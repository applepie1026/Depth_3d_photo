/**
 * measure.js — 加载期对已解析 PLY 做单遍几何测量，导出「旋转限幅」与「灵敏度」
 *
 * 背景：交互把旋转角度硬限幅为 CONFIG.MAX_YAW / MAX_PITCH（±8°），对模型一视同仁。
 * 但 mesh 的“抗旋转能力”随模型差异很大（外推边界宽度 / 深度杠杆臂 / 画幅宽高比），
 * 写死限幅要么露洞（前景边界后的遮挡洞、画面边缘外背景楔形 #181818），要么转不够。
 *
 * 做法：解析完成后调用 measureRotModel(data, cfg)，用三路从 mesh 自身测得的信号，
 * 按轴（yaw 用水平几何，pitch 用垂直几何）推导限幅：
 *   1) alpha=5 外推边界相对原图画幅的超框宽度（每侧 p99 像素，弱侧取 min）
 *   2) 近/远深度杠杆臂：gap=(p99-p1)/mean 驱动遮挡保守因子；lever=1-mean/p99 描述
 *      轨道视差下远平面相对枢轴的滑移（深背景 → 每度暴露更多 → 收紧）
 *   3) 画幅宽高比：经 imgHalf 与 tan(hFov|vFov/2) 逐轴独立计入，非方形自然 yaw≠pitch
 * 灵敏度随限幅自适应：sens = limit / PX_FULL —— 满摆 ≈ PX_FULL 拖距，跨模型手感一致，
 * 不再“拖 100px 就打满”。
 *
 * 无 alpha=5（未外推文件，如 `extrapolate_border: False`）→ LIMIT_FALLBACK_DEG，与旧硬限幅逐字节一致。
 *
 * 依赖：data 为 parsePLY 产物 { positions(已 y=-y,z=-z → 深度=-z), alphas, W, H,
 *        hFov, vFov, vertexCount }。纯 CPU 单遍 O(Nv)，无 GPU / 渲染依赖；
 *        ASCII / 任意顶点布局均可用（吃解析后的统一数组）。
 *
 * 暴露：PLYViewer.measureRotModel(data, cfg?)
 *        → { yawLimit, pitchLimit, yawSensDeg, pitchSensDeg, diag }
 */
(function (global) {
  'use strict';

  var PV = (global.PLYViewer = global.PLYViewer || {});

  var MIN_SIDE = 50;      // 单侧超框顶点数下限（不足视为缺侧）
  var SAMPLE = 2048;      // 深度分位数采样子点数（等距抽样，避免全量排序）

  function clamp(v, lo, hi) { return v < lo ? lo : (v > hi ? hi : v); }

  /** 升序数组分位数（线性取整索引；调用方保证 arr 已排序） */
  function quantile(arr, p) {
    var L = arr.length;
    if (!L) return NaN;
    return arr[clamp(Math.round((p / 100) * (L - 1)), 0, L - 1)];
  }

  /** 单侧超框数组的 p99；样本不足返回 NaN */
  function sideP99(arr) {
    if (arr.length < MIN_SIDE) return NaN;
    var b = arr.slice().sort(function (a, x) { return a - x; });
    return quantile(b, 99);
  }

  /**
   * 解析完成后调用一次。
   * @param {object} data  parsePLY 结果
   * @param {object} [cfg] CONFIG（缺省用模块内置默认，便于独立测试）
   * @returns {{ yawLimit:number, pitchLimit:number, yawSensDeg:number,
   *             pitchSensDeg:number, diag:object }}
   */
  PV.measureRotModel = function (data, cfg) {
    cfg = cfg || {};
    var FLOOR    = (cfg.LIMIT_FLOOR_DEG    != null) ? cfg.LIMIT_FLOOR_DEG    : 3;
    var CEIL     = (cfg.LIMIT_CEIL_DEG     != null) ? cfg.LIMIT_CEIL_DEG     : 12;
    var FALLBACK = (cfg.LIMIT_FALLBACK_DEG != null) ? cfg.LIMIT_FALLBACK_DEG : 8;
    var CAL_K    = (cfg.CAL_K              != null) ? cfg.CAL_K              : 5.0;
    var CAL_O    = (cfg.CAL_O              != null) ? cfg.CAL_O              : 0.2;
    var PX_FULL  = (cfg.PX_FULL            != null) ? cfg.PX_FULL            : 300;

    function lim() {
      var y = FALLBACK, p = FALLBACK;
      var px = PX_FULL > 0 ? PX_FULL : 300;
      return {
        yawLimit: y, pitchLimit: p,
        yawSensDeg: y / px, pitchSensDeg: p / px
      };
    }
    var res = lim();
    var diag = { hasBorder: false };

    var pos = data.positions;
    var alphas = data.alphas;
    var Nv = data.vertexCount;
    if (!pos || !alphas || !(Nv > 0) || pos.length < Nv * 3 || alphas.length < Nv) {
      res.diag = diag;
      return res;
    }
    var W = data.W, H = data.H, hFov = data.hFov, vFov = data.vFov;
    var needX = (W > 0) && (hFov > 0);
    var needY = (H > 0) && (vFov > 0);
    if (!needX && !needY) { res.diag = diag; return res; }
    var tanH = needX ? Math.tan(hFov / 2) : 0;
    var tanV = needY ? Math.tan(vFov / 2) : 0;

    // ---- 单遍扫描 ----
    var sum = 0, dN = 0, hasBorder = false;
    var step = Math.max(1, Math.floor(Nv / SAMPLE));
    var dSamples = [];
    // 超框侧桶：yaw 右/左（qX>0 / <0）；pitch 顶/底（qY>0 / <0），q 为帧归一坐标
    var oxR = [], oxL = [], oyT = [], oyB = [];

    for (var i = 0; i < Nv; i++) {
      var z = -pos[i * 3 + 2];          // 深度 = -z（three.js 空间，y=-y,z=-z 已翻转）
      if (!(z > 1e-6)) continue;        // 非正深度视为退化顶点，跳过
      sum += z; dN++;
      if ((i % step) === 0) dSamples.push(z);

      if (alphas[i] === 5) {
        hasBorder = true;
        if (needX) {
          var qx = pos[i * 3] / (tanH * z);
          if (qx > 1) oxR.push((qx - 1) * (W / 2));
          else if (qx < -1) oxL.push((-qx - 1) * (W / 2));
        }
        if (needY) {
          var qy = pos[i * 3 + 1] / (tanV * z);
          if (qy > 1) oyT.push((qy - 1) * (H / 2));
          else if (qy < -1) oyB.push((-qy - 1) * (H / 2));
        }
      }
    }

    if (!(dN > 0)) { res.diag = diag; return res; }
    var d0 = sum / dN;
    dSamples.sort(function (a, b) { return a - b; });
    var dNear = quantile(dSamples, 1);
    var dFar = quantile(dSamples, 99);
    diag = { hasBorder: hasBorder, d0: d0, dNear: dNear, dFar: dFar, pxFull: PX_FULL, verts: Nv };

    function axisLimit(tanF, imgHalf, arrNeg, arrPos) {
      var info = { overhangPx: null, delta: null };
      var pN = sideP99(arrNeg), pP = sideP99(arrPos);
      if (!isNaN(pN) && !isNaN(pP)) info.overhangPx = Math.min(pN, pP);  // 弱侧胜出
      else if (!isNaN(pN)) info.overhangPx = pN;
      else if (!isNaN(pP)) info.overhangPx = pP;

      if (!hasBorder) return { value: FALLBACK, info: info };
      if (info.overhangPx == null || !(info.overhangPx > 0) ||
          !(tanF > 0) || !(imgHalf > 0) ||
          !(dFar > 0) || !(d0 > 0)) {
        return { value: FALLBACK, info: info };
      }
      info.delta = info.overhangPx / imgHalf;
      var gap = Math.max((dFar - dNear) / d0, 0);
      var lever = Math.max(1 - d0 / dFar, 0.05);              // 近平面模型极宽容
      var occDamp = 1 + CAL_O * Math.max(gap - 1, 0);         // 深度差驱动去遮挡，保守收紧
      var raw = CAL_K * info.delta * tanF * (180 / Math.PI) / lever / occDamp;
      var value = clamp(raw, FLOOR, CEIL);
      return { value: value, info: info };
    }

    var ay = axisLimit(tanH, W / 2, oxL, oxR);   // yaw：水平（弱侧取左右 min）
    var ap = axisLimit(tanV, H / 2, oyB, oyT);   // pitch：垂直
    diag.yaw = ay.info; diag.pitch = ap.info;

    var px = PX_FULL > 0 ? PX_FULL : 300;
    res.yawLimit = ay.value; res.pitchLimit = ap.value;
    res.yawSensDeg = ay.value / px; res.pitchSensDeg = ap.value / px;
    res.diag = diag;
    return res;
  };
})(typeof window !== 'undefined' ? window : globalThis);

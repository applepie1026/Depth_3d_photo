/**
 * scene.js — three.js 场景 / 相机 / 渲染循环（本地 UMD r147，无 ES Module）
 *
 * 只做渲染职责：接收解析结果构造 BufferGeometry/Mesh，每个 rAF tick 依据
 * 共享 state（平移/旋转/滚轮的目标与当前值）低通插值后摆放相机并渲染。
 * 交互与状态由 interactions.js / main.js 驱动；本文件不持有 DOM 之外的逻辑。
 *
 * 相机位姿推导（与旧版静止位逐项对齐 + 旋转扩展）见注释 buildPose：
 *   - 静止: 相机位于 (cTx, cTy, mcz + planeW/tan(fov/2))，视线 -z；
 *   - 旋转: 绕注视点 (0,0,mcz) 的轨道 (yaw/pitch)，平移量(planeW 归一化)投影到视图右/上轴；
 *   - yaw=pitch=0 时严格退化为旧版平移语义（不做 lookAt 把视线拉向中心）。
 */

(function (global) {
  'use strict';

  var PV = (global.PLYViewer = global.PLYViewer || {});
  var THREE = global.THREE;

  /**
   * 创建渲染器
   * @param {object} cfg  CONFIG（背景色、抗锯齿、面裁剪等）
   * @param {HTMLElement} container  画布容器
   */
  PV.createRenderer = function (cfg, container) {
    var renderer, scene, camera;
    var model = null;          // 当前模型几何信息
    var el;                    // canvas
    var cw = 1, ch = 1;        // 当前画布 css 尺寸
    var onStats = null;        // 渲染后回调（更新底栏）
    var disposed = false;

    // ---------- 基础 ----------
    scene = new THREE.Scene();
    scene.background = new THREE.Color(cfg.BG);
    camera = new THREE.PerspectiveCamera(53, 1, 0.05, 2000);

    renderer = new THREE.WebGLRenderer({
      antialias: true,
      powerPreference: 'high-performance'
    });
    renderer.setPixelRatio(Math.max(window.devicePixelRatio || 1, cfg.PIXEL_RATIO_CAP));
    container.appendChild(renderer.domElement);
    el = renderer.domElement;
    el.style.display = 'block';
    el.style.cursor = 'grab';

    // letterbox：在容器内按 PLY 宽高比居中（不拉伸）
    function letterbox() {
      var W = (model && model.data) ? model.data.W : 1;
      var H = (model && model.data) ? model.data.H : 1;
      var fw = container.clientWidth || 1;
      var fh = container.clientHeight || 1;
      var asp = W / H;
      var w, h;
      if (fw / fh > asp) { h = fh; w = h * asp; } else { w = fw; h = w / asp; }
      cw = Math.max(1, Math.round(w));
      ch = Math.max(1, Math.round(h));
      renderer.setSize(cw, ch, false);
      camera.aspect = cw / ch;
      camera.updateProjectionMatrix();
      el.style.width = cw + 'px';
      el.style.height = ch + 'px';
      el.style.marginLeft = Math.floor((fw - cw) / 2) + 'px';
      el.style.marginTop = Math.floor((fh - ch) / 2) + 'px';
    }

    // ---------- 几何构建 ----------
    function setModel(data) {
      clearModel();
      var geo = new THREE.BufferGeometry();
      geo.setAttribute('position', new THREE.BufferAttribute(data.positions, 3));
      // 颜色为原始 sRGB 字节 (0..255)，normalized=true 让 GPU 除 255
      geo.setAttribute('color', new THREE.BufferAttribute(data.colors, 3, true));
      geo.setIndex(new THREE.BufferAttribute(data.indices, 1));

      var mat = new THREE.MeshBasicMaterial({
        vertexColors: true,
        side: cfg.MAT_SIDE,
        color: 0xffffff
      });

      var mesh = new THREE.Mesh(geo, mat);
      scene.add(mesh);

      // 计算平均位置（质心），推导相机静止位
      var pos = data.positions, N = data.vertexCount, i;
      var sx = 0, sy = 0, sz = 0;
      for (i = 0; i < N; i++) { sx += pos[i * 3]; sy += pos[i * 3 + 1]; sz += pos[i * 3 + 2]; }
      var mcx = sx / N, mcy = sy / N, mcz = sz / N;
      var origFov = Math.round(data.vFov * 180 / Math.PI) || 53;
      var baseDist = Math.abs(mcz) || 1e-6;
      var planeW = Math.tan(origFov * Math.PI / 360) * baseDist;

      model = {
        mesh: mesh, geo: geo, mat: mat,
        data: data,
        mcx: mcx, mcy: mcy, mcz: mcz,
        origFov: origFov, baseDist: baseDist, planeW: planeW
      };
      letterbox();
    }

    function clearModel() {
      if (!model) return;
      scene.remove(model.mesh);
      if (model.geo) model.geo.dispose();
      if (model.mat) model.mat.dispose();
      model = null;
    }

    /** 用给定索引数组（或 null=用原始）重建 index 并更新绘制 */
    function setVisibleIndex(idx) {
      if (!model) return;
      var geo = model.geo;
      var old = geo.getIndex();
      if (idx) {
        geo.setIndex(new THREE.BufferAttribute(idx, 1));
      } else {
        geo.setIndex(new THREE.BufferAttribute(model.data.indices, 1));
      }
      if (old) old.dispose && old.dispose();
    }

    // ---------- 相机位姿 ----------
    // R = Ry(yaw) * Rx(pitch)，作用于偏移 (0,0,r) 与平移量 (cTx,cTy,0)
    function buildPose(s) {
      var g = model;
      var yawR = s.yawC * Math.PI / 180;
      var pitchR = s.pitchC * Math.PI / 180;
      var cy = Math.cos(yawR), sy = Math.sin(yawR);
      var cp = Math.cos(pitchR), sp = Math.sin(pitchR);

      function R(x, y, z) {
        var x1 = x;
        var y1 = y * cp - z * sp;
        var z1 = y * sp + z * cp;
        var x2 = x1 * cy + z1 * sy;
        var y2 = y1;
        var z2 = -x1 * sy + z1 * cy;
        return [x2, y2, z2];
      }

      var half = Math.max(s.cFov, 0.1) * Math.PI / 360;
      var t = Math.tan(half);
      var r = (t > 1e-9) ? g.planeW / t : g.baseDist;

      var off = R(0, 0, r);          // 轨道半径（含 FOV-dolly 缩短/拉长）
      var tr = R(s.cTx * g.planeW, s.cTy * g.planeW, 0);   // 平移(planeW 归一化)投影到视图右/上轴
      var fwd = R(0, 0, -1);         // 视线方向

      var px = tr[0] + off[0];
      var py = tr[1] + off[1];
      var pz = g.mcz + tr[2] + off[2];
      return {
        px: px, py: py, pz: pz,
        lx: px + fwd[0], ly: py + fwd[1], lz: pz + fwd[2]
      };
    }

    // ---------- 渲染循环 ----------
    function renderTick(s) {
      if (!model || disposed) return;
      // 低通插值
      s.cTx += (s.tTx - s.cTx) * cfg.LOWPASS_TRANS;
      s.cTy += (s.tTy - s.cTy) * cfg.LOWPASS_TRANS;
      s.yawC += (s.yawT - s.yawC) * cfg.LOWPASS_ROT;
      s.pitchC += (s.pitchT - s.pitchC) * cfg.LOWPASS_ROT;
      s.cFov += (s.tFov - s.cFov) * cfg.LOWPASS_FOV;

      var p = buildPose(s);
      camera.position.set(p.px, p.py, p.pz);
      camera.up.set(0, 1, 0);
      camera.lookAt(p.lx, p.ly, p.lz);
      camera.fov = s.cFov;
      camera.updateProjectionMatrix();

      el.style.cursor = s.dragging ? 'grabbing' : 'grab';
      renderer.render(scene, camera);
      if (onStats) onStats(s);
    }

    // ---------- 尺寸 ----------
    function resize() {
      if (!renderer || disposed) return;
      letterbox();
      // 待模型已加载时重算；无模型时也更新画布背景
      renderer.render(scene, camera);
    }

    // ---------- 对外 API ----------
    return {
      get canvas() { return el; },
      get hasModel() { return !!model; },
      get model() { return model; },
      setModel: setModel,
      clearModel: clearModel,
      setVisibleIndex: setVisibleIndex,
      renderTick: renderTick,
      resize: resize,
      setStats: function (cb) { onStats = cb; },
      dispose: function () {
        disposed = true;
        clearModel();
        renderer.dispose();
        if (el && el.parentNode) el.parentNode.removeChild(el);
      }
    };
  };
})(typeof window !== 'undefined' ? window : globalThis);

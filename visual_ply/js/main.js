/**
 * main.js — 入口装配：CONFIG 集中定义 + DOM 编排 + rAF 循环
 *
 * 流程：欢迎页选文件夹(output) → 立即进入主界面 + 顶部 PLY 下拉栏
 *       自动加载第一个；下拉切换某项 → 选中即解析渲染。
 * 任何“没选到 .ply”的情况都会弹窗提示，绝不无反应地停在欢迎页。
 */

(function () {
  'use strict';

  var PV = window.PLYViewer;
  var THREE = window.THREE;

  /* ---------------- 可调参数集中处 ---------------- */
  PV.CONFIG = {
    // 旋转视差（拖拽主交互，陀螺仪手感：前景/背景围绕对焦平面反向移动）
    // 安全模式限幅 = measure.js 初值 + 渲染探针标定（scene.js calibrateSafeLimits）；
    // 以下 ROT_SENS_DEG / MAX_YAW / MAX_PITCH 仅作“未测量模型/空态”的默认回退。
    ROT_SENS_DEG: 0.08,         // 每 px 度数（默认回退）
    MAX_YAW: 8,                 // 度（默认回退）
    MAX_PITCH: 8,               // 度（默认回退）
    // —— 自由模式（360°）：yaw 无限位，pitch 软限防 up 向量退化
    ROT_SENS_FREE: 0.12,        // 每 px 度数（固定值，避免小限幅模型一拖转半圈）
    PITCH_CAP_FREE: 85,         // 度（±90° lookAt up 向量退化 → 85 软限）
    // —— 按模型自适应限幅（measure.js 使用；缺省写这里，独立测试亦可内置默认）
    PX_FULL: 300,               // 满摆≈此拖距（px），sens = limit / PX_FULL
    LIMIT_FLOOR_DEG: 3,         // 限幅下限（保守兜底）
    LIMIT_CEIL_DEG: 12,         // 限幅上限
    LIMIT_FALLBACK_DEG: 8,      // 无 alpha=5 外推边界时的限幅（与旧硬限幅一致）
    CAL_K: 5.0,                 // 标定常数（锚定“moon ±8° 已露洞 → 落 ~5.2°”，见 measure.js 头注）
    CAL_O: 0.2,                 // 遮挡保守阻尼（深度 gap 越大越收紧）
    // —— 渲染探针（模式 A 加载期标定，见 scene.js calibrateSafeLimits）
    PROBE_FLOOR_DEG: 0.25,      // 二分下限；低于此仍露底（无外扩带文件）→ 限幅 0（近静态）
    // 滚轮/捏合 FOV 缩放（相对 origFov 的度数偏移，不受场景尺度影响）
    SCROLL_FOV_DEG: 3,
    SAFE_FOV_MIN_OFF: -3,       // 安全模式 FOV 下限（zoom-out 露底 → 只许推近 0）
    WHEEL_FOV_SENS_DEG: 0.0075, // 每归一化滚行 px（400px ≈ 3°）
    PINCH_FOV_SENS_DEG: 0.02,   // 每捏合 px
    // 低通插值系数
    LOWPASS_ROT: 0.10,
    LOWPASS_FOV: 0.12,
    // 渲染
    BG: 0x181818,
    PIXEL_RATIO_CAP: 2,        // pixelRatio 上限 = min(dpr,2)（评审 P2：原方向写反）
    MAT_SIDE: THREE.DoubleSide, // 文档四验证口径：2.5D 网格背面可见性需要
    PIVOT_RATIO: 0.4,           // 枢轴深度 = focusZ × 此比（近端侧，前景稳）
    VIEW_MODE_KEY: 'plyv_view_mode'  // 模式记忆（localStorage）
  };
  var cfg = PV.CONFIG;

  /* ---------------- DOM ---------------- */
  function $(id) { return document.getElementById(id); }
  var stage = $('stage');
  var fileNameEl = $('fileName');
  var appbar = $('appbar'), plySelect = $('plySelect'), plyCount = $('plyCount');
  var stYaw = $('stYaw'), stPitch = $('stPitch'), stFov = $('stFov'), stVerts = $('stVerts');
  var btnMode = $('btnMode');
  var welcome = $('welcome'), loading = $('loading'), dropmask = $('dropmask');
  var loadText = $('loadText'), progressFill = $('progressFill');
  var layerPanel = $('layerPanel'), layerList = $('layerList');
  var btnSem = $('btnSem');
  var inFolder = $('inFolder');

  /* ---------------- 状态 ---------------- */
  var state = {
    // 旋转（度；free 模式 yawT/yawC 自由累计，显示时归一化到 (-180,180]）
    yawT: 0, yawC: 0, pitchT: 0, pitchC: 0,
    // FOV（fovOff = 相对 origFov 的偏移，度）
    tFov: 53, cFov: 53, fovOff: 0,
    origFov: 53,
    // 旋转限幅/灵敏度（measure.js 初值 + 探针标定，加载时写入；复位不归零）
    yawLimit: null, pitchLimit: null,
    yawSensDeg: null, pitchSensDeg: null,
    // 视角模式：'safe'（有限旋转不露洞）| 'free'（360° 自由）
    viewMode: 'safe',
    dragging: false,
    // 当前模型
    pointCount: 0, faceCount: 0, loadedName: ''
  };

  var collection = [];        // 当前可用 File[]（一次选目录/拖拽后保留）
  var currentLayers = null;   // buildLayers 结果
  var layerEnabled = {};

  /* ---------------- 渲染器 ---------------- */
  var r = PV.createRenderer(cfg, stage);
  PV.bindInteractions(r.canvas, state, cfg);

  function deg(v) { return (Math.round(v) || 0) + '°'; }
  function normYaw(v) {   // free 模式 360° 累计角 → 显示 (-180, 180]
    var d = v % 360;
    if (d > 180) d -= 360; else if (d < -180) d += 360;
    return d;
  }
  r.setStats(function (s) {
    stYaw.textContent = deg(s.viewMode === 'free' ? normYaw(s.yawC) : s.yawC);
    stPitch.textContent = deg(s.pitchC);
    stFov.textContent = deg(s.cFov);
  });

  function loop() {
    requestAnimationFrame(loop);
    r.renderTick(state);
  }
  loop();
  window.addEventListener('resize', function () { r.resize(); });
  if ('ResizeObserver' in window) {
    new ResizeObserver(function () { r.resize(); }).observe(stage);
  }

  /* ---------------- 格式化 ---------------- */
  function cnCount(n) {
    if (n >= 10000) return (n / 10000).toFixed(1).replace(/\.0$/, '') + '万';
    return String(n);
  }
  function setStatus(text) { fileNameEl.textContent = text; }

  /* ---------------- 界面状态机 ---------------- */
  /** 离开欢迎页进入主界面（先于渲染成功发生，杜绝“卡在选择页”） */
  function enterViewer() {
    welcome.classList.add('hidden');
    appbar.classList.remove('hidden');
  }

  function showLoading(on) {
    loading.classList.toggle('hidden', !on);
    progressFill.style.width = '0%';
    if (on) loadText.textContent = '读取文件…';
  }

  /* ---------------- 下拉栏 ---------------- */
  function populateDropdown() {
    plySelect.innerHTML = '';
    collection.forEach(function (f) {
      var o = document.createElement('option');
      o.value = PV.filePath(f);
      o.textContent = PV.filePath(f);
      plySelect.appendChild(o);
    });
    plyCount.textContent = '共 ' + collection.length + ' 个';
    // 同步到当前加载项
    var cur = state.loadedName || (collection.length ? PV.filePath(collection[0]) : '');
    if (cur) plySelect.value = cur;
  }

  plySelect.addEventListener('change', function () {
    var path = plySelect.value;
    for (var i = 0; i < collection.length; i++) {
      if (PV.filePath(collection[i]) === path) { loadFile(collection[i]); break; }
    }
  });

  /* ---------------- 模型加载 ---------------- */
  var loadSeq = 0;   // 并发解析竞态保护

  function loadFile(file) {
    if (!file) return;
    enterViewer();               // 先离开欢迎页
    var my = ++loadSeq;
    setStatus('加载 ' + PV.filePath(file) + ' …');
    showLoading(true);

    PV.parsePLY(file, {
      onProgress: function (p) {
        if (my !== loadSeq) return;
        loadText.textContent = p.stage + '  ' + Math.round(p.frac * 100) + '%';
        progressFill.style.width = (p.frac * 100).toFixed(1) + '%';
      }
    }).then(function (data) {
      if (my !== loadSeq) return;   // 已被更新的加载取代
      // 解码内嵌纹理（PNG → THREE.Texture），异步完成后再建模型
      var texKeys = Object.keys(data.textures || {});
      var texMap = {};
      return Promise.all(texKeys.map(function (k) {
        return PV.bytesToTexture(data.textures[k], r.maxAnisotropy).then(function (t) {
          if (t) texMap[k] = t;
        });
      })).then(function () {
        if (my !== loadSeq) return;
        // 组装模型（submeshes + 纹理）
        r.setModel(data, texMap);
        currentLayers = PV.buildLayers(data.alphas, data.indices);

        // 按模型测量旋转限幅/灵敏度（单遍几何测量，见 js/measure.js）——探针初值
        var lim = PV.measureRotModel(data, cfg);
        state.yawLimit = lim.yawLimit;
        state.pitchLimit = lim.pitchLimit;
        state.yawSensDeg = lim.yawSensDeg;
        state.pitchSensDeg = lim.pitchSensDeg;
        console.log('[measure]', lim.diag, 'limit yaw/pitch =',
          state.yawLimit.toFixed(2), '/', state.pitchLimit.toFixed(2));

        // 模式 A 标定：渲染探针二分（只收紧不放宽；失败回退 measure 初值）
        var probe = r.calibrateSafeLimits({
          yawInit: state.yawLimit, pitchInit: state.pitchLimit,
          cap: cfg.LIMIT_CEIL_DEG, floor: cfg.PROBE_FLOOR_DEG
        });
        if (probe.ok) {
          state.yawLimit = probe.yawLimit;
          state.pitchLimit = probe.pitchLimit;
          console.log('[probe] ok, limit yaw/pitch =',
            probe.yawLimit.toFixed(2), '/', probe.pitchLimit.toFixed(2), probe.diag);
        } else {
          console.warn('[probe] failed, fallback to measure limits:', probe.reason);
        }
        // 灵敏度跟随最终限幅：满摆 ≈ PX_FULL 拖距（free 模式不用此值）
        state.yawSensDeg = state.yawLimit / (cfg.PX_FULL || 300);
        state.pitchSensDeg = state.pitchLimit / (cfg.PX_FULL || 300);

        // 复位相机 + 同步状态
        state.origFov = data.vFov ? Math.round(data.vFov * 180 / Math.PI) : 53;
        state.pointCount = data.vertexCount;
        state.faceCount = data.triangleCount;
        PV.resetState(state);
        setSemantic(false);   // 语义开关复位

        // 底栏统计（仅顶点数）
        stVerts.textContent = cnCount(data.vertexCount);

        // 图层面板（默认全选）
        layerEnabled = {};
        currentLayers.labels.forEach(function (a) { layerEnabled[a] = true; });
        buildLayerPanel();
        r.setVisibleIndex(null);

        state.loadedName = PV.filePath(file);
        setStatus(state.loadedName);
        if (plySelect.value !== state.loadedName) plySelect.value = state.loadedName;
        layerPanel.classList.add('hidden');
        showLoading(false);
      });
    }).catch(function (err) {
      if (my !== loadSeq) return;
      console.error(err);
      showLoading(false);
      setStatus('加载失败：' + PV.filePath(file));
      alert('PLY 解析失败: ' + (err && err.message ? err.message : err));
    });
  }

  /* ---------------- 语义着色开关（调试） ---------------- */
  function setSemantic(on) {
    r.setSemantic(on);
    state.semanticOn = on;
    btnSem.classList.toggle('active', on);
  }
  btnSem.addEventListener('click', function () {
    if (!r.hasModel) { alert('请先加载一个 PLY'); return; }
    setSemantic(!state.semanticOn);
  });

  /* ---------------- 视角模式（安全 / 自由，见《前端视角调整技术分析与实施报告》§4） ---------------- */
  function layersFiltered() {
    if (!currentLayers) return false;
    for (var i = 0; i < currentLayers.labels.length; i++) {
      if (!layerEnabled[currentLayers.labels[i]]) return true;
    }
    return false;
  }
  /** 图层过滤激活时安全模式的无洞保证不适用 → 按钮灰显提示 */
  function updateModeHint() {
    var filtered = layersFiltered();
    btnMode.classList.toggle('dimmed', filtered && state.viewMode === 'safe');
    btnMode.title = filtered
      ? '图层过滤激活——安全模式的无洞保证不适用（恢复全选后有效）'
      : '视角模式：安全=有限旋转不露洞 / 自由=360°自由旋转';
  }
  function setViewMode(mode, skipSave) {
    state.viewMode = (mode === 'free') ? 'free' : 'safe';
    btnMode.textContent = '视角: ' + (state.viewMode === 'free' ? '自由' : '安全');
    btnMode.classList.toggle('active', state.viewMode === 'free');
    if (!skipSave) {
      try { localStorage.setItem(cfg.VIEW_MODE_KEY, state.viewMode); } catch (_) {}
    }
    // 切回安全：目标角/FOV 收回限内（低通自动平滑，不跳变）
    PV.clampTargetsToLimits(state, cfg);
    updateModeHint();
  }
  btnMode.addEventListener('click', function () {
    setViewMode(state.viewMode === 'safe' ? 'free' : 'safe');
  });
  // 初始模式：localStorage 记忆（默认安全）
  (function () {
    var saved = null;
    try { saved = localStorage.getItem(cfg.VIEW_MODE_KEY); } catch (_) {}
    setViewMode(saved === 'free' ? 'free' : 'safe', true);
  })();

  /* ---------------- 采集入口：选文件夹 / 拖拽 ---------------- */
  function addFiles(files) {
    if (!files || !files.length) {
      alert('未找到 .ply 文件——请选择包含 output/<图名>/mesh/*.ply 的文件夹，或拖入 .ply 文件');
      return;
    }
    collection = files;                 // 新选择替换旧集合
    populateDropdown();
    enterViewer();
    loadFile(collection[0]);            // 自动加载第一个
  }

  inFolder.addEventListener('change', function () {
    var files = PV.collectPLY(inFolder.files);
    console.log('[picker] ply found =', files.length);
    inFolder.value = '';
    addFiles(files);
  });

  $('btnPickFolder').addEventListener('click', function () { inFolder.click(); });
  $('btnFolder').addEventListener('click', function () { inFolder.click(); });

  // 拖拽（文件夹 / 文件均可）
  var dragDepth = 0;
  document.addEventListener('dragenter', function (e) {
    e.preventDefault();
    dragDepth++;
    dropmask.classList.remove('hidden');
  });
  document.addEventListener('dragleave', function (e) {
    e.preventDefault();
    dragDepth--;
    if (dragDepth <= 0) { dragDepth = 0; dropmask.classList.add('hidden'); }
  });
  document.addEventListener('dragover', function (e) { e.preventDefault(); });
  document.addEventListener('drop', function (e) {
    e.preventDefault();
    dragDepth = 0;
    dropmask.classList.add('hidden');
    PV.walkDataTransfer(e.dataTransfer).then(function (files) {
      if (!files.length) { alert('未发现 .ply 文件'); return; }
      addFiles(files);
    });
  });

  /* ---------------- 复位 / 图层 ---------------- */
  $('btnReset').addEventListener('click', function () { PV.resetState(state); });

  $('btnLayers').addEventListener('click', function () {
    if (!currentLayers) { alert('请先加载一个 PLY'); return; }
    layerPanel.classList.toggle('hidden');
  });
  $('lpClose').addEventListener('click', function () { layerPanel.classList.add('hidden'); });

  // 图层色板（按 alpha 固定，便于稳定记忆）
  var LAYER_COLORS = { 1: '#4cc9f0', 2: '#f7b733', 3: '#fc6d6d', 4: '#7ef0a6', 5: '#c86bfa' };
  function layerColor(a) { return LAYER_COLORS[a] || '#8899aa'; }

  function buildLayerPanel() {
    layerList.innerHTML = '';
    var layers = currentLayers;
    layerEnabled = {};
    layers.labels.forEach(function (a) {
      layerEnabled[a] = true;
      var label = document.createElement('label');
      label.className = 'layer-item';
      var cb = document.createElement('input');
      cb.type = 'checkbox';
      cb.checked = true;
      cb.addEventListener('change', function () {
        layerEnabled[a] = cb.checked;
        applyLayerFilter();
      });
      var dot = document.createElement('span');
      dot.className = 'dot';
      dot.style.background = layerColor(a);
      var txt = document.createElement('span');
      txt.textContent = PV.layerLegend(a);
      var cnt = document.createElement('span');
      cnt.className = 'cnt';
      cnt.textContent = cnCount(layers.counts[a]) + '面';
      label.appendChild(cb);
      label.appendChild(dot);
      label.appendChild(txt);
      label.appendChild(cnt);
      layerList.appendChild(label);
    });
    updateModeHint();
  }

  function applyLayerFilter() {
    var idx = PV.mergeVisible(currentLayers, layerEnabled, null);
    r.setVisibleIndex(idx);
    updateModeHint();
  }

  /* ---------------- 测试钩子（供自动化验证 / 排查，体积很小） ---------------- */
  window.PLYApp = {
    addFiles: addFiles,
    loadFile: loadFile,
    openFolder: function () { inFolder.click(); },
    getState: function () { return state; },
    hasModel: function () { return r.hasModel; }
  };

  /* ---------------- 空状态默认提示 ---------------- */
  setStatus('3D Photo — PLY Viewer');
})();

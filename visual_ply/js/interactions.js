/**
 * interactions.js — 交互：旋转视差（拖拽主交互，双模式限幅） + 滚轮 FOV + R 复位
 *
 * 只改共享 state 的目标值(yawT/pitchT/fovOff/tFov)，平滑过渡由
 * scene.js 渲染循环低通完成；状态读写在 main.js 的 state 对象上。
 *
 * 视角模式（state.viewMode，main.js 切换/记忆）：
 *   safe：yaw/pitch 限幅（measure.js 初值 + scene.js 渲染探针标定），FOV 只许推近
 *   free：yaw 无限位（360° 自由），pitch ±PITCH_CAP_FREE 软限，FOV ±SCROLL_FOV_DEG
 * 手势分配：
 *   鼠标左键/右键拖拽 = 旋转视差（yaw/pitch 轨道，前景与背景围绕对焦平面反向移动）
 *   滚轮              = FOV 缩放（度数制不受场景尺度影响）
 *   R / 复位按钮      = 角度/FOV 归零（模式与限幅保持）
 * 触屏：单指 = 旋转；双指 = 质心旋转 + 捏合调 FOV。
 * 依赖 CSS：#stage canvas { touch-action: none; }（否则浏览器接管触摸手势）
 */

(function (global) {
  'use strict';

  var PV = (global.PLYViewer = global.PLYViewer || {});

  // 与旧版一致的 smoothclamp（限幅并平滑逼近上限）
  function smoothclamp(v, limit) {
    if (!(limit > 0)) return 0;   // 限幅 0（探针判"锁死"）→ 恒 0；防 0/0=NaN 进入相机
    var a = Math.abs(v);
    if (a < limit * 0.7) return v;
    return Math.sign(v) * limit * (0.7 + 0.3 * Math.tanh((a / limit - 0.7) / 0.3));
  }

  /** 归零角度/FOV 目标与当前值（复位；模式与限幅保持） */
  PV.resetState = function (s) {
    s.yawT = 0; s.yawC = 0; s.pitchT = 0; s.pitchC = 0;
    s.fovOff = 0;
    s.tFov = s.origFov; s.cFov = s.origFov;
  };

  /** 模式切换/标定后：把目标值收回当前模式限内（低通自动平滑过渡，不跳变） */
  PV.clampTargetsToLimits = function (s, cfg) {
    if (s.viewMode === 'free') {
      s.pitchT = smoothclamp(s.pitchT, cfg.PITCH_CAP_FREE);
      return;
    }
    var yl = (s.yawLimit != null) ? s.yawLimit : cfg.MAX_YAW;
    var pl = (s.pitchLimit != null) ? s.pitchLimit : cfg.MAX_PITCH;
    s.yawT = smoothclamp(s.yawT, yl);
    s.pitchT = smoothclamp(s.pitchT, pl);
    var fmin = (cfg.SAFE_FOV_MIN_OFF != null) ? cfg.SAFE_FOV_MIN_OFF : -cfg.SCROLL_FOV_DEG;
    if (s.fovOff > 0) s.fovOff = 0;         // 安全模式禁 zoom-out（视锥宽于照片锥即露底）
    if (s.fovOff < fmin) s.fovOff = fmin;
    s.tFov = s.origFov + s.fovOff;
  };

  /**
   * 绑定画布交互
   * @param {HTMLCanvasElement} canvas
   * @param {object} s  state（fovOff 为相对 origFov 的度数；viewMode 决定限幅分支）
   * @param {object} cfg CONFIG
   */
  PV.bindInteractions = function (canvas, s, cfg) {
    var ptrs = {};              // pointerId -> {x,y}
    var g = null;              // 双指手势快照 {cx,cy,dist}

    function applyFovDelta(ddeg) {
      if (s.viewMode === 'safe') {
        // 安全模式只许推近：zoom-out 视锥宽于照片锥 → 正视即露底
        var fmin = (cfg.SAFE_FOV_MIN_OFF != null) ? cfg.SAFE_FOV_MIN_OFF : -cfg.SCROLL_FOV_DEG;
        s.fovOff = Math.min(0, Math.max(fmin, s.fovOff + ddeg));
      } else {
        s.fovOff = smoothclamp(s.fovOff + ddeg, cfg.SCROLL_FOV_DEG);
      }
      s.tFov = s.origFov + s.fovOff;
    }
    function applyRot(dx, dy) {
      // 双模式：safe=标定限幅（灵敏度随限幅）；free=yaw 无限位、pitch 软限、固定灵敏度
      var sy, sp, yl, pl;
      if (s.viewMode === 'free') {
        sy = sp = cfg.ROT_SENS_FREE;
        yl = null; pl = cfg.PITCH_CAP_FREE;
      } else {
        // 限幅/灵敏度优先取按模型标定的值（main.js 加载时写入 state），
        // 未加载模型（空态）回退 CONFIG 默认。
        sy = (s.yawSensDeg != null) ? s.yawSensDeg : cfg.ROT_SENS_DEG;
        sp = (s.pitchSensDeg != null) ? s.pitchSensDeg : cfg.ROT_SENS_DEG;
        yl = (s.yawLimit != null) ? s.yawLimit : cfg.MAX_YAW;
        pl = (s.pitchLimit != null) ? s.pitchLimit : cfg.MAX_PITCH;
      }
      s.yawT -= dx * sy;
      s.pitchT += dy * sp;
      if (yl != null) s.yawT = smoothclamp(s.yawT, yl);
      if (pl != null) s.pitchT = smoothclamp(s.pitchT, pl);
    }

    function count() { var n = 0; for (var k in ptrs) n++; return n; }
    function active() {
      var ids = [];
      for (var k in ptrs) ids.push(k);
      return ids;
    }

    function onDown(e) {
      e.preventDefault();
      ptrs[e.pointerId] = { x: e.clientX, y: e.clientY };
      try { canvas.setPointerCapture(e.pointerId); } catch (_) {}
      s.dragging = true;
      g = null;
    }

    function onMove(e) {
      var p = ptrs[e.pointerId];
      if (!p) return;
      var dx = e.clientX - p.x;
      var dy = e.clientY - p.y;
      p.x = e.clientX; p.y = e.clientY;
      e.preventDefault();

      var n = count();
      if (n >= 2 && e.pointerType === 'touch') {
        // 双指：质心旋转 + 捏合调 FOV
        recomputeGesture();
        if (g && (g.dcx !== 0 || g.dcy !== 0)) applyRot(g.dcx, g.dcy);
        if (g && Math.abs(g.dpinch) > 1e-3) {
          applyFovDelta(-g.dpinch * cfg.PINCH_FOV_SENS_DEG);  // 张开=放大(FOV变小)
        }
        return;
      }
      applyRot(dx, dy);
    }

    function recomputeGesture() {
      var ids = active();
      if (ids.length < 2) { g = null; return; }
      var a = ptrs[ids[0]], b = ptrs[ids[1]];
      var cx = (a.x + b.x) / 2, cy = (a.y + b.y) / 2;
      var dist = Math.hypot(b.x - a.x, b.y - a.y) || 1;
      if (!g) {
        g = { cx: cx, cy: cy, dist: dist, dcx: 0, dcy: 0, dpinch: 0 };
      } else {
        g.dcx = cx - g.cx; g.dcy = cy - g.cy;
        g.dpinch = dist - g.dist;
        g.cx = cx; g.cy = cy; g.dist = dist;
      }
    }

    function onUp(e) {
      if (ptrs[e.pointerId]) delete ptrs[e.pointerId];
      if (count() === 0) s.dragging = false;
      g = null;
    }

    function onWheel(e) {
      e.preventDefault();
      var dy = e.deltaY * (e.deltaMode === 1 ? 33 : 1);   // 行模式(Firefox)归一为像素
      applyFovDelta(-dy * cfg.WHEEL_FOV_SENS_DEG);        // 下滚=放大(FOV变小)，沿旧约定
    }

    function onKey(e) {
      if (e.key === 'r' || e.key === 'R') {
        if (!(e.target && (e.target.tagName === 'INPUT'))) {
          PV.resetState(s);
          if (cfg.onReset) cfg.onReset();
        }
      }
    }

    function onCtx(e) { e.preventDefault(); }

    canvas.addEventListener('pointerdown', onDown);
    canvas.addEventListener('pointermove', onMove);
    canvas.addEventListener('pointerup', onUp);
    canvas.addEventListener('pointercancel', onUp);
    canvas.addEventListener('wheel', onWheel, { passive: false });
    canvas.addEventListener('contextmenu', onCtx);
    window.addEventListener('keydown', onKey);
  };
})(typeof window !== 'undefined' ? window : globalThis);

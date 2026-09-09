/**
 * scene.js — three.js 场景 / 相机 / 渲染循环（本地 UMD r147，无 ES Module）
 *
 * 职责：接收解析结果（含 submeshes + 解码后纹理）构造 BufferGeometry/Mesh，
 * 每个 rAF tick 依共享 state（yaw/pitch 目标与当前、fov、pan）低通插值后
 * 摆放「枢轴相机」并渲染。交互/状态由 interactions.js / main.js 驱动。
 *
 * 材质四分支（顺序关键）：
 *   ① uvs + colors + alpha + tex  → ShaderMaterial（UV 纹理 PLY 主路径）
 *   ② 仅 tex                     → MeshBasicMaterial(map)
 *   ③ 仅 colors                  → MeshBasicMaterial(vertexColors)（老 16B 兜底）
 *   ④ 均无                       → 灰 0x888888
 * 所有材质 DoubleSide（2.5D 网格背面可见性）。
 *
 * 色彩链（线性空间统一混合，防灰/暗）：
 *   顶点色：解析期 CPU LUT sRGB→linear；纹理：encoding=sRGB（GPU SRGB8 采样自动解码）
 *   renderer.outputEncoding = sRGBEncoding —— 内建材质自动 linear→sRGB 编码；
 *   ShaderMaterial 手动编码（1.055*pow(col,1/2.4)−0.055），无自动编码 chunk、不双编码。
 *
 * 相机：文档四「枢轴模型」——绕图像轴 F=(0,0,pivotZ) 有限范围球面轨道 + lookAt(F)，
 *   pivotZ = focusZ(alpha==1 顶点均值 z) × PIVOT_RATIO；yaw=pitch=0 ⇒ 相机=锥顶(0,0,0)。
 *   无平移（Shift+平移已按需求移除：平移使视线偏离锥轴，是"露底"风险源）；
 *   FOV dolly 不改枢轴。安全模式另有加载期"渲染探针"标定安全限幅（calibrateSafeLimits）。
 */

(function (global) {
  'use strict';

  var PV = (global.PLYViewer = global.PLYViewer || {});
  var THREE = global.THREE;

  var SHADER_VERT = [
    'attribute vec3 aColor;',
    'attribute float aSem;',
    'attribute float aMask;',
    'varying vec3 vColor;',
    'varying float vAlpha;',
    'varying float vMask;',
    'varying vec2 vUv;',
    'void main(){',
    '  vColor = aColor;',
    '  vAlpha = aSem;',
    '  vMask = aMask;',
    '  vUv = uv;',
    '  gl_Position = projectionMatrix * modelViewMatrix * vec4(position, 1.0);',
    '}'
  ].join('\n');

  var SHADER_FRAG = [
    'precision highp float;',
    'uniform sampler2D map;',
    'varying vec3 vColor;',
    'varying float vAlpha;',
    'varying float vMask;',
    'varying vec2 vUv;',
    'void main(){',
    '  vec3 tex = texture2D(map, vUv).rgb;',                       // 纹理 linear（GPU SRGB8 解码）
    '  float wM = fwidth(vMask);',                                 // 切换线屏幕宽度
    '  float mMask = clamp((vMask - 0.5) / (3.0 * max(wM, 1e-6)) + 0.5, 0.0, 1.0);', // ~3px AA
    '  float useTex = step(1.0, 2.0 - vAlpha) * mMask;',           // code-1 且非撕裂带 → 纹理
    '  vec3 col = mix(vColor, tex, useTex);',                      // 两个 linear 混合
    '  col = clamp(1.055 * pow(col, vec3(1.0 / 2.4)) - 0.055, 0.0, 1.0);', // 手动 linear→sRGB
    '  gl_FragColor = vec4(col, 1.0);',
    '}'
  ].join('\n');

  // 语义着色（调试）— 独立 Shader，不采样纹理
  var SEM_VERT = [
    'attribute vec3 aSemColor;',
    'varying vec3 vSemColor;',
    'void main(){',
    '  vSemColor = aSemColor;',
    '  gl_Position = projectionMatrix * modelViewMatrix * vec4(position, 1.0);',
    '}'
  ].join('\n');
  var SEM_FRAG = [
    'precision highp float;',
    'varying vec3 vSemColor;',
    'void main(){ gl_FragColor = vec4(vSemColor, 1.0); }'
  ].join('\n');

  // 语义码 → RGB（线性域近似：绿/红/橙/黄/蓝）
  function semColor(a) {
    switch (a) {
      case 1: return [0.0, 0.85, 0.1];    // 绿 原图
      case 2: return [0.85, 0.1, 0.1];    // 红 补绘1
      case 3: return [1.0, 0.55, 0.0];    // 橙 补绘2
      case 4: return [0.9, 0.8, 0.1];     // 黄 遮挡
      case 5: return [0.2, 0.4, 1.0];     // 蓝 外扩
      default: return [0.55, 0.55, 0.55]; // 灰
    }
  }

  PV.createRenderer = function (cfg, container) {
    var renderer, scene, camera;
    var model = null;
    var el;
    var cw = 1, ch = 1;
    var onStats = null;
    var disposed = false;

    scene = new THREE.Scene();
    scene.background = new THREE.Color(cfg.BG);
    camera = new THREE.PerspectiveCamera(53, 1, 0.05, 2000);

    renderer = new THREE.WebGLRenderer({ antialias: true, powerPreference: 'high-performance' });
    renderer.outputEncoding = THREE.sRGBEncoding;          // r147
    // pixelRatio 上限（修：原方向写反 max → min，评审 P2 + 文档四双重依据）
    renderer.setPixelRatio(Math.min(window.devicePixelRatio || 1, cfg.PIXEL_RATIO_CAP || 2));
    container.appendChild(renderer.domElement);
    el = renderer.domElement;
    el.style.display = 'block';
    el.style.cursor = 'grab';

    var maxAniso = renderer.capabilities.getMaxAnisotropy();

    // letterbox：按 PLY 宽高比居中（不拉伸）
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

    /* ---------- 几何/材质构建 ---------- */

    function uvShaderMat(tex) {
      return new THREE.ShaderMaterial({
        uniforms: { map: { value: tex } },
        vertexShader: SHADER_VERT,
        fragmentShader: SHADER_FRAG,
        side: cfg.MAT_SIDE,
        extensions: { derivatives: true }     // WebGL1 fwidth
      });
    }

    /** 为 submesh 装配 BufferGeometry + 材质，返回 THREE.Mesh */
    function buildSubMesh(sm, texMap, vOffset) {
      var geo = new THREE.BufferGeometry();
      geo.setAttribute('position', new THREE.BufferAttribute(sm.verts, 3));
      if (sm.uvs) geo.setAttribute('uv', new THREE.BufferAttribute(sm.uvs, 2));
      if (sm.faces) geo.setIndex(new THREE.BufferAttribute(sm.faces, 1));
      geo.computeVertexNormals();

      // 语义色（调试）属性：所有子网格都挂，独立于顶点色
      var N = sm.verts.length / 3;
      var semArr = new Float32Array(N * 3);
      if (sm.alphas) {
        for (var i = 0; i < N; i++) {
          var c = semColor(sm.alphas[i]);
          semArr[i * 3] = c[0]; semArr[i * 3 + 1] = c[1]; semArr[i * 3 + 2] = c[2];
        }
      } else {
        var g = 0.55;
        for (var k = 0; k < N * 3; k++) semArr[k] = g;
      }
      geo.setAttribute('aSemColor', new THREE.BufferAttribute(semArr, 3));

      var tex = (sm.texName && texMap) ? texMap[sm.texName] : null;
      var mat;
      if (sm.uvs && sm.colors && sm.alphas && tex) {
        // ShaderMaterial 路径：aColor/aSem/aMask + uv
        var aColor = new Float32Array(N * 3);
        for (var p = 0; p < N * 3; p++) aColor[p] = sm.colors[p] / 255;   // 线性
        geo.setAttribute('aColor', new THREE.BufferAttribute(aColor, 3));
        var aSem = new Float32Array(N);
        var aMask = new Float32Array(N);
        for (var q = 0; q < N; q++) {
          aSem[q] = sm.alphas[q];
          aMask[q] = (sm.texMask && sm.texMask[q] !== 0) ? 1 : 1;
          if (sm.texMask && sm.texMask[q] === 0) aMask[q] = 0;
        }
        geo.setAttribute('aSem', new THREE.BufferAttribute(aSem, 1));
        geo.setAttribute('aMask', new THREE.BufferAttribute(aMask, 1));
        mat = uvShaderMat(tex);
      } else if (tex) {
        mat = new THREE.MeshBasicMaterial({ map: tex, side: cfg.MAT_SIDE });
      } else if (sm.colors) {
        // 老 16B 顶点色兜底（MeshBasic vertexColors 需要属性名 'color'）
        var lin = new Float32Array(N * 3);
        for (var t = 0; t < N * 3; t++) lin[t] = sm.colors[t] / 255;
        geo.setAttribute('color', new THREE.BufferAttribute(lin, 3));
        mat = new THREE.MeshBasicMaterial({
          vertexColors: true, side: cfg.MAT_SIDE, color: 0xffffff
        });
      } else {
        mat = new THREE.MeshBasicMaterial({ color: 0x888888, side: cfg.MAT_SIDE });
      }

      var mesh = new THREE.Mesh(geo, mat);
      mesh.userData.baseMat = mat;
      mesh.userData.baseIdx = sm.faces ? sm.faces : null;
      mesh.userData.semMat = new THREE.ShaderMaterial({
        vertexShader: SEM_VERT,
        fragmentShader: SEM_FRAG,
        side: cfg.MAT_SIDE
      });
      mesh.userData.semOn = false;
      mesh.userData.vOffset = vOffset;
      scene.add(mesh);
      return mesh;
    }

    function setModel(data, texMap) {
      clearModel();
      texMap = texMap || {};
      var meshes = [];
      var vOff = 0;
      for (var s = 0; s < data.submeshes.length; s++) {
        meshes.push(buildSubMesh(data.submeshes[s], texMap, vOff));
        vOff += data.submeshes[s].verts.length / 3;
      }
      // 相机标定：focusZ = alpha==1 顶点均值 z（无 alpha 回退全量均值）
      var pos = data.positions, alphas = data.alphas, N = data.vertexCount, i;
      var sz = 0, n1 = 0, sz1 = 0, nAll = 0;
      if (pos) {
        for (i = 0; i < N; i++) {
          var z = pos[i * 3 + 2];
          sz += z; nAll++;
          if (alphas && alphas[i] === 1) { sz1 += z; n1++; }
        }
      }
      var mcz = nAll ? sz / nAll : -1;
      var focusZ = (alphas && n1) ? sz1 / n1 : mcz;
      if (!(focusZ < 0)) focusZ = -Math.abs(mcz || 1);
      var origFov = (data.vFov && data.vFov > 0)
        ? Math.round(data.vFov * 180 / Math.PI) : 53;
      var baseDist = Math.abs(focusZ) || 1e-6;
      var planeW = Math.tan(origFov * Math.PI / 360) * baseDist;

      model = {
        meshes: meshes,
        data: data,
        focusZ: focusZ,
        mcz: mcz,
        origFov: origFov,
        baseDist: baseDist,
        planeW: planeW
      };
      letterbox();
    }

    function clearModel() {
      if (!model) return;
      model.meshes.forEach(function (m) {
        scene.remove(m);
        m.geometry.dispose();
        if (m.userData.baseMat) m.userData.baseMat.dispose();
        if (m.userData.semMat) m.userData.semMat.dispose();
      });
      model = null;
    }

    /** 语义着色开关（调试）：overlay 语义色 ShaderMaterial，关闭还原 baseMat */
    function setSemantic(on) {
      if (!model) return;
      model.meshes.forEach(function (m) {
        if (m.userData.semOn === !!on) return;
        m.userData.semOn = !!on;
        m.material = on ? m.userData.semMat : m.userData.baseMat;
      });
    }

    /**
     * 图层过滤：idx = 聚合顶点空间的索引子集（null = 全选），
     * 按各 submesh 顶点范围切分回本地索引（面不跨 submesh）。
     */
    function setVisibleIndex(idx) {
      if (!model) return;
      var vOff = 0;
      model.meshes.forEach(function (m, s) {
        var sm = model.data.submeshes[s];
        var vStart = vOff, vEnd = vOff + sm.verts.length / 3;
        vOff = vEnd;
        var geo = m.geometry;
        var old = geo.getIndex();
        if (!idx) {
          geo.setIndex(new THREE.BufferAttribute(m.userData.baseIdx, 1));
        } else {
          var local = [];
          var tri = idx.length;
          for (var f = 0; f + 2 < tri; f += 3) {
            var a = idx[f], b = idx[f + 1], c = idx[f + 2];
            if (a >= vStart && a < vEnd && b >= vStart && b < vEnd && c >= vStart && c < vEnd) {
              local.push(a - vStart, b - vStart, c - vStart);
            }
          }
          geo.setIndex(new THREE.BufferAttribute(new Uint32Array(local), 1));
        }
        if (old) old.dispose && old.dispose();
      });
    }

    /* ---------- 相机位姿（文档四枢轴模型） ---------- */

    function cameraPose(s) {
      var g = model;
      var pivotZ = g.focusZ * (cfg.PIVOT_RATIO != null ? cfg.PIVOT_RATIO : 0.4);
      var rpiv = -pivotZ;
      var ry = s.yawC * Math.PI / 180;
      var rp = s.pitchC * Math.PI / 180;
      // 绕 F=(0,0,pivotZ)：ry=rp=0 → cam=(0,0,pivotZ+rpiv)=(0,0,0)=锥顶
      var px = rpiv * Math.sin(ry) * Math.cos(rp);
      var py = rpiv * Math.sin(rp);
      var pz = pivotZ + rpiv * Math.cos(ry) * Math.cos(rp);
      return { x: px, y: py, z: pz, pivotZ: pivotZ };
    }

    function renderTick(s) {
      if (!model || disposed) return;
      s.yawC += (s.yawT - s.yawC) * cfg.LOWPASS_ROT;
      s.pitchC += (s.pitchT - s.pitchC) * cfg.LOWPASS_ROT;
      s.cFov += (s.tFov - s.cFov) * cfg.LOWPASS_FOV;

      var p = cameraPose(s);
      // 绕 F=(0,0,pivotZ) 轨道 + lookAt F（文档四 §2.2，无平移）
      camera.position.set(p.x, p.y, p.z);
      camera.up.set(0, 1, 0);
      camera.lookAt(0, 0, p.pivotZ);

      camera.fov = s.cFov;
      camera.updateProjectionMatrix();

      el.style.cursor = s.dragging ? 'grabbing' : 'grab';
      renderer.render(scene, camera);
      if (onStats) onStats(s);
    }

    /* ---------- 模式 A 渲染探针（加载期标定安全限幅，见《前端视角调整技术分析与实施报告》§4.2） ---------- */
    // 以 128px 级 render target 渲染极限位姿并统计背景色像素，二分求每轴最大角
    // （上限取 measure.js 初值——探针只收紧不放宽），再对 (±yaw,±pitch) 四象限做对角联合校验。
    // 判据为「基线容差」：正视帧自身存在固有背景（网格边缘半像素缝/抗锯齿边、画幅失配
    // 条带、无外扩带文件的画幅外露），不能要求背景为 0；covered ⟺ 背景数 ≤ 正视基线 +
    // 容差，即只惩罚"旋转新增露出"。预算 ~20 次 1ms 级渲染，加载期一次性完成。
    function calibrateSafeLimits(opts) {
      opts = opts || {};
      if (!model) return { ok: false, reason: 'no model' };
      var cap = (opts.cap != null) ? opts.cap : 12;
      var floor = (opts.floor != null) ? opts.floor : 0.25;
      try {
        // 探针分辨率：保持画布宽高比，短边 128
        var w, h;
        if (cw >= ch) { w = 128; h = Math.max(2, Math.round(128 * ch / cw)); }
        else { h = 128; w = Math.max(2, Math.round(128 * cw / ch)); }
        var rt = new THREE.WebGLRenderTarget(w, h, { stencilBuffer: false });
        var pc = new THREE.PerspectiveCamera(53, w / h, 0.05, 2000);
        var buf = new Uint8Array(w * h * 4);
        var bc = new THREE.Color(cfg.BG);
        var br = bc.r * 255, bgc = bc.g * 255, bbl = bc.b * 255;
        var pivotZ = model.focusZ * (cfg.PIVOT_RATIO != null ? cfg.PIVOT_RATIO : 0.4);
        var rpiv = -pivotZ;
        var fov0 = model.origFov;   // 探针取 origFov：zoom-in 只收缩视锥，恒更安全

        function bgPixels(yawDeg, pitchDeg) {
          var ry = yawDeg * Math.PI / 180, rp = pitchDeg * Math.PI / 180;
          pc.position.set(rpiv * Math.sin(ry) * Math.cos(rp), rpiv * Math.sin(rp),
                          pivotZ + rpiv * Math.cos(ry) * Math.cos(rp));
          pc.up.set(0, 1, 0);
          pc.lookAt(0, 0, pivotZ);
          pc.fov = fov0;
          pc.updateProjectionMatrix();
          renderer.setRenderTarget(rt);
          renderer.render(scene, pc);
          renderer.readRenderTargetPixels(rt, 0, 0, w, h, buf);
          renderer.setRenderTarget(null);
          var n = 0;
          for (var i = 0; i < buf.length; i += 4) {
            if (Math.abs(buf[i] - br) <= 3 && Math.abs(buf[i + 1] - bgc) <= 3 &&
                Math.abs(buf[i + 2] - bbl) <= 3) n++;
          }
          return n;
        }
        var bgBase = bgPixels(0, 0);                              // 正视基线（固有背景）
        var bgAllow = bgBase + Math.max(40, Math.round(0.01 * w * h));  // +容差：≥40px 或视锥 1%
        function covered(y, p) { return bgPixels(y, p) <= bgAllow; }
        function bisect(test, hiInit) {
          var lo = floor, hi = Math.min(cap, hiInit);
          if (lo >= hi) return hi;
          if (!test(lo)) return 0;      // 极小角仍新增露出（病理文件）→ 近静态（smoothclamp 已防 NaN）
          if (test(hi)) return hi;      // 初值内全覆盖 → 用初值（只收紧不放宽）
          while (hi - lo > 0.25) {
            var mid = (lo + hi) / 2;
            if (test(mid)) lo = mid; else hi = mid;
          }
          return lo;
        }
        var yl = bisect(function (t) { return covered(t, 0) && covered(-t, 0); },
                        (opts.yawInit != null) ? opts.yawInit : cap);
        var pl = bisect(function (t) { return covered(0, t) && covered(0, -t); },
                        (opts.pitchInit != null) ? opts.pitchInit : cap);
        // 对角联合：任一象限露底则同步收缩（每轮 ×0.8，最多收到 5%）
        if (yl > floor && pl > floor) {
          var k = 1.0;
          while (k > 0.05) {
            if (covered(yl * k, pl * k) && covered(yl * k, -pl * k) &&
                covered(-yl * k, pl * k) && covered(-yl * k, -pl * k)) break;
            k *= 0.8;
          }
          yl *= k; pl *= k;
        }
        rt.dispose();
        return { ok: true, yawLimit: yl, pitchLimit: pl,
                 diag: { w: w, h: h, fov: fov0, bgBase: bgBase, bgAllow: bgAllow } };
      } catch (e) {
        return { ok: false, reason: String((e && e.message) || e) };
      }
    }

    function resize() {
      if (!renderer || disposed) return;
      letterbox();
      renderer.render(scene, camera);
    }

    return {
      get canvas() { return el; },
      get hasModel() { return !!model; },
      get model() { return model; },
      get maxAnisotropy() { return maxAniso; },
      setModel: setModel,
      clearModel: clearModel,
      setVisibleIndex: setVisibleIndex,
      setSemantic: setSemantic,
      calibrateSafeLimits: calibrateSafeLimits,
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

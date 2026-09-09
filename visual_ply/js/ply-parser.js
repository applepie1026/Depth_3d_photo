/**
 * ply-parser.js — PLY 通用元素序分片异步解析器（纯前端，file:// 可用）
 *
 * 三代 PLY 同时可读：
 *   1. 老 16B 顶点色 PLY（moon.ply 等）—— 1 submesh，无 uv/texMask/纹理
 *   2. UV 纹理 PLY（25B 顶点块 + 13B 面 + 内嵌 texture_bytes_fg PNG）
 *   3. （解析器内部兼容）多 submesh 双纹理文件
 *
 * 解析按 header「元素声明序」推进 body 偏移（废除旧的
 * `faceBase = dataStart + Nv*stride` 硬假设——UV PLY 尾部有 texture_bytes_* 元素）。
 * 坐标就地翻转：y = -y;  z = -z（项目 y 向下 / 相机看 +z → three.js y 向上 / 看 -z）。
 * 顶点色在解析时就地 sRGB→linear（256 项 LUT），与纹理 GPU 解码统一线性域。
 *
 * 产物：
 *   {
 *     H, W, hFov, vFov,
 *     submeshes: [{ verts, uvs, colors(linear), alphas, texMask, faces, texName }],
 *     textures: { fg: Uint8Array(bytes), ... },
 *     // —— 全 submesh 拼接的聚合数组（供 layers/measure/统计使用）——
 *     positions, colors(linear), alphas, indices, vertexCount, triangleCount
 *   }
 *
 * 暴露: PLYViewer.parsePLY(file, { onProgress }) → Promise<Data>
 */

(function (global) {
  'use strict';

  var PV = (global.PLYViewer = global.PLYViewer || {});

  // 分片大小：每片让出一次主线程
  var VERT_CHUNK = 40000;   // 顶点
  var FACE_CHUNK = 300000;  // 面

  // property 类型 → 单值字节数
  var TYPE_SIZE = {
    'char': 1, 'int8': 1, 'uchar': 1, 'uint8': 1, 'byte': 1,
    'short': 2, 'int16': 2, 'ushort': 2, 'uint16': 2,
    'int': 4, 'int32': 4, 'uint': 4, 'uint32': 4,
    'float': 4, 'float32': 4, 'double': 8, 'float64': 8
  };
  var FLOAT_LIKE = { 'float': 1, 'float32': 1, 'double': 1, 'float64': 1 };

  // 语义通道的候选属性名（按优先级）；map: 通道 → 属性名匹配表
  var CHANNEL_ALIASES = {
    x: ['x'], y: ['y'], z: ['z'],
    alpha: ['alpha', 'a'],
    red: ['red', 'r'], green: ['green', 'g'], blue: ['blue', 'b'],
    texture_u: ['texture_u', 'u'],
    texture_v: ['texture_v', 'v'],
    tex_mask: ['tex_mask', 'mask', 'm']
  };

  // 顶点色 sRGB → linear 256 项 LUT（floor 映射回 [0,255]）
  function buildSRGBLUT() {
    var lut = new Uint8Array(256);
    for (var i = 0; i < 256; i++) {
      var s = i / 255;
      var lin = (s <= 0.04045) ? s / 12.92 : Math.pow((s + 0.055) / 1.055, 2.4);
      lut[i] = Math.min(255, Math.max(0, Math.round(lin * 255)));
    }
    return lut;
  }
  var SRGB_LUT = buildSRGBLUT();

  function yieldFrame() {
    return new Promise(function (resolve) { setTimeout(resolve, 0); });
  }
  function clamp255(v) { return v < 0 ? 0 : v > 255 ? 255 : v; }
  function colorToU8(raw, type) {
    return FLOAT_LIKE[type] ? clamp255(Math.round(raw * 255)) : clamp255(Math.round(raw));
  }
  function report(onProgress, frac, stage) {
    if (onProgress) onProgress({ frac: frac, stage: stage });
  }

  /* ---------------- header 解析 ---------------- */

  function parseHeader(text) {
    var info = {
      format: 'ascii',
      H: NaN, W: NaN, hFov: NaN, vFov: NaN,
      elements: []          // {name, count, props:[{name,type}], list:null|{cntType,idxType}}
    };
    var cur = null;
    var lines = text.split(/\r?\n/);
    for (var i = 0; i < lines.length; i++) {
      var line = lines[i].trim();
      if (!line) continue;
      if (line === 'end_header') break;

      if (line.indexOf('comment') === 0) {
        var cm = /^comment\s+(H|W|hFov|vFov)\s+([-\d.eE+]+)/.exec(line);
        if (cm) info[cm[1]] = parseFloat(cm[2]);
        continue;
      }
      if (line.indexOf('format') === 0) {
        var fm = /\s+(ascii|binary_little_endian|binary_big_endian)\s/.exec(line);
        if (fm) info.format = fm[1];
        continue;
      }
      var em = /^element\s+(\w+)\s+(\d+)/.exec(line);
      if (em) {
        cur = { name: em[1], count: parseInt(em[2], 10), props: [], list: null };
        info.elements.push(cur);
        continue;
      }
      var pm = /^property\s+(?:list\s+(\w+)\s+(\w+)\s+(\w+)|(\w+)\s+(\w+))/.exec(line);
      if (pm && cur) {
        if (pm[3]) {
          cur.list = { cntType: pm[1], idxType: pm[2] };   // list 属性（face 等）
        } else {
          cur.props.push({ name: pm[5], type: pm[4] });
        }
      }
    }
    if (isNaN(info.W) || info.W <= 0) info.W = 1;
    if (isNaN(info.H) || info.H <= 0) info.H = 1;
    if (isNaN(info.vFov)) info.vFov = 0.9272952079772949;   // 53.13° 回退
    if (isNaN(info.hFov)) info.hFov = info.vFov;
    return info;
  }

  /* ---------------- 通道读取 ---------------- */

  function makeReader(dv, type, le) {
    switch (type) {
      case 'uchar': case 'uint8': case 'byte':
        return function (off) { return dv.getUint8(off, le); };
      case 'char': case 'int8':
        return function (off) { return dv.getInt8(off, le); };
      case 'ushort': case 'uint16':
        return function (off) { return dv.getUint16(off, le); };
      case 'short': case 'int16':
        return function (off) { return dv.getInt16(off, le); };
      case 'uint': case 'uint32':
        return function (off) { return dv.getUint32(off, le); };
      case 'int': case 'int32':
        return function (off) { return dv.getInt32(off, le); };
      case 'float': case 'float32':
        return function (off) { return dv.getFloat32(off, le); };
      case 'double': case 'float64':
        return function (off) { return dv.getFloat64(off, le); };
      default:
        throw new Error('不支持的 property 类型: ' + type);
    }
  }

  /** 在一个 vertex 元素的属性表上定位通道偏移/读取器，返回 {stride, map} */
  function locateVertexChannels(props, dv, le) {
    var stride = 0;
    var map = {};          // channel -> {read, off, type}
    for (var i = 0; i < props.length; i++) {
      var p = props[i];
      var size = TYPE_SIZE[p.type];
      if (!size) throw new Error('未知 property 类型: ' + p.type);
      var read = makeReader(dv, p.type, le);
      var ch = null;
      for (var name in CHANNEL_ALIASES) {
        if (CHANNEL_ALIASES[name].indexOf(p.name) >= 0) { ch = name; break; }
      }
      map[p.name] = { read: read, off: stride, size: size, type: p.type };
      if (ch) map[ch] = { read: read, off: stride, size: size, type: p.type };
      stride += size;
    }
    return { stride: stride, map: map };
  }

  /* ---------------- 二进制主体（按元素序推进） ---------------- */

  function findAsciiHeaderEnd(ab) {
    // 兼容 \n 与 \r\n
    var probe = new Uint8Array(ab, 0, Math.min(ab.byteLength, 256 * 1024));
    var needleCR = new TextEncoder().encode('end_header\r\n');
    var needleLF = new TextEncoder().encode('end_header\n');
    var m = 0, n = 0;
    for (var i = 0; i < probe.length; i++) {
      var b = probe[i];
      if (b === needleLF[n]) { n++; if (n === needleLF.length) return i + 1; }
      else { n = (b === needleLF[0]) ? 1 : 0; }
      if (b === needleCR[m]) { m++; if (m === needleCR.length) return i + 1; }
      else { m = (b === needleCR[0]) ? 1 : 0; }
    }
    return -1;
  }

  async function parseBinary(file, info, onProgress) {
    var ab = await file.arrayBuffer();
    var dv = new DataView(ab);
    var le = (info.format === 'binary_little_endian');
    var headerEnd = findAsciiHeaderEnd(ab);
    if (headerEnd < 0) throw new Error('header 解析失败（找不到 end_header）');

    var off = headerEnd;
    var submeshes = [];
    var textures = {};
    var curSm = null;                 // 当前/最近的 vertex 元素对应的 submesh
    var totV = totalVerts(info);

    for (var ei = 0; ei < info.elements.length; ei++) {
      var el = info.elements[ei];
      var count = el.count;
      if (el.name === 'vertex') {
        var lay = locateVertexChannels(el.props, dv, le);
        var stride = lay.stride;
        var mp = lay.map;
        if (!(mp.x && mp.y && mp.z)) throw new Error('vertex 元素缺少 x/y/z');
        var hasUv = !!(mp.texture_u && mp.texture_v);
        var hasRGB = !!(mp.red && mp.green && mp.blue);
        var hasA = !!mp.alpha;
        var hasM = !!mp.tex_mask;

        var verts = new Float32Array(count * 3);
        var colors = hasRGB ? new Uint8Array(count * 3) : null;
        var uvs = hasUv ? new Float32Array(count * 2) : null;
        var alphas = hasA ? new Uint8Array(count) : null;
        var texMask = hasM ? new Uint8Array(count) : null;
        var colorReader = hasRGB ? { r: mp.red, g: mp.green, b: mp.blue } : null;

        var vStart = off;
        var done = 0;
        while (done < count) {
          var end = Math.min(done + VERT_CHUNK, count);
          for (var i = done; i < end; i++) {
            var base = vStart + i * stride;
            verts[i * 3] = mp.x.read(base + mp.x.off);
            verts[i * 3 + 1] = -mp.y.read(base + mp.y.off);   // 坐标翻转
            verts[i * 3 + 2] = -mp.z.read(base + mp.z.off);
            if (hasRGB) {
              colors[i * 3]     = SRGB_LUT[colorToU8(colorReader.r.read(base + colorReader.r.off), colorReader.r.type)];
              colors[i * 3 + 1] = SRGB_LUT[colorToU8(colorReader.g.read(base + colorReader.g.off), colorReader.g.type)];
              colors[i * 3 + 2] = SRGB_LUT[colorToU8(colorReader.b.read(base + colorReader.b.off), colorReader.b.type)];
            }
            if (hasUv) {
              uvs[i * 2] = mp.texture_u.read(base + mp.texture_u.off);
              uvs[i * 2 + 1] = mp.texture_v.read(base + mp.texture_v.off);
            }
            if (hasA) alphas[i] = clamp255(Math.round(mp.alpha.read(base + mp.alpha.off)));
            if (hasM) texMask[i] = (mp.tex_mask.read(base + mp.tex_mask.off) !== 0) ? 1 : 0;
          }
          done = end;
          report(onProgress, 0.2 + 0.5 * (done / Math.max(1, totV)), '顶点');
          await yieldFrame();
        }
        off = vStart + count * stride;
        curSm = {
          verts: verts, uvs: uvs, colors: colors, alphas: alphas,
          texMask: texMask, faces: null, texName: null
        };
        submeshes.push(curSm);
      } else if (el.name === 'face') {
        // face 绑定到前一个 vertex 元素
        if (!curSm) throw new Error('face 元素前无 vertex 元素');
        var fl = el.list || { cntType: 'uchar', idxType: 'int' };
        var countReader = makeReader(dv, fl.cntType, le);
        var indexReader = makeReader(dv, fl.idxType, le);
        var cntSize = TYPE_SIZE[fl.cntType] || 1;
        var idxSize = TYPE_SIZE[fl.idxType] || 4;
        var tri = [];
        var fo = off;
        for (var f = 0; f < count; f++) {
          var n = countReader(fo);
          var start = fo + cntSize;
          if (n === 3) {
            tri.push(indexReader(start), indexReader(start + idxSize), indexReader(start + 2 * idxSize));
          } else if (n >= 4) {
            var i0 = indexReader(start);
            for (var q = 1; q + 1 < n; q++) {
              tri.push(i0, indexReader(start + q * idxSize), indexReader(start + (q + 1) * idxSize));
            }
          }
          fo += cntSize + n * idxSize;
        }
        curSm.faces = new Uint32Array(tri);
        off = fo;
      } else if (el.name.indexOf('texture_bytes') === 0) {
        var key = el.name.slice('texture_bytes_'.length);
        textures[key] = new Uint8Array(ab.slice(off, off + count));
        off += count;
      } else {
        // 未知元素：单标量属性按 count×size 跳过，否则报错
        var skip = 0;
        for (var s = 0; s < el.props.length; s++) {
          if (!TYPE_SIZE[el.props[s].type]) throw new Error('未知元素 ' + el.name + ' 无法跳过');
          skip += TYPE_SIZE[el.props[s].type];
        }
        if (el.list) throw new Error('未知 list 元素 ' + el.name);
        off += skip * count;
      }
      report(onProgress, 0.35 + 0.25 * ((ei + 1) / info.elements.length), '解析');
    }

    // texName 缺省：单 submesh 且存在纹理 → 首个纹理键
    var texKeys = Object.keys(textures);
    if (submeshes.length === 1 && texKeys.length && !submeshes[0].texName) {
      submeshes[0].texName = texKeys[0];
    }
    return makeResult(info, submeshes, textures);
  }

  function totalVerts(info) {
    var s = 0;
    for (var i = 0; i < info.elements.length; i++) {
      if (info.elements[i].name === 'vertex') s += info.elements[i].count;
    }
    return s;
  }

  /* ---------------- ASCII 主体（legacy 兼容） ---------------- */

  async function parseAscii(file, info, onProgress) {
    var text = await file.text();
    var lines = text.split(/\r?\n/);
    var li = 0;
    for (; li < lines.length; li++) {
      if (lines[li].trim() === 'end_header') { li++; break; }
    }

    var vertsAll = [];
    var colorsAll = [];
    var alphaAll = [];
    var faceAll = [];
    // 为每条非注释数据行定属性位置：与 header 属性名对齐
    var propNames = [];
    for (var p = 0; p < info.elements.length; p++) {
      if (info.elements[p].name === 'vertex') {
        for (var q = 0; q < info.elements[p].props.length; q++) propNames.push(info.elements[p].props[q].name);
        break;
      }
    }
    var ix = propNames.indexOf('x'), iy = propNames.indexOf('y'), iz = propNames.indexOf('z');
    var ir = propNames.indexOf('red') >= 0 ? propNames.indexOf('red')
          : propNames.indexOf('r');
    var ig = propNames.indexOf('green') >= 0 ? propNames.indexOf('green')
          : propNames.indexOf('g');
    var ib = propNames.indexOf('blue') >= 0 ? propNames.indexOf('blue')
          : propNames.indexOf('b');
    var ia = propNames.indexOf('alpha') >= 0 ? propNames.indexOf('alpha')
          : propNames.indexOf('a');
    if (ix < 0 || iy < 0 || iz < 0) throw new Error('PLY 缺少 x/y/z 坐标属性');

    // 顶点
    var count = 0;
    for (var el of info.elements) if (el.name === 'vertex') count = el.count;
    var Nv = count;
    var pos = new Float32Array(Nv * 3);
    var col = new Uint8Array(Nv * 3);
    var alp = new Uint8Array(Nv);
    var hasC = (ir >= 0 && ig >= 0 && ib >= 0);
    var hasA = ia >= 0;
    var got = 0;
    while (got < Nv && li < lines.length) {
      var line = lines[li++].trim();
      if (!line) continue;
      var tok = line.split(/\s+/);
      pos[got * 3] = parseFloat(tok[ix]);
      pos[got * 3 + 1] = -parseFloat(tok[iy]);
      pos[got * 3 + 2] = -parseFloat(tok[iz]);
      if (hasC) {
        col[got * 3] = SRGB_LUT[clamp255(Math.round(parseFloat(tok[ir])))];
        col[got * 3 + 1] = SRGB_LUT[clamp255(Math.round(parseFloat(tok[ig])))];
        col[got * 3 + 2] = SRGB_LUT[clamp255(Math.round(parseFloat(tok[ib])))];
      } else { col[got * 3] = col[got * 3 + 1] = col[got * 3 + 2] = 255; }
      alp[got] = hasA ? clamp255(Math.round(parseFloat(tok[ia]))) : 1;
      got++;
      if (got % VERT_CHUNK === 0) {
        report(onProgress, 0.2 + 0.5 * (got / Nv), '顶点');
        await yieldFrame();
      }
    }
    // 面
    var faces = [];
    while (li < lines.length && faceAll.length === 0) {
      var fl = lines[li++].trim();
      if (!fl) continue;
      var t = fl.split(/\s+/);
      var n = parseInt(t[0], 10);
      if (n >= 3) {
        // 本项目恒 3（4 边形也支持 fan 拆分）
        for (var k = 1; k + 1 < n; k++) {
          faces.push(parseInt(t[1], 10), parseInt(t[k], 10), parseInt(t[k + 1], 10));
        }
        if (faces.length >= FACE_CHUNK * 3) {
          faceAll = faces.slice();
          report(onProgress, 0.7 + 0.3, '面');
        }
      }
    }
    while (li < lines.length) {
      var fl2 = lines[li++].trim();
      if (!fl2) continue;
      var t2 = fl2.split(/\s+/);
      var n2 = parseInt(t2[0], 10);
      for (var k2 = 1; k2 + 1 < n2; k2++) {
        faces.push(parseInt(t2[1], 10), parseInt(t2[k2], 10), parseInt(t2[k2 + 1], 10));
      }
      if (faces.length % (FACE_CHUNK * 3) < 3) {
        report(onProgress, 0.7 + 0.3, '面');
        await yieldFrame();
      }
    }
    var sm = {
      verts: pos, uvs: null, colors: hasC ? col : null, alphas: hasA ? alp : null,
      texMask: null, faces: new Uint32Array(faces), texName: null
    };
    return makeResult(info, [sm], {});
  }

  /* ---------------- 聚合与产物 ---------------- */

  function makeResult(info, submeshes, textures) {
    var positions = [], colors = [], alphas = [], indices = [];
    var vOff = 0;
    var anyColor = false, anyAlpha = false, anyFaces = false;
    for (var s = 0; s < submeshes.length; s++) {
      var sm = submeshes[s];
      positions.push(sm.verts);
      if (sm.colors) { colors.push(sm.colors); anyColor = true; }
      if (sm.alphas) { alphas.push(sm.alphas); anyAlpha = true; }
      if (sm.faces && sm.faces.length) {
        var fs = sm.faces;
        var o = new Uint32Array(fs.length);
        for (var i = 0; i < fs.length; i++) o[i] = fs[i] + vOff;
        indices.push(o);
        anyFaces = true;
      }
      vOff += sm.verts.length / 3;
    }
    var concatPos = new Float32Array(vOff * 3);
    var concatCol = anyColor ? new Uint8Array(vOff * 3) : null;
    var concatA = anyAlpha ? new Uint8Array(vOff) : null;
    var pw = 0, cw = 0, ai = 0;
    for (var j = 0; j < submeshes.length; j++) {
      var smj = submeshes[j];
      concatPos.set(smj.verts, pw); pw += smj.verts.length;
      if (anyColor) { concatCol.set(smj.colors, cw); cw += smj.colors.length; }
      if (anyAlpha) {
        if (smj.alphas) { concatA.set(smj.alphas, ai); ai += smj.alphas.length; }
        else { ai += smj.verts.length / 3; }
      }
    }

    var allIdx = null;
    if (indices.length) {
      var total = 0;
      for (var x = 0; x < indices.length; x++) total += indices[x].length;
      allIdx = new Uint32Array(total);
      var ww = 0;
      for (var y = 0; y < indices.length; y++) { allIdx.set(indices[y], ww); ww += indices[y].length; }
    }

    var vertexCount = vOff;
    var triangleCount = allIdx ? allIdx.length / 3 : 0;

    // 无 alpha 属性的老/外部文件：聚合 alphas 兜底为全 1（原图）
    if (!anyAlpha && vertexCount > 0) {
      concatA = new Uint8Array(vertexCount);
      for (var aa = 0; aa < vertexCount; aa++) concatA[aa] = 1;
    }

    // texName 指认纹理：单 submesh 有 textures → 取第一个；否则 null
    var texNames = Object.keys(textures);
    for (var m = 0; m < submeshes.length; m++) {
      if (!submeshes[m].texName && texNames.length) submeshes[m].texName = texNames[0];
    }

    return {
      H: info.H, W: info.W, hFov: info.hFov, vFov: info.vFov,
      submeshes: submeshes,
      textures: textures,
      positions: concatPos, colors: concatCol, alphas: concatA,
      indices: allIdx, vertexCount: vertexCount, triangleCount: triangleCount
    };
  }

  async function parsePLY(file, opts) {
    opts = opts || {};
    var onProgress = opts.onProgress || null;
    var headBuf;
    try {
      headBuf = await file.slice(0, 256 * 1024).arrayBuffer();
    } catch (e) {
      headBuf = await file.arrayBuffer();
    }
    var headText = new TextDecoder('ascii').decode(new Uint8Array(headBuf));
    var info = parseHeader(headText);

    if (info.format === 'ascii') {
      return await parseAscii(file, info, onProgress);
    }
    return await parseBinary(file, info, onProgress);
  }

  PV.parsePLY = parsePLY;
  PV.srgbLUT = SRGB_LUT;   // 测试钩子
})(typeof window !== 'undefined' ? window : globalThis);

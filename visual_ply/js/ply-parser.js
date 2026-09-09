/**
 * ply-parser.js — PLY 分片异步解析器（纯前端，file:// 可用）
 *
 * 解析结果与 main.py mesh.read_ply 语义对齐，直接产出 three.js 可用的
 * TypedArray，并在解析时完成项目坐标系 → three.js 坐标系的变换：
 *     y = -y;  z = -z;    // 项目 y 向下 / 相机看 +z → three.js y 向上 / 看 -z
 *
 * 数据量实测：640 长边输入的单文件约 20~35MB、50 万顶点 / 200 万面。
 * 为避免 file:// 下 UI 冻结，按 chunk 分片解析，每片之间让出主线程
 * (setTimeout 0) 并回调进度，不依赖 Web Worker。
 *
 * 属性解析做通用化处理：按 property 名称定位 x/y/z/r/g/b/a 通道偏移与类型，
 * 不硬编码 16B/顶点 布局 —— 本项目 PLY 走最优路径，外部常规 PLY 亦可读
 * （缺颜色填白、缺 vFov 回退 53°）。
 *
 * 暴露: PLYViewer.parsePLY(file, { onProgress }) → Promise<Data>
 */

(function (global) {
  'use strict';

  var PV = (global.PLYViewer = global.PLYViewer || {});

  // 分片大小：每片让出一次主线程
  var VERT_CHUNK = 40000;   // 顶点
  var FACE_CHUNK = 300000;  // 面

  // property 类型 → DataView 读取字节数
  var TYPE_SIZE = {
    'char': 1, 'int8': 1, 'uchar': 1, 'uint8': 1, 'byte': 1,
    'short': 2, 'int16': 2, 'ushort': 2, 'uint16': 2,
    'int': 4, 'int32': 4, 'uint': 4, 'uint32': 4,
    'float': 4, 'float32': 4, 'double': 8, 'float64': 8
  };
  var FLOAT_LIKE = { 'float': 1, 'float32': 1, 'double': 1, 'float64': 1 };

  function yieldFrame() {
    return new Promise(function (resolve) { setTimeout(resolve, 0); });
  }

  /* ---------------- header 解析 ---------------- */

  function parseHeader(text) {
    var lines = text.split(/\r?\n/);
    var info = {
      format: 'ascii',
      vertexCount: 0,
      faceCount: 0,
      H: NaN, W: NaN, hFov: NaN, vFov: NaN,
      vertexProps: [],   // {name, type}
      faceList: null     // {countType, indexType}
    };
    var element = null;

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
        element = em[1];
        if (element === 'vertex') info.vertexCount = parseInt(em[2], 10);
        else if (element === 'face') info.faceCount = parseInt(em[2], 10);
        continue;
      }
      var pm = /^property\s+(?:list\s+(\w+)\s+(\w+)\s+(\w+)|(\w+)\s+(\w+))/.exec(line);
      if (pm) {
        if (pm[3]) {
          // list 属性（面）
          if (element === 'face') info.faceList = { countType: pm[1], indexType: pm[2] };
        } else if (element === 'vertex') {
          info.vertexProps.push({ name: pm[5], type: pm[4] });
        }
      }
    }
    // 兜底：注释缺失时回退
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

  function clamp255(v) { return v < 0 ? 0 : v > 255 ? 255 : v; }

  // 颜色通道值 → 0..255 的 u8（float 类型按 [0,1] 归一化换算）
  function colorToU8(raw, type) {
    return FLOAT_LIKE[type] ? clamp255(Math.round(raw * 255)) : clamp255(Math.round(raw));
  }

  function locateChannel(vertexProps, names) {
    var stride = 0;
    var found = {};
    var order = vertexProps.map(function (p) {
      var ch = null;
      for (var i = 0; i < names.length; i++) {
        if (p.name === names[i]) { ch = names[i]; break; }
      }
      var item = { name: p.name, type: p.type, size: TYPE_SIZE[p.type] || 0, off: stride };
      stride += item.size;
      if (ch) found[ch] = item;
      return item;
    });
    // 校验类型存在
    for (var j = 0; j < order.length; j++) {
      if (!order[j].size) throw new Error('未知 property 类型: ' + order[j].type);
    }
    return { stride: stride, found: found, props: order };
  }

  /* ---------------- 二进制主体 ---------------- */

  async function parseBinary(file, info, onProgress) {
    var ab = await file.arrayBuffer();
    var dv = new DataView(ab);
    var le = (info.format === 'binary_little_endian');
    // header 字节长度（以 \n 逐行扫描精确对齐——header 是 ASCII）
    var headerEnd = findAsciiHeaderEnd(ab, info);
    if (headerEnd < 0) throw new Error('header 解析失败');

    var ch = locateChannel(info.vertexProps, ['x', 'y', 'z', 'red', 'green', 'blue', 'alpha']);
    var stride = ch.stride;
    var hasXYZ = ch.found.x && ch.found.y && ch.found.z;
    if (!hasXYZ) throw new Error('PLY 缺少 x/y/z 坐标属性');
    var hasRGB = !!(ch.found.red && ch.found.green && ch.found.blue);

    var Nv = info.vertexCount;
    var positions = new Float32Array(Nv * 3);
    var colors = new Uint8Array(Nv * 3);   // 丢弃 alpha 列
    var alphas = new Uint8Array(Nv);       // 单独保留，供图层分类
    var dataStart = headerEnd;

    var readX = makeReader(dv, ch.found.x.type, le);
    var readY = makeReader(dv, ch.found.y.type, le);
    var readZ = makeReader(dv, ch.found.z.type, le);
    var readR = hasRGB ? makeReader(dv, ch.found.red.type, le) : null;
    var readG = hasRGB ? makeReader(dv, ch.found.green.type, le) : null;
    var readB = hasRGB ? makeReader(dv, ch.found.blue.type, le) : null;
    var readA = ch.found.alpha ? makeReader(dv, ch.found.alpha.type, le) : null;
    var yType = ch.found.y.type, zType = ch.found.z.type; // (仅用于类型探测，值由 reader 取)
    var rType = hasRGB ? ch.found.red.type : 'uchar';
    var gType = hasRGB ? ch.found.green.type : 'uchar';
    var bType = hasRGB ? ch.found.blue.type : 'uchar';
    var aType = ch.found.alpha ? ch.found.alpha.type : 'uchar';

    var done = 0;
    while (done < Nv) {
      var end = Math.min(done + VERT_CHUNK, Nv);
      for (var i = done; i < end; i++) {
        var base = dataStart + i * stride;
        var px = readX(base + ch.found.x.off);
        var py = readY(base + ch.found.y.off);
        var pz = readZ(base + ch.found.z.off);
        // 坐标变换在此完成
        positions[i * 3] = px;
        positions[i * 3 + 1] = -py;
        positions[i * 3 + 2] = -pz;

        if (hasRGB) {
          colors[i * 3] = colorToU8(readR(base + ch.found.red.off), rType);
          colors[i * 3 + 1] = colorToU8(readG(base + ch.found.green.off), gType);
          colors[i * 3 + 2] = colorToU8(readB(base + ch.found.blue.off), bType);
        } else {
          colors[i * 3] = 255; colors[i * 3 + 1] = 255; colors[i * 3 + 2] = 255;
        }
        alphas[i] = readA ? clamp255(Math.round(readA(base + ch.found.alpha.off))) : 1;
      }
      done = end;
      report(onProgress, 0.2 + 0.5 * (done / Nv), '顶点');
      await yieldFrame();
    }

    // ---- 面 ----
    var faceBase = dataStart + Nv * stride;
    var Nf = info.faceCount;
    var fl = info.faceList || { countType: 'uchar', indexType: 'int' };
    var countReader = makeReader(dv, fl.countType, le);
    var indexReader = makeReader(dv, fl.indexType, le);
    var countTypeSize = TYPE_SIZE[fl.countType] || 1;
    var indexTypeSize = TYPE_SIZE[fl.indexType] || 4;

    // 预扫一遍：算出三角形总数（遇 4 边形拆两个三角），一次性分配
    var total = 0;
    var fo = faceBase;
    for (var f = 0; f < Nf; f++) {
      var n = countReader(fo);
      fo += countTypeSize + n * indexTypeSize;
      total += (n === 3 ? 1 : (n === 4 ? 2 : 0));
    }

    var indices = new Uint32Array(total * 3);
    var w = 0;
    var cur = faceBase;
    var fDone = 0;
    while (fDone < Nf) {
      var fEnd = Math.min(fDone + FACE_CHUNK, Nf);
      for (var j = fDone; j < fEnd; j++) {
        var cnt = countReader(cur);
        var start = cur + countTypeSize;
        if (cnt === 3) {
          indices[w] = indexReader(start);
          indices[w + 1] = indexReader(start + indexTypeSize);
          indices[w + 2] = indexReader(start + 2 * indexTypeSize);
          w += 3;
        } else if (cnt === 4) {
          var i0 = indexReader(start);
          var i1 = indexReader(start + indexTypeSize);
          var i2 = indexReader(start + 2 * indexTypeSize);
          var i3 = indexReader(start + 3 * indexTypeSize);
          indices[w] = i0; indices[w + 1] = i1; indices[w + 2] = i2;
          indices[w + 3] = i0; indices[w + 4] = i2; indices[w + 5] = i3;
          w += 6;
        }
        cur += countTypeSize + cnt * indexTypeSize;
      }
      fDone = fEnd;
      report(onProgress, 0.7 + 0.3 * (fDone / Nf), '面');
      await yieldFrame();
    }

    return makeResult(positions, colors, alphas, indices, Nv, Nf, info);
  }

  // 精确定位二进制文件中的 header 结束偏移（header 为纯 ASCII 行）
  function findAsciiHeaderEnd(ab, info) {
    var probe = new Uint8Array(ab, 0, Math.min(ab.byteLength, 256 * 1024));
    var needle = new TextEncoder().encode('end_header\n');
    var n = 0;
    for (var i = 0; i < probe.length; i++) {
      if (probe[i] === needle[n]) {
        n++;
        if (n === needle.length) return i + 1; // end_header\n 之后的起点
      } else {
        n = (probe[i] === needle[0]) ? 1 : 0;
      }
    }
    return -1;
  }

  /* ---------------- ASCII 主体 ---------------- */

  async function parseAscii(file, info, onProgress) {
    var text = await file.text();
    var Nv = info.vertexCount;
    var lines = text.split(/\r?\n/);
    var body = [];
    for (var i = 0; i < lines.length; i++) {
      var t = lines[i].trim();
      if (t === 'end_header') { body = lines.slice(i + 1); break; }
    }

    var positions = new Float32Array(Nv * 3);
    var colors = new Uint8Array(Nv * 3);
    var alphas = new Uint8Array(Nv);
    var li = 0;
    var idxName = {};
    var props = info.vertexProps;
    for (var p = 0; p < props.length; p++) {
      idxName[props[p].name] = p;
    }
    var ix = idxName.x, iy = idxName.y, iz = idxName.z;
    var ir = idxName.red != null ? idxName.red : (idxName.r != null ? idxName.r : -1);
    var ig = idxName.green != null ? idxName.green : (idxName.g != null ? idxName.g : -1);
    var ib = idxName.blue != null ? idxName.blue : (idxName.b != null ? idxName.b : -1);
    var ia = idxName.alpha != null ? idxName.alpha : (idxName.a != null ? idxName.a : -1);
    if (ix == null || iy == null || iz == null) throw new Error('PLY 缺少 x/y/z 坐标属性');

    var done = 0;
    while (done < Nv && li < body.length) {
      var end = Math.min(done + VERT_CHUNK, Nv);
      for (var v = done; v < end && li < body.length; v++, li++) {
        var tok = body[li].trim().split(/\s+/);
        positions[v * 3] = parseFloat(tok[ix]);
        positions[v * 3 + 1] = -parseFloat(tok[iy]);
        positions[v * 3 + 2] = -parseFloat(tok[iz]);
        if (ir >= 0 && ig >= 0 && ib >= 0) {
          colors[v * 3] = clamp255(Math.round(parseFloat(tok[ir])));
          colors[v * 3 + 1] = clamp255(Math.round(parseFloat(tok[ig])));
          colors[v * 3 + 2] = clamp255(Math.round(parseFloat(tok[ib])));
        } else {
          colors[v * 3] = 255; colors[v * 3 + 1] = 255; colors[v * 3 + 2] = 255;
        }
        alphas[v] = ia >= 0 ? clamp255(Math.round(parseFloat(tok[ia]))) : 1;
      }
      done = end;
      report(onProgress, 0.2 + 0.5 * (done / Nv), '顶点');
      await yieldFrame();
    }

    // 面
    var Nf = info.faceCount;
    var tris = [];
    var f = 0;
    while (f < Nf && li < body.length) {
      var lTok = body[li].trim().split(/\s+/);
      li++;
      if (lTok.length < 1) continue;
      var n = parseInt(lTok[0], 10);
      if (n === 3 && lTok.length >= 4) {
        tris.push(parseInt(lTok[1], 10), parseInt(lTok[2], 10), parseInt(lTok[3], 10));
      } else if (n === 4 && lTok.length >= 5) {
        var a0 = parseInt(lTok[1], 10), a1 = parseInt(lTok[2], 10);
        var a2 = parseInt(lTok[3], 10), a3 = parseInt(lTok[4], 10);
        tris.push(a0, a1, a2, a0, a2, a3);
      }
      f++;
      if (f % FACE_CHUNK === 0) {
        report(onProgress, 0.7 + 0.3 * (f / Nf), '面');
        await yieldFrame();
      }
    }
    var indices = new Uint32Array(tris);
    return makeResult(positions, colors, alphas, indices, Nv, Nf, info);
  }

  /* ---------------- 公共 ---------------- */

  function report(onProgress, frac, stage) {
    if (onProgress) onProgress({ frac: frac, stage: stage });
  }

  function makeResult(positions, colors, alphas, indices, Nv, Nf, info) {
    return {
      positions: positions,          // Float32Array (已做 y=-y,z=-z)
      colors: colors,                // Uint8Array rgb，原始 sRGB 字节
      alphas: alphas,                // Uint8Array 顶点图层标签
      indices: indices,              // Uint32Array 三角形索引
      vertexCount: Nv,
      faceCount: Nf,
      triangleCount: indices.length / 3,
      H: info.H, W: info.W,
      hFov: info.hFov, vFov: info.vFov
    };
  }

  async function parsePLY(file, opts) {
    opts = opts || {};
    var onProgress = opts.onProgress || null;
    // 读 header：只取前 256KB 判断格式
    var headBuf;
    try {
      var chunk = await file.slice(0, 256 * 1024).arrayBuffer();
      headBuf = chunk;
    } catch (e) {
      var all = await file.arrayBuffer();
      headBuf = all;
    }
    var headText = new TextDecoder('ascii').decode(new Uint8Array(headBuf));
    var info = parseHeader(headText);

    if (info.format === 'ascii') {
      return await parseAscii(file, info, onProgress);
    }
    return await parseBinary(file, info, onProgress);
  }

  PV.parsePLY = parsePLY;
})(typeof window !== 'undefined' ? window : globalThis);

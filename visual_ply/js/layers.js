/**
 * layers.js — 顶点 alpha(图层标签) → 面分桶 + 按层开关合并索引
 *
 * alpha 语义（见 mesh.py write_ply / 重构方案）：
 *     1 = 原始像素；4 = edge_occlusion 遮挡修补；5 = 外推/modified border；
 *     inpaint_id+1 = 第 N 层 inpainting（N 从 1 起 → alpha≥2）。
 * 面的标签取 3 个顶点 alpha 的最大值；按标签分桶后，勾选开关时把可见桶
 * 合并为新索引数组替换 geometry.index —— 语义精确，按整块面显隐。
 * 全选时直接复用原始索引（零拷贝），收起面板后无额外开销。
 */

(function (global) {
  'use strict';

  var PV = (global.PLYViewer = global.PLYViewer || {});

  /**
   * 解析完成后调用一次：按面归类分桶
   * @returns {{
   *   labels:number[],
   *   counts:Object<number,number>,          // 面计数
   *   vertexCounts:Object<number,number>,    // 顶点计数
   *   segments:Object<number,Uint32Array>,   // 每层索引子数组
   * }}
   */
  PV.buildLayers = function (alphas, indices) {
    var Nf = Math.floor(indices.length / 3);
    var segments = {};       // label -> number[]（先暂存）
    var counts = {};
    var vcounts = {};
    var i, f, la, seg;

    // 顶点 alpha 直方图
    var Nv = alphas.length;
    for (i = 0; i < Nv; i++) {
      vcounts[alphas[i]] = (vcounts[alphas[i]] || 0) + 1;
    }

    for (f = 0; f < Nf; f++) {
      var a0 = alphas[indices[f * 3]];
      var a1 = alphas[indices[f * 3 + 1]];
      var a2 = alphas[indices[f * 3 + 2]];
      la = (a0 > a1) ? a0 : a1;
      if (a2 > la) la = a2;
      seg = segments[la];
      if (!seg) { seg = segments[la] = []; counts[la] = 0; }
      seg.push(indices[f * 3], indices[f * 3 + 1], indices[f * 3 + 2]);
      counts[la]++;
    }

    // 转成 Uint32Array
    var labels = Object.keys(segments).map(Number).sort(function (a, b) { return a - b; });
    var out = {};
    for (var j = 0; j < labels.length; j++) {
      out[labels[j]] = new Uint32Array(segments[labels[j]]);
    }
    return { labels: labels, counts: counts, vertexCounts: vcounts, segments: out };
  };

  /**
   * 合并可见层的索引桶
   * @param {object} layers   buildLayers 结果
   * @param {object} enabled  {label: boolean}
   * @param {Uint32Array} originalIndices  全选时直接复用
   * @returns {Uint32Array|null}  null 表示全选（用原始索引）
   */
  PV.mergeVisible = function (layers, enabled, originalIndices) {
    var all = true;
    for (var j = 0; j < layers.labels.length; j++) {
      if (!enabled[layers.labels[j]]) { all = false; break; }
    }
    if (all) return null;

    var pieces = [];
    var total = 0;
    for (var k = 0; k < layers.labels.length; k++) {
      var lab = layers.labels[k];
      if (!enabled[lab]) continue;
      pieces.push(layers.segments[lab]);
      total += layers.segments[lab].length;
    }
    if (!total) return new Uint32Array(0);
    var merged = new Uint32Array(total);
    var w = 0;
    for (var p = 0; p < pieces.length; p++) {
      merged.set(pieces[p], w);
      w += pieces[p].length;
    }
    return merged;
  };

  /** alpha 标签 → 图例文字 */
  PV.layerLegend = function (a) {
    if (a === 1) return '原图';
    if (a === 4) return '遮挡修补';
    if (a === 5) return '外推边界';
    return 'inpaint L' + (a - 1);
  };
})(typeof window !== 'undefined' ? window : globalThis);

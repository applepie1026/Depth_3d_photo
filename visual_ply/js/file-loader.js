/**
 * file-loader.js — File API 采集与过滤（file:// 下的唯一数据来源）
 *
 * 三种入口统一收敛为「File 对象数组」：
 *   1. 选文件夹：<input webkitdirectory>（FileList 自带 webkitRelativePath）
 *   2. 多选 .ply：<input multiple accept>
 *   3. 拖拽：文件或文件夹 —— DataTransferItem.webkitGetAsEntry 递归遍历目录
 * 过滤：扩展名 .ply（大小写不敏感）。
 */

(function (global) {
  'use strict';

  var PV = (global.PLYViewer = global.PLYViewer || {});
  var EXT = /\.ply$/i;

  PV.isPLY = function (name) { return EXT.test(name || ''); };

  /** FileList / File[] → 过滤后的 .ply 数组（保留相对路径信息） */
  PV.collectPLY = function (fileList) {
    var out = [];
    for (var i = 0; i < fileList.length; i++) {
      var f = fileList[i];
      if (PV.isPLY(f.name)) out.push(f);
    }
    return out.sort(function (a, b) { return a.name < b.name ? -1 : a.name > b.name ? 1 : 0; });
  };

  /** DataTransfer → 递归展开的 File[]（支持拖文件夹） */
  PV.walkDataTransfer = function (dataTransfer) {
    var items = dataTransfer && dataTransfer.items ? dataTransfer.items : [];
    var entries = [];
    for (var i = 0; i < items.length; i++) {
      var it = items[i];
      if (it.kind !== 'file') continue;
      var en = it.webkitGetAsEntry ? it.webkitGetAsEntry() : null;
      if (en) entries.push(en);
    }
    if (!entries.length) {
      // 不支持 webkitGetAsEntry（个别浏览器）时回退到 files
      return Promise.resolve(PV.collectPLY(dataTransfer.files || []));
    }
    return walkEntries(entries);
  };

  function walkEntries(entries) {
    var files = [];
    function readEntry(entry) {
      return new Promise(function (resolve, reject) {
        if (entry.isFile) {
          entry.file(function (f) {
            f._rel = entry.fullPath || entry.name || f.name;
            files.push(f);
            resolve();
          }, reject);
        } else if (entry.isDirectory) {
          var reader = entry.createReader();
          var batch = [];
          function nextBatch() {
            reader.readEntries(function (es) {
              if (!es.length) { resolve(); return; }
              Promise.all(es.map(function (e) { return readEntry(e); })).then(nextBatch, reject);
            }, reject);
          }
          nextBatch();
        } else {
          resolve();
        }
      });
    }
    return Promise.all(entries.map(readEntry)).then(function () {
      return PV.collectPLY(files);
    });
  }

  /** 显示用相对路径：webkitRelativePath 或拖拽 fullPath 去掉前导 / */
  PV.filePath = function (file) {
    if (file._rel) {
      var r = file._rel;
      if (r.charAt(0) === '/') r = r.slice(1);
      return r;
    }
    if (file.webkitRelativePath) return file.webkitRelativePath;
    return file.name;
  };

  PV.formatBytes = function (n) {
    if (n >= 1048576) return (n / 1048576).toFixed(1) + ' MB';
    if (n >= 1024) return (n / 1024).toFixed(1) + ' KB';
    return n + ' B';
  };
})(typeof window !== 'undefined' ? window : globalThis);

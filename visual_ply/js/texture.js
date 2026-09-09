/**
 * texture.js — 内嵌 PNG 字节 → THREE.Texture（r147 API）
 *
 * 关键约定（极易错）：
 *   - flipY = false —— 项目 v=0 在图像顶部，与 three 默认相反
 *   - encoding = THREE.sRGBEncoding —— GPU SRGB8 内格式采样即自动解码 linear；
 *     r147 无 colorSpace 属性
 *   - minFilter = LinearMipmapLinear + generateMipmaps + anisotropy（斜视角抑制混染）
 *
 * 暴露: PLYViewer.bytesToTexture(bytes, anisotropy) → Promise<THREE.Texture|null>
 */
(function (global) {
  'use strict';

  var PV = (global.PLYViewer = global.PLYViewer || {});
  var THREE = global.THREE;

  /**
   * @param {Uint8Array} bytes  PNG 字节
   * @param {number} [anisotropy] 渲染器 getMaxAnisotropy()
   * @returns {Promise<THREE.Texture|null>}
   */
  PV.bytesToTexture = function (bytes, anisotropy) {
    if (!THREE || !bytes || !bytes.length) return Promise.resolve(null);
    return new Promise(function (resolve, reject) {
      var blob = new Blob([bytes], { type: 'image/png' });
      var url = URL.createObjectURL(blob);
      var img = new Image();
      img.onload = function () {
        var tex = new THREE.Texture(img);
        tex.needsUpdate = true;
        tex.encoding = THREE.sRGBEncoding;      // r147 API（colorSpace 是 r152+）
        tex.flipY = false;
        tex.magFilter = THREE.LinearFilter;
        tex.minFilter = THREE.LinearMipmapLinearFilter;
        tex.generateMipmaps = true;
        if (anisotropy) tex.anisotropy = anisotropy;
        URL.revokeObjectURL(url);
        resolve(tex);
      };
      img.onerror = function () {
        URL.revokeObjectURL(url);
        reject(new Error('内嵌 PNG 解码失败'));
      };
      img.src = url;
    });
  };
})(typeof window !== 'undefined' ? window : globalThis);

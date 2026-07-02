"""
3D Photo Interactive Viewer — Flask Backend

Routes:
  GET  /              → main page (file selector + viewer)
  GET  /api/list      → scan output/*/mesh/*.ply, return JSON
  GET  /api/ply?id=   → read_ply + coordinate transform + binary stream

Usage:
  python viewer_server.py
  → open http://localhost:5000
"""

import os
import io
import glob
import struct
import numpy as np
from flask import Flask, render_template, request, jsonify, send_file

# 复用项目 PLY 解析
from mesh import read_ply

app = Flask(__name__)
PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))


def srgb_to_linear(rgb):
    """将 sRGB [0,1] 转换为线性空间 [0,1]

    Three.js outputColorSpace=SRGBColorSpace 管线假设输入为线性空间，
    渲染时自动做 linear→sRGB 编码。但 PLY 文件中的顶点颜色来自照片，
    本身就是 sRGB 空间，不转换会导致双重 gamma 校正（色彩偏暗/过饱和）。

    与 vispy shading=None 对比：vispy 不做色彩管理，[0,1] 直写 framebuffer，
    显示器直接解释为 sRGB → 正确。Three.js 做了色彩管理 → 需输入线性数据。
    """
    rgb = np.clip(rgb, 0.0, 1.0)
    # sRGB 传输函数: linear = sRGB/12.92 (暗部) 或 ((sRGB+0.055)/1.055)^2.4 (亮部)
    mask = rgb <= 0.04045
    out = np.empty_like(rgb)
    out[mask] = rgb[mask] / 12.92
    out[~mask] = np.power((rgb[~mask] + 0.055) / 1.055, 2.4)
    return out


# ============================================================
# Route: 主页面
# ============================================================
@app.route('/')
def index():
    return render_template('viewer.html')


# ============================================================
# Route: 扫描 PLY 文件列表
# ============================================================
@app.route('/api/list')
def list_ply():
    pattern = os.path.join(PROJECT_ROOT, 'output', '*', 'mesh', '*.ply')
    files = sorted(glob.glob(pattern))
    result = []
    for f in files:
        rel = os.path.relpath(f, PROJECT_ROOT)
        name = os.path.basename(f)
        result.append({
            'id': rel.replace('\\', '/'),
            'name': name,
        })
    return jsonify(result)


# ============================================================
# Route: 加载 PLY → 坐标变换 → 二进制流
# ============================================================
@app.route('/api/ply')
def serve_ply():
    ply_id = request.args.get('id', '')
    path = os.path.join(PROJECT_ROOT, ply_id)
    if not os.path.exists(path):
        return 'PLY not found', 404

    # 复用 mesh.py read_ply 解析
    verts, colors, faces, H, W, hFov, vFov = read_ply(path)

    # 坐标系变换: 项目坐标系 → Three.js 坐标系
    verts = verts.astype(np.float32).copy()
    verts[:, 1] = -verts[:, 1]   # Y翻转 (项目行向下 → three.js y向上)
    verts[:, 2] = -verts[:, 2]   # Z翻转 (项目看+z → three.js 看-z)
    # 不做 x/y 居中 — 相机内参已保证原始位置正确

    # 颜色: read_ply 返回 sRGB [0,1] → 转线性 → [0,255] u8
    # 必须转线性: Three.js outputColorSpace=SRGBColorSpace 管线会做 linear→sRGB 编码
    colors_linear = srgb_to_linear(colors[:, :3])
    colors_u8 = (np.clip(colors_linear, 0, 1) * 255).astype(np.uint8)
    faces_u32 = faces.astype(np.uint32)

    Nvert = verts.shape[0]
    Nface = faces_u32.shape[0]

    # 打包二进制: Header(24B) + verts + colors + padding + faces
    # colors(Nvert*3 u8) 后补齐到 4 字节对齐（Uint32Array 要求）
    colors_raw = colors_u8.tobytes()
    pad_len = (4 - (len(colors_raw) % 4)) % 4
    faces_raw = faces_u32.tobytes()

    buf = io.BytesIO()
    buf.write(struct.pack('<ii', H, W))
    buf.write(struct.pack('<ff', float(hFov), float(vFov)))
    buf.write(struct.pack('<ii', Nvert, Nface))
    buf.write(verts.tobytes())
    buf.write(colors_raw)
    buf.write(b'\x00' * pad_len)    # padding to 4-byte align
    buf.write(faces_raw)
    buf.seek(0)

    # 设置高压缩率响应头以加速传输
    resp = send_file(buf, mimetype='application/octet-stream',
                     as_attachment=False,
                     download_name=os.path.basename(path) + '.bin')
    resp.headers['Content-Encoding'] = 'identity'
    return resp


if __name__ == '__main__':
    print("=" * 50)
    print("  3D Photo Interactive Viewer")
    print("  http://localhost:8080")
    print("=" * 50)
    app.run(host='127.0.0.1', port=8080, debug=False)

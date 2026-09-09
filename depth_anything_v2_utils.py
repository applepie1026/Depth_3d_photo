"""
Depth Anything V2 深度估计封装

仿 boostmonodepth_utils.py 的职责，提供 run_depth_anything() 入口。
输出与 MiDaS 链路完全兼容（存 .npy disparity 格式）。

关键：DA-V2 的 DPT 输出头使用 ReLU 激活 → 输出本身就是 disparity（近大远小），
与 MiDaS 输出语义一致，直接存盘即可，无需任何转换。
"""

import os
import cv2
import numpy as np
import torch

from depth_anything_v2.dpt import DepthAnythingV2

# 四种规格的模型配置（来自官方 run.py）
_DEPTH_ANYTHING_V2_CONFIGS = {
    'vits': {'encoder': 'vits', 'features': 64,  'out_channels': [48, 96, 192, 384]},
    'vitb': {'encoder': 'vitb', 'features': 128, 'out_channels': [96, 192, 384, 768]},
    'vitl': {'encoder': 'vitl', 'features': 256, 'out_channels': [256, 512, 1024, 1024]},
    'vitg': {'encoder': 'vitg', 'features': 384, 'out_channels': [1536, 1536, 1536, 1536]},
}


def run_depth_anything(img_path, src_folder, depth_folder, ckpt_path,
                       encoder='vitl', device='cuda', input_size=518,
                       target_w=640, disp_gamma=0.5, **kwargs):
    """单张图深度估计，输出格式与 MiDaS 链路完全兼容。

    DA-V2 DPT 输出 ReLU → 高值=近(disparity)，无需转换直接存盘。

    Args:
        img_path: 输入图像路径
        src_folder: 未使用（保持接口兼容）
        depth_folder: 深度图输出目录
        ckpt_path: DA-V2 权重 .pth 路径
        encoder: 编码器规格 (vits/vitb/vitl/vitg)
        device: torch device 字符串
        input_size: 推理输入尺寸（必须 14 的倍数）
        target_w: 输出长边尺寸
        disp_gamma: 动态范围压缩系数 (默认 0.5, <1 压缩高端值减少视差)
    """
    if encoder not in _DEPTH_ANYTHING_V2_CONFIGS:
        raise ValueError(f"Unknown encoder '{encoder}'. Choose: {list(_DEPTH_ANYTHING_V2_CONFIGS.keys())}")

    # 1. 加载模型
    cfg = _DEPTH_ANYTHING_V2_CONFIGS[encoder]
    model = DepthAnythingV2(**cfg)
    model.load_state_dict(torch.load(ckpt_path, map_location='cpu'))
    model.device = device                      # 注入 device（配合 dpt.py 的 getattr(self, 'device', ...)）
    model = model.to(device).eval()

    # 2. 读图（官方 API 期望 BGR 的 cv2 图像）
    raw_image = cv2.imread(img_path)
    if raw_image is None:
        raise FileNotFoundError(f"Cannot read image: {img_path}")
    h, w = raw_image.shape[:2]

    # 3. 推理
    #    DA-V2 DPT 输出头为 ReLU → 输出 ≥0，高值=近(disparity语义)
    with torch.no_grad():
        disp = model.infer_image(raw_image, input_size)   # (H, W) float, disparity

    # 3a. 动态范围压缩（两步）
    #    DA-V2 ReLU 输出动态范围极大，少数极端高值会主导 read_MiDaS_depth 的 min-max
    #    归一化，导致 depth 比达 60x（MiDaS 仅 3x），相机运动视差过激。
    #
    #    第1步: 裁剪离群值 — 用 98 分位数截断少数极高 disparity 像素
    #    第2步: 幂压缩 — gamma < 1 进一步压缩高端值
    if disp_gamma != 1.0:
        disp = np.maximum(disp, 0)
        clip_val = np.percentile(disp, 98)
        if clip_val > 0:
            disp = np.clip(disp, 0, clip_val)
        disp = np.power(disp, disp_gamma)

    # 4. 按 640 长边缩放（与 MiDaS/BoostMono 保持一致）
    scale = target_w / max(h, w)
    th, tw = int(round(h * scale)), int(round(w * scale))
    disp = cv2.resize(disp, (tw, th), interpolation=cv2.INTER_AREA)

    # 5. 写盘：存 disparity 的 .npy（read_MiDaS_depth 期望的格式）
    base = os.path.splitext(os.path.basename(img_path))[0]
    np.save(os.path.join(depth_folder, base + '.npy'), disp.astype(np.float32))

    # 6. 可视化 PNG（复用 MiDaS_utils.write_depth 做 min-max 归一化）
    from MiDaS.MiDaS_utils import write_depth
    write_depth(os.path.join(depth_folder, base), disp, bits=2)

    # 释放显存
    del model
    torch.cuda.empty_cache()

    print(f"  Depth Anything V2 ({encoder}): {h}×{w} → {tw}×{th}")

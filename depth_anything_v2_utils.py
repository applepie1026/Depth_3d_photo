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
        input_size: 推理输入尺寸。⚠ 它拟合的是**短边**（transform 用 lower_bound，
            短边对齐到 input_size），实际网络张量按宽高比推导、两边再各自向上取整到
            14 的倍数 —— 所以 1024x768 的图在 350 下实际网络输入是 462x350，不是 350。
            非 14 倍数不会报错，只会被静默圆整。
        target_w: 输出 .npy 的长边尺寸（视差图分辨率）。0/None = 保持原图分辨率。
            ⚠ 它**不改变 mesh 的分辨率**（那由 longer_side_len 钉死），但**会改变 mesh 的内容**：
            重采样路径与本函数内 98 分位裁剪所处的分辨率都随之变化，几何会有差异。
            调高它不会增加真实细节：网络原生长边由 input_size 决定，超过的部分是插值放大。
        disp_gamma: 动态范围压缩系数 (默认 0.5, <1 压缩高端值减少视差)
    """
    if encoder not in _DEPTH_ANYTHING_V2_CONFIGS:
        raise ValueError(f"Unknown encoder '{encoder}'. Choose: {list(_DEPTH_ANYTHING_V2_CONFIGS.keys())}")

    if input_size % 14 != 0:
        print(f"  [DA-V2] 提示: input_size={input_size} 不是 14 的倍数，"
              f"网络输入会被自动向上圆整到 14 的倍数（不会报错）。建议显式取 14 的倍数。")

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
    #    注意 infer_image 内部会把网络输出 bilinear 插值回**原图分辨率**再返回，
    #    所以这里拿到的是原图尺寸的视差图，下一步再由我们降采样到目标分辨率。
    with torch.no_grad():
        disp = model.infer_image(raw_image, input_size)   # (H, W) 原图尺寸, disparity

    # 4. 降采样到目标输出分辨率（长边 = target_w）
    #    放在动态范围压缩**之前**。原实现的顺序相反（先在全分辨率裁剪/gamma、
    #    之后再缩放），等于让 98 分位统计与整个幂运算白跑在远大于目标的网格上。
    #    ⚠ 这会改变数值结果 —— 降采样后离群值已被 INTER_AREA 平均进邻居，
    #    分位阈值随之变化、裁剪力度不同。
    if not target_w:                      # 0/None = 不缩放，保持原图分辨率
        target_w = max(h, w)
    scale = target_w / max(h, w)
    th, tw = int(round(h * scale)), int(round(w * scale))
    disp = cv2.resize(disp, (tw, th), interpolation=cv2.INTER_AREA)

    # 5. 动态范围压缩（两步）
    #    DA-V2 ReLU 输出动态范围极大，少数极端高值会主导 read_MiDaS_depth 的 min-max
    #    归一化，导致 depth 比达 60x（MiDaS 仅 3x），相机运动视差过激。
    #    第1步: 98 分位截断离群值；第2步: disp^gamma 幂压缩（gamma<1 压缩高端）
    if disp_gamma != 1.0:
        disp = np.maximum(disp, 0)
        clip_val = np.percentile(disp, 98)
        if clip_val > 0:
            disp = np.clip(disp, 0, clip_val)
        disp = np.power(disp, disp_gamma)

    # 6. 写盘：存 disparity 的 .npy（read_MiDaS_depth 期望的格式）
    #    这里存的是**视差**、不是深度。main.py 随后会读取它、换算成深度并按工作
    #    分辨率另存一份；换算前会先把它备份为 <name>_raw.npy（同为视差语义）。
    base = os.path.splitext(os.path.basename(img_path))[0]
    np.save(os.path.join(depth_folder, base + '.npy'), disp.astype(np.float32))

    # 释放显存
    del model
    torch.cuda.empty_cache()

    print(f"  Depth Anything V2 ({encoder}): {h}×{w} → {tw}×{th}")

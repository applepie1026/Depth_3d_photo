"""
3D Photography using Context-aware Layered Depth Inpainting

直接执行: python main.py
输出结构: output/<图片名>/
  ├── depth/         深度图 (.npy + .png)
  ├── bilateral/     双边滤波中间结果
  ├── mesh/          3D 网格 (.ply)
  └── video/         渲染视频 (.mp4)
"""

import numpy as np
import os
import shutil
import sys
import time
import copy
import cv2
import imageio
import torch
import vispy
from tqdm import tqdm
import yaml
from skimage.transform import resize

from mesh import write_ply, read_ply, output_3d_photo
from utils import get_MiDaS_samples, read_MiDaS_depth
from networks import Inpaint_Color_Net, Inpaint_Depth_Net, Inpaint_Edge_Net
from MiDaS.run import run_depth
from boostmonodepth_utils import run_boostmonodepth
from depth_anything_v2_utils import run_depth_anything
from MiDaS.monodepth_net import MonoDepthNet
import MiDaS.MiDaS_utils as MiDaS_utils
from bilateral_filtering import sparse_bilateral_filtering


def save_depth_visualization(depth, filepath, max_val=None):
    """保存深度图为可视化 PNG"""
    d = depth.copy()
    if max_val is None:
        max_val = d.max()
    d = np.clip(d / max_val * 255, 0, 255).astype(np.uint8)
    imageio.imwrite(filepath, d)


def save_discontinuity_map(discont_map, filepath):
    """保存不连续性图为可视化 PNG"""
    d = (discont_map * 255).astype(np.uint8)
    imageio.imwrite(filepath, d)


def process_image(sample, config, device, models):
    """处理单张图像: 深度估计 → 双边滤波 → 3D修复 → 视频渲染"""

    img_name = sample['src_pair_name']
    out_dir = os.path.join(config['output_folder'], img_name)
    depth_dir = os.path.join(out_dir, 'depth')
    bilateral_dir = os.path.join(out_dir, 'bilateral')
    mesh_dir = os.path.join(out_dir, 'mesh')
    video_dir = os.path.join(out_dir, 'video')

    for d in [depth_dir, bilateral_dir, mesh_dir, video_dir]:
        os.makedirs(d, exist_ok=True)

    # 更新路径到当前图片的输出目录
    config['depth_folder'] = depth_dir
    config['mesh_folder'] = mesh_dir
    config['video_folder'] = video_dir

    # 同步更新 sample 中的 depth_fi 路径
    sample['depth_fi'] = os.path.join(depth_dir, img_name + config['depth_format'])

    mesh_fi = os.path.join(mesh_dir, img_name + '.ply')

    print(f"\n{'='*60}")
    print(f"Processing: {img_name}")
    print(f"Output:    {out_dir}")
    print(f"{'='*60}")

    # ── Step 1: Load image ──
    image = imageio.imread(sample['ref_img_fi'])
    if image.ndim == 2:
        image = image[..., None].repeat(3, -1)

    # ── Step 2: Depth estimation ──
    print(f"\n[Step 1/5] Depth estimation...")
    t0 = time.time()

    if config['use_boostmonodepth'] is True:
        run_boostmonodepth(sample['ref_img_fi'], config['src_folder'], depth_dir)
    elif config.get('use_depth_anything', False) is True:
        run_depth_anything(
            sample['ref_img_fi'], config['src_folder'], depth_dir,
            ckpt_path=config['depth_anything_ckpt'],
            encoder=config.get('depth_anything_encoder', 'vitl'),
            device=str(device),
            input_size=config.get('depth_anything_input_size', 518),
            # 深度图输出长边；0/未设 = 跟随工作分辨率 (longer_side_len)。
            # 它不改变 mesh 的分辨率（那由 longer_side_len 决定），但会改变 mesh 的内容
            # （重采样路径与 98 分位裁剪的分辨率随之变化），故调整会得到不同的 PLY。
            target_w=config.get('depth_anything_output_long_side') or config['longer_side_len'],
            disp_gamma=config.get('depth_anything_disp_gamma', 0.5),
        )
    elif config['require_midas'] is True:
        run_depth([sample['ref_img_fi']], config['src_folder'], depth_dir,
                  config['MiDaS_model_ckpt'], MonoDepthNet, MiDaS_utils, target_w=640)

    # 确定输出尺寸
    # 用 mmap_mode='r' 只读 header 拿 shape，避免为取尺寸而完整载入整份深度数组
    # （后面 read_MiDaS_depth 还会再读一遍真正的数据）。
    if 'npy' in config['depth_format']:
        config['output_h'], config['output_w'] = np.load(sample['depth_fi'], mmap_mode='r').shape[:2]
    else:
        config['output_h'], config['output_w'] = imageio.imread(sample['depth_fi']).shape[:2]

    frac = config['longer_side_len'] / max(config['output_h'], config['output_w'])
    config['output_h'], config['output_w'] = int(config['output_h'] * frac), int(config['output_w'] * frac)
    config['original_h'], config['original_w'] = config['output_h'], config['output_w']

    # 灰度检测
    if np.sum(np.abs(image[..., 0] - image[..., 1])) == 0 and np.sum(np.abs(image[..., 1] - image[..., 2])) == 0:
        config['gray_image'] = True
    else:
        config['gray_image'] = False

    image = cv2.resize(image, (config['output_w'], config['output_h']), interpolation=cv2.INTER_AREA)
    depth = read_MiDaS_depth(sample['depth_fi'],
                            config.get('disp_rescale', 3.0),
                            config['output_h'], config['output_w'])
    mean_loc_depth = depth[depth.shape[0] // 2, depth.shape[1] // 2]

    # 保存深度图。此前先把 DA-V2 的产出备份为 <name>_raw.npy —— 下面这次 np.save
    # 会覆盖同一路径 (sample['depth_fi'])，不备份的话高分辨率版本就丢了。
    # ⚠ 语义差异：<name>_raw.npy 是 DA-V2 的**视差 (disparity)**、未经 1/disp 转换；
    #    而 <name>.npy 是**深度**。两者定义域不同，不要混用。
    if config.get('use_depth_anything', False) is True:
        shutil.copyfile(sample['depth_fi'], os.path.join(depth_dir, img_name + '_raw.npy'))

    np.save(os.path.join(depth_dir, img_name + '.npy'), depth)
    save_depth_visualization(depth, os.path.join(depth_dir, img_name + '_depth.png'))
    imageio.imwrite(os.path.join(depth_dir, img_name + '_input.png'), image)
    print(f"  Depth saved to {depth_dir}")
    print(f"  Elapsed: {time.time() - t0:.1f}s")

    # ── Step 3: Bilateral filtering ──
    print(f"\n[Step 2/5] Bilateral filtering ({config['sparse_iter']} iterations)...")
    t0 = time.time()

    vis_photos, vis_depths = sparse_bilateral_filtering(
        depth.copy(), image.copy(), config,
        num_iter=config['sparse_iter'], spdb=False
    )

    # 保存双边滤波中间结果
    for i, (vis_photo, vis_depth) in enumerate(zip(vis_photos, vis_depths)):
        save_depth_visualization(vis_depth,
                                 os.path.join(bilateral_dir, f'{img_name}_depth_iter{i+1}.png'))
        imageio.imwrite(os.path.join(bilateral_dir, f'{img_name}_marked_iter{i+1}.png'),
                        vis_photo)

    depth = vis_depths[-1]
    print(f"  Bilateral results saved to {bilateral_dir}")
    print(f"  Elapsed: {time.time() - t0:.1f}s")

    # ── Step 4: 3D Photo inpainting ──
    print(f"\n[Step 3/5] Loading inpainting models...")
    t0 = time.time()

    torch.cuda.empty_cache()
    rgb_model, depth_edge_model, depth_feat_model = models

    # 确认模型非空
    assert rgb_model is not None, "rgb_model is None!"
    assert depth_edge_model is not None, "depth_edge_model is None!"
    assert depth_feat_model is not None, "depth_feat_model is None!"

    print(f"\n[Step 4/5] 3D photo inpainting (this may take a while)...")
    config['uv_ref_img'] = sample['ref_img_fi']   # 供 write_ply 尾部 UV 纹理导出使用
    rt_info = write_ply(image, depth, sample['int_mtx'], mesh_fi, config,
                        rgb_model, depth_edge_model, depth_edge_model, depth_feat_model)

    if rt_info is False:
        print(f"  ERROR: write_ply failed for {img_name}")
        return False

    torch.cuda.empty_cache()
    print(f"  Mesh saved to {mesh_fi}")
    print(f"  Elapsed: {time.time() - t0:.1f}s")

    # ── Step 5: Video rendering ──
    print(f"\n[Step 5/5] Rendering videos...")
    t0 = time.time()

    if config['save_ply'] is True or config['load_ply'] is True:
        verts, colors, faces, Height, Width, hFov, vFov = read_ply(mesh_fi)
    else:
        verts, colors, faces, Height, Width, hFov, vFov = rt_info

    videos_poses, video_basename = copy.deepcopy(sample['tgts_poses']), sample['tgt_name']
    top = config.get('original_h') // 2 - sample['int_mtx'][1, 2] * config['output_h']
    left = config.get('original_w') // 2 - sample['int_mtx'][0, 2] * config['output_w']
    down, right = top + config['output_h'], left + config['output_w']
    border = [int(xx) for xx in [top, down, left, right]]

    output_3d_photo(
        verts.copy(), colors.copy(), faces.copy(),
        copy.deepcopy(Height), copy.deepcopy(Width),
        copy.deepcopy(hFov), copy.deepcopy(vFov),
        copy.deepcopy(sample['tgt_pose']), sample['video_postfix'],
        copy.deepcopy(sample['ref_pose']), video_dir,
        image.copy(), copy.deepcopy(sample['int_mtx']), config, image,
        videos_poses, video_basename,
        config.get('original_h'), config.get('original_w'),
        border=border, depth=depth,
        normal_canvas=None, all_canvas=None,
        mean_loc_depth=mean_loc_depth
    )
    print(f"  Videos saved to {video_dir}")
    print(f"  Elapsed: {time.time() - t0:.1f}s")

    return True


def list_available_images(src_folder, img_formats):
    """列出所有可用的输入图片（支持多格式）"""
    import glob as _glob
    seen = set()
    result = []
    for fmt in img_formats:
        for f in sorted(_glob.glob(os.path.join(src_folder, '*' + fmt))):
            name = os.path.splitext(os.path.basename(f))[0]
            if name not in seen:
                seen.add(name)
                result.append(name)
    return result


def select_images(src_folder, img_formats, specific_from_config):
    """
    选择要处理的图片:
    - specific_from_config 非空 → 直接使用
    - 只有一张图 → 自动选择
    - 多张图 → 交互式选择
    """
    available = list_available_images(src_folder, img_formats)

    if len(available) == 0:
        print(f"ERROR: 在 {src_folder}/ 中没有找到 {img_formats} 格式的图片")
        print(f"请将图片放入 {src_folder}/ 文件夹后重试")
        sys.exit(1)

    # 配置文件中指定了特定图片
    if specific_from_config:
        if specific_from_config in available:
            return [specific_from_config]
        else:
            print(f"WARNING: 未找到 '{specific_from_config}', 可用: {available}")

    # 只有一张图，直接处理
    if len(available) == 1:
        print(f"只有一张图片，自动选择: {available[0]}")
        return available

    # 多张图，交互式选择
    print(f"\n可用的图片 ({len(available)} 张):")
    print(f"  [0] 全部处理")
    for i, name in enumerate(available, 1):
        print(f"  [{i}] {name}")

    while True:
        try:
            choice = input(f"\n请选择 (0-{len(available)}): ").strip()
            if choice == '0':
                return available
            idx = int(choice) - 1
            if 0 <= idx < len(available):
                return [available[idx]]
            print(f"请输入 0 到 {len(available)} 之间的数字")
        except (ValueError, KeyboardInterrupt):
            if isinstance(sys.exc_info()[0], KeyboardInterrupt):
                print("\n已取消")
                sys.exit(0)
            print("请输入有效数字")


def main():
    # ── 加载配置 ──
    config_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'argument.yml')
    config = yaml.safe_load(open(config_path, 'r', encoding='utf-8'))

    # 输出根目录
    config['output_folder'] = 'output'

    if config.get('offscreen_rendering', False) is True:
        vispy.use(app='egl')

    # ── 设备 ──
    if isinstance(config["gpu_ids"], int) and (config["gpu_ids"] >= 0):
        device = torch.device(f"cuda:{config['gpu_ids']}")
    else:
        device = torch.device("cpu")
    print(f"Running on device: {device}")

    # ── 选择图片 ──
    # 兼容旧 img_format (str) 和新 img_formats (list)
    img_formats = config.get('img_formats', [config.get('img_format', '.jpg')])
    selected = select_images(config['src_folder'], img_formats,
                             config.get('specific', ''))

    # ── 加载模型 (只加载一次，所有图片复用) ──
    print("\nLoading models...")
    depth_edge_model = Inpaint_Edge_Net(init_weights=True)
    depth_edge_model.load_state_dict(
        torch.load(config['depth_edge_model_ckpt'], map_location=device))
    depth_edge_model = depth_edge_model.to(device).eval()

    depth_feat_model = Inpaint_Depth_Net()
    depth_feat_model.load_state_dict(
        torch.load(config['depth_feat_model_ckpt'], map_location=device), strict=True)
    depth_feat_model = depth_feat_model.to(device).eval()

    rgb_model = Inpaint_Color_Net()
    rgb_model.load_state_dict(
        torch.load(config['rgb_feat_model_ckpt'], map_location=device))
    rgb_model = rgb_model.to(device).eval()

    models = (rgb_model, depth_edge_model, depth_feat_model)
    print("Models loaded.\n")

    # ── 生成样本列表 ──
    sample_list = get_MiDaS_samples(config['src_folder'], config['depth_folder'],
                                    config, config.get('specific', ''))
    # 过滤到用户选择的图片
    sample_list = [s for s in sample_list if s['src_pair_name'] in selected]

    print(f"将处理 {len(sample_list)} 张图片: {[s['src_pair_name'] for s in sample_list]}\n")

    # ── 逐张处理 ──
    for idx in tqdm(range(len(sample_list)), desc="Images"):
        sample = sample_list[idx]
        process_image(sample, config, device, models)

    print(f"\n{'='*60}")
    print(f"All done! Results in: {config['output_folder']}/")
    print(f"{'='*60}")


if __name__ == "__main__":
    main()

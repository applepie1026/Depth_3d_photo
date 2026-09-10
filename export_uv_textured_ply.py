# -*- coding: utf-8 -*-
"""
export_uv_textured_ply.py —— 撕裂边几何平滑 + 单文件自包含 UV 纹理 PLY 导出器
================================================================================

消费「网格数组 + 原图 RGB」→ 产出单文件自包含 UV 纹理 PLY（25B/顶点 + 13B/面 +
内嵌 PNG 前景纹理），纯 numpy + Pillow，无 GPU、无 np.linalg（规避 numpy 2.x
inv/lstsq 崩溃）。

链路（按执行顺序不变式，文档一 §2.0）：几何（含可选平滑）先定 → UV / tex_mask /
纹理烘焙全部由同一份 verts 导出（同源同步，无错位）。

```
export_uv_from_data(verts, colors, faces, H, W, hFov, vFov, rgb_path, output_ply, ...)
  ① [语义码分布日志]
  ② verts, stats = smooth_fg_edge_verts(...)     # 撕裂边几何平滑（可选，iters≤0 原样返回）
  ③ mesh          = build_single_mesh(...)        # UV + tex_mask
  ④ tex_png       = make_fg_texture(...)          # 合成前景纹理（受控烘焙）
  ⑤ write_uv_ply(output_ply, mesh, tex_png, ...)  # 单文件自包含 PLY
  返回 (output_ply, verts, stats)                 # 平滑后 verts 供双 PLY 一致写出
```

离线等价入口：`export_uv_from_ply(input_ply, rgb_path, output_ply, ...)`
= read_old_ply（读 legacy 16B PLY）→ 同一 `export_uv_from_data`。

CLI：
  python export_uv_textured_ply.py --input old.ply --rgb img.jpg --output out_uv.ply \
        [--extrapolation 60 --tex-maxlen 1024 --edge-smooth-iters 2
         --tex-mask-radius 2 --edge-smooth-wall]

精度双轨：
  - 坐标恢复 / UV / tex_mask / 烘焙：float64 中间量（落盘 float32 / 像素 int）；
  - 撕裂边平滑 smooth_fg_edge_verts：刻意全程 float32（含累加器、定序累加，端侧同语义）。
  两套不可混用。
"""

import os
import io
import argparse

import numpy as np

try:
    from PIL import Image
except ImportError:  # pragma: no cover
    Image = None

try:
    import cv2
except ImportError:  # pragma: no cover
    cv2 = None

# --------------------------------------------------------------------------
# 常量
# --------------------------------------------------------------------------
TEX_MASK_RADIUS = 2      # 撕裂边保护带半径（工作像素）；对 far 的【边界】膨胀，见 build_single_mesh
TEX_BAKE_THRESH = 12     # 异分辨率烘焙阈值（max 通道色差，滤内核噪声）
EDGE_SMOOTH_CLAMP_PX = 0.5   # 撕裂平滑每顶点每迭代像素位移上限

# 撕裂平滑 8 邻域（行主序 = 定序累加序，端侧同序可逐位复现）
EDGE8 = [(-1, -1), (-1, 0), (-1, 1), (0, -1), (0, 1), (1, -1), (1, 0), (1, 1)]


# --------------------------------------------------------------------------
# 坐标恢复基础设施（float64，文档一 §2.1）
# --------------------------------------------------------------------------
def _k_inv(H, W):
    """归一化相机 K_pix=[[m,0,W//2],[0,m,H//2],[0,0,1]] 的解析逆（m=max(H,W)）。"""
    m = float(max(H, W))
    return (1.0 / m, -(W // 2) / m, 1.0 / m, -(H // 2) / m)


def recover_pixel_coords(verts, H, W, EXTR):
    """顶点 3D → 画布像素连续坐标（row_ext, col_ext）；−EXTR 即原图像素连续坐标。"""
    k00, k02, k11, k12 = _k_inv(H, W)
    X = verts[:, 0].astype(np.float64)
    Y = verts[:, 1].astype(np.float64)
    Z = verts[:, 2].astype(np.float64)
    absZ = np.abs(Z)
    col_ext = (X / absZ - k02) / k00 - 0.5 + EXTR   # 列（含 EXTR，下游相消）
    row_ext = (Y / absZ - k12) / k11 - 0.5 + EXTR   # 行
    return row_ext, col_ext


def _roundtrip_check(verts, H, W, EXTR):
    """round-trip 自检：顶点像素中心 (col+0.5) 正向重建回 X，误差应 < 1e-3。"""
    k00, k02, k11, k12 = _k_inv(H, W)
    row_ext, col_ext = recover_pixel_coords(verts, H, W, EXTR)
    col = col_ext - EXTR
    row = row_ext - EXTR
    absZ = np.abs(verts[:, 2].astype(np.float64))
    X_back = absZ * ((col + 0.5) * k00 + k02)
    Y_back = absZ * ((row + 0.5) * k11 + k12)
    err = np.max(np.abs(X_back - verts[:, 0].astype(np.float64)))
    err = max(err, float(np.max(np.abs(Y_back - verts[:, 1].astype(np.float64)))))
    return float(err)


# --------------------------------------------------------------------------
# 撕裂边几何平滑（smooth_fg_edge_verts，文档二 v4 全规格，全程 float32）
# --------------------------------------------------------------------------
def _shift(m, dr, dc, fill):
    """邻域取数：out[r,c] = m[r+dr, c+dc]，越界 = fill（不回绕）。"""
    out = np.full(m.shape, fill, m.dtype)
    Hh, Ww = m.shape
    r0, r1 = max(0, -dr), min(Hh, Hh - dr)
    c0, c1 = max(0, -dc), min(Ww, Ww - dc)
    out[r0:r1, c0:c1] = m[r0 + dr:r1 + dr, c0 + dc:c1 + dc]
    return out


def _k_inv_f32(H, W):
    m = float(max(H, W))
    return (np.float32(1.0 / m), np.float32(-(W // 2) / m),
            np.float32(1.0 / m), np.float32(-(H // 2) / m))


def smooth_fg_edge_verts(verts, colors, H, W,
                         smooth_iters=2, smooth_strength=1.0,
                         disp_tau=0.05, clamp_px=0.5):
    """撕裂边（前景轮廓）几何平滑 —— 只改 X/Y、keep-Z，faces/alpha/rgb 零改动。

    verts(N,3) f32 × colors(N,4) u8（a 列 = 语义码）→ (新 verts f32, stats)。
    语义 = kumorikuma FilterFgBorderVertices「同为边缘均值池摊平」+ 视差撕裂对判据
    （与建网端 tear_edges 同源同阈 disp_tau）+ 孪生跟随（背景前沿同步）。
    全程 float32（含累加器）；池求和定序（自身 → EDGE8 顺次），无随机规约序。
    """
    N = len(verts)
    stats = dict(A=0, follow=0, it1=None, tot=None)
    if smooth_iters is None or smooth_iters <= 0 or N < 8:
        return verts, stats                        # 早退：字节级回归基线
    k00, k02, k11, k12 = _k_inv_f32(H, W)
    pos = verts.astype(np.float32).copy()
    absZ = np.abs(pos[:, 2])
    # 1) 逆投影 → 原图像素连续坐标（外扩偏移在闭式中相消，与 extrapolation 无关）
    cf = (pos[:, 0] / absZ - k02) / k00 - np.float32(0.5)    # 列（连续）
    rf = (pos[:, 1] / absZ - k12) / k11 - np.float32(0.5)    # 行（连续）
    px = np.round(cf).astype(np.int64)
    py = np.round(rf).astype(np.int64)
    inb = (px >= 0) & (px < W) & (py >= 0) & (py < H)
    a = colors[:, 3]
    m1 = inb & (a == 1)                            # 只认 code-1 前景顶点
    if not m1.any():
        return verts, stats
    # 2) 近表面视差图 Dm / 顶点号图 Idx（每像素至多一个 code-1，后写覆盖=确定性）
    Dm = np.full((H, W), np.nan, np.float32)
    Dm[py[m1], px[m1]] = np.float32(1.0) / absZ[m1]
    Idx = np.full((H, W), -1, np.int64)
    Idx[py[m1], px[m1]] = np.nonzero(m1)[0]
    # 3) A 集 = 视差撕裂对的近侧 code-1（8 邻域判据；NaN 比较为 False 自动跳过）
    A = np.zeros((H, W), bool)
    nanf = np.float32(np.nan)
    for dr, dc in EDGE8:
        A |= (Dm - _shift(Dm, dr, dc, nanf)) > disp_tau
    A &= (Idx >= 0)
    rr, cc = np.nonzero(A)
    vk = Idx[rr, cc]                               # A 顶点号（数组序 = A 非零序）
    stats['A'] = int(len(vk))
    if len(vk) == 0:
        return verts, stats
    Aidx = np.where(A, Idx, np.int64(-1))          # 像素→A 顶点号（静态网格邻接）
    ccf = cf.copy()
    rrf = rf.copy()                                # A 顶点【当前】像素坐标
    dcf = np.zeros(len(vk), np.float32)            # 累计位移（孪生跟随用）
    drf = np.zeros(len(vk), np.float32)
    f1 = np.float32(1.0)
    for it in range(int(smooth_iters)):            # 4) Jacobi：邻居取当前迭代坐标
        sumc = np.zeros((H, W), np.float32)
        sumr = np.zeros((H, W), np.float32)
        cnt = np.zeros((H, W), np.float32)
        sumc[rr, cc] = ccf[vk]
        sumr[rr, cc] = rrf[vk]
        cnt[rr, cc] = f1                            # 自身
        for dr, dc in EDGE8:                       # 邻居：原像素邻接 + 同表面守卫
            sh = _shift(Aidx, dr, dc, np.int64(-1))
            shD = _shift(Dm, dr, dc, nanf)
            has = (sh >= 0) & (np.abs(shD - Dm) <= disp_tau)   # |Δdisp|≤tau 才入池
            if has.any():
                sumc[has] += ccf[sh[has]]          # 定序累加：自身 → EDGE8 顺次
                sumr[has] += rrf[sh[has]]
                cnt[has] += f1
        dc_ = (sumc[A] / cnt[A] - ccf[vk]) * np.float32(smooth_strength)
        dr_ = (sumr[A] / cnt[A] - rrf[vk]) * np.float32(smooth_strength)
        Ln = np.sqrt(dc_ * dc_ + dr_ * dr_)
        s = np.minimum(np.float32(1.0),
                       np.float32(clamp_px) / np.maximum(Ln, np.float32(1e-12)))
        dc_ *= s
        dr_ *= s                                   # L2 clamp ≤ clamp_px
        ccf[vk] += dc_
        rrf[vk] += dr_                             # 写回当前坐标（Jacobi）
        dcf += dc_
        drf += dr_                                 # 累计（孪生跟随用）
        if it == 0:
            stats['it1'] = (float(np.median(Ln)), float(np.percentile(Ln, 90)),
                            float(Ln.max()))
    tot = np.sqrt(dcf * dcf + drf * drf)
    stats['tot'] = (float(np.median(tot)), float(np.percentile(tot, 90)),
                    float(tot.max()))
    # 5) keep-Z：X/Y 由【原 |Z|】× 新像素坐标闭式重算（与 reproject_3d_int_detail 同式）
    pos[vk, 0] = absZ[vk] * ((ccf[vk] + np.float32(0.5)) * k00 + k02)
    pos[vk, 1] = absZ[vk] * ((rrf[vk] + np.float32(0.5)) * k11 + k12)
    # 6) 孪生跟随：同像素 far(code∈{2,3,4}，不含 5) 按宿主累计位移 × 自身 |Z|
    far = inb & (a != 1) & (a != 5)
    dcA = np.zeros(H * W, np.float32)
    drA = np.zeros(H * W, np.float32)
    dcA[rr * W + cc] = dcf
    drA[rr * W + cc] = drf
    hp = np.clip(py * W + px, 0, H * W - 1)        # 越界顶点已被 far 掩掉，clip 只防索引
    f = far & ((dcA[hp] != 0) | (drA[hp] != 0))
    pos[f, 0] += absZ[f] * dcA[hp[f]] * k00
    pos[f, 1] += absZ[f] * drA[hp[f]] * k11
    stats['follow'] = int(f.sum())
    return pos, stats


# --------------------------------------------------------------------------
# 工作分辨率表面重建 / 纹理合成
# --------------------------------------------------------------------------
def _dilate(mask, radius):
    """mask(H,W)bool 做 radius 轮 4 邻域膨胀（工作像素）。"""
    m = mask
    for _ in range(int(radius)):
        acc = m.copy()
        acc[1:, :] |= m[:-1, :]
        acc[:-1, :] |= m[1:, :]
        acc[:, 1:] |= m[:, :-1]
        acc[:, :-1] |= m[:, 1:]
        m = acc
    return m


def _tear_map(verts, colors, H, W, EXTR, disp_tau):
    """视差跳变集 A —— 与 smooth_fg_edge_verts / tear_edges 同判据（8 邻域同阈值）。

    只认 code-1（原始可见）顶点；NaN 比较为 False，故缺失像素自动跳过。
    返回 (H,W) bool：True = 该像素是撕裂边（近侧）。
    """
    k00, k02, k11, k12 = _k_inv_f32(H, W)
    pos = verts.astype(np.float32)
    absZ = np.abs(pos[:, 2])
    cf = (pos[:, 0] / absZ - k02) / k00 - np.float32(0.5)
    rf = (pos[:, 1] / absZ - k12) / k11 - np.float32(0.5)
    px = np.round(cf).astype(np.int64)
    py = np.round(rf).astype(np.int64)
    inb = (px >= 0) & (px < W) & (py >= 0) & (py < H)
    m1 = inb & (colors[:, 3] == 1)
    nanf = np.float32(np.nan)
    Dm = np.full((H, W), nanf, np.float32)
    Dm[py[m1], px[m1]] = np.float32(1.0) / absZ[m1]
    A = np.zeros((H, W), bool)
    for dr, dc in EDGE8:
        A |= (Dm - _shift(Dm, dr, dc, nanf)) > np.float32(disp_tau)
    return A


def build_single_mesh(verts, colors, faces, H, W, EXTR,
                      tex_mask_radius=TEX_MASK_RADIUS, disp_tau=0.05):
    """单网格构建：UV + tex_mask（几何/颜色/面不变）。输出 dict。"""
    N = len(verts)
    row_ext, col_ext = recover_pixel_coords(verts, H, W, EXTR)
    # 纹理坐标：−EXTR 后取原图像素中心 (+0.5) → 归一化（texel 中心对中心）
    u = np.clip((col_ext - EXTR + 0.5) / float(W), 0.0, 1.0)
    v = np.clip((row_ext - EXTR + 0.5) / float(H), 0.0, 1.0)
    # tex_mask：**撕裂边**邻域禁用纹理（走逐顶点色），遮盖「边平滑位移后 UV 采到
    # 另一侧」的亚像素错位。基准必须是**视差跳变集**（真正的撕裂轮廓），因为：
    #   · 用整个 far 区域（alpha≠1）：被遮挡主体的每个像素都带一份后层，整块主体
    #     都会掉出纹理 → 主体随 longer_side_len 变小而明显发糊。
    #   · 用 far 的【边界】：它含两条轮廓 —— 外圈是前景/背景交界（真撕裂，该护），
    #     内圈是补全区与原始背景的交界（深度连续，不是撕裂，由受控烘焙负责色差），
    #     实测只有 52% 落在真撕裂上，那 48% 是白丢的清晰度。
    #   · 用视差跳变集 A：带面积再降约 40%，且护住率 94.7%/98.5% → 100%
    #     （A 还包含 ∂far 漏掉的、不挨着补全区的撕裂）。
    tex_mask = np.ones(N, np.uint8)
    px = np.round(col_ext - EXTR).astype(np.int64)
    py = np.round(row_ext - EXTR).astype(np.int64)
    ok = (py >= 0) & (py < H) & (px >= 0) & (px < W)
    pyc = np.clip(py, 0, H - 1)
    pxc = np.clip(px, 0, W - 1)
    A = _tear_map(verts, colors, H, W, EXTR, disp_tau)
    band = _dilate(A, tex_mask_radius)
    tex_mask[band[pyc, pxc]] = 0
    return {
        'verts': verts.astype(np.float32),
        'uvs': np.stack([u, v], 1).astype(np.float32),
        'colors': colors[:, :3].astype(np.uint8),
        'alpha': colors[:, 3].astype(np.uint8),
        'tex_mask': tex_mask,
        'faces': faces.astype(np.int32),
    }


def _build_surface(verts, colors, H, W, EXTR):
    """工作分辨率表面重建 → (surface(H,W,3) u8, taken(H,W) bool)。

    逐顶点 round 落格；按 code 优先序 (1,5,2,3,4) 占位，每像素一个代表顶点。
    双顶点像素（code-1+far）保留 code-1 色。
    """
    row_ext, col_ext = recover_pixel_coords(verts, H, W, EXTR)
    px = np.round(col_ext - EXTR).astype(np.int64)
    py = np.round(row_ext - EXTR).astype(np.int64)
    ok = (py >= 0) & (py < H) & (px >= 0) & (px < W)
    a = colors[:, 3]
    surf = np.zeros((H, W, 3), np.uint8)
    taken = np.zeros((H, W), bool)
    for code in (1, 5, 2, 3, 4):                   # code-1 优先占位，依次填空
        m = ok & (a == code)
        if not m.any():
            continue
        keys = py[m] * W + px[m]
        _, i = np.unique(keys, return_index=True)  # 每像素一个代表顶点
        ii = m.nonzero()[0][i]
        free = ~taken[py[ii], px[ii]]
        sub = ii[free]
        if sub.size:
            surf[py[sub], px[sub]] = colors[sub][:, :3]
        taken[py[ii], px[ii]] = True
    return surf, taken


def _open_rgb(rgb_path):
    img = Image.open(rgb_path).convert('RGB')
    return np.asarray(img)


def _resize(img, w, h, interp='area'):
    """把 (H,W,C) uint8 图缩放到 (h,w)。interp: area(面积平均) / linear(双线性) / nearest。

    注意 cv2.INTER_AREA 在**放大**时会退化成最近邻，所以放大必须用 'linear'。
    """
    if img.shape[0] == h and img.shape[1] == w:
        return img
    if cv2 is not None:
        flag = {'area': cv2.INTER_AREA, 'linear': cv2.INTER_LINEAR}.get(interp, cv2.INTER_NEAREST)
        out = cv2.resize(img, (int(w), int(h)), interpolation=flag)
        return out
    # PIL 回退
    resample = {'area': Image.BOX, 'linear': Image.BILINEAR}.get(interp, Image.NEAREST)
    pil = Image.fromarray(img).resize((int(w), int(h)), resample)
    return np.asarray(pil)


def _fill_holes(img, mask):
    """~mask 区域用 4 邻域迭代均值补洞（无原图回退路径）。"""
    img = img.copy()
    m = mask.astype(bool)
    it = 0
    while (~m).any() and it < max(img.shape):
        it += 1
        nb = np.zeros(img.shape[:2], np.int32)
        s = np.zeros((*img.shape[:2], 3), np.float64)
        for dr, dc in ((1, 0), (-1, 0), (0, 1), (0, -1)):
            sh_r0, sh_r1 = max(0, -dr), min(img.shape[0], img.shape[0] - dr)
            sh_c0, sh_c1 = max(0, -dc), min(img.shape[1], img.shape[1] - dc)
            nb[sh_r0:sh_r1, sh_c0:sh_c1] += m[sh_r0 + dr:sh_r1 + dr, sh_c0 + dc:sh_c1 + dc]
            s[sh_r0:sh_r1, sh_c0:sh_c1] += img[sh_r0 + dr:sh_r1 + dr, sh_c0 + dc:sh_c1 + dc]
        hole = (~m) & (nb > 0)
        img[hole] = (s[hole] / nb[hole][..., None]).astype(np.uint8)
        m[hole] = True
    return img


def make_fg_texture(rgb_path, verts, colors, H, W, EXTR, tex_maxlen=0):
    """合成前景纹理（受控烘焙）→ PNG 字节。

    只替换「有顶点覆盖(taken) 且 管线改过色(diff>阈)」像素，其余保留原图 ——
    防抽稀后无顶点区域烘焙成黑空洞。
    """
    surface, taken = _build_surface(verts, colors, H, W, EXTR)
    if rgb_path:
        orig = _open_rgb(rgb_path)
        # ① 纹理预算：长边 > tex_maxlen → INTER_AREA 面积平均降采样
        if tex_maxlen and tex_maxlen > 0 and max(orig.shape[:2]) > tex_maxlen:
            s = float(tex_maxlen) / max(orig.shape[:2])
            tw = max(1, int(round(orig.shape[1] * s)))
            th = max(1, int(round(orig.shape[0] * s)))
            orig = _resize(orig, tw, th, 'area')
        FH, FW = orig.shape[:2]
        if (FH, FW) == (H, W):                     # 小图测试：纹理 = 工作分辨率
            surf_up = surface
            orig_wk = orig
            diff = np.abs(surface.astype(np.int16) - orig_wk.astype(np.int16)).max(-1)
            bake_wk = taken & (diff > 0)
            bake = bake_wk
        else:                                       # 主流：纹理 ≠ 工作分辨率
            # 用双线性放大（而非 NEAREST）：工作像素的栅格若按整块 texel 铺开，
            # 在 longer_side_len 偏小（如 256→1024 即 4×4 texel 方块）时会显出明显方块感。
            surf_up = _resize(surface, FW, FH, 'linear')      # 工作像素 → 平滑放大到整张纹理
            # 比较参考必须用**公平降采样**（面积平均）。原先用 NEAREST：它是规则网格的
            # 4× 抽取，与 surface 的「逐顶点点采样」采的是**不同的原图像素**，于是差值被
            # 混叠主导 —— 实测在「管线什么都没改」的理想情况下，就有 42%(L=384)/45%(L=256)
            # 的像素越过 TEX_BAKE_THRESH，且噪声随工作分辨率下降而放大。结果是与原图仅
            # 微差的区域被大量误判为「改过色」并替换成低分辨率的 surf_up。
            # 实测改后烘焙面积（占工作像素）384: 15.8%→4.1%，256: 22.1%→4.6%。
            orig_wk = _resize(orig, W, H, 'area')
            diff = np.abs(surface.astype(np.int16) - orig_wk.astype(np.int16)).max(-1)
            bake_wk = taken & (diff > TEX_BAKE_THRESH)
            # 掩膜同样平滑放大后取中点阈值：NEAREST 会让烘焙区边界呈现与工作像素同宽的
            # 方块阶梯。（先乘 255 再比较，使「未发生缩放」的早退分支与缩放分支量纲一致。）
            bake = _resize(bake_wk.astype(np.uint8) * 255, FW, FH, 'linear') >= 128
        composite = orig.copy()
        composite[bake] = surf_up[bake]             # 只替换「管线真改色」区
        img = composite
    else:                                           # 无原图：表面图即纹理
        img = _fill_holes(surface, taken)
    png = io.BytesIO()
    Image.fromarray(img).save(png, format='PNG', optimize=True)
    return png.getvalue()


# --------------------------------------------------------------------------
# 写出单文件自包含 PLY
# --------------------------------------------------------------------------
def write_uv_ply(path, mesh, tex_png, H, W, hFov, vFov):
    """字节布局：header + 顶点 25B + 面 13B + 内嵌 PNG 字节。

    顶点 dtype: x,y,z(f4) alpha(u1) texture_u,v(f4) r,g,b(u1) tex_mask(u1) = 25B
    面 dtype: cnt(u1)=3 + i32×3 = 13B
    """
    verts = mesh['verts']
    uvs = mesh['uvs']
    colors = mesh['colors']
    alpha = mesh['alpha']
    tex_mask = mesh['tex_mask']
    faces = mesh['faces']
    N = len(verts)
    M = len(faces)
    with open(path, 'wb') as f:
        f.write(b'ply\n')
        f.write(b'format binary_little_endian 1.0\n')
        f.write(('comment H %d\n' % int(H)).encode('ascii'))
        f.write(('comment W %d\n' % int(W)).encode('ascii'))
        f.write(('comment hFov %.10g\n' % float(hFov)).encode('ascii'))
        f.write(('comment vFov %.10g\n' % float(vFov)).encode('ascii'))
        f.write(('element vertex %d\n' % N).encode('ascii'))
        f.write(b'property float x\nproperty float y\nproperty float z\n')
        f.write(b'property uchar alpha\n')
        f.write(b'property float texture_u\nproperty float texture_v\n')
        f.write(b'property uchar red\nproperty uchar green\nproperty uchar blue\n')
        f.write(b'property uchar tex_mask\n')
        f.write(('element face %d\n' % M).encode('ascii'))
        f.write(b'property list uchar int vertex_index\n')
        f.write(('element texture_bytes_fg %d\n' % len(tex_png)).encode('ascii'))
        f.write(b'property uchar data\n')
        f.write(b'end_header\n')

        vert_dtype = np.dtype([('x', '<f4'), ('y', '<f4'), ('z', '<f4'), ('a', 'u1'),
                               ('u', '<f4'), ('v', '<f4'),
                               ('r', 'u1'), ('g', 'u1'), ('b', 'u1'), ('m', 'u1')])
        vblock = np.empty(N, dtype=vert_dtype)
        vblock['x'] = verts[:, 0]
        vblock['y'] = verts[:, 1]
        vblock['z'] = verts[:, 2]
        vblock['a'] = alpha
        vblock['u'] = uvs[:, 0]
        vblock['v'] = uvs[:, 1]
        vblock['r'] = colors[:, 0]
        vblock['g'] = colors[:, 1]
        vblock['b'] = colors[:, 2]
        vblock['m'] = tex_mask
        f.write(vblock.tobytes())

        face_dtype = np.dtype([('cnt', 'u1'), ('v1', '<i4'), ('v2', '<i4'), ('v3', '<i4')])
        fblock = np.empty(M, dtype=face_dtype)
        fblock['cnt'] = 3
        fblock['v1'] = faces[:, 0]
        fblock['v2'] = faces[:, 1]
        fblock['v3'] = faces[:, 2]
        f.write(fblock.tobytes())

        f.write(np.frombuffer(tex_png, dtype=np.uint8).tobytes())


# --------------------------------------------------------------------------
# 编排 + 离线入口 + CLI
# --------------------------------------------------------------------------
def _log_semantic_distribution(colors):
    codes, counts = np.unique(colors[:, 3], return_counts=True)
    desc = ' '.join('code%d=%d' % (int(c), int(n)) for c, n in zip(codes, counts))
    print('  [语义码分布] ' + desc)


def export_uv_from_data(verts, colors, faces, H, W, hFov, vFov,
                        rgb_path, output_ply, EXTR=60, tex_maxlen=0,
                        edge_smooth_iters=2, disp_tau=0.05, edge_smooth_wall=False,
                        tex_mask_radius=TEX_MASK_RADIUS):
    """从「网格数组 + 原图 RGB」构建并写出单文件 UV PLY。

    返回 (output_ply, verts, stats)：verts 为平滑后的 verts（供 write_ply 双 PLY
    一致写出；平滑关闭时原样返回）。
    """
    H = int(H); W = int(W)
    verts = np.asarray(verts, np.float32)
    colors = np.asarray(colors, np.uint8)
    faces = np.asarray(faces, np.int32)
    _log_semantic_distribution(colors)

    stats = dict(A=0, follow=0, it1=None, tot=None)
    if edge_smooth_iters is not None and int(edge_smooth_iters) > 0:
        verts, stats = smooth_fg_edge_verts(
            verts, colors, H, W, smooth_iters=int(edge_smooth_iters),
            disp_tau=float(disp_tau))
        if stats['A'] > 0:
            it1 = stats['it1']
            tot = stats['tot']
            print('  [边平滑] 边界顶点=%d 孪生跟随=%d '
                  '位移it1 med/p90/max=%.3f/%.3f/%.3fpx '
                  '总位移 med/p90/max=%.3f/%.3f/%.3fpx'
                  % (stats['A'], stats['follow'], it1[0], it1[1], it1[2],
                     tot[0], tot[1], tot[2]))
        else:
            print('  [边平滑] 无视差撕裂边（A=0），跳过')
    else:
        print('  [边平滑] iters=0，关闭')

    mesh = build_single_mesh(verts, colors, faces, H, W, EXTR, tex_mask_radius, disp_tau)
    print('  [单网格] %d 顶点 / %d 面' % (len(verts), len(faces)))

    tex_png = make_fg_texture(rgb_path, verts, colors, H, W, EXTR, tex_maxlen)
    print('  [前景纹理] %d B' % len(tex_png))

    write_uv_ply(output_ply, mesh, tex_png, H, W, hFov, vFov)
    print('  [UV导出] %s' % output_ply)
    return output_ply, verts, stats


def read_old_ply(path):
    """读 legacy 16B PLY（write_ply 二进制路径产物）：顶点 16B + 面 13B。

    返回 (verts f32, colors u8(N,4), faces i32, H, W, hFov, vFov)。
    """
    with open(path, 'rb') as f:
        header_lines = []
        is_binary = False
        while True:
            line = b''
            while True:
                ch = f.read(1)
                if not ch:
                    break
                line += ch
                if ch == b'\n':
                    break
            ls = line.decode('ascii', errors='replace').rstrip('\r\n')
            header_lines.append(ls)
            if 'binary_little_endian' in ls:
                is_binary = True
            if ls.startswith('end_header'):
                break
        if not is_binary:
            raise ValueError('read_old_ply: 仅支持 binary_little_endian')
        H = W = None
        hFov = vFov = None
        num_vertex = num_face = 0
        for ls in header_lines:
            if ls.startswith('element vertex'):
                num_vertex = int(ls.split()[-1])
            elif ls.startswith('element face'):
                num_face = int(ls.split()[-1])
            elif ls.startswith('comment'):
                parts = ls.split()
                if len(parts) >= 3:
                    if parts[1] == 'H':
                        H = int(parts[-1])
                    elif parts[1] == 'W':
                        W = int(parts[-1])
                    elif parts[1] == 'hFov':
                        hFov = float(parts[-1])
                    elif parts[1] == 'vFov':
                        vFov = float(parts[-1])
        vd = np.dtype([('x', '<f4'), ('y', '<f4'), ('z', '<f4'),
                       ('r', 'u1'), ('g', 'u1'), ('b', 'u1'), ('a', 'u1')])
        vraw = np.frombuffer(f.read(num_vertex * 16), dtype=vd)
        verts = np.column_stack([vraw['x'], vraw['y'], vraw['z']]).astype(np.float32)
        colors = np.column_stack([vraw['r'], vraw['g'], vraw['b'], vraw['a']]).astype(np.uint8)
        fd = np.dtype([('cnt', 'u1'), ('v1', '<i4'), ('v2', '<i4'), ('v3', '<i4')])
        fraw = np.frombuffer(f.read(num_face * 13), dtype=fd)
        faces = np.column_stack([fraw['v1'], fraw['v2'], fraw['v3']]).astype(np.int32)
    return verts, colors, faces, H, W, hFov, vFov


def export_uv_from_ply(input_ply, rgb_path, output_ply, EXTR=60, tex_maxlen=0,
                       edge_smooth_iters=2, disp_tau=0.05, edge_smooth_wall=False,
                       tex_mask_radius=TEX_MASK_RADIUS):
    """离线等价入口：read_old_ply → export_uv_from_data。"""
    verts, colors, faces, H, W, hFov, vFov = read_old_ply(input_ply)
    if hFov is None or vFov is None:
        m = float(max(H, W))
        hFov = 2.0 * np.arctan((W / 2.0) / m)
        vFov = 2.0 * np.arctan((H / 2.0) / m)
    return export_uv_from_data(verts, colors, faces, int(H), int(W),
                               float(hFov), float(vFov),
                               rgb_path=rgb_path, output_ply=output_ply,
                               EXTR=EXTR, tex_maxlen=tex_maxlen,
                               edge_smooth_iters=edge_smooth_iters,
                               disp_tau=disp_tau,
                               edge_smooth_wall=edge_smooth_wall,
                               tex_mask_radius=tex_mask_radius)


def main():
    ap = argparse.ArgumentParser(description='legacy PLY → 单文件 UV 纹理 PLY 离线转换')
    ap.add_argument('--input', required=True, help='legacy 16B PLY 输入')
    ap.add_argument('--rgb', required=True, help='原图 RGB 路径')
    ap.add_argument('--output', required=True, help='输出 UV PLY 路径')
    ap.add_argument('--extrapolation', type=int, default=60, help='EXTR（代数相消，值不影响 UV）')
    ap.add_argument('--tex-maxlen', type=int, default=1024, help='纹理长边 cap；0=原图')
    ap.add_argument('--edge-smooth-iters', type=int, default=2, help='平滑迭代；0=关闭')
    ap.add_argument('--edge-smooth-wall', action='store_true', help='v4.1 墙侧（本版预留）')
    ap.add_argument('--tex-mask-radius', type=int, default=TEX_MASK_RADIUS,
                    help='撕裂边保护带宽度（工作像素）；越大越能遮错位、但禁用纹理的范围越大')
    args = ap.parse_args()
    export_uv_from_ply(args.input, args.rgb, args.output,
                       EXTR=args.extrapolation, tex_maxlen=args.tex_maxlen,
                       edge_smooth_iters=args.edge_smooth_iters,
                       edge_smooth_wall=args.edge_smooth_wall,
                       tex_mask_radius=args.tex_mask_radius)


if __name__ == '__main__':
    main()

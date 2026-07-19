# RGB 图像分割引导深度边缘的技术方案

> 版本：v1.0  日期：2026-07-14
> 关联项目：3D Photography using Context-aware Layered Depth Inpainting（本项目变体）
> 关联文件：`main.py` / `bilateral_filtering.py` / `mesh.py` / `utils.py` / `argument.yml`

---

## 0. 摘要（TL;DR）

本方案针对当前"单图→3D 动态照片"链路中**深度边缘检测完全依赖视差跳变、缺乏刚性物体轮廓约束**导致物体被"断开"、画面割裂的问题，提出**"RGB 语义分割 + 深度边缘"联合引导**策略：

1. 用分割模型（推荐 SAM2 / FastSAM）对输入图做实例级分割，得到物体轮廓 patch；
2. 用 patch 内深度统计判定前后景关系，构建有序图层；
3. 在每个 patch 内用 RGB 边缘（Canny + 分割 mask 边界）**引导/修正**深度边缘，采用 **"RGB 优先 + 深度验证"的 Snap-to-Edge 融合**策略，而非简单相加；
4. 在**双边滤波之后、`tear_edges` 之前**注入一个独立的"语义边缘引导模块"，对原架构改动最小、可开关回退。

**结论：方案合理可行**。方向与学术界"语义引导深度精修"一致，已有开源项目（`dylanebert/3d-photo-effect` 等）验证 SAM+Depth 分层路线可行。核心风险在于分割过碎、软边缘物体、玻璃/镜面等深度-语义不一致场景，需要配套过滤与降级策略。本文给出完整算法设计、集成点、代码改动点、参数配置、风险对策与实施路线图。

---

## 1. 背景与问题分析

### 1.1 当前链路概述

本项目是 Shih et al. CVPR 2020《3D Photography using Context-aware Layered Depth Inpainting》的变体，深度后端替换为 Depth Anything V2。主流程（`main.py:51` `process_image()`）：

```
输入图 → 深度估计(DA-V2) → 双边滤波(稀疏加权中值) → 建网(create_mesh)
       → 撕裂遮挡边(tear_edges) → 边缘分组(group_edges) → 构造孔洞(context_and_holes)
       → 三网络补全(边缘/深度/颜色) → 外推(extrapolate) → 渲染视频
```

### 1.2 深度边缘检测的现状（问题根源）

边缘检测贯穿三处，**全部基于视差（1/depth）跳变 + 全局阈值 `depth_threshold`**：

| 环节 | 位置 | 检测方式 | 阈值 |
|---|---|---|---|
| 双边滤波不连续检测 | `bilateral_filtering.py:54-71` | 4 方向视差差 `abs(disp_diff) > depth_threshold` | 0.08 |
| 撕裂遮挡边 | `mesh.py:66` `tear_edges` | `abs(disp差) > depth_threshold` 则断边 | 0.08 |
| 边缘分组对角连接 | `mesh.py:450` `group_edges` | `exceed_thre(...)` 判定 | 0.08 |

**全局统一阈值 0.08 的固有缺陷：**

1. **无法适配多尺度物体**：棒球棒这类细长物体，沿长边方向的深度跳变可能局部低于 0.08，导致部分边缘漏检 → 物体被"断开"成几段。
2. **深度估计"渗漏"（depth bleeding）**：DA-V2/MiDaS 在物体边缘的深度值常向背景或前景蔓延，使真实物体边界处的视差跳变被"抹平"，低于阈值。
3. **碎片丢弃加剧断裂**：`max_depth_edges=60`（`mesh.py:1900`）只保留最大的 60 个边缘块，小碎片被丢弃，细长/远距物体的边缘可能整段丢失。
4. **group_edges 误切**：对角连接判定（`mesh.py:450`）基于视差差，若物体内部深度估计不均匀，同一物体可能被切成多个 `edge_cc`，各自独立补全 → 段间接缝 → 画面割裂。
5. **`redundant_number=12`** 过滤短边缘，小物体边缘可能被误删。

**根本矛盾**：深度边缘是"统计意义的跳变"，不是"语义意义的物体边界"。两者重合是理想情况，但深度估计误差使二者经常错位或缺失。用户描述的"棒球棒被断开"正是典型表现。

### 1.3 为什么需要 RGB 引导

RGB 图像的物体轮廓是**刚性、语义级、对深度估计误差不敏感**的先验。即使深度估计在物体边缘渗漏，RGB 仍能清晰给出物体边界。因此用 RGB 轮廓约束/修正深度边缘，可以：

- 补全深度漏检的物体边界（解决"断开"）；
- 抑制物体内部虚假的深度跳变（解决"割裂"）；
- 为 tear_edges 提供语义级撕裂依据，使分层更符合真实物体结构。

---

## 2. 相关工作与可行性依据

### 2.1 学术依据

- **Shih et al., CVPR 2020**（本项目基础）：已指出深度边缘对 inpainting 质量的决定性作用，但未引入语义先验。
- **语义引导深度精修**：Springer/Elsevier 多篇工作（语义分割 + 跨模态注意力精修深度边界、mask 引导双边滤波）证明 RGB 语义边界可有效锐化深度边缘。
- **Joint/Cross Bilateral Filtering**：用 RGB 作为引导图对深度做保边滤波，是成熟技术，可改造现有 `bilateral_filtering.py`。
- **Layered Depth Images (Shade et al., 1998)**：分层深度的"撕裂边"本质就是遮挡边界，语义分割天然提供遮挡边界先验。

### 2.2 开源项目依据

- **`dylanebert/3d-photo-effect`**（2024）：SAM + Depth Anything 的分层 3D 照片方案，验证了"分割→分层→视差"路线可行（简化版，无 inpainting）。
- **`DepthAnything/Depth-Anything-V2`**：本项目已接入，深度质量高，但边界仍需引导。
- **SAM2 / FastSAM / MobileSAM**：分割模型成熟，SAM2（2024）速度与精度均优于 SAM，FastSAM 可满足轻量需求。

### 2.3 可行性结论

| 维度 | 评估 | 说明 |
|---|---|---|
| 算法合理性 | ✅ 高 | 语义引导深度精修是已验证方向 |
| 技术成熟度 | ✅ 高 | SAM2、Canny、joint bilateral 均成熟 |
| 集成可行性 | ✅ 高 | 可在现有链路注入独立模块，改动可控 |
| 性能开销 | ⚠️ 中 | 增加一次分割推理（SAM2-vitb 约 0.3-0.5s/图），可接受 |
| 风险可控 | ✅ 中高 | 需配套过滤/降级策略（见 §6） |
| 回退能力 | ✅ 高 | 开关式集成，可一键回退原方案 |

---

## 3. 总体架构设计

### 3.1 模块定位

新增模块 **`SemanticEdgeGuide`（语义边缘引导模块）**，定位在流水线中：

```
深度估计(DA-V2)
    ↓
双边滤波(sparse_bilateral_filtering)   ← 现有，保留
    ↓
[NEW] 语义边缘引导模块(SemanticEdgeGuide)
    │   ├─ RGB 分割 → 物体 patch + mask 边界
    │   ├─ 前后景判定（patch 深度排序）
    │   ├─ RGB 边缘检测（Canny + mask 边界）
    │   └─ Snap-to-Edge 融合 → 修正后的深度边缘图
    ↓ 输出：精修后的 depth + 增强的 discontinuity_map
create_mesh → tear_edges（用精修边缘）→ group_edges → inpainting...
```

**关键设计原则：**

1. **不推翻重写**，在双边滤波后注入一个独立模块，输出修正后的深度与边缘图，供下游 `create_mesh/tear_edges` 使用。
2. **可开关**：`argument.yml` 加 `use_semantic_edge_guide: True/False`，关闭则完全走原逻辑。
3. **RGB 优先 + 深度验证**：融合策略以 RGB 物体边界为刚性约束，深度用于验证真伪与确定撕裂方向（前后景），而非简单"RGB边缘 ∪ 深度边缘"。

### 3.2 数据流

```
输入: image (H×W×3), depth (H×W), config
          │
          ▼
   ┌──────────────────────────┐
   │ 1. RGB 分割 (SAM2)        │ → masks[]: 每个物体的二值 mask
   └──────────────────────────┘
          │
          ▼
   ┌──────────────────────────┐
   │ 2. Patch 过滤与合并       │ → 有效 patches[]（面积/深度一致性过滤）
   │    - 面积阈值过滤          │
   │    - 深度一致性合并        │
   └──────────────────────────┘
          │
          ▼
   ┌──────────────────────────┐
   │ 3. 前后景判定             │ → patch 深度序 + 图层标签
   │    patch 深度中位数排序    │
   └──────────────────────────┘
          │
          ▼
   ┌──────────────────────────┐
   │ 4. RGB 边缘提取           │ → rgb_edge (Canny ∪ mask 边界)
   │    Canny + mask dilate-erode│
   └──────────────────────────┘
          │
          ▼
   ┌──────────────────────────┐
   │ 5. Snap-to-Edge 融合      │ → fused_edge (H×W, 0/1)
   │    对每个 RGB 边缘点:      │
   │    - 搜索邻域深度跳变       │
   │    - 对齐到最强深度梯度     │
   │    - 强制撕裂该边界         │
   │    对每个深度边缘点:        │
   │    - 若无 RGB 支撑且在物内 → 抑制
   └──────────────────────────┘
          │
          ▼
   ┌──────────────────────────┐
   │ 6. 深度边界精修           │ → refined_depth
   │    在 fused_edge 处强制    │
   │    snap 深度到 patch 均值  │
   └──────────────────────────┘
          │
          ▼
输出: refined_depth, fused_edge, patches_info
      → 传入 create_mesh / tear_edges
```

---

## 4. 详细算法设计

### 4.1 RGB 语义分割

**模型选择（按优先级）：**

| 模型 | 优点 | 缺点 | 适用 |
|---|---|---|---|
| **SAM2（vitb）** | 精度高、速度快、自动模式 | 需下载权重 | **推荐默认** |
| FastSAM | 轻量、极快 | 精度略低 | 实时/移动端 |
| MobileSAM | 最轻 | 精度最低 | 资源受限 |
| OneFormer/全景分割 | 带语义类别 | 重、需 COCO 预训练 | 需要类别时 |

**调用方式**：SAM2 自动 mask 生成（`automatic_mask_generator`），输出 `masks: List[{segmentation, area, bbox, ...}]`。

**配置参数（新增到 `argument.yml`）：**
```yaml
semantic_edge_guide:
  use_semantic_edge_guide: True      # 总开关
  seg_model: 'sam2'                  # 'sam2' | 'fastsam' | 'mobilesam'
  sam_ckpt: 'checkpoints/sam2_vitb.pt'
  sam_pred_iou_thresh: 0.8           # mask 质量过滤
  sam_stability_thresh: 0.95         # 稳定性过滤
  min_mask_area_ratio: 0.002         # 最小面积占比（过滤碎片）
  max_mask_area_ratio: 0.6           # 最大面积占比（过滤全图背景）
```

### 4.2 Patch 过滤与合并

SAM 自动模式会产生大量 mask（几十到上百），需过滤：

**过滤规则：**
1. **面积过滤**：`area / (H*W)` 不在 `[min_mask_area_ratio, max_mask_area_ratio]` 内的丢弃（去碎片、去过大背景）。
2. **深度一致性过滤**：计算 mask 内深度的变异系数 `cv = std/mean`，若 `cv > depth_inconsistency_thresh`（如 0.5），说明 mask 跨越多个深度层，可能是错误分割，**拆分或丢弃**。
3. **嵌套合并**：若 mask A 完全包含 mask B 且深度同层，合并为同一物体（处理 SAM 过分割）。
4. **边界过滤**：触及图像四边的 mask 视为背景层，单独标记不参与前后景排序的"物体"判定，但仍用于边缘保护。

**输出**：`patches: List[Patch]`，每个 Patch 含 `{mask, bbox, depth_median, depth_mean, area, layer_idx, is_background}`。

### 4.3 前后景判定

**目标**：为每个 patch 打上深度序标签，供 tear_edges 决定撕裂方向（near/far）。

**算法：**
1. 对所有非背景 patch，按 `depth_median`（深度中位数，比均值抗噪）升序排序（深度小=近=前景）。
2. `layer_idx = rank`（0 = 最近）。
3. **相对关系图**：对每对有空间重叠（投影相交）的 patch (A, B)，若 `depth_median_A < depth_median_B`，记 A 在 B 前。构建遮挡关系 DAG。
4. tear_edges 时：在两个 patch 的公共边界处，深度小的一侧为 near，深度大的一侧为 far，与现有 `mesh.py:71-77` 的 near/far 记录逻辑一致。

**注意**：前后景是**相对**的，不是绝对二分。多物体场景需保留完整序关系，而非简单"前/后"二值。

### 4.4 RGB 边缘提取

**两路融合得到 RGB 边缘图 `rgb_edge`：**

1. **Canny 边缘**：对原图灰度做 Canny（`threshold1=50, threshold2=150`，可配置），捕捉纹理/亮度边界。
2. **Mask 边界**：对每个 patch 的 mask 做 `dilate(erode(mask)) - erode(mask)`（形态学梯度），得到物体语义边界。
3. **融合**：`rgb_edge = Canny ∪ MaskBoundary`（逐像素或）。

**Mask 边界是主体**（语义级，可靠），Canny 作为补充（捕捉 mask 漏掉的细纹理边界，如棒球棒的木纹刻痕不必要，可按需关闭 Canny 仅用 mask 边界）。

**配置：**
```yaml
  use_canny: True
  canny_thresh1: 50
  canny_thresh2: 150
  mask_boundary_width: 2      # mask 边界宽度（像素）
```

### 4.5 Snap-to-Edge 融合策略（核心）

这是本方案的关键创新，**不是简单并集，而是"RGB 引导 + 深度验证"的对齐融合**。

定义三类边缘点：
- **A 类（RGB 有，深度有且对齐）**：理想，直接保留。
- **B 类（RGB 有，深度无或不对齐）**：深度渗漏/漏检，**强制撕裂 + 深度 snap**。这是解决"物体断开"的核心。
- **C 类（深度有，RGB 无）**：物体内部虚假跳变（噪声/纹理），**抑制**。这是解决"画面割裂"的核心。

**算法：**

```python
def snap_to_edge_fusion(rgb_edge, depth, disp, patches, config):
    H, W = depth.shape
    fused_edge = np.zeros_like(rgb_edge, dtype=np.uint8)
    depth_edge_raw = detect_depth_edge(disp, config['depth_threshold'])  # 现有逻辑

    # --- B 类处理：RGB 边缘点，搜索邻域深度跳变并对齐 ---
    for (y, x) in np.argwhere(rgb_edge > 0):
        # 在 R×R 邻域内找最强深度梯度点
        R = config['snap_search_radius']  # 如 5
        neighborhood = disp[max(0,y-R):y+R+1, max(0,x-R):x+R+1]
        grad = compute_gradient_magnitude(neighborhood)
        local_max = find_local_max(grad)
        if local_max_grad > config['snap_min_grad']:
            # 对齐到该点，标记为强制撕裂边
            fused_edge[snap_y, snap_x] = 1
            # 记录该边的 near/far（用两侧 patch 的 layer_idx）
        else:
            # 邻域内无显著深度跳变 → 纯 RGB 边界，仍强制撕裂
            # （语义边界即使深度平缓也要撕裂，防物体内部粘连）
            fused_edge[y, x] = 1
            forced_tear_set.add((y, x))

    # --- C 类处理：深度边缘点，若无 RGB 支撑且在物体内部 → 抑制 ---
    for (y, x) in np.argwhere(depth_edge_raw > 0):
        if rgb_edge_supports(y, x, radius=config['rgb_support_radius']):
            fused_edge[y, x] = 1   # A 类，保留
        else:
            # 检查是否在某个 patch 内部（非边界）
            if is_inside_patch_interior(y, x, patches):
                # 物体内部虚假跳变，抑制
                continue
            else:
                # patch 之间的真实深度跳变但 RGB 未检出（如阴影缝隙），保留
                fused_edge[y, x] = 1

    return fused_edge, forced_tear_set
```

**关键参数：**
```yaml
  snap_search_radius: 5        # Snap-to-Edge 邻域搜索半径
  snap_min_grad: 0.02          # 认为有深度跳变的最小梯度
  rgb_support_radius: 3        # 深度边缘点需要 RGB 支撑的搜索半径
  suppress_intra_object: True  # 抑制物体内部虚假深度跳变
```

**与现有代码的衔接**：`fused_edge` 直接作为下游 `tear_edges` 的撕裂依据，**替代**原 `abs(disp差) > depth_threshold` 的判定。可改造 `mesh.py:66` 的 `tear_edges` 增加一个 `edge_map` 参数：若传入则用 edge_map 撕裂，否则用原阈值逻辑（向后兼容）。

### 4.6 深度边界 Snap 精修

融合得到 `fused_edge` 后，在边缘处对深度做 snap，消除 depth bleeding：

```python
def snap_depth_to_edge(depth, fused_edge, patches, config):
    refined_depth = depth.copy()
    for edge_point in fused_edge 的点:
        # 确定该边两侧属于哪个 patch
        near_patch, far_patch = identify_patches_on_both_sides(edge_point, patches)
        if near_patch and far_patch:
            # 边缘 near 侧像素深度 snap 到 near_patch 深度
            # 边缘 far 侧像素深度 snap 到 far_patch 深度
            # 用各自 patch 的局部深度均值，避免渗漏
            snap_region = get_snap_region(edge_point, width=config['snap_depth_width'])
            refined_depth[near_side] = near_patch.local_depth(near_side)
            refined_depth[far_side] = far_patch.local_depth(far_side)
    return refined_depth
```

**作用**：让深度边界严格贴合 RGB 物体边界，彻底消除"半红半绿"的渗漏带，使 tear_edges 撕裂位置精确。

**参数：**
```yaml
  snap_depth_width: 3    # 深度 snap 的单侧宽度（像素）
```

---

## 5. 集成方案与代码改动点

### 5.1 新增文件

| 文件 | 作用 |
|---|---|
| `semantic_edge_guide.py` | 新模块主逻辑：分割、过滤、前后景、融合、snap 精修的编排 |
| `segmentation_utils.py` | 分割模型封装（SAM2/FastSAM 加载与推理，类似 `depth_anything_v2_utils.py` 的组织方式） |
| `edge_fusion.py` | Snap-to-Edge 融合、深度 snap 精修算法实现 |

### 5.2 修改文件

#### (1) `argument.yml` — 新增配置段

在文件末尾追加 `semantic_edge_guide` 配置段（见 §4 各参数），并加总开关 `use_semantic_edge_guide`。

#### (2) `main.py:51` `process_image()` — 注入调用

在双边滤波之后（`main.py:151` 之后）、`write_ply`（`main.py:166`）之前插入：

```python
# main.py:151 之后
if config.get('semantic_edge_guide', {}).get('use_semantic_edge_guide', False):
    from semantic_edge_guide import SemanticEdgeGuide
    guide = SemanticEdgeGuide(config)
    depth, fused_edge, patches_info = guide.run(image, depth)
    # fused_edge / patches_info 通过 config 或额外参数传给 write_ply
    config['_fused_edge'] = fused_edge
    config['_patches_info'] = patches_info
    # 保存可视化
    cv2.imwrite(os.path.join(bilateral_dir, f'{name}_fused_edge.png'),
                (fused_edge * 255).astype(np.uint8))
```

#### (3) `mesh.py:66` `tear_edges()` — 支持外部边缘图

修改签名增加可选参数 `edge_map=None`：

```python
def tear_edges(mesh, config, edge_map=None):
    mesh_nodes = {n: d for n, d in mesh.nodes(data=True)}
    remove_edge_list = []
    for edge in mesh.edges:
        n1, n2 = edge
        if edge_map is not None:
            # 用外部融合边缘图判定撕裂
            y, x = ...  # 从节点坐标取
            if edge_map[y, x] > 0 or edge_map[y2, x2] > 0:
                # 撕裂 + near/far 记录（用 patches_info 的 layer_idx）
                ...
        else:
            # 原逻辑：abs(disp差) > depth_threshold
            if abs(mesh_nodes[edge[0]]['disp'] - mesh_nodes[edge[1]]['disp']) > config['depth_threshold']:
                ...
```

#### (4) `mesh.py:1825` `write_ply()` — 透传 edge_map

`write_ply` 内部调用 `tear_edges`（约 `mesh.py:1840` 附近）时，从 `config` 取出 `_fused_edge` 传入。

#### (5) `mesh.py:384` `group_edges()` — 可选：用 patches 修正分组

可选增强：在 group_edges 的对角连接判定中，若两个候选节点属于同一 patch（同一物体），强制连接，避免物体被误切。需要 patches_info。

### 5.3 改动量评估

- 新增 3 个文件，约 600-800 行；
- 修改 `main.py`（~10 行）、`mesh.py`（tear_edges ~30 行 + write_ply 透传 ~5 行）、`argument.yml`（~20 行）；
- **不修改** `bilateral_filtering.py`、`networks.py`、`mesh_tools.py`、`depth_anything_v2_utils.py`，保持现有补全网络与深度后端不变。

---

## 6. 风险评估与对策

| 风险 | 等级 | 表现 | 对策 |
|---|---|---|---|
| **分割过碎**（SAM 过分割） | 高 | 一个物体被切成多块，反而引入新割裂 | §4.2 嵌套合并 + 深度一致性合并；`min_mask_area_ratio` 过滤 |
| **软边缘物体**（毛发/毛绒） | 中 | SAM 边缘锯齿，snap 后深度边界不平滑 | 对 mask 边界做轻量平滑（guided filter）；软边缘物体降级为只用深度边缘 |
| **玻璃/镜面/透明** | 中 | RGB 边界与深度边界天然不一致，snap 反而错误 | 检测高反射区域（亮度+饱和度），该区域跳过 snap，用原深度边缘 |
| **前后景误判** | 中 | 深度中位数被渗漏污染，排序错误 | 用 mask 内深度的**众数/中位滤波**而非均值；对遮挡关系做一致性校验（A 在 B 前 则 A 的边缘应遮挡 B） |
| **Canny 噪声过多** | 低 | 物体内部纹理被误判为边缘 | Canny 仅作补充，默认可关闭（`use_canny: False`）；mask 边界为主 |
| **性能开销** | 中 | SAM2 推理 0.3-0.5s/图 | 用 FastSAM/MobileSAM 降级；可缓存分割结果 |
| **与现有 inpainting 网络不匹配** | 低 | 补全网络训练时未见过精修边缘 | 补全网络是通用的边缘→深度→颜色，对边缘来源不敏感；实测验证 |
| **小物体丢失** | 中 | `min_mask_area_ratio` 过滤掉远距小物体 | 面积阈值按"深度归一化面积"（面积×深度²）而非绝对占比 |

### 6.1 降级与回退策略

1. **总开关**：`use_semantic_edge_guide: False` 完全回退原方案。
2. **分项开关**：可独立开关 Canny、depth snap、intra-object suppress，便于定位问题。
3. **质量门控**：若分割 mask 总覆盖率 < 阈值（如 10%），自动降级为仅用深度边缘（分割失效兜底）。
4. **可视化调试**：始终输出 `fused_edge.png`、`patches_overlay.png`、`depth_before_after.png` 便于对比。

---

## 7. 配置参数总览（新增到 argument.yml）

```yaml
# ===== 语义边缘引导模块（新增）=====
semantic_edge_guide:
  use_semantic_edge_guide: True       # 总开关
  seg_model: 'sam2'                   # 'sam2' | 'fastsam' | 'mobilesam'
  sam_ckpt: 'checkpoints/sam2_vitb.pt'
  sam_pred_iou_thresh: 0.8
  sam_stability_thresh: 0.95
  min_mask_area_ratio: 0.002          # 最小面积占比
  max_mask_area_ratio: 0.6            # 最大面积占比
  depth_inconsistency_thresh: 0.5     # mask 内深度变异系数上限
  use_canny: True
  canny_thresh1: 50
  canny_thresh2: 150
  mask_boundary_width: 2
  snap_search_radius: 5               # Snap-to-Edge 搜索半径
  snap_min_grad: 0.02                 # 最小深度梯度
  rgb_support_radius: 3               # RGB 支撑搜索半径
  suppress_intra_object: True         # 抑制物内虚假深度跳变
  snap_depth_width: 3                 # 深度 snap 单侧宽度
  soft_edge_fallback: True            # 软边缘物体降级
```

---

## 8. 实施路线图

### 阶段一：分割接入与可视化（1-2 天）
- [ ] 实现 `segmentation_utils.py`，接入 SAM2，输出 masks
- [ ] 实现 patch 过滤（§4.2）
- [ ] 输出可视化：mask 叠加图、patch 边界图
- [ ] 在 `image/` 现有测试图（building1/moon/sea/rabbits）上验证分割质量

### 阶段二：边缘融合核心（2-3 天）
- [ ] 实现 RGB 边缘提取（Canny + mask 边界）
- [ ] 实现 Snap-to-Edge 融合（§4.5）
- [ ] 实现深度 snap 精修（§4.6）
- [ ] 实现前后景判定（§4.3）
- [ ] 输出 `fused_edge.png`、`depth_before_after.png` 对比

### 阶段三：流水线集成（1-2 天）
- [ ] `main.py` 注入调用（§5.2）
- [ ] 改造 `tear_edges` 支持 edge_map（§5.2）
- [ ] `write_ply` 透传
- [ ] 总开关与回退验证

### 阶段四：调参与验证（2-3 天）
- [ ] 在棒球棒类细长物体图上验证"断开"问题是否解决
- [ ] 调参 `snap_search_radius`、`depth_threshold` 联动
- [ ] 对比开关前后渲染视频，评估画面割裂改善
- [ ] 软边缘/玻璃场景降级测试

### 阶段五：优化与文档（1 天）
- [ ] 性能优化（FastSAM 降级路径）
- [ ] 更新 README
- [ ] 补充单元测试

---

## 9. 验证方案

### 9.1 定性验证
- **关键测试图**：棒球棒/细长物体（验证"断开"修复）、多物体场景（验证前后景）、毛绒/软边缘（验证降级）、玻璃/反光（验证降级）。
- **对比方式**：同一图，开关 `use_semantic_edge_guide` 各渲染一次，并排对比视频。
- **关注点**：物体完整性、镜头移动时是否割裂、边缘是否锯齿、补全是否自然。

### 9.2 定量指标（可选）
- 边缘对齐度：`fused_edge` 与 RGB 物体边界的 IoU
- 深度边界锐度：边缘处深度梯度均值
- 补全一致性：inpainting 区域与 context 的颜色/深度方差
- 渲染时帧间一致性（防 flickering）

### 9.3 回归测试
- 对现有正常工作的图（building1/sea），确保开启模块后不退化。
- 关闭模块后行为与当前完全一致（向后兼容）。

---

## 10. 与原方案的差异说明

| 维度 | 原方案 | 本方案 |
|---|---|---|
| 边缘来源 | 纯视差跳变 | RGB 语义分割 + 视差跳变 |
| 阈值 | 全局 `depth_threshold=0.08` | RGB 边界刚性 + 深度梯度局部自适应 |
| 物体完整性 | 依赖深度估计质量，易断 | 语义边界强制保护，不断 |
| 物内割裂 | 无抑制，虚假跳变直接撕裂 | `suppress_intra_object` 抑制 |
| 撕裂依据 | `abs(disp差) > threshold` | `fused_edge`（RGB 优先 + 深度验证） |
| 前后景 | 隐式（near/far 记录） | 显式 patch 深度序 + 遮挡 DAG |
| 计算开销 | 低 | 增加一次分割推理 |
| 可控性 | 调阈值，全局影响 | 多分项开关，局部可控 |

---

## 11. 结论

方案**合理可行**，建议实施。核心价值在于用 RGB 语义边界为深度边缘提供**刚性物体轮廓约束**，从根源解决"物体断开/画面割裂"。关键技术点已明确：Snap-to-Edge 融合（RGB 优先 + 深度验证）、深度边界 snap 精修、显式前后景图层。集成方式为独立模块注入，改动可控、可回退。主要风险（过分割、软边缘、透明物体）均有对应降级策略。建议按 §8 路线图分阶段实施，优先在棒球棒类场景验证核心效果。

---

## 附录 A：关键代码位置速查

| 功能 | 文件:行号 |
|---|---|
| 深度边缘检测（视差跳变） | `bilateral_filtering.py:54-71` |
| tear_edges 撕裂遮挡边 | `mesh.py:66-103` |
| group_edges 边缘分组 | `mesh.py:384-537` |
| max_depth_edges 碎片限制 | `mesh.py:1900-1928` |
| 双边滤波主入口 | `bilateral_filtering.py:4` |
| write_ply 补全编排 | `mesh.py:1825-2010` |
| DL_inpaint_edge 三网络 | `mesh.py:1392-1820` |
| process_image 主流程 | `main.py:51-208` |
| 深度估计调用 | `main.py:84-131` |
| depth_threshold 配置 | `argument.yml:30` |
| ext_edge_threshold 配置 | `argument.yml:31` |
| disp_rescale 配置 | `argument.yml:60` |

## 附录 B：参考资料

> 说明：以下分类整理相关方向的工作。**标注 ⚠️ 的条目为建议核实项**——我对方法方向有把握，但具体作者/年份/出处建议通过 Google Scholar / arXiv / CVF Open Access 二次确认后再引用，避免张冠李戴。

### B.1 本项目直接相关的基础工作

- **Shih, Su, Kopf, Huang.** *3D Photography using Context-aware Layered Depth Inpainting.* CVPR 2020.
  - 项目代码：<https://github.com/vt-vl-lab/3d-photo-inpainting>
- **Shade, Lischinski, Salesin, DeRose, Snyder.** *Layered Depth Images.* SIGGRAPH 1998.
  - LDI（分层深度图）的奠基性论文，本项目的"撕裂边/多层深度"理论基础。
- **Depth Anything V2.** 2024. <https://github.com/DepthAnything/Depth-Anything-V2>
- **SAM / SAM2 (Segment Anything).** Meta AI, 2023/2024. <https://github.com/facebookresearch/sam2>
- **dylanebert/3d-photo-effect.** SAM + Depth Anything 的简化分层 3D 照片实现. <https://github.com/dylaneert/3d-photo-effect>

### B.2 经典边缘保持滤波 / RGB 引导深度精修（本方案 §4.5/§4.6 的理论依据）

这一类是本方案"Snap-to-Edge + 深度 snap 精修"最直接的理论支撑，均为高引经典，引用时核对年份即可：

- **Petschnigg, Szeliski, Agrawala, Cohen, Hoppe, Toyama.** *Digital Photography with Flash and No-Flash Image Pairs.* SIGGRAPH 2004.
  - 首次提出 Joint Bilateral Filter（联合双边滤波）的概念，用一张引导图的范围核去滤波另一张图。
- **Kopf, Cohen, Lischinski, Uyttendaele.** *Joint Bilateral Upsampling.* ACM TOG 2007.
  - 用高分辨率 RGB 引导低分辨率深度/albedo 上采样，是 RGB 引导深度精修的标志性工作。
- **He, Sun, Tang.** *Guided Image Filtering.* IEEE TPAMI 2010.
  - O(N) 复杂度的边缘保持滤波，本方案 §4.4 mask 边界平滑推荐用它。代码：<http://kaiminghe.com/eccv10/index.html>
- **Eisemann, Durand.** *Flash Photography Enhancement via Intrinsic Relighting.* SIGGRAPH 2004.
  - 与 Petschnigg 同期独立提出双边滤波的引导变体。

### B.3 语义/分割引导深度估计与精修（本方案 §4.1-4.3 的理论依据）

这一类对应方案文档原表述"语义引导深度精修相关工作（Springer/Elsevier/CVPR Workshop）"。**以下条目方向可靠，但具体出处建议核实**：

- ⚠️ **Jiao, Cao, Song, Lau.** *Look Deeper into Depth: Monocular Depth Estimation with Semantic Booster and Attention-Driven Loss.* ECCV 2018.
  - 用语义分割作为辅助任务提升单目深度估计，并在边界处施加注意力驱动的损失。本方案"语义边界引导深度边界"的直接思想来源之一。
- ⚠️ **Wang, Liu, Liu, Ramalingam.** *Edge-aware Learning for Single-image Depth Perception.* （或同期边界感知深度学习工作）
  - 在深度损失中显式加入边界对齐项，与本方案 §4.5 的 Snap-to-Edge 思路一致。
- ⚠️ **Zhu, Mousavi, Kautz.** *Semantic Segmentation with Boundary-aware Refinement.* / 或 **SegFix (Yuan et al., ECCV 2020)**
  - 分割结果的边界精修思路，可反哺到深度边界精修。
- ⚠️ **CAD / Cross-modal Attention for Depth 类工作**（多篇文章）
  - 用语义 logits 作为注意力门控，只在语义一致区域内传播深度特征，避免跨边界平滑。与本方案"抑制物内虚假深度跳变"对应。

### B.4 深度补全（Sparse-to-Dense / 深度补全网络）

与本项目三个补全网络（edge/depth/color）的训练范式相关：

- ⚠️ **Cheng et al.** *CSPN++: Learning Context and Consistent Adaptive Spatial Propagation Network for Depth Completion.* CVPR 2020.
  - 空间传播类深度补全，可参考其边缘保持传播策略。
- ⚠️ **Lin et al.** *CompletionFormer: Depth Completion with Convolutions and Vision Transformers.* CVPR 2023.
- ⚠️ **NLSPN (Park et al., ECCV 2020)** / **GuideNet** / **PENet (Hu et al., CVPR 2021)**
  - 深度补全方向的代表性工作，用于对比与思路借鉴。

### B.5 立体匹配 / 深度图后处理中的边界对齐

经典立体匹配中的边界处理思路对本方案有直接借鉴价值：

- ⚠️ **Domain Transform for Edge-Aware Image and Video Processing.** Gastal & Oliveira, SIGGRAPH 2011.
  - 在 RGB 引导下做边缘保持滤波，本方案 §4.5 的 snap 搜索可参考其距离变换思想。
- ⚠️ **Fast Guided Filter / Real-time Edge-Aware Filtering** 相关工作
  - 用于本方案性能优化（FastSAM 路径配套）。

### B.6 多任务学习中的深度-语义联合建模

- ⚠️ **Zhang, Funkhouser.** *Deep Depth Completion of a Single RGB-D Image.* ICRA 2018（或相关深度补全工作）
- ⚠️ 多任务框架中以语义约束正则化深度的系列工作（基于 HRNet / DeepLab / Swin 主干）

---

### 检索建议（核实上述 ⚠️ 条目的途径）

1. **Google Scholar**：<https://scholar.google.com>，按"标题 + 作者"精确搜索。
2. **arXiv**：<https://arxiv.org/search>，cs.CV 分类，按关键词搜。
3. **CVF Open Access**：<https://openaccess.thecvf.com>，CVPR/ICCV/ECCV 官方免费全文。
4. **Papers with Code**：<https://paperswithcode.com>，按任务（Depth Completion / Monocular Depth Estimation）检索并对比 SOTA。
5. **Semantic Scholar**：<https://www.semanticscholar.org>，查看引用图谱，核实作者与年份。

### 与本方案各章节的对应关系

| 方案章节 | 对应参考类别 |
|---|---|
| §1.2 当前链路 / tear_edges | B.1（Shih 2020, Shade 1998） |
| §4.1 RGB 分割 | B.1（SAM/SAM2） |
| §4.2 Patch 过滤合并 | B.3（语义引导深度） |
| §4.3 前后景判定 | B.1（LDI 层次结构） |
| §4.4 RGB 边缘提取 / mask 边界平滑 | B.2（Guided Filter, Joint Bilateral） |
| §4.5 Snap-to-Edge 融合 | B.2 + B.3（边界对齐 + 语义引导） |
| §4.6 深度边界 snap 精修 | B.2（Joint Bilateral Upsampling） |
| §5 补全网络集成 | B.4（深度补全网络） |

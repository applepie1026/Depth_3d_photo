# 3D-Photo-Inpainting 项目分析报告

> 论文：**3D Photography using Context-aware Layered Depth Inpainting** (CVPR 2020)
> 作者：Meng-Li Shih, Shih-Yang Su, Johannes Kopf, Jia-Bin Huang
> 仓库：单张 2D RGB 图像 → 3D 立体照片（含运动视差的视频）
>
> **本报告基于项目源码全面分析，反映当前最新状态（含 Depth Anything V2 接入、PLY 压缩减面与精确补面、UV 纹理 PLY 导出、纯前端 file:// PLY 查看器 visual_ply 等全部特性）。**

---

## 一、项目概述

本项目实现了一种将**单张普通 RGB 图像**转换为**3D 照片**的方法。核心思想是：

1. 用单目深度估计网络（MiDaS / BoostMonocularDepth / **Depth Anything V2**）从单张 RGB 图估计深度图；
2. 将 RGB-D 建成一个带**显式像素连通性**的 **Layered Depth Image（LDI）分层深度图网格**；
3. 对原图中被前景遮挡的区域，用**基于学习的 Context-aware 补全模型**（深度边缘 + 深度 + 颜色三网络）逐层补全（幻觉出被遮挡部分的颜色与深度）；
4. 用 OpenGL（vispy）将补全后的 3D 网格按预设相机轨迹（推拉/摆动/环绕/电影变焦）**渲染成视频**。

最终输出：`output/<图片名>/` 下含深度图（`.npy/.png`）、双边滤波中间结果、补全后的 3D 网格（`.ply`，另导出带 UV 纹理的 `<name>_uv.ply`）、4 段运动视差视频（`.mp4`）。

### 目录结构

```
3d-photo-inpainting-master/
├── main.py                      # 主入口：编排整条流水线
├── argument.yml                 # 全流程配置（模型路径/渲染参数/补全参数）
├── bilateral_filtering.py       # 深度图双边/中值滤波预处理
├── boostmonodepth_utils.py      # 调用 BoostMonocularDepth 估计更锐利深度
├── depth_anything_v2_utils.py   # [NEW] Depth Anything V2 深度估计封装
├── utils.py                     # 通用工具：采样、深度读取、相机轨迹规划、边缘清理
├── mesh.py                      # 核心：LDI 构建、边缘分组、补全编排、PLY 读写、视频渲染
├── mesh_tools.py                # mesh.py 的支撑函数：边缘补全/深度补全/外推/拓扑维护
├── export_uv_textured_ply.py    # [v1_0] UV 纹理 PLY 导出器：撕裂边平滑 + 25B 自包含 UV 纹理 PLY
├── networks.py                  # 补全网络结构（深度/边缘/颜色），基于 PartialConv
├── MiDaS/                       # MiDaS 单目深度估计网络
│   ├── run.py                   #   深度估计入口
│   ├── monodepth_net.py         #   ResNet50 + RefineNet 深度网络
│   └── MiDaS_utils.py           #   深度读写/缩放工具
├── depth_anything_v2/           # [NEW] Depth Anything V2 官方模型代码
│   ├── dpt.py                   #   DepthAnythingV2 主模型 + DPTHead
│   ├── dinov2.py                #   DINOv2 encoder
│   ├── dinov2_layers/           #   DINOv2 底层模块
│   └── util/                    #   DPT 工具（blocks, transform）
├── BoostingMonocularDepth/      # 外部仓库（git submodule）：分块深度估计
├── visual_ply/                  # [NEW] 纯前端 PLY 查看器（file:// 双击即用，详见第七章）
├── image/                       # 输入图像目录（放 *.jpg）
├── output/                      # [NEW] 输出根目录（每张图一个子目录）
│   └── <图名>/
│       ├── depth/               #   深度图 (.npy + 可视化 .png)
│       ├── bilateral/           #   双边滤波中间结果
│       ├── mesh/                #   3D 网格：<name>.ply（16B 顶点色）+ <name>_uv.ply（UV 纹理，25B 顶点块）
│       └── video/               #   渲染视频 (.mp4)
├── checkpoints/                 # 预训练权重（需通过 download.sh 下载）
│   ├── edge-model.pth
│   ├── depth-model.pth
│   ├── color-model.pth
│   └── depth_anything_v2_vitb.pth  # [NEW] DA-V2 权重
└── requirements.txt             # 依赖
```

---

## 二、整体流水线（Pipeline）

`main.py` 是唯一入口，运行命令为 `python main.py --config argument.yml`。主要流程：

```
选择图片(交互式) → 加载3个补全网络(一次) → 逐张处理:
  读图 → 深度估计(MiDaS/BoostMono/DA-V2) → 尺寸归一化 → 双边滤波预处理
       → write_ply(构建LDI网格 + 边界外推 + 逐层补全)
            ├─ 尾部处理链: 减面(stride块合并) → 精确补面 → [UV 导出]
            ├─ <name>.ply     16B 顶点色（read_ply / vispy 视频渲染依赖）
            └─ <name>_uv.ply  25B UV 纹理 PLY（平滑→UV/tex_mask→烘焙纹理→内嵌 PNG）
       → read_ply → output_3d_photo(渲染4段视频)
```

### 新增特性（相对于原始论文实现）

| 特性 | 说明 |
|---|---|
| **Depth Anything V2 支持** | 第3种深度估计后端，ViT-B/L/S/G 四种规格可选 |
| **交互式图片选择** | 多图时可按编号选择或全部处理 |
| **独立输出目录** | `output/<图名>/` 结构，每张图隔离 |
| **fast_mode** | 跳过边界外推 + 单次补全，速度提升 5×（~10s vs ~50s） |
| **Binary PLY** | binary_little_endian 格式，读写速度大幅提升 |
| **减面 + 精确补面** | `face_mode: quad`（2 三角/格）+ 平坦区块降采样（`ply_subsample`）+ `fill_open_cells_precise` 补细格空洞；mesh 从 32MB 级降至 MB 级 |
| **双 PLY 输出** | 同一份最终数组写 legacy 16B 与 UV 两份 PLY，几何/面逐位一致 |
| **UV 纹理 PLY** | 新增 `export_uv_textured_ply.py`：撕裂边平滑（可选）+ UV/tex_mask + 烘焙前景纹理 + 25B 单文件自包含 PLY |
| **深度边缘限制** | `max_depth_edges` 截断碎片边缘，加速处理 |
| **PLY 前端查看器** | 纯前端 `visual_ply/`：file:// 双击即用、本地 three.js r147；支持 16B 顶点色 / UV 纹理 / 多 submesh 三代 PLY，安全·自由视角 + 语义着色 |
| **动态范围压缩** | `disp_gamma` / `disp_rescale` 参数控制视差幅度 |

下面分模块详述。

---

## 三、模块一：图像处理链路（输入 → 深度 → 预处理）

### 3.1 图片选择与输出组织 — `main.py:211-265`

`select_images()` 扫描 `image/*.{img_format}`：
- **只有 1 张**：自动处理
- **多张**：列出编号，支持"全部处理(0)"或"选一张(N)"
- 可在 `argument.yml` 的 `specific` 字段指定图片名跳过交互

`process_image()` 为每张图创建独立的 `output/<图名>/` 目录，内含 `depth/`、`bilateral/`、`mesh/`、`video/` 四个子目录。

### 3.2 采样与内参构造 — `utils.get_MiDaS_samples()` (utils.py:837)

- 扫描 `image/*.{img_format}` 得到图像列表；
- 为每张图构造**默认相机内参** `int_mtx`：焦距取 `max(H,W)`，主点在图像中心，并归一化到 `[0,1]`；
- 预生成**所有目标相机位姿** `tgts_poses`：对 `argument.yml` 中的每种轨迹类型（`traj_types`），调用 `path_planning()` 生成 `num_frames` 帧的平移序列 `(sx, sy, sz)`，写入 4×4 齐次位姿矩阵。位姿类型有：
  - `straight-line` / `double-straight-line`：二次样条插值的直线推拉；
  - `circle`：基于 `cos/sin` 的圆周/摆动轨迹。
- 返回的 `sample` 字典包含：`ref_img_fi`(原图路径)、`depth_fi`(深度路径)、`int_mtx`(内参)、`tgts_poses`(各轨迹位姿集)、`video_postfix`(视频后缀名)。

### 3.3 深度估计（三种可选，优先级：BoostMono > DA-V2 > MiDaS）

**① BoostMonocularDepth（`use_boostmonodepth: True`）** — `boostmonodepth_utils.run_boostmonodepth()` (boostmonodepth_utils.py:14)
- 把图像拷进外部 `BoostingMonocularDepth/inputs/`，`os.system` 调用其 `run.py --Final --depthNet 0`；
- 读取输出深度 PNG，按 `640/max(H,W)` 缩放，做 `cv2.blur(3,3)` 轻微模糊；
- 归一化后存为 `depth/{name}.npy`（`depth/32768.-1.`）与可视化 PNG。
- **特点**：分块推理，深度边界更锐利，质量更高，但依赖外部仓库与更大算力。
- **注意**：`os.system('cd ... && python run.py ...')` 和 `shutil.copy` 需要对应环境支持。

**② Depth Anything V2（`use_depth_anything: True`，默认开启）** — `depth_anything_v2_utils.run_depth_anything()` (depth_anything_v2_utils.py:27)
- 加载 `DepthAnythingV2` 模型 + DPT head，支持四种规格：vits(24M)、vitb(98M)、vitl(335M)、vitg(1.3B)；
- DA-V2 DPT 输出头使用 ReLU 激活 → 输出本身就是 disparity 语义（近大远小），与 MiDaS 输出一致，无需取倒数转换；
- **动态范围压缩**（两步）：第 1 步用 98 分位数裁剪离群值，第 2 步做 `disp^gamma` 幂压缩（`disp_gamma=0.5` 默认），防止极端高值主导 min-max 归一化导致视差过激；
- 按 `target_w=640` 长边缩放后存 `.npy` + 可视化 PNG；
- `read_MiDaS_depth` 无差别读取 → `1/disp` 反转回 depth，方向正确；
- **特点**：深度质量显著优于 MiDaS，边界清晰，支持 4 种规格灵活平衡速度/质量。

**DA-V2 四种规格配置** (depth_anything_v2_utils.py:19-24)：

| 规格 | encoder | features | out_channels | 权重约大小 |
|---|---|---|---|---|
| vits | vits | 64 | [48, 96, 192, 384] | ~24MB |
| vitb | vitb | 128 | [96, 192, 384, 768] | ~98MB |
| vitl | vitl | 256 | [256, 512, 1024, 1024] | ~335MB |
| vitg | vitg | 384 | [1536, 1536, 1536, 1536] | ~1.3GB |

**③ MiDaS（备选，`require_midas: True`）** — `MiDaS.run.run_depth()` (MiDaS/run.py:14)
- 加载 `MonoDepthNet`，CPU 推理；
- 输入归一化、缩放到长边 640，前向得到视差，resize 回原比例；
- 存 `.npy` + 16bit PNG（`write_depth(bits=2)`）。

**MonoDepthNet 网络结构** (MiDaS/monodepth_net.py:10)：ResNet50 作 encoder（取 layer1~4），scratch 部分用 4 个 `FeatureFusionBlock`（含 `ResidualConvUnit` + 双线性 2× 上采样）逐级解码融合，最后两层卷积 + 2× 上采样输出单通道深度。属于 RefineNet 风格的 U-Net。

### 3.4 尺寸归一化 (main.py:104-120)
- 读取深度图尺寸，按 `longer_side_len=384` 等比缩放，得到统一的 `output_h/output_w`（工作/网格分辨率）；
- 灰度图检测（三通道差为 0 则标记 `gray_image`）；
- 用 `cv2.INTER_AREA` 重采样原图，避免下采样锯齿。

### 3.5 深度读取与视差转换 — `utils.read_MiDaS_depth()` (utils.py:941)
- 视差 `disp` 归一化到 `[0, disp_rescale]`（默认 0.8，先 blur 平滑再缩放）；
- **深度 = 1 / max(disp, 0.05)**，限制最小视差避免数值爆炸；
- 记录图像中心深度 `mean_loc_depth`，后续渲染时用作 dolly-zoom 的焦平面参考。

### 3.6 双边/中值滤波预处理 — `bilateral_filtering.sparse_bilateral_filtering()` (bilateral_filtering.py:4)
对深度图做 `sparse_iter=3` 次迭代滤波，**目的：在保留深度不连续边缘的同时平滑区域内部噪声**。
- 每轮先用 `vis_depth_discontinuity()` 检测 4 方向（上/下/左/右）的视差跳变（> `depth_threshold=0.05`），生成 `discontinuity_map`；
- 在跳变处保留原值，仅在连续区域用**加权中值滤波**（窗口 `filter_size=[7,5,3,5,5]` 逐轮缩小，空间高斯 `sigma_s=4.0`、值域高斯 `sigma_r=0.5`）平滑；
- 通过 `rolling_window` 滑窗加速邻域提取。
- 中间结果保存至 `output/<图名>/bilateral/` 目录。

> 该步是纯 numpy 实现，是整条流水线里较慢的 CPU 环节之一。

---

## 四、模块二：网格构建与学习式补全（write_ply 核心）

`mesh.write_ply()` (mesh.py:1825) 是全项目最复杂、最核心的函数，完成 **LDI 构建 → 边缘拓扑分析 → 逐层补全 → 写出 PLY**。它接收三个补全网络：`rgb_model` / `depth_edge_model` / `depth_feat_model`。

### 4.1 LDI 分层深度网格构建

**(1) `create_mesh()` (mesh.py:29)** — 把 RGB-D 转成 networkx 图 `LDI`：
- 图像四周扩展 `extrapolation_thickness=15` 像素的边框（用于后续外推补全画外区域）；
- 每个像素 → 一个节点 `(x, y, -depth)`，附带 `color / disp / synthesis=False`；
- 相邻像素（右、下）连边，形成规则四连通网格；
- `calculate_fov()` 由内参算水平/垂直视场角 `hFov/vFov`。

**(2) `tear_edges()` (mesh.py:66)** — **撕裂边**：视差差 > `depth_threshold` 的相邻像素断开连接，模拟"前景遮挡"产生的不连续。同时检测"悬空边"（dangling，前后都被断开的像素）二次清理。被断开的节点记录 `near/far` 邻接关系——这就是 **Layered Depth（分层）** 的由来：同一像素位置可叠加多个深度层。

**(3) `generate_init_node()` (mesh.py:159)** — 连通分量分析，剔除过小连通块（<200 像素），建立 `info_on_pix`（像素 → 节点信息）映射。

**(4) 一系列拓扑整理**：`reassign_floating_island`（重新分配游离层）、`remove_dangling`（去悬空）、`fill_missing_node`、`group_edges`（边缘分组）、`remove_redundant_edge`（移除冗余边）。

### 4.2 边界外推 extrapolate（`extrapolate_border: True`，fast_mode 时跳过）

`mesh_tools.extrapolate()` (mesh_tools.py:76) 对 **8 个方向**（上/下/左/右/左上/左下/右上/右下）依次外推，把图像原始边界外的扩展区域用补全网络**幻觉填充**，使相机移动时不露出黑边：
- 每个方向构造 `mask`（待补全区）、`context`（已知上下文区）；
- 调用 `Inpaint_Depth_Net` 补深度、`Inpaint_Color_Net` 补颜色；
- 将新合成的节点/边并入全局 mesh。

**fast_mode**：当前默认 `False`（完整外推 alpha=5 + 双轮补全）；置 `True` 则跳过全部 8 方向外推并只跑单轮补全，大幅加速（从 ~50s 降至 ~10s），适合预览和不需要大幅相机运动的场景（如 swing/circle 轨迹）。dolly-zoom / 需外推边界的场景建议保持 `False` 以获得完整外推效果。

### 4.3 深度边缘限制 (mesh.py:1900-1928)

新增 `max_depth_edges` 机制：当检测到的深度边缘数量超过阈值（默认 60）时，只保留最大的 N 个边缘块，跳过小碎片。此步骤在 group_edges 之后、context_and_holes 之前执行，减少后续补全的计算量。

### 4.4 Context-aware 逐层补全

**(1) `context_and_holes()` (mesh.py:909)** — 针对每个被撕裂的深度边缘（即前景遮挡产生的"洞"），构造：
- `context_ccs`：上下文（已知）连通块；
- `mask_ccs`：待补全的孔洞区域（前景遮挡处）；
- `erode_context_ccs`：腐蚀后的上下文边界；
- `edge_ccs`：深度边缘连通块；
- `extend_context_ccs` / `extend_edge_ccs`：扩展的上下文和边缘。

**(2) `DL_inpaint_edge()` (mesh.py:1392)** — **深度边缘补全编排**：调用 `Inpaint_Edge_Net` 在孔洞处补全深度边缘连通性，让前后景的边缘能正确连接（`repeat_inpaint_edge: True` 可重复补全以延长短边缘）。

**(3) `depth_inpainting()` (mesh_tools.py:746)** — 用 `Inpaint_Depth_Net` 补全孔洞深度（`log_depth: True` 在对数尺度补全更稳）。

**(4) `get_rgb_from_nodes()` / `Inpaint_Color_Net`** — 补全孔洞颜色。

**fast_mode 影响**：只执行 `inpaint_iter=0` 的第一次补全，跳过 `inpaint_iter=1` 的第二次细化。

补全后所有新节点标记 `synthesis=True`，并写回 `info_on_pix` 与 mesh 边。

### 4.5 三个补全网络结构 (networks.py)

| 网络 | 类 | 输入通道 | 核心结构 | 输出 |
|---|---|---|---|---|
| 深度补全 | `Inpaint_Depth_Net` (networks.py:134) | 4 (depth, edge, context, mask) | **PartialConv (PCBActiv)** U-Net，7 层 encoder-decoder，down-7/5/3 卷积 | 1 通道深度 |
| 边缘补全 | `Inpaint_Edge_Net` (networks.py:237) | 7 (rgb, disp, edge, context, mask) | spectral_norm + InstanceNorm + **8 个 ResnetBlock** 的 encoder-decoder（EdgeConnect 风格） | 1 通道边缘（sigmoid） |
| 颜色补全 | `Inpaint_Color_Net` (networks.py:332) | 6 (rgb, edge, context, mask) | PartialConv U-Net，7 层 encoder-decoder | 3 通道 RGB |

关键技术：**PartialConv（部分卷积，networks.py:62）** —— 卷积只在有效（非 mask）区域计算，输出按有效像素数归一化，使网络只依赖已知区域填充孔洞，是 image inpainting 的标准做法（源自 NVIDIA 的 partial-conv）。所有补全过程都 `with torch.no_grad()` 推理，且对输入做 `add_border` 把尺寸补齐到 128 的倍数以适应网络。

### 4.6 写出 PLY 尾部处理链与双 PLY 输出 (mesh.py:2097-2160)

`write_ply` 顶点循环把每个节点写出为 `(verts, colors, faces)` 数组（`colors` 第 4 列为 **alpha 语义码**：1=原始可见像素 / 2,3=补绘轮次 / 4=撕裂遮挡 far 层 / 5=边框外扩）。随后在**仅 `ply_binary: True`** 时进入尾部处理链，顺序与管线数据流一致：

```
① 数组化 verts/colors/faces + 顶点反投影原图像素标签
② apply_mesh_subsample( )   # 平坦区块降采样（§4.7），返回新数组 + 代表顶点像素
③ fill_open_cells_precise( ) # 只补细格真空洞（§4.7）
④⑤ uv_export ? export_uv_from_data( )  # 平滑→UV→纹理→<name>_uv.ply（§4.8），返回平滑后 verts
   → 写 legacy 16B PLY（从处理后同一份数组写出）→ 双 PLY 几何一致
```

- 支持两种 legacy 格式：**Binary PLY（默认）** 顶点块 `3×f32+4×u8=16B`、面块 `u8(3)+3×i32=13B`；**ASCII PLY（legacy）** 纯文本。ASCII 路径保持纯 legacy（不进入处理链）。
- PLY header 通过 comment 记录 `H/W/hFov/vFov`。
- 关 `uv_export` 可得 legacy-only 对照运行；关减面 `ply_subsample: 1` 输出全分辨率网格。

### 4.7 减面与精确补面（`generate_face` quad / `apply_mesh_subsample` / `fill_open_cells_precise`）

**(1) `generate_face()` (mesh.py:196)** 发面模式 `face_mode`：
- `quad`（默认）：4 邻域（上/下/左/右）各恰有 1 个邻居的内点只发 SE+NW 两条对角 → **每格 2 三角**（面数较 4-fan 约减半）；缺邻居或多邻居（多层堆叠）的节点回退传统 4-fan 填缝；最后精确去重（ASCII 跳过去重）。
- `fan`：传统 4-fan，语义回退。

**(2) `apply_mesh_subsample()` (mesh.py:2246)** 平坦区块代表点降采样（非 QEM/边坍缩）：
- **合并语义**：`ply_subsample`（stride=3）平坦区每个 `stride×stride` 块合并为 1 个代表顶点（组内几何/RGB 均值、α 恒定 code-1）；保护区整块原样保留。面只靠 `old_to_new` 索引重映射 + 退化面过滤自然减少，不重新生成面。
- **三重保护**：① α≠1 像素所在块；② 平坦内 **log 深度梯度** `|∇log|z|| > ply_gradient_threshold(0.02)` 像素所在块（防跨深度台阶合并出斜三角）；③ 保护块再以 ±stride 两轴**膨胀 `ply_protect_dilate(3)` 层块**（护轮廓过渡带，防相机移动毛刺）。
- 顶点像素标签由 3D 顶点经归一化相机反投影得到（`_verts_photo_pixel`），与 UV 导出同一坐标系。

**(3) `fill_open_cells_precise()` (mesh.py:2337)** 减面后的精确补面（增面修复，防撕裂黑线/细格空洞）：
- 对每个「四角 code-1 幸存顶点齐全、且该格两条对角均未存在」的单位格补两条对角桥接；**四角视差跨度 ≤ depth_threshold** 的同表面守卫保证绝不跨大撕裂连平。无空洞场景补面数 = 0。

### 4.8 UV 纹理 PLY 导出（`export_uv_textured_ply.py`，[v1_0] 新增）

纯 numpy + Pillow、无 GPU、无 np.linalg。消费处理链产出的最终数组（verts/colors/faces + 原图 RGB），产出**单文件自包含 UV 纹理 PLY**。入口与编排：

```
export_uv_from_data(verts, colors, faces, H, W, hFov, vFov, rgb_path, output_ply, ...)
  ① [语义码分布日志]
  ② smooth_fg_edge_verts( )   # 撕裂边几何平滑（可选，iters≤0 原样返回）
  ③ build_single_mesh( )      # UV + tex_mask（几何/颜色/面不变）
  ④ make_fg_texture( )        # 合成前景纹理（受控烘焙）
  ⑤ write_uv_ply( )           # 25B 顶点块 + 13B 面 + 内嵌 PNG → <name>_uv.ply
  返回平滑后 verts（write_ply 用它写 legacy → 双 PLY 一致）
```

- **坐标恢复**：归一化相机 `K_pix=[[m,0,W//2],[0,m,H//2],[0,0,1]]` 解析逆，float64 像素坐标恢复；`EXTR` 在 UV/像素落格中**代数相消**（`uv_extrapolation: 60` 值不影响映射）。
- **撕裂边平滑 `smooth_fg_edge_verts()`**（export_uv_textured_ply.py:117）：kumorikuma `FilterFgBorderVertices`「同为边缘均值池摊平」移植——视差撕裂对判据（与 `tear_edges` 同源同阈 `disp_tau=depth_threshold`）定 A 集，池含同表面守卫，每步位移 clamp ≤0.5px，keep-Z、**孪生跟随**（同像素 far 层按宿主位移×自身 |Z| 同步）；刻意全程 float32 + 定序累加（端侧可逐位复现）。`uv_edge_smooth_iters: 0` 关闭=字节级基线。
- **tex_mask 撕裂带**：far（alpha≠1）像素 4 邻域膨胀 2 轮形成带，带内 code-1 顶点禁用纹理、走逐顶点色——根治纹理边界 vs 工作撕裂边亚像素错位。
- **受控烘焙纹理**：`make_fg_texture()` 只替换「有顶点覆盖 且 管线改过色（>阈值）」像素，其余保留原图；长边超 `uv_tex_maxlen(1024)` 先 INTER_AREA 降采样。
- **字节布局**：顶点 25B `x,y,z(f32)·alpha(u1)·texture_u,v(f32)·r,g,b(u1)·tex_mask(u1)`；面 13B `cnt(u1)=3 + i32×3`；自定义元素 `texture_bytes_fg` = 内嵌 PNG。预算 `≈ header + 25·N + 13·M + len(PNG)`。
- 离线等价入口：`export_uv_from_ply(input_ply, rgb_path, output_ply, ...)`（读 legacy 16B PLY → 同一 `export_uv_from_data`）；CLI：`python export_uv_textured_ply.py --input x.ply --rgb img.jpg --output x_uv.ply [--edge-smooth-iters 0|2]`。

### 4.9 读取 PLY (mesh.py:2419)

`read_ply()` 支持 Binary 和 ASCII 两种 PLY 格式的自动检测和读取：
- **Binary**：通过 `np.frombuffer` + 结构化 dtype 直接读取顶点块和面块；
- **ASCII**：逐行解析文本。

返回 `(verts, colors, faces, Height, Width, hFov, vFov)`。colors RGB 已做 `/255` 归一化到 [0,1]。

---

## 五、模块三：渲染与示例保存（output_3d_photo）

### 5.1 数据准备 (main.py:177-204)
- 读取 PLY → `verts, colors, faces, H, W, hFov, vFov`；
- 计算 `border`：基于内参主点偏移的裁剪框；
- 调用 `output_3d_photo()` 渲染。

### 5.2 渲染器 `Canvas_view` (mesh.py:2512)
基于 **vispy**（OpenGL）的离屏渲染：
- `scene.SceneCanvas` + 透视相机，FOV 由 PLY 中存储的 vFov 计算得到（`fov_vispy = vFov*180/π + 0.5`）；
- `visuals.Mesh` 加载顶点/面/顶点颜色（每顶点带 RGB）；
- 初始旋转 180°（X 轴）对齐图像坐标系。

### 5.3 `output_3d_photo()` 渲染主循环 (mesh.py:2557)
对 `videos_poses` 中**每条相机轨迹**（默认 4 条）：
1. 逐帧（共 `num_frames=60` 帧）：
   - 计算相对位姿 `rel_pose = inv(tp · inv(ref_pose))`；
   - 用 `transforms3d.axangles.mat2axangle` 把旋转转成轴-角；
   - 对 canvas 做 `rotate` + `translate`，模拟相机运动；
   - **dolly-zoom 特效**：保持焦平面 `plane_width` 不变，按新深度动态调整 FOV `new_fov = 2·arctan(plane_width / |new_mean_loc_depth|)`，实现"希区柯克式"推拉变焦；
   - `canvas.render()` 出图 → 高斯模糊（`anti_flickering: True` 时用 3× 超采样降采样，抑制闪烁）→ 裁剪 `anchor` 与 `border` → 可选 `crop_border` 去边；
   - 渲染后**反向 translate/rotate 复位**相机，进入下一帧。
2. 收集所有帧 `stereos`，用 **moviepy `ImageSequenceClip`** 以 `fps=30` 编码为 MP4。

### 5.4 默认输出（argument.yml）

| 轨迹类型 | video_postfix | 平移 (x,y,z) | 效果 |
|---|---|---|---|
| double-straight-line | **dolly-zoom-in** | (0,0,-0.025) | 电影感推拉变焦（FOV 联动） |
| double-straight-line | **zoom-in** | (0,0,-0.025) | 直线推进 |
| circle | **circle** | (-0.01,-0.01,-0.025) | 圆周环绕 |
| circle | **swing** | (-0.01,0,-0.025) | 左右摆动 |

最终在 `output/<图名>/video/` 生成：`{name}_dolly-zoom-in.mp4`、`{name}_zoom-in.mp4`、`{name}_circle.mp4`、`{name}_swing.mp4`。

---

## 六、关键配置参数说明（argument.yml）

### 基础路径与开关

| 参数 | 默认值 | 作用 |
|---|---|---|
| `src_folder` | `image` | 输入图像目录 |
| `output_folder` | `output` | 输出根目录 |
| `specific` | `''` | 指定处理某张图（留空则扫描全部或交互选择） |
| `img_formats` | `['.jpg','.jpeg','.png']` | 输入图像格式列表 |
| `depth_format` | `.npy` | 深度图存储格式 |

### 深度估计

| 参数 | 默认值 | 作用 |
|---|---|---|
| `use_boostmonodepth` | `False` | 使用 BoostMonocularDepth（需外部仓库） |
| `use_depth_anything` | `True` | 使用 Depth Anything V2（默认开启） |
| `require_midas` | `False` | 使用 MiDaS 作为备选（仅当前两者都不启用时） |
| `depth_anything_ckpt` | `checkpoints/depth_anything_v2_vits.pth` | DA-V2 权重路径 |
| `depth_anything_encoder` | `vits` | DA-V2 编码器规格 (vits/vitb/vitl/vitg) |
| `depth_anything_input_size` | `350` | DA-V2 推理输入尺寸（必须为 14 的倍数） |
| `depth_anything_disp_gamma` | `0.5` | DA-V2 动态范围压缩系数 (<1 压缩高端值) |
| `disp_rescale` | `0.8` | 视差归一化上限（越小=视差越小=景深感越弱） |

### 图像/补全参数

| 参数 | 默认值 | 作用 |
|---|---|---|
| `longer_side_len` | `384` | 输出（工作网格）长边分辨率 |
| `depth_threshold` | `0.05` | 视差跳变阈值，决定哪些边被"撕裂"；同时是补面守卫与撕裂平滑 `disp_tau`（同源同阈） |
| `sparse_iter` / `filter_size` | 3 / [7,5,3,5,5] | 双边滤波迭代与逐轮窗口 |
| `extrapolation_thickness` | `15` | 画外扩展区厚度，影响外推范围 |
| `background_thickness` / `context_thickness` | 20 / 40 | 补全区 / 上下文区厚度 |
| `background_thickness_2` / `context_thickness_2` | 10 / 20 | 第二轮补全的厚度 |
| `largest_size` | `768` | 补全网络单次处理的最大 patch |
| `depth_edge_dilate` / `depth_edge_dilate_2` | 8 / 5 | 深度边缘膨胀厚度 |
| `repeat_inpaint_edge` | `True` | 重复边缘补全以延长短边缘 |
| `max_depth_edges` | `60` | 最大深度边缘数（截断碎片，加速） |

### 减面 / 面模式（write_ply 尾部处理链）

| 参数 | 默认值 | 作用 |
|---|---|---|
| `face_mode` | `quad` | 建网发面模式：quad=每格 2 三角（面数约半）；fan=传统 4-fan 回退 |
| `ply_subsample` | `3` | 平坦区块降采样 stride；1=off（全分辨率基线） |
| `ply_gradient_threshold` | `0.02` | log 深度梯度保护阈值（平坦内超此也整块保护，防跨台阶合并） |
| `ply_protect_dilate` | `3` | 保护块 ±stride 两轴膨胀层数（护轮廓过渡带） |

### fast_mode 与优化

| 参数 | 默认值 | 作用 |
|---|---|---|
| `fast_mode` | `False` | `False`=完整外推(alpha=5)+双轮补全；`True`=跳过边界外推+单次补全（更快） |
| `ply_binary` | `True` | Binary PLY 格式（读写快，体积小；处理链仅在此启用） |

### UV 纹理 PLY 导出（uv_export）

| 参数 | 默认值 | 作用 |
|---|---|---|
| `uv_export` | `True` | UV PLY 总开关（可关做 legacy-only 对照） |
| `uv_tex_maxlen` | `1024` | 内嵌前景纹理长边 cap px；0=原图 |
| `uv_extrapolation` | `60` | EXTR 画布外扩偏移（代数相消，值不影响 UV 映射） |
| `uv_edge_smooth_iters` | `2` | 撕裂边几何平滑迭代数；0=关闭（字节级基线） |
| `uv_edge_smooth_wall` | `0` | v4.1 拼接边墙侧纳入预留；0 = v4 行为（仅近侧） |

### 渲染参数

| 参数 | 默认值 | 作用 |
|---|---|---|
| `fps` / `num_frames` | 30 / 60 | 视频帧率与帧数（2 秒视频） |
| `anti_flickering` | `True` | 3× 超采样降反闪烁，渲染更慢 |
| `crop_border` | [0.03,0.03,0.05,0.03] | 渲染时裁掉边缘（上/左/下/右） |
| `offscreen_rendering` | `False` | 远程 SSH 时开 EGL 离屏渲染 |
| `gpu_ids` | `0` | 使用的 GPU 编号 |

---

## 七、模块四：3D 照片交互查看器（纯前端 file:// 版）

### 7.1 概述

`visual_ply/` 是**纯前端、file:// 双击即用**的 PLY 交互查看器：无 Flask 服务端、无构建、无 CDN/网络依赖。浏览器 File API 直读磁盘 PLY，本地 three.js r147 (UMD) 渲染。**三代 PLY 同时可读**：老 16B 顶点色、UV 纹理 PLY（25B 顶点块 + 内嵌 PNG 前景纹理）、（解析器兼容）多 submesh 双纹理。查看器支持**安全 / 自由双视角模式**、alpha 图层过滤与语义着色调试视图。详细设计与验证见 `visual_ply/README.md` 与《前端渲染与 PLY 解析 —— 完整流程与复现手册.md》。

### 7.2 模块与架构

```
visual_ply/
├── index.html             # 经典 <script> 按序引入（ply-parser → texture → scene → interactions/layers/measure/file-loader → main）
├── css/style.css
├── js/ply-parser.js       # 通用元素序解析器：按 header 元素序推进 body；多 submesh + 内嵌纹理 + 顶点色 sRGB→linear LUT + y=-y,z=-z
├── js/texture.js          # [v1_0] 内嵌 PNG → THREE.Texture（r147：encoding=sRGBEncoding / flipY=false / mipmap / anisotropy）
├── js/scene.js            # 场景/相机/渲染：材质四分支 + ShaderMaterial + 线性色彩链 + 枢轴相机 + 渲染探针标定
├── js/interactions.js     # 安全/自由双模式拖拽/平移/FOV dolly/R 复位
├── js/layers.js           # alpha 图层按面分桶与过滤
├── js/measure.js          # 按模型自适应限幅/灵敏度初值测量
├── js/file-loader.js      # 文件夹/多选/拖拽采集（.ply 过滤）
└── libs/three.min.js      # three.js r147 UMD 本地 vendor
```

数据流：

```
[选文件夹/拖拽] → File(.ply) → parsePLY：header 元素序 → body 顺序推进
    → submeshes[ {verts, uvs, colors(linear), alphas, texMask, faces} ] + textures{fg: PNG}
    → bytesToTexture(PNG) → scene 按 submesh 装配 BufferGeometry + 材质四分支 → three.js 渲染循环
```

### 7.3 关键设计点

- **file:// 三红线**：`<script>` 经典脚本按序引入（无 ES Module）、数据走 File API（无 fetch）、不用 Web Worker（分片解析每片 `setTimeout 0` 让出主线程）。
- **通用元素序解析**：`ply-parser.js` 不再假设 `faceBase = dataStart + Nv·stride`，body 按 header 元素声明序推进；`vertex`（逐顶点 DataView）→ `face`（绑定前一个 vertex 元素）→ `texture_bytes_*`（整段切片）→ 未知单标量元素跳过。header 扫描兼容 CRLF。
- **色彩链（统一 linear 域，防灰/暗）**：顶点色解析期 CPU LUT sRGB→linear；纹理 `encoding=sRGBEncoding`（GPU SRGB8 内格式采样自动解码）；`renderer.outputEncoding = sRGBEncoding`——内建材质自动 linear→sRGB；ShaderMaterial 手动编码 `1.055·pow(col,1/2.4)−0.055`（不含自动编码 chunk，不双编码）。老 16B 路径 LUT→linear + 自动编码 ≈ 逐字节视觉恒等。
- **材质四分支**（`scene.js`，顺序关键）：① uvs+colors+alpha+tex → **ShaderMaterial**（UV 纹理主路径，`aColor/aSem/aMask` 属性 + `useTex=step(1,2−vAlpha)·mMask`，撕裂带 tex_mask=0 走逐顶点色，vMask 切换线 fwidth ~3px AA）；② 仅 tex → `MeshBasicMaterial(map)`；③ 仅 colors → `MeshBasicMaterial(vertexColors)`（老 16B 兜底）；④ 均无 → 灰 `0x888888`。所有材质 `DoubleSide`（2.5D 背面可见）。
- **枢轴相机**：`pivotZ = focusZ(alpha==1 顶点均值 z)·0.4`，相机绕图像轴 `F=(0,0,pivotZ)` 球面轨道 + `lookAt(F)`；yaw=pitch=0 ⇒ 相机在锥顶 `(0,0,0)` = 正视满幅。枢轴/lookAt 的 x/y 恒为 0（图像矩形中线），避免 code-5 外扩带拉偏俯仰。
- **安全 / 自由双视角模式**（右上角「视角」按钮，localStorage 记忆）：
  - **安全 safe**（默认）：yaw/pitch 限幅 = `measure.js` 初值 + **加载期渲染探针标定**（`scene.js calibrateSafeLimits` 二分渲染探测四角露底 `#181818`，只收紧不放宽，失败回退 measure 初值）；FOV 只许推近（禁止 zoom-out 露底）。
  - **自由 free**：yaw 无限位（360°），pitch ±`PITCH_CAP_FREE`(85°) 软限防 lookAt up 向量退化；FOV ±3°；灵敏度用固定值（`ROT_SENS_FREE`），避免小限幅模型一拖转半圈。
- **语义着色视图**（「语义」按钮）：每顶点 `aSemColor` = SEM_COLOR[alpha]（1绿/2红/3橙/4黄/5蓝），Shader 覆盖显示；关闭还原 `baseMat`。与图层过滤（显隐）互补。
- **图层过滤**：alpha 标签按面分桶（面标签 = 3 顶点 alpha 最大值），「图层」面板开关即合并可见层 `setIndex` 替换。
- **自适应限幅初值**：`measure.js` 单遍测量 alpha=5 外推边界宽度 + 深度杠杆 + 宽高比 → 每轴限幅与灵敏度（`sens=limit/PX_FULL`），供安全模式探针标定作初值。
- **其他**：letterbox 响应式、`pixelRatio = min(dpr, 2)`（修：旧方向写反）、`R`/复位、图层过滤时提示安全模式限幅可能不再保守。

### 7.4 运行方式

```bash
# 零依赖：直接双击打开（Chrome / Edge / Firefox）
start visual_ply/index.html
# 页面内：打开文件夹 → 选 output（或 output/<图名>/mesh）→ 点选 PLY（也可拖拽文件/文件夹）
# .ply 与 _uv.ply 均可加载；同目录放一份 16B 与一份 UV 可直观对照纹理/顶点色效果
```

---

## 八、技术亮点与设计要点

1. **Layered Depth Image (LDI)**：用 networkx 图 + `info_on_pix` 字典表达"同像素多深度层"，天然支持遮挡区域的分层表示。

2. **撕裂边 + Context-aware 补全**：通过视差阈值断开遮挡边，再用 PartialConv 网络逐层补全深度边缘→深度→颜色，三者解耦、依次填充。

3. **边界外推**：8 方向外推把画面外的深度/颜色幻觉出来，使大幅相机运动也不露黑边，这是相对简单 LDI 拉伸方案的核心改进。

4. **dolly-zoom 效果**：渲染时联动 FOV 与深度，复现电影级变焦语言。

5. **anti-flickering**：3× 超采样 + 高斯模糊 + INTER_AREA 降采样，抑制逐帧渲染的闪烁。

6. **三种深度后端可切换**：MiDaS / BoostMonocularDepth / Depth Anything V2，质量与速度可灵活平衡。

7. **fast_mode 快速预览**：跳过边界外推和二次补全，处理时间从 ~50s 降至 ~10s，适合快速迭代。

8. **减面 + 精确补面 + 双 PLY**：quad 面模式（2 三角/格）与平坦区块降采样（三重保护）把 32MB 级 mesh 压到 MB 级；`fill_open_cells_precise` 只补「同表面微空洞」、绝不跨大撕裂连平；legacy 16B 与 UV 两份 PLY 从同一最终数组写出、几何逐位一致。

9. **UV 纹理 PLY 导出**：新增 `export_uv_textured_ply.py`，纯 numpy+Pillow、无 np.linalg，产出 25B 顶点块 + 13B 面 + 内嵌 PNG 的**单文件自包含** UV PLY；受控烘焙只改写「有顶点覆盖且管线真改色」像素，tex_mask 撕裂带根治亚像素错位。

10. **DA-V2 动态范围压缩**：`disp_gamma` 幂压缩机制解决 DA-V2 输出动态范围过大导致的视差过激问题。

11. **撕裂边几何平滑**：`smooth_fg_edge_verts` 移植 kumorikuma「同为边缘均值池摊平」——视差撕裂对（与 `tear_edges` 同源同阈）+ 同表面守卫 + 孪生跟随 + keep-Z；刻意全程 float32 定序累加，端侧可逐位复现。

12. **纯前端 PLY 查看器（UV 版）**：`visual_ply/` 通用元素序解析三代 PLY，ShaderMaterial 做 UV 纹理 × 顶点色线性混合 + fwidth AA；枢轴相机 + 安全（渲染探针标定限幅）/ 自由（360°）双视角 + 图层过滤 + 语义着色；file:// 双击即用、零服务端依赖。

---

## 九、潜在改进 / 注意事项

### 环境兼容性
- **Windows 兼容**：`boostmonodepth_utils.py` 使用 `os.system('cd ...')` 和 `shutil.copy`，在 Windows Git Bash 环境下可运行，但需注意路径分隔符和 shell 差异；（当前 Windows 11 + Git Bash 环境已验证可用）
- **checkpoints 管理**：`download.sh` 为 Linux shell 脚本，Windows 下需手动下载或用 Git Bash 执行；
- **vispy 离屏渲染**：远程服务器需开 `offscreen_rendering: True` 并配 EGL，否则 vispy 无法创建 OpenGL 上下文。

### 性能优化
- **纯 Python 双边滤波**：`bilateral_filtering` 是双层 Python 循环，大图耗时显著。已有 `cynetworkx` 加速图操作，但双边滤波本身仍是瓶颈；
- **DA-V2 首次加载**：模型加载 + `load_state_dict` 耗时几秒，目前每张图重新加载（`run_depth_anything` 每次创建新模型）。可优化为 `main()` 中加载一次、传入 `process_image` 复用；
- **fast_mode 默认关闭（完整外推）**：当前 `fast_mode: False`，处理时间约 ~50s；如需快速预览可置 `True`（~10s，跳过外推 + 单轮补全）。

### 版本依赖
- 原始依赖：PyTorch 1.4 / Python 3.7 / vispy 0.6.4；
- 当前环境：Python 3.10 + PyTorch 2.x，已验证兼容；
- DA-V2 额外依赖：`torchvision`（Compose/Resize）、无其他额外依赖（DINOv2 自包含）。

### 参数调优
- **`disp_rescale`**：从默认 3.0 降至 0.8，大幅降低相机运动视差幅度。DA-V2 输出动态范围远大于 MiDaS，此参数是控制景深感的最关键开关；
- **`disp_gamma`**：DA-V2 专用参数。降至 0.25 强烈压缩高端 disparity，防止 3D 场景过度拉伸。值越小越"平"，值越大越"深"；
- **`max_depth_edges`**：默认 60。减小可加速处理但可能遗漏小遮挡边缘；增大可覆盖更多细节但补全时间线性增加。

---

## 十、一图总结：端到端数据流

```
image/*.jpg
   │  (select_images: 交互选择 / specific指定)
   ▼
[深度估计] BoostMonocularDepth / DA-V2 / MiDaS  ──► output/<name>/depth/*.npy (+*.png 可视化)
   │  (read_MiDaS_depth: disp→depth=1/disp, disp_rescale 控制幅度)
   ▼
[双边滤波预处理] sparse_bilateral_filtering (保边去噪, 5 轮)
   │  (中间结果保存至 bilateral/)
   ▼
[write_ply: LDI 网格构建与补全]
   ├─ create_mesh → tear_edges(撕裂遮挡边) → 连通分量整理
   ├─ max_depth_edges 截断碎片边缘
   ├─ [if not fast_mode] extrapolate ×8 方向(边界外推: 深度网 + 颜色网)
   ├─ context_and_holes(构造孔洞/上下文)
   ├─ DL_inpaint_edge + depth_inpainting + Color网 (逐层补全, iter=0)
   └─ [if not fast_mode] 第二轮补全 (iter=1)
   │
   ▼
   └─ 尾部处理链: 减面(ply_subsample) → 精确补面 → [uv_export] 平滑/UV/烘焙纹理
   ▼
output/<name>/mesh/
   ├─ <name>.ply (16B 顶点色; 与 UV 几何一致)
   │     ▼
   │     [read_ply] ─► [output_3d_photo: vispy OpenGL 渲染]
   │           ├─ Canvas_view(透视相机 + Mesh, fov=vFov*180/π+0.5)
   │           ├─ 4 条轨迹 × 60 帧: rotate/translate/dolly-zoom(FOV联动)
   │           ├─ anti_flickering: 3×超采样 + 高斯模糊
   │           └─ moviepy ImageSequenceClip → MP4 (fps=30)
   │           ▼
   │     output/<name>/video/{name}_{dolly-zoom-in|zoom-in|circle|swing}.mp4
   └─ <name>_uv.ply (25B UV 纹理 + 内嵌 PNG) ──► visual_ply/ 纯前端查看器 (file:// 双击)
```

---

## 十一、文件依赖关系图

```
main.py
├── argument.yml (配置)
├── utils.py
│   ├── get_MiDaS_samples() → 路径规划 + 内参构造
│   ├── read_MiDaS_depth() → disp→depth 转换
│   └── path_planning() → 相机轨迹生成
├── MiDaS/ (深度后端 1)
│   ├── run.py → run_depth()
│   ├── monodepth_net.py → MonoDepthNet
│   └── MiDaS_utils.py → write_depth
├── boostmonodepth_utils.py (深度后端 2)
│   └── → BoostingMonocularDepth/
├── depth_anything_v2_utils.py (深度后端 3)
│   └── → depth_anything_v2/dpt.py → DepthAnythingV2
├── bilateral_filtering.py → sparse_bilateral_filtering()
├── networks.py
│   ├── Inpaint_Depth_Net (PartialConv U-Net)
│   ├── Inpaint_Edge_Net (EdgeConnect 风格)
│   └── Inpaint_Color_Net (PartialConv U-Net)
├── mesh.py
│   ├── create_mesh / tear_edges / generate_init_node
│   ├── group_edges / remove_dangling / combine_end_node
│   ├── context_and_holes / DL_inpaint_edge
│   ├── write_ply (含尾部处理链: 减面/补面 → 双 PLY 写出)
│   ├── read_ply
│   └── output_3d_photo / Canvas_view
├── mesh_tools.py
│   ├── extrapolate (8 方向外推)
│   ├── depth_inpainting
│   ├── edge_inpainting
│   └── get_*_from_nodes/maps (数据提取/转换工具)
└── export_uv_textured_ply.py   # [v1_0] UV 纹理 PLY 导出（write_ply 内嵌调用 / 离线 CLI）
    ├── smooth_fg_edge_verts / build_single_mesh
    ├── make_fg_texture / write_uv_ply
    └── export_uv_from_data / export_uv_from_ply

visual_ply/ (独立模块, 纯前端)
├── index.html            # 经典 <script> 按序引入
├── css/style.css
├── js/ply-parser.js      # 通用元素序 PLY 解析（多 submesh/内嵌纹理/坐标翻转/sRGB LUT）
├── js/texture.js         # [v1_0] 内嵌 PNG → THREE.Texture
├── js/scene.js           # 场景/材质四分支/ShaderMaterial/枢轴相机/渲染探针
├── js/interactions.js    # 安全/自由双视角模式交互
├── js/layers.js          # alpha 图层分桶与过滤
├── js/measure.js         # 按模型自适应限幅初值测量
├── js/file-loader.js     # 文件夹/多选/拖拽
├── js/main.js            # CONFIG + 装配
└── libs/three.min.js     # three.js r147 UMD 本地 vendor
```

---

## 十二、版本历史

| 日期 | 变更 |
|---|---|
| 2026-06-28 | 初始版本：基于论文原始实现的分析 |
| 2026-07-02 | 重构更新：新增 DA-V2 接入、Web 3D 查看器、fast_mode、Binary PLY、降采样、交互式选择、独立输出目录等全部特性；重新组织章节结构；更新配置参数表和数据流图 |
| 2026-09-06 | 查看器重构：删除 Flask 版（viewer_server.py / templates/ / static/），新增纯前端 file:// 版 `visual_ply/`（平移+旋转视差、图层过滤、零依赖）；第七章重写 |
| 2026-09-06 | 查看器增强：旋转限幅从硬编码 ±8° 改为按模型测量的自适应限幅 + 灵敏度匹配（`js/measure.js`：alpha=5 外推边界宽度 + 深度杠杆 + 宽高比 → yaw/pitch 限幅；`sens=limit/PX_FULL`；无外推回退 8°），修复露洞与“一碰打满” |
| 2026-09-06 | 管线：`fast_mode` 默认改为开启（argument.yml `True`），开关保留；置 `False` 可得完整外推（alpha=5）+ 双轮补全的 mesh |
| 2026-09-09 | **重构 v1_0**：PLY 压缩减面与精确补面（`face_mode: quad` 2 三角/格、降采样三重保护、`fill_open_cells_precise` 补细格）+ write_ply 尾部处理链与双 PLY 输出；新增 `export_uv_textured_ply.py` UV 纹理 PLY 导出（撕裂边平滑 / UV+tex_mask / 受控烘焙 / 25B 内嵌 PNG）；前端查看器升级为通用元素序解析 + ShaderMaterial UV 纹理 + 枢轴相机 + 语义着色 + 安全/自由双视角；参数口径对齐 384 / `depth_threshold=0.05` |

---

*报告更新日期：2026-09-09*
*分析依据：项目全部源码（main.py / mesh.py / mesh_tools.py / export_uv_textured_ply.py / utils.py / networks.py / bilateral_filtering.py / MiDaS/* / depth_anything_v2/* / depth_anything_v2_utils.py / visual_ply/* / argument.yml / DOCUMENTATION.md）*

# 3D-Photo-Inpainting 项目分析报告

> 论文：**3D Photography using Context-aware Layered Depth Inpainting** (CVPR 2020)
> 作者：Meng-Li Shih, Shih-Yang Su, Johannes Kopf, Jia-Bin Huang
> 仓库：单张 2D RGB 图像 → 3D 立体照片（含运动视差的视频）
>
> **本报告基于项目源码全面分析，反映当前最新状态（含 Depth Anything V2 接入、纯前端 file:// PLY 查看器 visual_ply、fast_mode 等全部特性）。**

---

## 一、项目概述

本项目实现了一种将**单张普通 RGB 图像**转换为**3D 照片**的方法。核心思想是：

1. 用单目深度估计网络（MiDaS / BoostMonocularDepth / **Depth Anything V2**）从单张 RGB 图估计深度图；
2. 将 RGB-D 建成一个带**显式像素连通性**的 **Layered Depth Image（LDI）分层深度图网格**；
3. 对原图中被前景遮挡的区域，用**基于学习的 Context-aware 补全模型**（深度边缘 + 深度 + 颜色三网络）逐层补全（幻觉出被遮挡部分的颜色与深度）；
4. 用 OpenGL（vispy）将补全后的 3D 网格按预设相机轨迹（推拉/摆动/环绕/电影变焦）**渲染成视频**。

最终输出：`output/<图片名>/` 下含深度图（`.npy/.png`）、双边滤波中间结果、补全后的 3D 网格（`.ply`）、4 段运动视差视频（`.mp4`）。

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
│       ├── mesh/                #   3D 网格 (.ply)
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
       → write_ply(构建LDI网格 + 边界外推 + 逐层补全 + 写PLY)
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
| **PLY 降采样** | 平坦区域顶点合并，减少文件体积 |
| **深度边缘限制** | `max_depth_edges` 截断碎片边缘，加速处理 |
| **PLY 前端查看器** | 纯前端 `visual_ply/`：file:// 双击即用、本地 three.js r147，平移视差 + 旋转视差 |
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
- **动态范围压缩**（两步）：第 1 步用 98 分位数裁剪离群值，第 2 步做 `disp^gamma` 幂压缩（`disp_gamma=0.25` 默认），防止极端高值主导 min-max 归一化导致视差过激；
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
- 读取深度图尺寸，按 `longer_side_len=720` 等比缩放，得到统一的 `output_h/output_w`；
- 灰度图检测（三通道差为 0 则标记 `gray_image`）；
- 用 `cv2.INTER_AREA` 重采样原图，避免下采样锯齿。

### 3.5 深度读取与视差转换 — `utils.read_MiDaS_depth()` (utils.py:941)
- 视差 `disp` 归一化到 `[0, disp_rescale]`（默认 0.8，先 blur 平滑再缩放）；
- **深度 = 1 / max(disp, 0.05)**，限制最小视差避免数值爆炸；
- 记录图像中心深度 `mean_loc_depth`，后续渲染时用作 dolly-zoom 的焦平面参考。

### 3.6 双边/中值滤波预处理 — `bilateral_filtering.sparse_bilateral_filtering()` (bilateral_filtering.py:4)
对深度图做 `sparse_iter=5` 次迭代滤波，**目的：在保留深度不连续边缘的同时平滑区域内部噪声**。
- 每轮先用 `vis_depth_discontinuity()` 检测 4 方向（上/下/左/右）的视差跳变（> `depth_threshold=0.025`），生成 `discontinuity_map`；
- 在跳变处保留原值，仅在连续区域用**加权中值滤波**（窗口 `filter_size=[7,7,5,5,5]` 逐轮缩小，空间高斯 `sigma_s=4.0`、值域高斯 `sigma_r=0.5`）平滑；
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

**fast_mode（`fast_mode: True`，默认开启）**：跳过全部 8 方向外推，大幅加速（从 ~50s 降至 ~10s）。适合预览和不需要大幅相机运动的场景（如 swing/circle 轨迹）。dolly-zoom 轨迹建议关闭 fast_mode 以获得完整外推效果。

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

### 4.6 写出 PLY (mesh.py:2103-2172)

支持两种格式：
- **Binary PLY（默认，`ply_binary: True`）**：binary_little_endian 格式，顶点块 `3×f32 + 4×u8 = 16B/vertex`，面块 `u8(3) + 3×i32 = 13B/face`。读写速度远快于 ASCII。
- **ASCII PLY（legacy）**：纯文本格式，兼容旧版本。

PLY header 通过 comment 记录 `H/W/hFov/vFov`。

### 4.7 PLY 降采样 (mesh.py:2174-2308)

**`ply_subsample`** 机制：在平坦区域（alpha==1 的原始像素），按 `stride×stride` 块合并顶点（坐标和颜色取均值），减少网格顶点数和面数。边缘区域（alpha≠1 的合成/遮挡像素）保持全分辨率。

**边缘保护**：如果 stride×stride 块内包含边缘邻域像素，整个块被保护不合并，防止边界三角面退化成线/点导致相机移动时出现面空洞（毛刺）。保护区向外扩张 3 层，密度过渡自然。

### 4.8 读取 PLY (mesh.py:2311-2402)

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

### 5.2 渲染器 `Canvas_view` (mesh.py:2405)
基于 **vispy**（OpenGL）的离屏渲染：
- `scene.SceneCanvas` + 透视相机，FOV 由 PLY 中存储的 vFov 计算得到（`fov_vispy = vFov*180/π + 0.5`）；
- `visuals.Mesh` 加载顶点/面/顶点颜色（每顶点带 RGB）；
- 初始旋转 180°（X 轴）对齐图像坐标系。

### 5.3 `output_3d_photo()` 渲染主循环 (mesh.py:2450)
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
| `img_format` | `.jpg` | 输入图像格式 |
| `depth_format` | `.npy` | 深度图存储格式 |

### 深度估计

| 参数 | 默认值 | 作用 |
|---|---|---|
| `use_boostmonodepth` | `False` | 使用 BoostMonocularDepth（需外部仓库） |
| `use_depth_anything` | `True` | 使用 Depth Anything V2（默认开启） |
| `require_midas` | `True` | 使用 MiDaS 作为备选（在前两者都不启用时） |
| `depth_anything_ckpt` | `checkpoints/depth_anything_v2_vitb.pth` | DA-V2 权重路径 |
| `depth_anything_encoder` | `vitb` | DA-V2 编码器规格 (vits/vitb/vitl/vitg) |
| `depth_anything_input_size` | `518` | DA-V2 推理输入尺寸（必须为 14 的倍数） |
| `depth_anything_disp_gamma` | `0.25` | DA-V2 动态范围压缩系数 (<1 压缩高端值) |
| `disp_rescale` | `0.8` | 视差归一化上限（越小=视差越小=景深感越弱，默认 3.0） |

### 图像/补全参数

| 参数 | 默认值 | 作用 |
|---|---|---|
| `longer_side_len` | `720` | 输出长边分辨率 |
| `depth_threshold` | `0.025` | 视差跳变阈值，决定哪些边被"撕裂" |
| `sparse_iter` / `filter_size` | 5 / [7,7,5,5,5] | 双边滤波迭代与窗口 |
| `extrapolation_thickness` | `15` | 画外扩展区厚度，影响外推范围 |
| `background_thickness` / `context_thickness` | 40 / 80 | 补全区 / 上下文区厚度 |
| `background_thickness_2` / `context_thickness_2` | 40 / 40 | 第二轮补全的厚度 |
| `largest_size` | `768` | 补全网络单次处理的最大 patch |
| `depth_edge_dilate` / `depth_edge_dilate_2` | 8 / 5 | 深度边缘膨胀厚度 |
| `repeat_inpaint_edge` | `True` | 重复边缘补全以延长短边缘 |
| `max_depth_edges` | `60` | 最大深度边缘数（截断碎片，加速） |

### fast_mode 与优化

| 参数 | 默认值 | 作用 |
|---|---|---|
| `fast_mode` | `True` | 跳过边界外推+单次补全（~10s vs ~50s） |
| `ply_binary` | `True` | Binary PLY 格式（读写快，体积小） |
| `ply_subsample` | `1` | 平坦区域降采样步长（1=关闭） |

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

`visual_ply/` 是**纯前端、file:// 双击即用**的 PLY 交互查看器：无 Flask 服务端、无构建、无 CDN/网络依赖。浏览器 File API 直读磁盘 PLY，本地 three.js r147 (UMD) 渲染，在旧版「平移视差」基础上新增**旋转视差**（yaw/pitch 轨道旋转，限幅按模型自适应测量）。详细设计与验证见《PLY前端查看器重构方案.md》与 `visual_ply/README.md`。

### 7.2 架构（对比旧 Flask 版）

旧版服务端承担的四件事全部由浏览器替代：

| 旧 Flask 职责 | 新前端替代 |
|---|---|
| 扫描 `output/*/mesh/*.ply` 列表 | 文件夹/文件选择器 + 拖拽（File API） |
| `read_ply()` 解析 | `js/ply-parser.js` 分片异步解析 |
| 坐标变换 `y=-y, z=-z` | 解析时同步变换 |
| 二进制打包 + HTTP 传输 | `File.arrayBuffer()` 本地直读 |

```
[选文件夹/拖拽] → File(.ply 过滤) → PLY 下拉菜单（选中即加载，默认第一个）
    → file.arrayBuffer() → ply-parser 分片解析
    → {positions, colors, alphas, indices, H, W, hFov, vFov}
    → y=-y,z=-z + alpha 图层分桶 → BufferGeometry → three.js 渲染循环
```

### 7.3 关键设计点

- **file:// 三红线对策**：`<script>` 经典脚本按序引入（无 ES Module/importmap）、数据走 File API（无 fetch）、不用 Web Worker（解析每片让出主线程，UI 不冻结）。
- **颜色零转换**：旧版「服务端 sRGB→线性 + three `SRGBColorSpace` 输出」一去一回为净恒等；r147 默认线性输出 → 前端**直接用 PLY 原始 sRGB 字节**（实测首帧 RGB 均值与源图一致）。
- **材质**：PLY 无法线 → `MeshBasicMaterial`；面朝向由 `js/main.js` 的 `CONFIG.MAT_SIDE` 控制，默认 `FrontSide`（背面剔除，按确认决策）。
- **交互**：左/右键、单指拖拽=旋转视差（轨道 yaw/pitch，限幅按模型测量、灵敏度随限幅自适应）；Shift+拖拽=平移视差（planeW 归一化）；滚轮/双指捏合=FOV 度数偏移（±3°）；R/按钮=复位。全屏响应式 letterbox（不再用手机外框）。
- **空洞抑制（旋转限幅自适应）**：加载时 `js/measure.js` 从 mesh 单遍测量 alpha=5 外推边界宽度 + 深度杠杆 + 宽高比 → 导出 yaw/pitch 限幅与灵敏度（`sens=limit/PX_FULL`），无外推文件回退 ±8°；辅以渲染全部 alpha 图层 + 低通平滑。标定常数集中在 `CONFIG.CAL_K/CAL_O`。
- **图层过滤**：alpha 标签（1=原图/4=遮挡修补/5=外推边界/其余=inpaint 第 N 层）按面分桶，「图层」面板开关即 `setIndex` 替换。

### 7.4 运行方式

```bash
# 零依赖：直接双击打开（Chrome / Edge / Firefox）
start visual_ply/index.html
# 页面内：打开文件夹 → 选 output → 点选 PLY（也可拖拽文件/文件夹）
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

8. **Binary PLY + 降采样**：大幅减少文件体积和读写时间，边缘区域自动保护不降采样。

9. **纯前端 PLY 查看器**：`visual_ply/` 独立模块、file:// 双击即用，浏览器端完成解析/坐标变换/渲染，零 Python/服务端依赖；平移视差 + 旋转视差复合，图层过滤辅助质检。

10. **DA-V2 动态范围压缩**：`disp_gamma` 幂压缩机制解决 DA-V2 输出动态范围过大导致的视差过激问题。

---

## 九、潜在改进 / 注意事项

### 环境兼容性
- **Windows 兼容**：`boostmonodepth_utils.py` 使用 `os.system('cd ...')` 和 `shutil.copy`，在 Windows Git Bash 环境下可运行，但需注意路径分隔符和 shell 差异；（当前 Windows 11 + Git Bash 环境已验证可用）
- **checkpoints 管理**：`download.sh` 为 Linux shell 脚本，Windows 下需手动下载或用 Git Bash 执行；
- **vispy 离屏渲染**：远程服务器需开 `offscreen_rendering: True` 并配 EGL，否则 vispy 无法创建 OpenGL 上下文。

### 性能优化
- **纯 Python 双边滤波**：`bilateral_filtering` 是双层 Python 循环，大图耗时显著。已有 `cynetworkx` 加速图操作，但双边滤波本身仍是瓶颈；
- **DA-V2 首次加载**：模型加载 + `load_state_dict` 耗时几秒，目前每张图重新加载（`run_depth_anything` 每次创建新模型）。可优化为 `main()` 中加载一次、传入 `process_image` 复用；
- **fast_mode 默认开启**：快速预览效果好，但正面大幅推拉的 dolly-zoom 可能需要关闭它以获得完整外推效果。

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
output/<name>/mesh/*.ply  (Binary/ASCII, 可选降采样)  ──► visual_ply/ 纯前端查看器 (file:// 双击)
   │
   ▼
[output_3d_photo: vispy OpenGL 渲染]
   ├─ Canvas_view(透视相机 + Mesh, fov=vFov*180/π+0.5)
   ├─ 4 条轨迹 × 60 帧: rotate/translate/dolly-zoom(FOV联动)
   ├─ anti_flickering: 3×超采样 + 高斯模糊
   └─ moviepy ImageSequenceClip → MP4 (fps=30)
   │
   ▼
output/<name>/video/{name}_{dolly-zoom-in|zoom-in|circle|swing}.mp4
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
│   ├── write_ply (含 Binary/ASCII/降采样)
│   ├── read_ply
│   └── output_3d_photo / Canvas_view
└── mesh_tools.py
    ├── extrapolate (8 方向外推)
    ├── depth_inpainting
    ├── edge_inpainting
    └── get_*_from_nodes/maps (数据提取/转换工具)

visual_ply/ (独立模块, 纯前端)
├── index.html            # 经典 <script> 按序引入
├── css/style.css
├── js/ply-parser.js      # 分片异步 PLY 解析 + 坐标变换
├── js/scene.js           # 场景/相机/letterbox/渲染循环
├── js/interactions.js    # 平移+旋转+滚轮+复位
├── js/layers.js          # alpha 图层分桶与过滤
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

---

*报告更新日期：2026-09-06*
*分析依据：项目全部源码（main.py / mesh.py / mesh_tools.py / utils.py / networks.py / bilateral_filtering.py / MiDaS/* / depth_anything_v2/* / depth_anything_v2_utils.py / visual_ply/* / argument.yml / DOCUMENTATION.md / DepthAnythingV2接入方案.md / PLY前端查看器重构方案.md）*

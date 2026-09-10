# 3D-Photo-Inpainting —— 单张图像到 3D 照片

> 论文：**3D Photography using Context-aware Layered Depth Inpainting** (CVPR 2020) — Meng-Li Shih, Shih-Yang Su, Johannes Kopf, Jia-Bin Huang
> 本仓库在原实现基础上以 **Depth Anything V2** 作为默认深度后端，并新增 PLY 减面/UV 纹理导出与纯前端查看器。

---

## 一、项目概述

把**单张普通 RGB 图像**转换为**3D 照片**（可交互视差的网格 + 运动视差视频）。核心思想四步：

1. **深度估计** —— 用单目深度网络（默认 **Depth Anything V2**）从单图估计视差图；
2. **LDI 建网** —— 把 RGB-D 建成带**显式像素连通性**的 Layered Depth Image 网格；
3. **分层补全** —— 对前景遮挡区域，用 context-aware 补全网络（边缘/深度/颜色三网络）逐层幻觉出被遮挡的深度与颜色；
4. **轨迹渲染** —— 用 OpenGL（vispy）按预设相机轨迹渲染成视频。

输入 `image/*.{jpg,jpeg,png}`，输出 `output/<图名>/`：`depth/`（视差 `.npy` + 可视化 PNG）、`bilateral/`（双边滤波逐轮中间结果）、`mesh/`（`<name>.ply` 16B 顶点色 + `<name>_uv.ply` UV 纹理）、`video/`（4 段运动视差 `.mp4`）。

**相对原实现的改动**

| 特性 | 说明 |
|---|---|
| Depth Anything V2 后端 | 默认深度估计器，vits/vitb/vitl/vitg 四规格可选 |
| 减面 + 精确补面 | `face_mode: quad` + 平坦区块降采样 + `fill_open_cells_precise`，mesh 从 32MB 级降到 MB 级 |
| 双 PLY 输出 | 同一份最终数组写 legacy 16B 与 UV 两份，几何逐位一致 |
| UV 纹理 PLY | 撕裂边平滑 + UV/tex_mask + 受控烘焙，25B 单文件自包含 |
| 纯前端查看器 / 交互式选图 | `visual_ply/` file:// 双击即用；多图按编号选择，每图一个独立输出目录 |

---

## 二、端到端数据流

```
image/*.jpg
   │  select_images —— specific 指定 / 单图自动 / 多图交互选择
   ▼
[1] 深度估计   run_depth_anything(默认) / run_boostmonodepth / run_depth
   │     └─► depth/<name>.npy（视差）+ <name>_raw.npy（DA-V2 原始视差副本，保留）
   ▼
[2] read_MiDaS_depth   视差 → 深度 = 1/max(disp,0.05)，上限 disp_rescale
   │    归一化到工作分辨率 longer_side_len；记录 mean_loc_depth
   │    深度按工作分辨率覆盖写回 <name>.npy（故最终它是深度、不是视差）
   ▼
[3] sparse_bilateral_filtering   保边去噪   └─► output/<name>/bilateral/
   ▼
[4] write_ply —— LDI 构建与补全
   ├─ create_mesh → tear_edges（撕裂遮挡边）→ generate_init_node → 拓扑整理
   ├─ 边界外推 ×8 方向 → max_depth_edges 截断碎片边缘
   ├─ 第 1 轮 context_and_holes + DL_inpaint_edge（边缘→深度→颜色）
   └─ 第 2 轮补全（background_thickness_2 / context_thickness_2）
   ▼
[5] 尾部处理链（仅 save_ply 且 ply_binary 时启用）
   └─ 减面 apply_mesh_subsample → 精确补面 fill_open_cells_precise → UV 导出
   ▼
output/<name>/mesh/<name>.ply ──► read_ply ──► output_3d_photo（vispy 渲染）
   │   4 条轨迹 × num_frames 帧：rotate / translate / dolly-zoom（FOV 联动）
   │   + anti_flickering 超采样 → moviepy 编码
   │   └─► output/<name>/video/<name>_{dolly-zoom-in|zoom-in|circle|swing}.mp4
   └─ <name>_uv.ply ──► visual_ply/ 前端查看器
```

---

## 三、算法流程

### 3.1 深度估计：Depth Anything V2（默认后端）

`depth_anything_v2_utils.run_depth_anything()` 加载 `depth_anything_v2/dpt.py` 的 `DepthAnythingV2`（**DINOv2 encoder + DPT head**），载入权重后 `infer_image()` 单次前向得到视差图。四种规格（`depth_anything_encoder` 决定网络宽度，**必须与权重文件匹配**）：

| encoder | features | out_channels | 参数量 | 本机权重 |
|---|---|---|---|---|
| vits | 64 | [48, 96, 192, 384] | ~24M | `depth_anything_v2_vits.pth` ✅（配置在用） |
| vitb | 128 | [96, 192, 384, 768] | ~98M | `depth_anything_v2_vitb.pth` ✅ |
| vitl | 256 | [256, 512, 1024, 1024] | ~335M | ✗ 需自行下载 |
| vitg | 384 | [1536, 1536, 1536, 1536] | ~1.3B | ✗ 需自行下载 |

参数量是模型规模、不是文件大小（实际权重 vits ≈ 99MB、vitb ≈ 390MB）。

- **输出即视差** —— DPT 输出头用 ReLU，输出 ≥0 且"近大远小"，与 MiDaS 语义一致，故**原样存盘、不做转换**；真正的视差→深度反转在后面 `read_MiDaS_depth()` 里。
- **两级分辨率（互相独立）** —— ① `depth_anything_input_size`（392）拟合的是**短边**：实际网络张量按宽高比推导、两边再各自向上取整到 14 的倍数，所以实际张量 ≠ 此值（例：取 350 时，1024×768 的图实际输入是 **462×350**）。**这是提升深度细节的唯一有效旋钮** —— 超过网络原生长边的部分都是插值放大出来的。 ② `depth_anything_output_long_side`（默认 `0` = 跟随 `longer_side_len`）决定存盘深度图的长边；它**不改变 mesh 的分辨率**（那由 `longer_side_len` 钉死），但**会改变 mesh 的内容** —— 重采样路径与分位裁剪所处的分辨率随之变化。
- **动态范围压缩（两步）** —— DA-V2 输出动态范围远大于 MiDaS（depth 比可达 60× vs 3×），少数极端高值会主导后续 min-max 归一化、导致视差过激。故先降采样到目标分辨率，再做 **98 分位裁剪** + **`disp^gamma`** 幂压缩（`depth_anything_disp_gamma`，默认 0.5）；`disp_gamma == 1.0` 时两步全跳过。
- **产物** —— `depth/<name>_raw.npy` 是该分辨率的**原始视差**（disparity，未经 `1/disp` 转换）；`depth/<name>.npy` 是**工作分辨率的深度**。两者定义域不同，不要混用。
- `encoder` 代码内默认 `vitl` 而配置是 `vits`，删掉该键会回退到 `vitl` 去加载并不存在的权重。推理后 `del model` + 清 CUDA 缓存，**但每张图都会重新加载一次模型**。

### 3.2 其他后端与后端选择

- **MiDaS**（`require_midas: True`）—— `MiDaS.run.run_depth()`，网络 `MonoDepthNet`：ResNet50 作 encoder 取 layer1~4，4 个 `FeatureFusionBlock` 逐级解码融合（RefineNet 风格 U-Net），CPU 推理。权重 `MiDaS/model.pt` **当前不在库中**，可用 `python download.py` 获取。
- **BoostMonocularDepth**（`use_boostmonodepth: True`）—— `boostmonodepth_utils.run_boostmonodepth()` 把图拷进外部仓库再用 `os.system` 调其 `run.py --Final`。**分块推理**，深度边界比 MiDaS 更锐利，代价是更慢且强依赖外部仓库；`BoostingMonocularDepth/` 目录**当前不存在**，需自行 clone。

选择逻辑是 `main.py` 里的 if/elif 链，先命中者生效：

```
use_boostmonodepth      → BoostMonocularDepth
elif use_depth_anything → Depth Anything V2     ← argument.yml 走这条
elif require_midas      → MiDaS
```

三者全为 False 时**没有任何回退**：不产出深度文件，后续步骤会因读不到深度路径而失败。

### 3.3 深度后处理：视差→深度、尺寸归一化、双边滤波

**(1) 视差 → 深度** —— `utils.read_MiDaS_depth()`：先归一化 `disp = disp/disp.max() * disp_rescale`，再 `depth = 1 / max(disp, 0.05)`（下限避免数值爆炸）。`disp_rescale` 直接决定视差幅度，是**控制景深感的最关键参数**。同时取图像中心深度记为 `mean_loc_depth`，供渲染时 dolly-zoom 作焦平面参考。

**(2) 尺寸归一化** —— 按 `longer_side_len` 等比缩放得到工作分辨率 `output_h/output_w`；原图用 `cv2.INTER_AREA` 重采样避免下采样锯齿；同时检测灰度图并记录标志。

**(3) 双边/中值滤波** —— `bilateral_filtering.sparse_bilateral_filtering()` 迭代 `sparse_iter` 次，逐轮窗口取 `filter_size` 的前若干项（实际用到 **7 → 5 → 3**）。每轮先用 `vis_depth_discontinuity()` 检测四方向的视差跳变（超过 `depth_threshold`），**跳变处保留原值**，仅在连续区域做加权中值滤波（空间高斯 `sigma_s`、值域高斯 `sigma_r`）。目的是**保边去噪**：平滑区域内部噪声而不破坏深度不连续边缘。纯 numpy 实现，是流水线中较慢的 CPU 环节。

### 3.4 LDI 网格构建与边界外推

**(1) `mesh.create_mesh()`** —— 把 RGB-D 转成 networkx 图：图像四周先扩 `extrapolation_thickness` 像素边框；每个像素一个节点 `(x, y, -depth)`（附 color/disp），相邻像素（右、下）连边形成规则四连通网格；由内参算出 `hFov/vFov`。

**(2) `mesh.tear_edges()`** —— **撕裂边**：视差差超过 `depth_threshold` 的相邻像素断开连接，模拟前景遮挡造成的深度不连续；再清理"悬空边"（前后都被断开的像素）。被断开的节点记录 `near/far` 邻接关系 —— 这就是 **Layered Depth（分层）** 的来源：**同一像素位置可叠加多个深度层**。

**(3) `mesh.generate_init_node()`** 做连通分量分析、剔除过小的连通块，建立「像素 → 节点」的 `info_on_pix` 映射；随后由 `reassign_floating_island`（重挂游离层）、`group_edges`（边缘分组）、`remove_dangling`（去悬空）、`fill_missing_node`、`remove_redundant_edge` 等把网格整理到可补全的状态。

**(4) 边界外推** —— `mesh_tools.extrapolate()` 对 **8 个方向**（上/下/左/右 + 四个对角）依次外推：每个方向构造待补全 `mask` 与已知 `context`，调深度网与颜色网幻觉填充画外区域，再把新节点与边并回全局 mesh。这是相机大幅移动时不露黑边的关键。

**alpha 语义码** —— 顶点色的第 4 列是全项目**唯一贯穿全链的全局约定**，标记顶点来源：**1** = 原始平坦、**2/3** = 第 1/第 2 轮补全新增、**4** = 撕裂遮挡处的远层（far）、**5** = 边框外扩。下游多处依赖它：减面只把 alpha=1 当作"平坦"、前端查看器按 alpha 分图层、限幅测量以"是否存在 alpha=5"判断文件是否外推过。

### 3.5 Context-aware 逐层补全

对被撕裂的深度边缘（即前景遮挡产生的"洞"），`mesh.context_and_holes()` 构造补全数据集：`context_ccs`（已知上下文连通块）、`mask_ccs`（待补孔洞）、`erode_context_ccs`（腐蚀后的上下文边界）、`edge_ccs`（深度边缘连通块）及各自的扩展版本。随后由 `mesh.DL_inpaint_edge()` 编排**三网络依次补全**：

| 网络 | 类 | 输入通道 | 结构 | 输出 |
|---|---|---|---|---|
| 边缘补全 | `Inpaint_Edge_Net` | 7 (rgb, disp, edge, context, mask) | spectral_norm + InstanceNorm + 8×ResnetBlock | 1 通道边缘 |
| 深度补全 | `Inpaint_Depth_Net` | 4 (depth, edge, context, mask) | **PartialConv** U-Net，7 层 | 1 通道深度 |
| 颜色补全 | `Inpaint_Color_Net` | 6 (rgb, edge, context, mask) | PartialConv U-Net，7 层 | 3 通道 RGB |

解耦顺序是**边缘 → 深度 → 颜色**：先补出边缘连通性让前后景正确衔接，再补深度，最后补颜色。技术核心是 **PartialConv（部分卷积）**：卷积只在有效（非 mask）区域计算、并按有效像素数归一化，使网络只能从已知区域推断孔洞。全部 `torch.no_grad()` 推理，输入先 `add_border` 补齐到 128 的倍数。

**两轮补全**：第 1 轮用 `background_thickness`/`context_thickness`（20/40），第 2 轮用 `background_thickness_2`/`context_thickness_2`（10/20）。同一套函数按 `inpaint_iter` 切换参数集，第 2 轮的 `depth_edge_dilate` 归零；颜色细化 `refine_color_around_edge` 只在第 1 轮末尾执行。

### 3.6 尾部处理链与导出

仅当 `save_ply: True` **且** `ply_binary: True` 时启用（把 `save_ply` 置 False 会**同时关掉整条链**——减面、精确补面、UV 导出全部不做，而不只是"不落盘"）。顶点数组写完后依次执行：

**(1) 减面 `mesh.apply_mesh_subsample()`** —— 平坦区块代表点降采样（非 QEM / 边坍缩）：以 `ply_subsample` 为 stride，平坦区每个 stride×stride 块合并为 1 个代表顶点（组内几何与 RGB 取均值、alpha 保持恒定）；面靠索引重映射 + 退化面过滤自然减少。**三重保护**确保不误合：① alpha≠1 的像素所在块；② 平坦区内部 log 深度梯度超过 `ply_gradient_threshold` 的块（防止跨深度台阶合并出斜三角）；③ 保护块再按 `ply_protect_dilate` 膨胀若干层（护住轮廓过渡带）。

**(2) 精确补面 `mesh.fill_open_cells_precise()`** —— 对"四角顶点齐全、但两条对角都不存在"的单位格补桥接对角，修复减面后的细格空洞与撕裂黑线。带**同表面守卫**：四角视差跨度超过 `depth_threshold` 时不补，保证绝不跨大撕裂连平。无空洞场景补面数为 0。

**(3) 双 PLY 与 UV 导出** —— `export_uv_textured_ply.py` 消费同一份最终数组（verts/colors/faces + 原图 RGB），产出 **25B 顶点块 + 13B 面 + 内嵌 PNG** 的单文件自包含 UV PLY。流程：撕裂边几何平滑（`smooth_fg_edge_verts()`，由 `uv_edge_smooth_iters` 控制，0 即关闭并作为字节级回归基线）→ 构建 UV + tex_mask → 受控烘焙前景纹理 → 写出。其中 **tex_mask 撕裂带**以**视差跳变集**（真正的撕裂轮廓，与 `tear_edges` 同判据同阈值）为基准膨胀 `uv_tex_mask_radius` 圈，带内顶点禁用纹理、改走逐顶点色，遮盖「边平滑位移后 UV 采到轮廓另一侧」的亚像素错位。基准的选取很关键，两个看似合理但都不对的候选：**整个 far 区域**（被遮挡主体的每个像素都带一份后层，会让整块主体掉出纹理）；**far 区域的边界**（它含两条轮廓 —— 外圈是前景/背景交界即真撕裂，内圈是补全区与原始背景的交界，那里深度连续、不是撕裂，色差由受控烘焙负责）。实测 far 边界里只有 52% 落在真撕裂上，那 48% 是白丢的清晰度；换成视差跳变集后带面积再降约 40%，且护住率从 94.7%/98.5% 升到 100%。**受控烘焙**只替换"有顶点覆盖且管线确实改过色"的像素，其判据用**面积平均**降采样做参考（用 NEAREST 会因 4× 抽取的混叠把大量微差区域误判为改色），替换内容与掩膜均用**双线性**放大（NEAREST 会在低 `longer_side_len` 下显出与工作像素同宽的方块）。UV 导出返回平滑后的顶点、legacy PLY 用它写出，**两份 PLY 几何逐位一致**。整条链纯 numpy + Pillow，无 GPU、不用 `np.linalg`；另有离线入口 `export_uv_from_ply()` 与 CLI。

**(4) 读回** —— `mesh.read_ply()` 自动识别 binary / ASCII，返回 `(verts, colors, faces, H, W, hFov, vFov)`。

### 3.7 相机轨迹与视频渲染

`mesh.output_3d_photo()` 基于 **vispy（OpenGL）**：`mesh.Canvas_view` 建立 `SceneCanvas` + 透视相机（FOV 由 PLY 中存的 vFov 换算）+ `visuals.Mesh`（带顶点色）。对 `traj_types` 的每条轨迹逐帧：

1. 由目标位姿算相对位姿 `rel_pose = inv(tp · inv(ref_pose))`，经 `transforms3d` 转轴-角后对相机 `rotate` + `translate`；
2. **dolly-zoom** —— 保持焦平面宽度 `plane_width` 不变，按新深度动态改 FOV `new_fov = 2·arctan(plane_width / |new_mean_loc_depth|)`，复现"希区柯克式"推拉变焦；
3. `render()` 出帧 → `anti_flickering` 时以 **3× 超采样**渲染 + 高斯模糊 + `INTER_AREA` 降采样（抑制逐帧闪烁）→ 裁剪 `anchor` / `border` / `crop_border`；渲染后**反向复位**相机进入下一帧。

所有帧用 moviepy `ImageSequenceClip` 以 `fps` 编码为 MP4。默认 4 条轨迹：`double-straight-line` → `dolly-zoom-in`（FOV 联动的电影感推拉变焦）、`double-straight-line` → `zoom-in`（直线推进）、`circle` → `circle`（圆周环绕）、`circle` → `swing`（左右摆动）。

---

## 四、算法要点

1. **管线骨架** —— 深度 → LDI 撕裂分层 → 逐层补全 → 减面 → 双 PLY → 渲染，每一步都落盘可查（→ 见 二）。
2. **分层表示 + alpha 语义码** —— 同一像素可叠加多个深度层，用 alpha 码（1/2/3/4/5）标记来源；这个约定贯穿建网、减面、导出直到前端查看器（→ 见 3.4）。
3. **一个视差阈值贯穿 5 处** —— `depth_threshold` 同时是 ① 撕裂边判据 ② `group_edges` 的对角判据 ③ 撕裂边几何平滑的 `disp_tau` ④ 精确补面的同表面守卫 ⑤ 双边滤波的深度不连续检测阈值。同源同阈、改一处五处联动，是全项目最隐晦的一条（→ 见 3.3 / 3.4 / 3.6）。
4. **三网络解耦补全** —— 边缘 → 深度 → 颜色依次填充，全部基于 PartialConv，只从已知区域推断孔洞（→ 见 3.5）。
5. **双 PLY 同源** —— legacy 16B 与 UV 纹理 PLY 从同一份最终数组写出，几何逐位一致，便于直观对照（→ 见 3.6）。
6. **电影感渲染两件套** —— FOV 与深度联动的 dolly-zoom + 3× 超采样抗闪烁（→ 见 3.7）。
7. **后端选择的真实情况** —— 只有 DA-V2 是开箱可用的默认后端；MiDaS / BoostMonocularDepth 需自行补齐权重或外部仓库；三者全关则静默无输出（→ 见 3.1 / 3.2）。

---

## 五、项目目录与文件依赖

```
3d-photo-inpainting/
├── main.py                     # 唯一入口：读配置 → 选图 → 逐图编排五个阶段
│      └─► 依赖 utils / 深度后端 / bilateral_filtering / mesh / export_uv_textured_ply
├── argument.yml                # 全流程配置；无命令行参数，直接读此文件
├── download.py / download.sh   # 权重下载（.py 为交互式多镜像源，Windows 推荐）
├── DOCUMENTATION.md            # 上游原始文档（英文，仅描述原项目文件）
├── utils.py                    # get_MiDaS_samples / read_MiDaS_depth / path_planning
├── bilateral_filtering.py      # 深度图保边滤波预处理
├── networks.py                 # 三个补全网络（PartialConv）
├── mesh.py                     # 核心：create_mesh / tear_edges / write_ply / read_ply
│                               #       output_3d_photo / Canvas_view
├── mesh_tools.py               # mesh.py 的支撑：extrapolate / depth_inpainting 等
├── export_uv_textured_ply.py   # UV 纹理 PLY 导出（被 write_ply 内嵌调用，另有 CLI）
├── depth_anything_v2_utils.py  # DA-V2 封装（默认深度后端）
├── depth_anything_v2/          # DA-V2 官方模型代码：dpt.py / dinov2.py / util/
├── MiDaS/                      # 上游 MiDaS 后端（run.py / monodepth_net.py）⚠ 权重不在库中
├── visual_ply/                 # 纯前端 PLY 查看器（见 六）
├── checkpoints/ · image/       # 权重与输入图像（gitignore）
└── output/<图名>/              # depth · bilateral · mesh · video（gitignore）
```

依赖关系只有两条值得注意：`mesh_tools.py` 依附 `mesh.py`（提供外推、补全与地图/尺寸工具）；`export_uv_textured_ply.py` 被 `mesh.write_ply` 内嵌调用，但也可独立用 CLI 运行。其余模块都是被 `main.py` 单向调用的叶子。

---

## 六、前端交互渲染（visual_ply）

`visual_ply/` 是**纯前端、file:// 双击即用**的 PLY 交互查看器：无服务端、无构建、无网络依赖，浏览器 File API 直读磁盘 PLY，本地 three.js r147 (UMD) 渲染。三代 PLY 同时可读：老 16B 顶点色、UV 纹理 PLY（25B 顶点块 + 内嵌 PNG）、以及多 submesh 双纹理格式。

```bash
start visual_ply/index.html     # Chrome / Edge / Firefox 均可
```

页面内选 `output` 目录（或把 `.ply`/文件夹直接拖进窗口），选好后自动进入渲染界面并加载第一个 PLY，顶部下拉菜单可切换其余文件；`<name>.ply` 与 `<name>_uv.ply` 放在一起可直观对照纹理与顶点色的差异。交互上：拖拽 = 陀螺仪式轨道旋转视差（主交互，前景与背景围绕对焦平面反向移动）、Shift+拖拽 = 相机平移、滚轮 = FOV 偏移 ±3°、`R` 复位；「图层」按 alpha 分桶开关（1 原图 / 4 遮挡修补 / 5 外推边界 / 其余为补绘层），「语义」按 alpha 着色做调试视图，「视角」在安全 / 自由两种模式间切换。

**核心策略**

- **file:// 三红线** —— 经典 `<script>` 按序引入（不用 ES Module）、数据走 File API（不用 fetch）、不用 Web Worker（分片解析，每片让出主线程）。
- **色彩链统一在 linear 域** —— 顶点色在解析期做 sRGB→linear LUT，纹理用 `sRGBEncoding` 让 GPU 采样时自动解码，渲染器输出 sRGB；避免灰/暗与双重编码。
- **材质按属性四分支降级** —— UV + 顶点色 + alpha 走 `ShaderMaterial`（撕裂带 tex_mask=0 时改走逐顶点色，并用 `fwidth` 做约 3px 抗锯齿）；仅有纹理走 `MeshBasicMaterial(map)`；仅有顶点色走 `vertexColors` 兜底；都没有则用灰色。所有材质 `DoubleSide`（2.5D 网格背面可见）。
- **旋转限幅自适应** —— 加载时从 mesh 自身单遍测量外推边界超框宽度、近远深度杠杆臂与画幅宽高比，推出每轴限幅与灵敏度，不再写死 ±8°；无 alpha=5 的未外推文件回退到固定值。安全模式还会用渲染探针二分探测四角是否露底，只收紧不放宽；自由模式则放开 yaw 360°。

---

## 七、使用注意事项

**运行**

```bash
python download.py        # 首次：交互式下载权重（可选 HuggingFace / hf-mirror 等源）
python main.py            # 跑全流程。无命令行参数，配置一律改 argument.yml
                          # 多图时会提示按编号选择（0 = 全部处理）；
                          # 也可在 argument.yml 设 specific 指定单张以跳过交互
start visual_ply/index.html
```

**权重与后端可用性**

- `checkpoints/` 当前有 3 个补全网络权重（`edge-` / `depth-` / `color-model.pth`）以及 `depth_anything_v2_vits.pth`、`_vitb.pth`。
- **`MiDaS/model.pt` 不在库中**（可用 `python download.py` 获取）；**`BoostingMonocularDepth/` 目录不存在**（需自行 clone）。这两个后端当前开箱即失败，`argument.yml` 里也都已置 `False`。
- 三种后端**全关不会回退**，只会静默不产出深度文件、在后续步骤报错。遇到"找不到深度图"先查这三个开关，并确认 `depth_anything_encoder` 与 `depth_anything_ckpt` 规格一致。

**环境**

- Windows 11 + Git Bash 已验证可用。`boostmonodepth_utils.py` 依赖 `os.system('cd ... && python run.py')`，跨平台时注意路径分隔符与 shell 差异；`download.sh` 是 Linux 脚本，Windows 下建议直接用 `download.py`。
- 远程服务器无显示时需设 `offscreen_rendering: True` 并配好 EGL，否则 vispy 建不出 OpenGL 上下文。
- 原始依赖 PyTorch 1.4 / Python 3.7 / vispy 0.6.4；当前已在 Python 3.10 + PyTorch 2.x 上验证兼容。DA-V2 额外只需要 `torchvision`，DINOv2 代码自包含。

**性能与调参**

- `sparse_bilateral_filtering` 是纯 numpy 双层循环，大图耗时显著，是主要 CPU 瓶颈（图操作已有 `cynetworkx` 加速，滤波本身没有），可直接调小 `sparse_iter` 与 `filter_size`。
- **DA-V2 每张图都会重新加载一次模型**；多图批处理时可改为在 `main()` 里加载一次后复用。`max_depth_edges`（60）减小可加速但可能漏掉小的遮挡边缘；`anti_flickering` 开启时像素量约 9 倍（3× 超采样）。
- **`disp_rescale`** 是控制视差幅度最关键的一档，越小景深越"平"。注意三处默认值不同：`read_MiDaS_depth` 函数签名 10.0、`main.py` 调用处 3.0、`argument.yml` 实际 **0.8**（DA-V2 输出动态范围远大于 MiDaS，故大幅调低）。
- **`depth_anything_disp_gamma`** 为 DA-V2 专用，`<1` 压缩高端视差值，越小越"平"、越大越"深"；置 `1.0` 完全关闭动态范围压缩。
- **`crop_border`** 可按上/左/下/右比例裁掉外推边界露出的一圈。

---

## 附录 A：配置参数速查（argument.yml）

> 分区与 `argument.yml` 内的注释分区一一对应，每项的「取值影响」以该文件内注释为准。

**0 路径与基础 / 1 补全网络权重**

| 参数 | 值 | 作用 |
|---|---|---|
| `src_folder` | `image` | 输入图像目录（唯一的真实输入目录） |
| `img_formats` | 3 项 | 输入后缀列表；⚠ 必须是列表，写成字符串会逐字符迭代、匹配不到图片 |
| `specific` | `''` | 非空则只处理该图名（**不含扩展名**），跳过交互选择 |
| `depth_folder` · `mesh_folder` · `video_folder` | `depth`/`mesh`/`video` | ⚠ **在主流程中不生效** —— 每图实际路径是 `output/<图名>/{depth,bilateral,mesh,video}`，由 `main.py` 拼接 |
| `depth_format` | `.npy` | 须含 `npy`，且与深度后端写盘格式一致 |
| `gpu_ids` / `offscreen_rendering` | `0` / `False` | ⚠ `gpu_ids` 须为 int 且 ≥ 0，否则**静默退回 CPU**；无显示环境改 True 走 EGL |
| 三个 `*_model_ckpt` | `checkpoints/*.pth` | 边缘 / 深度 / 颜色三个补全网络的权重，缺一不可 |

**2 阶段 1：深度估计**

| 参数 | 值 | 作用 |
|---|---|---|
| `use_depth_anything` | `True` | ← **当前实际生效的后端** |
| `use_boostmonodepth` / `require_midas` | False / False | 优先级 BoostMono > DA-V2 > MiDaS；三者全关**无回退**，静默无深度产出 |
| `depth_anything_ckpt` · `depth_anything_encoder` | `.../depth_anything_v2_vits.pth` · `vits` | 两者规格必须一致（代码内默认 encoder=`vitl`，删键会退回而出错） |
| `depth_anything_input_size` | `392` | ★ 深度细节的唯一有效旋钮。⚠ 拟合**短边**，实际网络张量 ≠ 此值（例：350 时 1024×768 实际输入 462×350）；非 14 倍数被静默圆整（代码内默认 518） |
| `depth_anything_output_long_side` | `0` | 存盘深度图长边；`0` = 跟随 `longer_side_len`。⚠ 不改 mesh 的**分辨率**，但改 mesh 的**内容**（实测 384 vs 960 → 93640 vs 95933 顶点） |
| `depth_anything_disp_gamma` | `0.5` | 两步动态范围压缩：98 分位裁剪 + `disp^gamma`；1.0 = 关闭 |
| `MiDaS_model_ckpt` | `MiDaS/model.pt` | 休眠键（仅 `require_midas` 为 True 时求值）；文件不在库中 |

**3 阶段 2：深度后处理**

| 参数 | 值 | 作用 |
|---|---|---|
| `longer_side_len` | `384` | 工作网格长边分辨率 |
| `disp_rescale` | `0.8` | ★ 视差归一化上限，**景深感主开关**。三处默认值不同：签名 10 / `main.py` 3.0 / 本文件 0.8。⚠ 调小会扩大 `max(disp,0.05)` 造成的「全平背景」 |
| `sparse_iter` / `filter_size` | `3` / `[7,5,3,5,5]` | 迭代数与逐轮窗口（实际只用到前 3 项 7→5→3）；⚠ `sparse_iter` ≤ `len(filter_size)`，且每项须为奇数 |
| `sigma_s` / `sigma_r` | `4.0` / `0.5` | 双边滤波的空间 / 值域高斯 |

**4 阶段 3：LDI 建网与逐层补全**

| 参数 | 值 | 作用 |
|---|---|---|
| `depth_threshold` | `0.05` | **一个阈值贯穿 5 处**：撕裂判据 + `group_edges` 对角判据 + 补面同表面守卫 + 撕裂边平滑 `disp_tau` + 双边滤波不连续检测 |
| `extrapolate_border` / `extrapolation_thickness` | `True` / `15` | 8 方向边界外推 / 画布外扩边距（⚠ 后者即使前者为 False 也照常生效） |
| `background_thickness(_2)` / `context_thickness(_2)` | `20`/`10` · `40`/`20` | 第 1 / 第 2 轮补全的孔洞与上下文厚度；⚠ `context_thickness=0` 会**跳过整个修复流程** |
| `depth_edge_dilate` / `_2` | `8` / `5` | 上下文腐蚀起始宽度 / 路径裁剪与膨胀迭代 |
| `max_depth_edges` | `60` | 深度边缘数上限；⚠ `0` = 不限制（不是全删） |
| `ext_edge_threshold` / `redundant_number` | `0.002` / `12` | 边缘网络输出二值化阈值 / 冗余边阈值 |
| `repeat_inpaint_edge` · `log_depth` | `True` · `True` | 边缘补全多跑 2 轮以延长短边 / 在对数深度域补全 |
| `largest_size` | `768` | **颜色补全 patch 的目标缩放尺寸**（只作用于颜色网，深度/边缘网用硬编码 `unit_length=128`） |
| `color_refine_iter` | `30` | 边缘颜色细化的 BFS **环数**（不是像素数；代码内默认 5） |

**5 阶段 4：PLY 输出与减面**

| 参数 | 值 | 作用 |
|---|---|---|
| `save_ply` / `ply_binary` | `True` / `True` | 尾部处理链的两个 gate；`save_ply=False` 会**同时禁用减面、精确补面、UV 导出** |
| `load_ply` | `False` | 只影响渲染阶段取数来源（读盘 vs 内存），**不影响** `write_ply` 是否执行 |
| `face_mode` | `quad` | quad = 每格 2 三角（面数约半）；fan = 传统 4-fan 回退 |
| `ply_subsample` | `3` | 平坦区块降采样 stride；1 = 关闭（全分辨率基线） |
| `ply_gradient_threshold` / `ply_protect_dilate` | `0.02` / `3` | log 深度梯度保护阈值 / 保护块膨胀层数 |

**6 阶段 5：UV 纹理 PLY 导出**

| 参数 | 值 | 作用 |
|---|---|---|
| `uv_export` | `True` | UV PLY 总开关（关掉可做 legacy-only 对照运行） |
| `uv_tex_maxlen` / `uv_edge_smooth_iters` | `1024` / `2` | 内嵌纹理长边上限 px（0=原图）/ 撕裂边平滑迭代数（0=字节级回归基线） |
| `uv_tex_mask_radius` | `2` | 撕裂边保护带半径（工作像素）；带内顶点改走逐顶点色以遮盖亚像素错位。调大→遮盖更稳但轮廓一圈更糊；0=关闭 |
| `uv_extrapolation` / `uv_edge_smooth_wall` | `60` / `0` | 前者在 UV 映射中代数相消（取值不影响结果）/ 后者**当前未接线、不生效**（v4.1 预留键位） |

**7 阶段 6：相机轨迹与视频渲染**

| 参数 | 值 | 作用 |
|---|---|---|
| `fps` / `num_frames` | `30` / `60` | 时长 = `num_frames/fps`；`num_frames` 同时决定 circle 轨迹的角步长 |
| `traj_types` | 4 项 | 只认 `straight-line` / `double-straight-line` / `circle`（写错会 `UnboundLocalError`） |
| `x_shift_range` · `y_shift_range` · `z_shift_range` | 各 4 项 | 每帧相机平移量 —— **调相机运动幅度的唯一入口** |
| `video_postfix` | 4 项 | ⚠ 双重语义：输出文件名后缀，且**含 `dolly` 子串时才启用 dolly-zoom 相机** |
| `anti_flickering` | `True` | 3× 超采样抗闪烁 —— 代价是**像素量约 9 倍**（不是 3 倍） |
| `crop_border` | `[0.03,0.03,0.05,0.03]` | 渲染后裁边，⚠ 顺序为 **[上, 左, 下, 右]**（非 CSS 顺序）；四项全 0 则整段跳过 |

> ⚠️ `traj_types`、`x_shift_range`、`y_shift_range`、`z_shift_range`、`video_postfix` 这五个列表**长度必须相等**且逐项一一对应（`utils.get_MiDaS_samples` 内有断言），否则直接报错。
>
> 上游遗留的死键 `inference_video` 与 `discount_factor` 已从 `argument.yml` 中删除（全仓库零代码引用）。其余未列出的键为上游原始参数，本仓库未改动其语义。

# 在 3D-Photo-Inpainting 中接入 Depth Anything V2 的技术方案

> 本文件为**技术方案文本**，不包含代码实施。配套项目分析报告见 `项目分析报告.md`。

---

## 〇、方案目标与原则

- **目标**：在现有 MiDaS 深度估计链路基础上，新增 Depth Anything V2（官方原始仓库 ViTS/B/L）作为一个**可选项**。
- **原则**：不启用时，原 MiDaS 链路行为 **100% 不变**；改动最小侵入、可回退。
- **已确认的决策**：
  - 模型来源：**官方原始仓库** `DepthAnything/Depth-Anything-V2` 的 ViTS/ViTB/ViTL（非 HuggingFace transformers 版）
  - 调用方式：`DepthAnythingV2` 模型类 + `load_state_dict`（官方 DPT 网络）
  - 权重获取：**本地路径**（方案里写清下载指引，不代下载）
  - 输出语义：相对 depth（近小远大），**需取倒数转成 disparity**

---

## 一、核心结论：必须先理解的关键差异

| 维度 | 现有 MiDaS | Depth Anything V2 (官方 ViTS/B/L) |
|---|---|---|
| **磁盘存的是什么** | **disparity（视差，近大远小）** | 我们要让它也存 disparity（需主动转换） |
| **模型直接输出语义** | 相对 disparity（近大远小） | **相对 depth（近小远大，值越大越远）** —— 方向相反！ |
| **反转 depth=1/disp 在哪** | `utils.py:951` `read_MiDaS_depth` 统一做 | 不变（只要我们存 disparity） |
| **归一化** | `read_MiDaS_depth` 做 min-max，绝对尺度无关 | 同左，所以只需保证**单调方向**正确 |
| **模型加载方式** | `MonoDepthNet(path)` 直接在构造函数 `torch.load` | `DepthAnythingV2(**cfg)` + `load_state_dict(torch.load(.pth))` |
| **推理 API** | `model.forward(tensor)`，需自己预处理 | `model.infer_image(cv2_image, input_size)` —— **内部自带预处理** |
| **device 控制** | MiDaS `run.py:25` 内部自定 `cuda/cpu`，**不收外部 device** | 官方 `dpt.py` 内部硬编码 `cuda/mps/cpu`，**也不收外部 device** —— 需修正 |
| **依赖** | torch + torchvision | torch + torchvision + **DINOv2 模块（仓库自带代码）** |

**最关键的一点**：Depth Anything V2 输出"近小远大"的相对深度，而本项目的 `read_MiDaS_depth`（utils.py:941-953）会无差别地 `depth = 1/disp`。所以**必须在写入 .npy 前把 DA-V2 的输出取倒数转成 disparity（近大远小）**，否则整张深度图前后景会反转，3D 效果完全错误。

---

## 二、改动范围（最小侵入，不影响 MiDaS）

### 改动文件清单
1. **新增** `depth_anything_v2/` 目录 —— 从官方仓库原样拷入模型代码（`dpt.py / dinov2.py / dinov2_layers/ / util/`），不改动其结构
2. **新增** `depth_anything_v2_utils.py` —— 仿 `boostmonodepth_utils.py` 的封装，提供 `run_depth_anything()` 入口
3. **修改** `main.py` —— 在深度估计分支加一个 `elif`，import 加一行
4. **修改** `argument.yml` —— 新增 4 个配置项（默认关闭，不影响原行为）
5. **修改** `requirements.txt` —— 显式补 torch / torchvision（DA-V2 依赖 torchvision 做 Compose 变换）

### 不改动的部分（保持 MiDaS 链路完全不变）
- `MiDaS/` 整个目录 ❌ 不动
- `utils.py:read_MiDaS_depth` ❌ 不动（关键！复用它的 disp→depth 反转）
- `boostmonodepth_utils.py` ❌ 不动
- `bilateral_filtering.py` / `mesh.py` / `mesh_tools.py` / `networks.py` ❌ 全不动

---

## 三、详细实现步骤

### 步骤 1：放入官方模型代码（`depth_anything_v2/`）

从 `https://github.com/DepthAnything/Depth-Anything-V2` 的 `depth_anything_v2/` 目录原样拷贝：

```
depth_anything_v2/
├── __init__.py          # 新增空文件，使其可作为包被 import
├── dpt.py               # DepthAnythingV2 主模型 + DPTHead + infer_image
├── dinov2.py            # DINOv2 encoder
├── dinov2_layers/       # DINOv2 底层模块（含 __init__.py）
│   ├── __init__.py
│   ├── block_layers.py
│   ├── patch_embed.py
│   ├── layer_scale.py
│   └── mlp.py
└── util/                # DPT 工具（含 __init__.py）
    ├── __init__.py
    ├── blocks.py        # FeatureFusionBlock, _make_scratch
    └── transform.py     # Resize, NormalizeImage, PrepareForNet
```

**唯一需要的微调**：官方 `dpt.py` 的 `image2tensor()` 内部硬编码了 `DEVICE = 'cuda' if torch.cuda.is_available() else ...`，且不接收外部 device。为了让它能用 main.py 统一管理的 device（包括指定的 `gpu_ids`），需要给 `DepthAnythingV2` 加一个 `self.device` 属性，让 `image2tensor` 和 `infer_image` 用 `self.device` 而非硬编码。在 `depth_anything_v2_utils.py` 加载模型时设置 `model.device = device`，并对 `dpt.py` 做一处替换（把硬编码 DEVICE 换成 `getattr(self, 'device', None) or <原逻辑>`）。

> 备选：完全不改 `dpt.py`，让 DA-V2 用它自己的 device 检测。但这样无法响应 argument.yml 的 `gpu_ids` 配置，且与三个补全网络可能不在同一卡上。**推荐做这一处微调。**

### 步骤 2：新建 `depth_anything_v2_utils.py`（核心封装）

仿照 `boostmonodepth_utils.py` 的职责，提供与 `run_depth` / `run_boostmonodepth` 同级的入口。函数签名与逻辑设计（**作为方案参考，非实施**）：

```python
import os
import cv2
import numpy as np
import imageio
import torch
from depth_anything_v2.dpt import DepthAnythingV2

# 四种规格的模型配置（来自官方 run.py）
_DEPTH_ANYTHING_V2_CONFIGS = {
    'vits': {'encoder': 'vits', 'features': 64,  'out_channels': [48, 96, 192, 384]},
    'vitb': {'encoder': 'vitb', 'features': 128, 'out_channels': [96, 192, 384, 768]},
    'vitl': {'encoder': 'vitl', 'features': 256, 'out_channels': [256, 512, 1024, 1024]},
}

def run_depth_anything(img_path, src_folder, depth_folder, ckpt_path,
                       encoder='vitl', device='cuda', input_size=518,
                       target_w=640):
    """单张图深度估计，输出格式与 MiDaS 链路完全兼容。

    关键：DA-V2 输出相对 depth（近小远大），这里取倒数转成 disparity（近大远小），
    并按 640 长边缩放后存 .npy，使 utils.read_MiDaS_depth 能无差别读取。
    """
    # 1. 加载模型
    cfg = _DEPTH_ANYTHING_V2_CONFIGS[encoder]
    model = DepthAnythingV2(**cfg)
    model.load_state_dict(torch.load(ckpt_path, map_location='cpu'))
    model.device = device                      # 注入 device（配合 dpt.py 微调）
    model = model.to(device).eval()

    # 2. 读图（注意官方要 BGR 的 cv2 图）
    raw_image = cv2.imread(img_path)
    h, w = raw_image.shape[:2]

    # 3. 推理 → 相对 depth（近小远大），numpy float32，原图尺寸
    with torch.no_grad():
        depth = model.infer_image(raw_image, input_size)   # (H, W) float

    # 4. ★核心转换：depth → disparity★
    #    depth 越大越远 → 取倒数后远处值小、近处值大 = MiDaS 的 disparity 语义
    disp = 1.0 / np.maximum(depth, 1e-6)        # 防止除零；与 read_MiDaS_depth 的 max(disp,0.05) 配合

    # 5. 按 640 长边缩放（与 MiDaS/BoostMono 保持一致，供后续 longer_side_len=960 二次缩放）
    scale = target_w / max(h, w)
    th, tw = int(round(h * scale)), int(round(w * scale))
    disp = cv2.resize(disp, (tw, th), interpolation=cv2.INTER_AREA)

    # 6. 写盘：存 disparity 的 .npy（read_MiDaS_depth 期望的格式）
    base = os.path.splitext(os.path.basename(img_path))[0]
    np.save(os.path.join(depth_folder, base + '.npy'), disp.astype(np.float32))
    # 可选：存一份可视化 PNG（复用 MiDaS_utils.write_depth 做 min-max 归一化）
    from MiDaS.MiDaS_utils import write_depth
    write_depth(os.path.join(depth_folder, base), disp, bits=2)

    # 释放显存
    del model
    torch.cuda.empty_cache()
```

**为什么这样设计（对应你最关心的差异点）**：
- **取倒数**（第 4 步）是整条适配的生命线。MiDaS 输出本身就是 disparity 不需要这一步，DA-V2 必须做。
- **缩放到 640 长边**（第 5 步）是为了与 `main.py:99` 的 `frac = longer_side_len(960) / max(H,W)` 配合，让深度图分辨率与原 MiDaS 链路一致，避免形状跳变。
- **存 .npy 的 disparity**（第 6 步）使得 `utils.read_MiDaS_depth`（utils.py:942-951）无需任何改动即可正确工作：它会 `1/disp` 反转回 depth，方向正确。
- 绝对数值范围无所谓，因为 `read_MiDaS_depth` 内部会 min-max 归一化。

### 步骤 3：修改 `main.py`（两处）

**改动 A：import**（顶部 import 区）

```python
from depth_anything_v2_utils import run_depth_anything
```

**改动 B：深度估计分支**（main.py:87-91 的 if/elif）

```python
if config['use_boostmonodepth'] is True:
    run_boostmonodepth(sample['ref_img_fi'], config['src_folder'], depth_dir)
elif config.get('use_depth_anything', False) is True:          # ★新增分支★
    run_depth_anything(
        sample['ref_img_fi'], config['src_folder'], depth_dir,
        ckpt_path=config['depth_anything_ckpt'],
        encoder=config.get('depth_anything_encoder', 'vitl'),
        device=str(device),
        input_size=config.get('depth_anything_input_size', 518),
        target_w=640,
    )
elif config['require_midas'] is True:
    run_depth([sample['ref_img_fi']], config['src_folder'], depth_dir,
              config['MiDaS_model_ckpt'], MonoDepthNet, MiDaS_utils, target_w=640)
```

**优先级顺序说明**：`boostmonodepth > depth_anything > midas`。三者互斥（elif）。默认 `use_depth_anything: False`，所以**不开启时行为与现在 100% 一致**，MiDaS 链路完全不受影响。

**分支之后的代码（main.py:93-110）完全不需要改**：
- 第 94 行 `'npy' in depth_format` 读 `.npy` —— DA-V2 也存 `.npy`，兼容 ✓
- 第 99 行按 `longer_side_len` 二次缩放 —— DA-V2 的 640 长边会被缩到 960，兼容 ✓
- 第 110 行 `read_MiDaS_depth(...)` —— 读 disparity、反转 —— DA-V2 存的就是 disparity，兼容 ✓

### 步骤 4：修改 `argument.yml`（新增配置，默认关闭）

在文件末尾追加：

```yaml
# ── Depth Anything V2 (可选深度后端，默认关闭) ──
use_depth_anything: False
depth_anything_ckpt: checkpoints/depth_anything_v2_vitl.pth   # 本地 .pth 权重路径
depth_anything_encoder: vitl                                   # vits / vitb / vitl
depth_anything_input_size: 518                                 # 推理输入尺寸（必须 14 的倍数）
```

切换示例：
- 显存紧张：`depth_anything_encoder: vits`，ckpt 指向 `depth_anything_v2_vits.pth`（约 10MB）
- 平衡：`vitb`（约 50MB）
- 最佳质量：`vitl`（约 330MB）

### 步骤 5：更新 `requirements.txt`

确认/追加（DA-V2 依赖）：
```
torch
torchvision
```
（项目原本就隐式依赖 torch/torchvision，DA-V2 复用 torchvision 的 `Compose`。无需 transformers —— 因为我们用的是官方原始仓库而非 HF 版。）

---

## 四、权重下载指引（方案里写清楚，不代下载）

从官方 HuggingFace 下载对应规格的 `.pth`，放到 `checkpoints/` 目录：

| 规格 | 下载地址 | 大小 | 适用场景 |
|---|---|---|---|
| vits | `https://huggingface.co/depth-anything/Depth-Anything-V2-Small/resolve/main/depth_anything_v2_small.pth` | ~10MB | 低显存 / 快速预览，改名为 `depth_anything_v2_vits.pth` |
| vitb | `https://huggingface.co/depth-anything/Depth-Anything-V2-Base/resolve/main/depth_anything_v2_base.pth` | ~50MB | 平衡 |
| vitl | `https://huggingface.co/depth-anything/Depth-Anything-V2-Large/resolve/main/depth_anything_v2_large.pth` | ~330MB | 最佳质量，推荐 |

> 注意：官方仓库的 `.pth` 文件名是 `depth_anything_v2_small/base/large.pth`，需重命名为 `depth_anything_v2_vits/vitb/vitl.pth` 以匹配 `argument.yml`（或反过来调整 yml 路径，二选一）。下载方式可用浏览器、`wget`、或 `huggingface-cli download`。

---

## 五、你需要特别注意的关键点（汇总）

1. **★取倒数★（最重要）**：DA-V2 输出"近小远大"的 depth，必须在存盘前 `disp = 1/depth`，否则 `read_MiDaS_depth` 再做一次 `1/disp` 会把前后景反转。这是与 MiDaS（直接输出 disparity）最本质的区别。

2. **device 控制**：官方 `dpt.py` 的 `image2tensor` 硬编码 device、不收参数。要么改它用 `self.device`，要么接受它自作主张。推荐改（一处），以响应 `gpu_ids` 配置并与补全网络同卡。

3. **互斥分支**：现有是 `if boostmonodepth / elif midas`。新增 DA-V2 必须用 `elif` 插入，且**默认 False**，保证不开则不影响 MiDaS。注意三者优先级。

4. **输出尺寸约定**：DA-V2 按 640 长边存（与 MiDaS/BoostMono 一致），后续 main.py 会再缩到 `longer_side_len=960`。不要直接存原图大尺寸，否则形状变化可能影响 `frac` 缩放比例（虽不致命，但保持一致最稳）。

5. **`.npy` 存的是 disparity 不是 depth**：这是项目隐含约定（变量名 `disp_fi`）。DA-V2 的输出叫 depth，但我们要存的语义是 disp。命名上 `depth_anything_v2_utils.py` 内部变量要清楚区分（`depth` = 模型输出，`disp` = 存盘内容）。

6. **`read_MiDaS_depth` 完全不改**：它的 min-max 归一化会抹掉绝对尺度，所以无论 DA-V2 输出什么量纲，只要单调方向（disparity 近大远小）正确即可。这是适配能如此简洁的根本原因。

7. **依赖 torch/torchvision**：DA-V2 用 torchvision 的 `Compose/Resize`。requirements.txt 原本没列 torch（被隐式带入），建议显式补上。

8. **首次推理较慢 / 离线可用**：DINOv2 encoder 首次加载会下载 ViT 权重（若 `dinov2.py` 用 `torch.hub`）。但官方 `dinov2.py` 是**自包含**实现（不依赖 hub 下载），所以只要 `.pth` 在本地，完全离线可用。这点优于 HF transformers 路线。

9. **input_size 必须是 14 的倍数**（默认 518=14×37）：DA-V2 的 patch 化要求。`argument.yml` 暴露此参数，用户改时需注意。

10. **跨图复用模型**（进阶）：上面 `run_depth_anything` 每次重新加载模型，多图时会重复开销。可优化为在 `main()` 里加载一次、传入 `process_image`。但**初版建议先做"每次加载"的简单版**保证正确，验证 OK 后再优化（符合"最小侵入"原则）。

---

## 六、验证方法

1. **不启用时回归测试**：保持 `use_depth_anything: False`，跑一张图，确认输出与改动前完全一致（MiDaS 链路无影响）。
2. **启用后正确性测试**：设 `use_depth_anything: True, depth_anything_encoder: vitl`，跑同一张图，检查 `output/<图名>/depth/<图名>_depth.png` 的深度可视化——**前景应比背景"近"**（颜色/亮度方向正确，没有前后反转）。
3. **方向反转的快速判据**：如果 3D 视频里物体"凹进本该凸出的地方"，100% 是忘了取倒数。

---

## 七、实施清单（Checklist，供后续实施时逐项打勾）

- [ ] **A. 准备官方模型代码**
  - [ ] A1. 下载 `depth_anything_v2/` 目录（dpt.py / dinov2.py / dinov2_layers/ / util/）
  - [ ] A2. 新增空的 `depth_anything_v2/__init__.py`
  - [ ] A3. 微调 `dpt.py`：`image2tensor` 的 device 改为 `getattr(self, 'device', None) or <原逻辑>`
- [ ] **B. 准备权重**
  - [ ] B1. 下载所需规格 `.pth`（vits/vitb/vitl 任选）
  - [ ] B2. 放到 `checkpoints/` 并（按需）重命名
- [ ] **C. 编写封装**
  - [ ] C1. 新建 `depth_anything_v2_utils.py`，实现 `run_depth_anything()`（含取倒数 + 缩放 + 存盘）
- [ ] **D. 修改 main.py**
  - [ ] D1. 顶部加 `from depth_anything_v2_utils import run_depth_anything`
  - [ ] D2. 深度估计分支插入 `elif config.get('use_depth_anything', False)`（默认 False）
- [ ] **E. 修改 argument.yml**
  - [ ] E1. 末尾追加 4 项（use_depth_anything / ckpt / encoder / input_size），默认关闭
- [ ] **F. 修改 requirements.txt**
  - [ ] F1. 显式补 `torch` / `torchvision`
- [ ] **G. 验证**
  - [ ] G1. 回归测试（不启用，与改动前一致）
  - [ ] G2. 启用 DA-V2 跑一张图，确认深度方向正确
  - [ ] G3. 检查 3D 视频无前后反转

---

## 八、改动汇总表

| 文件 | 操作 | 说明 |
|---|---|---|
| `depth_anything_v2/` | 新增（拷贝官方代码） | 含 dpt.py/dinov2.py/dinov2_layers/util，加 __init__.py |
| `depth_anything_v2_utils.py` | 新增 | `run_depth_anything()`，含取倒数+缩放+存盘 |
| `main.py` | 改 2 处 | 顶部 import；深度分支加 elif（~6 行） |
| `argument.yml` | 改 1 处 | 末尾加 4 行配置（默认 False） |
| `requirements.txt` | 改 1 处 | 补 torch/torchvision |
| `MiDaS/*` `utils.py` `boostmonodepth_utils.py` 等 | **不改** | MiDaS 链路完全保留 |

净新增代码量约 60-80 行（含注释），改动集中、可回退。

---

*方案日期：2026-06-28*
*本文件仅为技术方案文本，不包含代码实施。*

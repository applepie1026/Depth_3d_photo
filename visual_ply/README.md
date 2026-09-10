# visual_ply — 3D Photo PLY 前端查看器（file:// 离线版）

> 纯前端 PLY 交互查看器：双击 `index.html` 即可使用，无需服务端、无需构建、无网络依赖。
> 详细技术方案见仓库根目录《PLY前端查看器重构方案.md》。

## 使用

1. **双击** `visual_ply/index.html`（Chrome / Edge 均可；Firefox 亦支持）。
2. 欢迎页点「选择文件夹」（或顶栏「打开文件夹」），选择项目的 `output` 目录；也可把 .ply 文件/文件夹直接拖进窗口。
3. 选好后**自动进入渲染界面**并加载第一个 PLY；用顶部 **PLY 下拉菜单**切换其它文件——选中即解析渲染。

## 交互

| 手势 | 桌面 | 触屏 | 效果 |
|---|---|---|---|
| 旋转视差（主交互） | 左/右键拖拽 | 单指拖拽 | 陀螺仪式轨道旋转，前景/背景围绕对焦平面反向移动 |
| 平移视差 | Shift+拖拽 | — | 相机平移（planeW 归一化，任何模型手感一致） |
| 缩放 | 滚轮 | 双指捏合 | FOV 相对初始值 ±3° |
| 复位 | `R` / 顶栏按钮 | 顶栏按钮 | 全部归零 |

「图层」按钮可按 alpha 图层开关（1=原图 / 4=遮挡修补 / 5=外推边界 / 其余=inpaint 第 N 层），默认全选。

## 目录

```
visual_ply/
├── index.html          经典 <script> 按序引入
├── css/style.css
├── js/ply-parser.js    分片异步 PLY 解析 + 坐标变换
├── js/scene.js         场景 / 相机 / letterbox / 渲染循环
├── js/interactions.js  平移 + 旋转 + 滚轮 + 复位
├── js/layers.js        alpha 图层分桶与过滤
├── js/measure.js       按模型测量旋转限幅/灵敏度（单遍几何扫描）
├── js/file-loader.js   选文件夹 / 多选 / 拖拽 三种入口
├── js/main.js          CONFIG + 装配 + rAF 循环
├── libs/three.min.js   three.js r147 UMD（本地 vendor）
└── README.md
```

## 说明 / 限制

- **file:// 三红线对策**：经典脚本（无 ES Module）、File API 读盘（无 fetch）、无 Worker（分片异步让出主线程）。
- **坐标变换**：解析时 `y=-y, z=-z`，与旧版 Flask 服务端一致；颜色直接用原始 sRGB 字节（r147 无输出色彩变换 = 旧版“sRGB→线性 + SRGB 输出”的净恒等），不做额外转换。
- **空洞抑制（旋转限幅按模型自适应）**：不再写死 ±8°——加载时 `js/measure.js` 从 mesh 自身单遍测量「抗旋转能力」并写入 `state.yawLimit/pitchLimit`：① alpha=5 外推边界相对原图画幅的超框宽度（每侧 p99，弱侧取 min）② 近/远深度杠杆臂（gap 驱动遮挡保守阻尼、lever 描述轨道视差远平面滑移）③ 画幅宽高比（yaw/pitch 逐轴独立）。限幅公式与标定常数见 `js/measure.js` 头注与 `CONFIG.CAL_K/CAL_O`；无 alpha=5（未外推文件，如 `extrapolate_border: False`）回退 `LIMIT_FALLBACK_DEG=8`。灵敏度随限幅自适应：`sens = limit / PX_FULL`（满摆≈300px），不再“拖 100px 打满”。材质 `CONFIG.MAT_SIDE` 为 `DoubleSide`（2.5D 网格背面可见）。图层过滤开关**不**联动重算限幅（保持加载时的测量值）。
- **交互修订（2026-09-06）**：拖拽改为主驱动旋转视差（陀螺仪），平移移至 Shift+拖拽并按 planeW 归一化，滚轮改为 FOV 度数偏移（±3°）——修复原常数在真实场景尺度下平移/缩放不可感知的问题。
- **Safari 桌面版**不支持 `webkitdirectory`，请改用“多选文件”或拖拽。
- 大文件（`longer_side_len` 提高后 PLY 可能 >100MB）解析期间 UI 不冻结；每张输入图对应一个 PLY（`output/<图名>/mesh/<图名>.ply`）。

## 验证记录（实施时）

- 解析对账：`output/moon/mesh/moon.ply` → 顶点 495,556 / 面 1,970,572 / H=W=640 / fov≈53.13°，与 header 一致（Node 数值校验）。
- 渲染正确性（headless Chromium 实测）：前视帧与 `output/moon/depth/moon_input.png` 相关性 0.947（水平镜像 0.31 / 垂直翻转 0.46），RGB 均值一致 → 不镜像 / 不倒置 / 颜色零转换正确。
- 三种交互视角（yaw=-8° / pitch=+8° / 平移）帧差显著，相机驱动正常。
- 图层面桶：moon.ply 存在 alpha ∈ {1,2,4,5}，面计数与分桶自洽；隐藏 alpha=1 后三角数 1,970,572 → 343,638。
- three.js r147 UMD：607,784 B，license 头正常，本地可用。
- 限幅测量对账（Python 离体重算同式）：moon.ply → d0=4.581 / 四边超框 p99≈14.5px / dFar(p99)≈20 → yaw=pitch 限幅 **5.20°**、sens≈0.017°/px；moon copy → **5.59°**、sens≈0.019°/px（`PX_FULL=300`）。
- 限幅测量在浏览器内跑通（headless Edge, file:// 加载 moon.ply）：`state.yawLimit/pitchLimit=5.199`、`yawSensDeg≈0.01733` 与离线一致；应用 pointer 拖拽中 `yawT` 被 smoothclamp 饱和到 ≈0.93×限幅（非旧 8°）；R 复位归零且限幅保持；控制台 0 报错。（真实手感/无洞目测需在实体浏览器复测。）

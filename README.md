# KKS Head Alignment

把 KKS（Koikatsu Sunshine）原生素体头模调成与 2D 参考图像素级对齐的自动化 3D 建模流水线。

A script-driven pipeline that fits KKS native head meshes to a 2D reference image using KKS native face sliders + KKABMX head bones, spline fields, orthographic texture baking and Blender headless rendering/export.

## 这个项目做什么

- 以 KKS 原生头部组件为底：`o_head`、`o_eyeline_up/low`、`o_eyebrow`、`o_sclera_L/R`、`o_iris_L/R`、`o_noseline`（保留 79+ 原生表情形态键）。
- 从参考图提取亚像素轮廓真值（头/耳外轮廓、眼白开合、睫毛、眉毛、唇线、双眼皮折痕）。
- 用 `numpy` / `scipy` 反解 KKS **52 项原生面部滑块** 与 **KKABMX 头部骨骼** 参数（最小二乘 / 样条场）。
- 正交光线投射反烘贴图（左右虹膜独立、睫毛/眉毛/唇线），Blender 无头渲染验收并导出 `.blend / .fbx / .glb`。
- 全程只输出独立的素体头模，不改动 `靓仔全套_*` 全身工程。

## 当前结果（v19）

| 指标 | 数值 |
|---|---|
| 正面轮廓误差 | 平均 5.76 px / 最大 14.49 px |
| 上眼睑 / 下眼睑 | 1.53 px / 2.06 px |
| 眉毛 / 嘴 | 1.03 px / 1.44 px |
| 侧面轮廓 | 平均 3.57 mm / 最大 14.67 mm |
| 下巴尖偏差 | −0.06 px |
| 颈部接缝漂移 | 0.235 mm |
| 保留形态键 | o_head=79, eyeline=26×2, eyebrow=33, sclera=25×2, noseline=60 |

导出物：8 个网格、7 个材质、6 张内嵌贴图、1 套蒙皮 389 骨（GLB 3.7 MB）。

![v19 overlay](docs/images/09_bald_head_v19_overlay_compare.png)

![v19 multiview](docs/images/12_bald_head_v19_multiview_and_expr.png)

## 延伸流水线：全身女仆 R5.1 → VRM 桌宠 / Somnia Studio

在同一套 KKS 原生骨骼与形态键模型上继续做了两条运行时输出，详见 `docs/liangzai_pipeline.md`：

- **VRM 1.0 导出修复**（`vrm/export_vrm_fixed.py`）：修复"MToon 启用后才扫贴图"导致的贴图丢失（灰白模型），以及继承自 Principled 的 Emission 导致的发白眼睛；导出 20 图 / 52 人形骨 / 13 表情 / 27 弹簧链的 VRM，可在 Ha-Gemi 桌宠（MateEngineX）中正常显示。
- **Somnia Studio KK mod 移植**（`somnia/export_liangzai_parts.py` + `LiangzaiModBuilder.cs` + `LiangzaiCardAssembler.cs`）：从 `.blend` 导出 8 个部件（外套裙装、前后发、白丝袜、兽耳、头饰、发带、尾巴）的网格/权重/贴图，Unity Editor 批处理打包为 `.zipu6`，通过 `KKModRegistry` 注册并在 `KKStudioFemale` 场景装配渲染。

![Somnia front](docs/images/20_liangzai_somnia_front.png)

![MateEngine fixed](docs/images/24_mateengine_fixed.png)

## 技术栈

- Python 3.12：`numpy`、`scipy`（样条/优化/最小二乘）、`Pillow`（轮廓提取与贴图）
- Blender 5.3（`bpy` 无头脚本：装配、材质、正交相机、渲染、导出）
- 数据格式：`.blend` / `.fbx` / `.glb`、JSON 参数、`.npz` 中间几何

## 目录

```
pipeline/   主流程脚本（见下方执行顺序）
data/       v19 参数快照（去敏）与头发弹簧物理配置
docs/images/ 自渲染验收图 + 终端核验截图
vrm/        VRM 导出修复脚本（环境变量取路径）
somnia/     Somnia Studio KK mod 导出与 Unity Editor 构建/装配脚本
```

主要脚本：

| 阶段 | 脚本 |
|---|---|
| 轮廓真值提取 | `extract_v9_truth_curves.py` / `extract_v9_side_truth.py` |
| KKS 滑块+骨骼求解 | `solve_kk_bald_head_v6.py` … `solve_kk_bald_head_v17.py` |
| 平滑形变场 | `optimize_v18_field.py` / `optimize_v18_warp.py` / `apply_v18_warp.py` / `optimize_v19_field.py` |
| 正交贴图反烘 | `bake_v9_ortho_textures.py` / `bake_v10_ortho_textures.py` / `bake_v18_ortho_textures.py` |
| Blender 装配 + 验收 + 导出 | `build_and_verify_v19_bald_head.py` |
| 闭环与驱动 | `run_v9_pipeline_driver.py` / `run_v9_closed_loop.py` / `run_v10_dual_closed_loop.py` |

## 运行前需要准备

脚本依赖你自己的项目目录，路径已全部改为环境变量，不再包含个人路径：

```powershell
$env:KKS_MODEL_DIR   = "X:\your\model\output"     # 放 .blend / 参数 JSON / endfield_renders
$env:KKS_REF_DIR     = "X:\your\refs"             # 参考图（头的素模型.jpeg、头模轮廓图.jpeg 等）
$env:CHARAKURU_WORK  = "X:\your\charakuru\work"   # Charakuru 的 work 目录（中间 .npz）
$env:PYTHON_EXE      = "C:\Path\To\Python312\python.exe"  # 可选，驱动脚本用
```

Python 依赖：

```
pip install numpy scipy Pillow
```

Blender 部分需要 Blender 5.3，且脚本会从 `%APPDATA%\Blender Foundation\Blender\5.3\scripts\addons` 加载 Charakuru 自带的 `character_material_bridge_user` 插件。

## 数据说明 / 不含什么

- 不含角色模型资产（`.blend` / `.fbx` / `.glb`）、参考人设图、材质包。
- 参数 JSON 与脚本均已去敏：无本机绝对路径、无用户名、无邮箱、无 token。
- `vrm/` 与 `somnia/` 脚本路径统一走环境变量占位（见 `docs/liangzai_pipeline.md`）。
- 图例为自渲染验收图。

## 许可

本仓库代码采用 MIT（见 `LICENSE`）。第三方工具（Charakuru、Blender、KKS 游戏资产）不在本许可范围内，使用时请遵守各自条款。

## 参考

- Charakuru（上游套件，Source-Available）：https://github.com/nanocle/Charakuru

# 本地 ComfyUI → 全身 3D 角色 → KKS 生态取骨骼/动作 → 桌宠与 Unity 双端复用流水线

把 2D 设定图做成带完整身体、原生骨骼与表情的 3D 角色，送进 KKS（Koikatsu Sunshine）生态里正常游玩、借用其中的动作库和骨骼系统，再把**带 KKS 骨骼的模型**导出到自改桌宠 Ha-Gemi（MateEngineX）与开源 Unity 项目 Somnia Studio 里复用。

## 端到端流程

```
本地 ComfyUI 出图（正/侧/背设定参考）
        ↓
Blender 5.3 全身建模（靓仔女仆_R5.1：53 网格 / 441 骨骼 / 51 材质 / 44 贴图 / 121 帧动作演示）
        ↓
进入 KKS 生态：原生 52 项面部滑块 + KKABMX 头骨 + 样条形变场对齐参考图；
              身体进游戏后直接借用 KKS 自带的动作库、骨骼、表情与物理来驱动角色
        ↓
把带 KKS 骨骼的模型搬出来
   ├─► VRM 1.0（52 规范人形骨 / 13 表情 / 27 弹簧链 / 20 贴图）→ Ha-Gemi 桌宠
   └─► Somnia Studio（开源 Unity）KK 类型 mod（8 部件 / .unity6 / .zipu6 / 角色卡）
```

## 已落地范围

![pipeline overview](docs/images/00_pipeline_overview.png)

### 流水线一览

| 步骤 | 做什么 | 关键产出 / 证据 |
|---|---|---|
| ① ComfyUI | 本地出角色设定图（正/侧/背参考） | 不依赖云端出图服务 |
| ② Blender 全身建模 | R5.1 全身女仆：53 网格 / 441 骨骼 / 51 材质 / 44 贴图 / 121 帧动作演示，保留 KKS 原生形态键 | 图 32、33（Blender 正面 + 动作帧） |
| ③ KKS 生态 | 52 项原生面部滑块 + KKABMX 头骨 + 样条形变场对齐；进游戏后直接借用 KKS 动作库/骨骼/表情/物理 | 图 31（KKS 人物卡） |
| ④ 带骨搬出 | `cf_j_*` 246 根 + IK 控制 + 私有发/尾/裙链，网格/法线/UV/4 骨权重/bindpose | `somnia/export_liangzai_parts.py` |
| ⑤ VRM 桌宠 | 52 规范人形骨 / 13 表情 / 27 弹簧链 / 20 贴图 → MateEngineX | 图 24（实机）、27、28（长门 VRM 审计） |
| ⑥ Somnia mod | 8 部件 → `.unity6` + `.zipu6`，`KKModRegistry` 注册，装配渲染 | 图 20–23（女仆）、29、30（长门） |
| ⑦ KKS 动作搬出 | KKS_Run01 / Run02 奔跑 → Unity Humanoid 130 曲线 14.67 s → `.unity3d` 自定义动作包装进 MateEngineX | 图 26（4 帧实际驱动） |

**① 全身建模（不只是脸）**

- R5.1 全身女仆：137 对象、53 网格、441 骨骼、51 材质、44 张已打包贴图；含服装（外套/裙/围裙/白丝袜）、前后发、兽耳、头饰、发带、尾巴。
- 骨骼混合 KKS `cf_j_*` 246 根 + IK 控制（`IK.Arm/Leg`、`MCH.*`、`Pole.*`） + 私有链（`R3.*` 发链、`Tail_01..06`、`Acc_*` 饰品、`Skirt_*` 裙摆）。
- 保留 KKS 原生形态键：`o_head` 79、`eyebrow` 33、`eyeline` 26×2、`sclera` 25×2、`noseline` 60。
- 121 帧动作演示（招手/眨眼/笑眼/抬膝，24fps，720×900，5.04s），由脚本生成并渲染验收。

**② KKS 生态借力（骨骼 + 动作）**

- 头部：`pipeline/` 里的轮廓真值提取 + 52 项原生滑块 + KKABMX 头骨 + 样条形变场联合求解。
- 身体/动作：角色在 KKS 中直接使用其自带动作库与骨骼/表情/物理系统，不手写动画。
- 带骨导出：从 `.blend` 与 KKS 工程提取网格、法线、UV、4 骨权重、KKS 骨骼层级与 bindpose。

**③ 搬出到桌宠与 Unity**

- VRM 1.0：`vrm/export_vrm_fixed.py`，修好 MToon 顺序与继承自发光两个导出 bug，实机在 MateEngineX 中颜色正常。
- Somnia Studio：`somnia/export_liangzai_parts.py` + `LiangzaiModBuilder.cs` + `LiangzaiCardAssembler.cs`，Unity Editor 批处理出 `.zipu6`，`KKModRegistry` 实测 8 部件注册、`warnings=0`、`ready=True`，装配后离线渲染四机位。

**④ KKS 生态动作搬出（Ha-Gemi 魔改版）**

- `mate_pet/export_kks_runs_fbx.py`：把 KKS 的 `f_hasiru_00_00_01` / `f_hasiru_00_01_01` 奔跑动作转成标准 Unity Humanoid T-pose + 动画 FBX（130 条曲线：RootT/Q + 28 条 Foot/Hand IK Goal + 95 肌肉 + 脚起点），Unity 里编译成 14.67 s 的 `KKS_Run01_Benpao1` / `KKS_Run02_Benpao2` 循环动画，打包 `.unity3d` 放进 `MateEngineX_Data/StreamingAssets/CustomDances/`。
- 自改桌宠 **Ha-Gemi 3D**（基于 DesktopGeminiGirl v1.5.11）：新增 3D 桌宠模式（MateEngineX 桥接）、VRM 1.0 五元音口型与音画同帧同步、Horon v3 长期记忆图谱；`mate_bridge/HaGemiMateBridge.cs` 用 Mono.Cecil 给 MateEngineX 打轻量补丁加载桥接 DLL，剥离本地 llama.cpp 后端；`models/` 里放 `Nagato_Qianxin.me` / `Nagato_Qianxin.vrm` / `Gemini_Phase5_Final.vrm`；`custom_dances/` 放上面那两个 KKS 动作包。
- 动作包验收（`diag_run_anim_v3.txt`）：Avatar `valid=True human=True humanScale=0.8887`，两段奔跑 `isHuman=True, len=14.67s, FootIK=TRUE`，逐帧输出 hips/knee/foot/hand/head 坐标确认肢体真的在动。

![KKS run motion](docs/images/26_kks_run_motion_sequence.png)

> 说明：KKS 生态里目前验证最完整的是长门（`KKFemale_长门_牵心结缘.png` 角色卡，VRM 与 Somnia 移植均已实机/渲染验证）；R5.1 女仆已完成全身建模与双端导出（VRM 桌宠 + Somnia mod）。图 26 是长门模型套用 KKS 奔跑动作后的实际驱动帧。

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

# 全流程方法与算法（ComfyUI → 全身 3D → KKS 生态 → 桌宠）

本文件按实际流程逐段记录每一步用什么工具、什么算法、解决什么问题。所有脚本都在本仓库里，路径统一走环境变量。

![workflow reference](images/workflow/01_nagato_reference_tpose.png)

> 上图为长门（Nagato）的 T-pose 参考设定图；长门是目前整条链跑通、效果最好的模型。靓仔女仆 R5.1 仍在修模型阶段。

---

## ① 设定图：ComfyUI 正面 + Gemini 环绕视频关键帧

- **问题**：扩散模型（ComfyUI）只出正面时质量最稳；直接让它出侧面/背面，会因扩散幻觉导致三视图不一致（发饰位置、衣服结构、尾巴长度对不上）。
- **做法**：
  1. 本地 ComfyUI 生成一张正面设定图（角色主体、配色、服装结构）。
  2. 用 Gemini 以这张正面图为参考，生成「角色原地平视旋转一圈」的视频（`人设/长门人设/生成指定平视旋转全身镜头视频*.mp4`）。
  3. 从视频里按角度截取关键帧（正面/侧面/背面/45°），得到互相一致的侧/背设定图；必要时再让 Gemini 出分件图（身体、衣服、头发、耳朵、配饰拆开）。
- **算法/技术**：视频关键帧抽帧 + 透明底/绿幕抠图 + 多视图一致性检查；分件图用于后续 Tripo 分批生成。
- **证据**：`docs/images/workflow/02_nagato_orbit_keyframe.png`（环绕视频截出的侧面关键帧）、`05_nagato_part_split_sheet.jpg`（拆件图）、`06_nagato_clothes_and_body_greenscreen.png`（衣服 / 素体绿幕对照）。

## ② 分件生成：Tripo 分批生成 + AI 组装

- **做法**：把拆好的部件（头模、体模、衣服、配饰、头发）分批丢给 Tripo 生成 3D 模型，再按参考图把部件对齐、拼装。
- **问题**：Tripo 输出的模型细节有瑕疵（穿模、拓扑乱、比例偏差、左右不对称），人眼不可能逐处发现。
- **证据**：`docs/images/workflow/03_tripo_hair_vs_reference_overlay.png`（Tripo 生成的头发与参考轮廓叠图比对，青色为参考、白色为生成结果）。

## ③ 身体拟合：KKS 素体 + 原生滑块 + KKABMX 头骨（核心）

身体不直接用 Tripo 体模，而是用 KKS 原生素体去拟合「组装后的模型」——这样布线、骨骼、权重都是 KKS 原生结构，并自带 KKS 的动作/表情/物理生态。

### 3.1 轮廓真值提取

- 脚本：`pipeline/extract_v9_truth_curves.py`、`extract_v9_side_truth.py`
- 做法：从参考图/线框图提取亚像素中心线（头/耳外轮廓、眼白开合、睫毛、眉毛、唇线、双眼皮折痕），用 `scipy.interpolate.UnivariateSpline` 做平滑样条，按对称轴镜像补全左右；侧面轮廓单独提取并配准到正面像素空间。
- 输出：`v9_truth_curves.json`、`v10_side_truth.json`、真值掩码 `.npz`。

### 3.2 滑块 + 骨骼联合求解

- 脚本：`pipeline/solve_kk_bald_head_v6.py` … `solve_kk_bald_head_v17.py`
- 未知量：52 项 KKS 原生面部滑块 + KKABMX 头部骨骼的位移/旋转/缩放（零逐顶点变形）。
- 目标函数：把当前参数下的头部网格投影到像素空间，与轮廓真值逐行求残差（`row_max_dx` 求每行最大半宽、`side_min_y` 求侧面轮廓），再叠加冠部高度、耳朵位置、眼位等约束项。
- 求解器：`scipy.optimize.least_squares`（信赖域反射 / Levenberg–Marquardt 类），带上下界，按行给权重（上半脸权重更高）。
- 指标（v19）：正面平均 5.76 px / 最大 14.49 px，上/下眼睑 1.53 / 2.06 px，眉毛/嘴 1.03 / 1.44 px，侧面 3.57 mm，下巴尖 −0.06 px，颈缝漂移 0.235 mm。

### 3.3 平滑形变场二次校正

- 脚本：`pipeline/optimize_v19_field.py`、`optimize_v18_field.py`、`apply_v18_warp.py`
- 做法：在滑块结果之上叠加一个「平滑冠部场」——横向幅度 `A(z)` 与垂直抬升 `H(z)` 都是 z 方向的分段线性插值（9 个 + 6 个控制点），横向再用 `smoothstep` 门控 `gate(|x|, z)` 控制作用范围（下部只作用于太阳穴外侧，上部放开到全部 |x|）。
- 正则项：二阶差分（`np.diff(a, 2)`）惩罚形变场曲率、幅值惩罚，保证形变连续、不撕裂、不破坏原生拓扑。
- 求解：`least_squares` 对场参数做小规模优化，同时拟合正面轮廓与侧面轮廓。

### 3.4 正交反烘贴图

- 脚本：`pipeline/bake_v9/v10/v18_ortho_textures.py`、`make_v19_textures.py`
- 做法：正交相机 + 三角形重心坐标（barycentric）UV 反烘：对每个像素找落在哪个三角形上，插值 UV，从参考图取色写入贴图；左右虹膜分开烘（零镜像偏移），睫毛/眉毛/唇线按解析曲线生成；脸部高光、腮红、双眼皮折痕、鼻点按物理位置对齐。
- 导出：`pipeline/build_and_verify_v19_bald_head.py` 在 Blender 里装好滑块头模 + 贴图 + alpha 卡片，导出 `.blend / .fbx / .glb` 并渲染多角度验收图。

## ④ 精修与校准（R5.1 当前阶段）

- **AI 精修衣服**：用 AI 补/改衣服细节（花边、拉链、袖口、缝线），并在 Blender 里用脚本做非破坏性收尾（`blender/R5.1/scripts/tailor.py`：`garment_fit` 给袖口加余量、调整铃铛位置、`zip_fit`/`neckline`/`knit_shade` 等）。
- **移植误差校准**：同一部件在不同体型/发型/性别下处理方式差异很大（福瑞/人类、成年/少年、有无尾巴和兽耳、要不要加额外骨骼；做夸张战斗动作时权重如何设置），目前还没有通用方法论，靠多动作验证迭代。
- **已验证的验证手段**：
  - 穿模检测：`blender/R5.1/scripts/contacts.py` 用 `mathutils.bvhtree.BVHTree.overlap` 在 Blender 求值后的三角网格上做逐帧三角形求交（发束 vs 身体/五官/尾巴、每件衣物 vs 身体、背结 vs 外套），输出每帧相交对数；`crosscheck.py` 做全对象两两检查。
  - 姿态与支撑：`matchik.py` 把 FK 骨架与 IK 控制骨（`IK.Arm/Leg`、`Pole.*`）对齐（极向目标位置由肢体平面法向计算），`animate.py` 做关键帧动画与脚部支撑采样，`twist_test.py` / `support_test.py` / `pose_test.py` 做扭转、支撑、姿态测试。
  - 权重检查：`check.py` / `measure.py` 统计每顶点有效骨骼数、权重归一化、各骨权重总和。
  - 物理：头发/裙摆/尾巴用弹簧链（VRM spring bone），裙骨支持「跟随抬腿」开关。
- **现状**：R5.1 的动作演示 121 帧里，指定检查范围内（发束/指定衣物 vs 身体）未检出相交；整体仍在精修（衣服贴合、头发/裙摆二级物理、Blender 脸与 KKS 脸合一）。

## ⑤ 搬出到桌宠：VRM 1.0 → Ha-Gemi（MateEngineX）

- **脚本**：`vrm/export_vrm_fixed.py`
- **流程**：重置姿态与 IK 属性 → 保留 Armature 与可见网格 → 应用非 Armature 修改器 → 权重限制 4 并归一化 → 贴图超 2048 下采样 → 扫描 `_BaseMap`/`_BumpMap`/常量色 → 启用 MToon 并写入 `base_color_texture` / `shade_multiply_texture` / `normal_texture` → 清零继承的 emissive → 52 根规范人形骨映射 → 13 个表情预设绑定（blink/happy/angry/sad/relaxed/surprised/aa/ih/ou/ee/oh 等）→ 27 条弹簧链 + 5 个碰撞体 → 导出 VRM。
- **已踩的坑（算法层面）**：
  1. 先启用 MToon 再扫贴图：MToon 启用会重建材质节点树，之前记下的 `_BaseMap` 节点 label 全部丢失 → 贴图丢失、模型灰白。改为启用前收集贴图、启用后写入。
  2. 继承 Principled 的 Emission（强度 1.26）被导出为 `emissiveFactor=(1,1,1)` + `emissiveTexture` → 在 MateEngineX 里瞳孔发白。改为所有材质启用 MToon 后清零 `emissive_factor` 与 `emissive_texture`。
- **材质映射**：Blender 节点组 → MToon（baseColor、shadeMultiply、normal、outline、alphaMode BLEND/OPAQUE、doubleSided）。
- **实机验证**：`docs/images/24_mateengine_fixed.png`。

## ⑥ 动作搬出：KKS 动作 → Unity Humanoid → MateEngineX 自定义动作

- **脚本**：`mate_pet/export_kks_runs_fbx.py`
- **做法**：把 KKS 的动作数据（`kks_rig_and_motions.json`：每帧每骨的 Unity 世界四元数 + 位置）转换到 Blender 右手系（`P_U2B` 坐标映射、`delta_u_to_bl_mat3` 做 SO(3) 旋转增量），生成标准 Unity Humanoid T-pose 骨架 + 动画 FBX；在 Unity 里用 Humanoid Avatar 编译成 130 条曲线（RootT/Q + 28 条 Foot/Hand IK Goal + 95 肌肉 + 脚起点），循环 20 次得到 14.67 s 的 `KKS_Run01_Benpao1` / `KKS_Run02_Benpao2`，打包 `.unity3d` 放进 `MateEngineX_Data/StreamingAssets/CustomDances/`。
- **验收**：`Avatar valid=True human=True humanScale=0.8887`、两段动画 `isHuman=True, len=14.67s, FootIK=TRUE`，逐帧输出 hips/knee/foot/hand/head 坐标，渲染 4 帧确认肢体确实在动（`docs/images/26_kks_run_motion_sequence.png`）。
- **桌宠侧（Ha-Gemi 3D）**：基于 DesktopGeminiGirl v1.5.11 魔改，新增 3D 桌宠模式（MateEngineX 桥接）、VRM 1.0 五元音口型与音画同帧同步、Horon v3 长期记忆；`mate_bridge/HaGemiMateBridge.cs` 用 Mono.Cecil 给 MateEngineX 打轻量补丁加载桥接 DLL；内置 API 接口可设人设、定时观察桌面。

## ⑦ 借鉴工具：Somnia Studio

Somnia Studio 是别人做的开源 Unity 工程，在本流程里主要起**借鉴作用**：方便从 KKS 里调用资源、做骨架映射以及扒动作（`KKModRegistry` / `KKCharacterController.Bind()` / `KKSourceComponent` / `KKExtraBoneAnchors`）。用它验证了 R5.1 的 8 个部件可以导出为 `.unity6` + `.zipu6` 并被正确加载（`warnings=0`、`ready=True`），长门角色卡的屈膝骨骼驱动也在其中跑通。

## 当前状态

| 模型 | 状态 |
|---|---|
| 长门（Nagato） | 整条链跑通、效果最好：KKS 角色卡 → VRM 导出 → Somnia 骨架映射验证 → KKS 奔跑动作搬进 MateEngineX 均已实机/渲染验证 |
| 靓仔女仆 R5.1 | 仍在修模型阶段：全身建模与两条导出链路已打通，衣服贴合、头发/裙摆二级物理、脸与 KKS 头模合一等细节还在迭代 |

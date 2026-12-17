# 靓仔女仆 R5.1 → VRM 桌宠 / Somnia 借鉴验证记录

本目录保存 2D 参考图 → Blender 全身女仆模型 → 桌宠（Ha-Gemi / MateEngineX）的导出与移植脚本，以及实际验证证据。Somnia Studio 在本流程里只作**借鉴验证**：方便从 KKS 调用资源、做骨架映射以及扒动作。

## 1. 资产链路

```
本地 ComfyUI 出图 (2D 设定图)
   ↓ 人工/脚本对位
Blender 5.3 全身女仆模型 靓仔女仆_R5.1.blend
   ├─ 137 对象 / 53 网格 / 441 骨骼（KKS cf_j_* 246 + IK 控制 + 私有头发/尾巴/饰品/裙摆链）
   ├─ 79/33/26/25/60 组形态键（o_head / eyebrow / eyeline / sclera / noseline）
   └─ 51 材质（节点组 + _BaseMap/_BumpMap 贴图，已全部打包）
      ↓
   ├─► VRM 1.0  (Liangzai_Maid_R5.1.vrm，32,094,520 bytes，20 图 / 52 人形骨 / 13 表情 / 27 弹簧链)
   │      用于 Ha-Gemi 桌宠 (MateEngineX) 的模型加载
   │
   └─► Somnia KK mod (Liangzai_Maid_R5.1.zipu6，15.8 MB)
         ├─ 8 个 part prefab：外套裙装、前后发、白丝袜、兽耳、头饰、发带、尾巴
         ├─ abdata/chara/liangzai_maid.unity6 (AssetBundle)
         └─ abdata/list/characustom/*.csv（8 行注册数据 + 缩略图）
```

## 2. VRM 导出修复（MateEngineX 里灰白/眼睛发光）

原始 Antigravity 导出脚本存在两个问题：

1. **顺序 bug：先 `mtoon.enabled = True` 再扫描 `_BaseMap`。**
   启用 MToon 时 VRM 扩展会重建材质节点树，之前保存的节点 label 全部丢失，
   导致 18 个贴图材质 `base_img = None`，只导出白色 baseColorFactor。
   在 MateEngineX 里看到的就是整个人灰白、头发灰、瞳孔发白。
   - 修复：在启用 mtoon **之前**扫描 `_BaseMap` / `_BumpMap` / 常量 RGB，
     之后再启用 mtoon，把找到的贴图写进 `pbr_metallic_roughness.base_color_texture`
     和 `mtoon.shade_multiply_texture`。
2. **继承的 Emission 没有清零。**
   原工程 Principled 的 Emission Strength = 1.26，地址指向眼睛贴图。
   启用 MToon 之后 VRM 导出器把 `emissiveFactor` 写为 (1,1,1) 并挂上 `emissiveTexture`，
   MateEngineX 按自发光渲染 → 眼睛整片白。
   - 修复：每个材质启用 mtoon 后统一
     `mtoon.emissive_factor = (0,0,0)`、`mtoon.emissive_texture.index.source = None`。

修复脚本：`vrm/export_vrm_fixed.py`（路径用 `KKS_MODEL_DIR` / `VRM_OUT_DIR` 两个环境变量）。

验证：
- VRM JSON 检查：20 张 image，23/40 材质带 baseColorTexture（身体/外套/围裙/上衣/裙子/脸/头发/尾巴/饰品/眼部件全覆盖），
  眼睛三个材质 `emissiveFactor = [0,0,0]`、`emissiveTexture = None`。
- 重新导入审计：humanoid 52 骨、13 表情、27 springs、20 images。
- 实机：重启 Ha-Gemi 后 MateEngineX 截图 `docs/images/24_mateengine_fixed.png` 可见
  头发香槟金、眼睛蓝灰、外套深灰、围裙白色，颜色正常（仍有 VRM 侧的 `KHR_materials_unlit` 标记，
  MateEngineX 按 unlit 渲染所以没有高光/阴影，但贴图正确、不再灰白）。

## 3. Somnia Studio (KK 类型) 借鉴验证

> Somnia Studio 是别人做的开源 Unity 工程，这里只用它验证"从 KKS 调用资源、骨架映射、扒动作"是否可行，不是最终交付目标。

### 3.1 导出：`somnia/export_liangzai_parts.py`

Blender 5.3 无头执行。读取 `靓仔女仆_R5.1.blend`，按部位把网格导出为 `.bin`：

- 文件布局与既有 Nagato 移植一致：
  `int32 vc, int32 ic`，随后 `float3[vc] 顶点 / float3[vc] 法线 / float2[vc] UV / int32[vc*4] 骨索引 / float32[vc*4] 权重 / int32[ic] 索引`。
  **注意：骨索引和权重必须是两个独立的连续块**（先全部 vc×4 骨索引，再全部 vc×4 权重），
  不是按顶点交错。
- 坐标：`unity_x = -arm_local.x, unity_y = arm_local.y, unity_z = arm_local.z`；
  armature 以 REST 位姿求值，顶点、法线、骨骼位置、bindpose 同处一个"单位 KK 空间"（1.0 比例），
  运行时由 Somnia 活骨架（0.89 缩放）套用。
- 骨骼：只保留 KKS 的 `cf_j_*` 权重骨（私有链 R3.* / Acc_* / Tail_* / Skirt_* 的权重折叠到最近的 `cf_j_*` 祖先），
  这样 Somnia `KKCharacterController.Bind()` 按名字重映射到活骨架后完全跟随角色动作；
  代价：头发末梢/丝带/裙摆没有独立的二级摆动。
- 贴图：`_BaseMap` 优先，其次 Principled Base Color/RGB；常量色用 8×8 纯色 PNG 还原。
  导出 32 张 PNG（去重后）。

产物：`export/parts_manifest.json`、`export/meshes/*.bin`、`export/textures/*.png`。

### 3.2 构建：`somnia/LiangzaiModBuilder.cs`

Unity 6000.3.22f1 Editor 批处理（`-executeMethod LiangzaiPort.LiangzaiModBuilder.Run`）。
读取 manifest + bin + PNG，在 `Assets/LocalGenerated/LiangzaiPort/Build` 下生成：

- 每个 part：Mesh asset（UInt32 索引、submesh 多材质）+ 材质（`KK/Toon` / `KK/Toon Transparent`）
  + 骨骼层级 + SkinnedMeshRenderer 的 prefab。
- 关键点：
  - 每个 submesh 的 `indexOffset / indexCount` 必须是**索引元素计数**（三角形数×3），
    否则 Unity 的 `mesh.SetTriangles` 报 "must be a multiple of 3"。
  - 子网格偏移必须按最终分组顺序累计（不是混排扫描时的首次遇到位置）。
  - 骨骼 parent 关系的 `localPosition` 用**相对父骨 rest 位置的偏移**，
    这样活骨架的 0.89 缩放会通过层级自动作用于私有骨。
  - 附属装饰（category 121/122）的 prefab 根上添加 `KKSourceComponent { sourceClass = "ChaAccessoryClothes" }`，
    否则 Somnia 的 `SelectAccessoryInstance` 不会调 `Bind()`，网格会停在预制件位置不跟随角色。
- 附件挂点：`a_n_headtop`（耳、头饰、发带）、`a_n_waist`（尾巴）。
- 打包：`abdata/chara/liangzai_maid.unity6`（LZ4 ChunkBased）+ `abdata/list/characustom/*.csv`
  + `manifest.xml` + 缩略图 `liangzai_thumb.png` → `Liangzai_Maid_R5.1.zipu6`，
  同时安装到 Somnia 源码工程与编译版运行目录的 `mods/KK/`。

### 3.3 装配与验收：`somnia/LiangzaiCardAssembler.cs`

打开 `Assets/Scenes/KKStudioFemale.unity` → `Initialize()` → 通过 `KKModRegistry` 找到
`modGuid = "liangzai.maid.port"` 的 8 个 part：

1. 移除默认 bottoms / bra / underwear / gloves / pantyhose；
2. 装备前后发、外套裙装、白丝过膝袜；
3. 4 个饰品槽：兽耳（slot 0）、头饰（1）、发带（2）挂 `a_n_headtop`；尾巴（3）挂 `a_n_waist`；
4. 保存 KKS 女性角色卡到 `output/KKFemale_靓仔_女仆R5.1.png` 并复制到两个运行目录的
   `UserData/KK/chara/female/`；
5. 渲染 4 张 QA：正面 / 背面 / 面部特写 / 3-4 侧。

实测结果：
- `ready=True status=KK 女性 · 已加载`，`warnings=0`，8 个 part 全部注册成功（`liangzai_eval` 显示 id 1852440760 等）。
- `verify_front.png`：黑外套 + 白围裙 + 白衬衫蓝领结 + 藏青条短裙 + 白丝过膝袜 + 香槟金长发 + 兽耳 +
  白花头饰 + 蓝色发带 + 尾巴，颜色和位置正确。
- 已知：脸部来自 KKS 原生头模，不是 Blender 角色的人脸（KKS 角色卡接管了脸）；
  无二级物理摆动；默认站立 A-pose。

## 4. 运行环境变量（脚本用）

```powershell
$env:KKS_MODEL_DIR         = "X:\your\models"           # 存放 .blend
$env:VRM_OUT_DIR           = "X:\your\pet"              # 输出 VRM
$env:LIANGZAI_SOMNIA_DIR   = "X:\your\liangzai_port"    # 输出 export/qa/work
$env:SOMNIA_RIG_JSON       = "X:\your\rig\kk_rig_matrices.json"
$env:LIANGZAI_THUMB_SRC    = "X:\your\models\next_front.png"
$env:SOMNIA_SOURCE_MODS    = "X:\your\Somnia-Studio\mods\KK"
$env:SOMNIA_COMPILED_MODS  = "X:\your\Somnia-Studio-win\mods\KK"
$env:SOMNIA_SOURCE_CARDS   = "X:\your\Somnia-Studio\UserData\KK\chara\female"
$env:SOMNIA_COMPILED_CARDS = "X:\your\Somnia-Studio-win\UserData\KK\chara\female"
```

Unity 批处理：

```powershell
Unity.exe -batchmode -nographics -quit -projectPath "<SOMNIA_PROJECT>" `
  -executeMethod LiangzaiPort.LiangzaiModBuilder.Run -logFile "build.log"
Unity.exe -batchmode -quit -projectPath "<SOMNIA_PROJECT>" `
  -executeMethod LiangzaiPort.LiangzaiCardAssembler.Run -logFile "assemble.log"
```

## 5. 证据图

| 文件 | 内容 |
|---|---|
| `docs/images/00_pipeline_overview.png` | 全流程示意（ComfyUI → 全身建模 → KKS → 双端） |
| `docs/images/32_liangzai_blender_front.png` | Blender 工作台 R5.1 全身 T-pose |
| `docs/images/33_liangzai_action_frame.png` | Blender 动作演示第 60 帧 |
| `docs/images/31_kks_card_nagato.png` | KKS 人物卡（长门 牵心结缘） |
| `docs/images/26_kks_run_motion_sequence.png` | KKS 奔跑动作在 Unity Humanoid 中的 4 帧驱动 |
| `docs/images/27_nagato_vrm_front.png` / `28_nagato_vrm_face.png` | 长门 VRM 审计渲染（正面 / 面部） |
| `docs/images/29_nagato_somnia_front.png` / `30_nagato_somnia_bent.png` | 长门在 Somnia 中的正面与屈膝 |
| `docs/images/20_liangzai_somnia_front.png` | Somnia 装配后正面 |
| `docs/images/21_liangzai_somnia_34.png` | 3/4 侧视 |
| `docs/images/22_liangzai_somnia_face.png` | 面部特写 |
| `docs/images/23_liangzai_somnia_back.png` | 背面（长发/尾巴/发带） |
| `docs/images/24_mateengine_fixed.png` | MateEngineX 桌宠实机截图（贴图修好后） |

以上图片均为本地自渲或实机窗口截图，不含第三方素材。

## 6. KKS 生态动作搬出到 Ha-Gemi 桌宠

`mate_pet/export_kks_runs_fbx.py`（Blender 无头）把 KKS 的 `f_hasiru_00_00_01` / `f_hasiru_00_01_01`
转成标准 Unity Humanoid T-pose + 动画 FBX（130 条曲线：RootT/Q + 28 条 Foot/Hand IK Goal + 95 肌肉 + 脚起点）。
Unity 里编译为 14.67 s 循环动画 `KKS_Run01_Benpao1` / `KKS_Run02_Benpao2`，打包 `.unity3d` 放进
`MateEngineX_Data/StreamingAssets/CustomDances/`。

自改桌宠 Ha-Gemi 3D（基于 DesktopGeminiGirl v1.5.11）在 `Ha-Gemi-3D/README_3D_MOD.md` 里记录：
3D 桌宠模式（MateEngineX 桥接）、VRM 1.0 五元音口型与音画同帧同步、Horon v3 长期记忆图谱；
`models/` 放 `Nagato_Qianxin.me` / `Nagato_Qianxin.vrm` / `Gemini_Phase5_Final.vrm`；
`custom_dances/` 放上面两个 KKS 动作包。

验收记录 `diag_run_anim_v3.txt`：Avatar `valid=True human=True humanScale=0.8887`，
两段奔跑 `isHuman=True, len=14.67s, FootIK=TRUE`，逐帧输出 hips/knee/foot/hand/head 坐标确认肢体确实在动。

## 7. 环境变量补充

```powershell
$env:KKS_MOTIONS_JSON      = "X:\your\rig\kks_rig_and_motions.json"
$env:MATE_UNITY_RUNFBX_DIR = "X:\your\MateUnity\Assets\RunFBX"
```

# Ha-Gemi 3D 魔改版说明（基于 DesktopGeminiGirl v1.5.11）

本包基于原版 [`DesktopGeminiGirl`](https://github.com/LYW199911/DesktopGeminiGirl)（`v1.5.11`），新增了 **3D 桌宠模式（MateEngineX 桥接）**、**VRM 1.0 五元音口型与音画同帧同步** 以及 **Horon v3 长期记忆图谱（`SOUL.db`）**。

**2D 动态/静态立绘模式已与 3D 模式严格隔离，完整保留原版行为不变。**

---

## 目录结构说明

- **Python 源码与 2D 动作资源**：根目录及 `brain/`、`perception/`、`tts/`、`ui/`、`assets/`（含原版 2D 动作数据 `assets/dynamic_actions/`）
- **`mate_bridge/`**：Unity 侧桥接源码（`HaGemiMateBridge.cs`）、项目文件（`.csproj`）、IL 补丁脚本（`deploy_and_patch.ps1`）及预编译产物（`prebuilt/HaGemiMateBridge.dll`）
- **`models/`**：已导出的 3D 成品模型（`.me` / `.vrm`，不含 Blender 等模型工程文件）：
  - `Nagato_Qianxin.me` / `Nagato_Qianxin.vrm`
  - `Gemini_Phase5_Final.vrm`
- **`custom_dances/`**：MateEngineX 3D 自定义动作/舞蹈包（`.unity3d`），放进 `MateEngineX_Data/StreamingAssets/CustomDances/` 即可加载

---

## 核心新增改动

1. **3D 桌宠模式与双工桥接（`ui/mate3d_pet_widget.py` + `mate_bridge/HaGemiMateBridge.cs`）**
   - 控制台立绘模式新增 **3D 桌宠模式 (MateEngineX)**，支持与 2D 模式热切换。
   - 通过 Mono.Cecil 给 MateEngineX 打轻量引导补丁加载 `HaGemiMateBridge.dll`，剥离本地 `llama.cpp` 后端（零额外显存占用），接管原生 ChatBot UI 为哈Gemi 大脑。
   - 右键弹出 Unity 内 9 格中文主轮盘，同时保留精简后的 7 格原生 3D 轮盘；大头模式支持完整历史滚动聊天，普通模式支持头侧悬浮气泡。
   - `LateUpdate()` 内新增 `ClampChatPanelInsideScreen()`，每帧将聊天面板和输入框钳制在可视窗口内，避免角色晃头或靠边时裁切。
   - `perception/window_tracker.py` 自动忽略 `MateEngineX` 窗口，防止自拍锐评。

2. **3D 专属五元音口型与音画同帧对齐（`tts/lipsync_mapper.py` + `tts/edge_speaker.py` + `main.py`）**
   - 仅 3D 模式启用：流式采集 Edge-TTS `WordBoundary` 时间戳并用 `pypinyin` 拆分声母/韵母映射到 VRM 1.0 五元音（`Aa / Ih / Ou / Ee / Oh` + 双唇闭合），无时间戳引擎自动回退到文本估算时间轴。
   - Unity 侧用 `NAudio` 后台解码 50Hz（20ms）RMS 响度包络做静音闭嘴门控，采用 `WasapiOut` 优先 + Unity `AudioSource` 自动回退播放，音频与包络全部就绪后在**同一帧**同时触发表情、对话文字、语音和口型。

3. **3D 专属 Horon v3 长期记忆层（`brain/horon_memory.py` + `brain/gemini_client.py`）**
   - 兼容 [`Dataojitori/horon`](https://github.com/Dataojitori/horon) v3 的单文件 SQLite `SOUL.db` Schema（开启 WAL 并发模式，可与 DSH / Horon CLI / Web UI 共享同一份记忆库）。
   - 保留 `memory.json` 负责短期流水与 3D 聊天窗回显；长期概念召回由 Python 本地毫秒级完成（含 `concept_transitions` 注意力路由联想），无需小模型调工具，并在后台线程异步沉淀高价值事实。

---

## 快速上手

1. **安装 Python 依赖**（已补充 `pypinyin`）：
   ```bash
   pip install -r requirements.txt
   ```
2. **准备 MateEngineX 并打桥接补丁**（仅 3D 模式需要）：
   - 将 MateEngineX 放到 `./MateEngine/MateEngineX.exe`（或在 `config.json` 中设置 `mate_engine_exe_path`）。
   - 将 `custom_dances/*.unity3d` 复制到 `MateEngineX_Data/StreamingAssets/CustomDances/`。
   - 运行补丁脚本（可直接用预编译 DLL，也可去掉 `-SkipBuild` 从源码编译）：
     ```powershell
     .\mate_bridge\deploy_and_patch.ps1 -MateEngineDataDir "<你的路径>\MateEngineX_Data" -MonoCecilPath "<你的路径>\Mono.Cecil.dll" -SkipBuild
     ```
3. **启动程序**：
   ```bash
   python main.py
   ```
   首次运行请打开控制台填写自己的 API Key，并在「立绘与语音」中切换到 **3D 桌宠模式**，在 MateEngineX 内加载 `models/` 中的 `.me` 或 `.vrm` 模型即可。

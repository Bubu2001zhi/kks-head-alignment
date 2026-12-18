using System;
using System.Collections;
using System.Collections.Concurrent;
using System.Collections.Generic;
using System.Diagnostics;
using System.Globalization;
using System.IO;
using System.Net;
using System.Net.Sockets;
using System.Reflection;
using System.Runtime.InteropServices;
using System.Text;
using System.Text.RegularExpressions;
using System.Threading;
using Kirurobo;
using NAudio.CoreAudioApi;
using NAudio.Wave;
using LLMUnitySamples;
using UnityEngine;
using UnityEngine.Events;
using UnityEngine.Networking;
using UnityEngine.UI;
using UniVRM10;
using Xamin;
using Debug = UnityEngine.Debug;

namespace HaGemiBridge
{
    public static class BridgeBootstrap
    {
        private static bool _booted = false;
        private static bool _active = false;
        private static bool _earlyApplied = false;
        private static HaGemiBridgeController _controller;

        [DllImport("user32.dll")] private static extern bool ShowWindow(IntPtr hWnd, int nCmdShow);
        private delegate bool EnumWindowsProc(IntPtr hWnd, IntPtr lParam);
        [DllImport("user32.dll")] private static extern bool EnumWindows(EnumWindowsProc lpEnumFunc, IntPtr lParam);
        [DllImport("user32.dll")] private static extern uint GetWindowThreadProcessId(IntPtr hWnd, out uint lpdwProcessId);
        [DllImport("user32.dll", CharSet = CharSet.Unicode)] private static extern int GetClassName(IntPtr hWnd, StringBuilder lpClassName, int nMaxCount);

        public static bool IsBridgeMode => !string.IsNullOrEmpty(Environment.GetEnvironmentVariable("HAGEMI_BRIDGE_PORT"));
        public static bool IsActive => _active && _controller != null;

        internal static IntPtr FindOwnUnityWindowStatic()
        {
            uint myPid = (uint)Process.GetCurrentProcess().Id;
            IntPtr found = IntPtr.Zero;
            EnumWindows((hWnd, lParam) =>
            {
                GetWindowThreadProcessId(hWnd, out uint pid);
                if (pid == myPid)
                {
                    var sb = new StringBuilder(64);
                    GetClassName(hWnd, sb, sb.Capacity);
                    if (sb.ToString() == "UnityWndClass")
                    {
                        found = hWnd;
                        return false;
                    }
                }
                return true;
            }, IntPtr.Zero);
            return found;
        }

        // Hooked at top of SystemTray.Awake() and Utils.TrayIcon.Init()
        // Suppresses MateEngineX tray icon (2-in-1: only Ha-Gemi icon in tray!), mutes startup chime,
        // and keeps window hidden until Nagato finishes loading without default-avatar flash!
        public static bool OnEarlySceneAwake()
        {
            if (!IsBridgeMode) return false;
            if (!_earlyApplied)
            {
                _earlyApplied = true;
                try
                {
                    // Keep window hidden during initial scene & avatar swap so user sees ZERO boot flash!
                    IntPtr hwnd = FindOwnUnityWindowStatic();
                    if (hwnd != IntPtr.Zero) ShowWindow(hwnd, 0); // SW_HIDE
                }
                catch { }
                try
                {
                    // Mark startup audio as already played so MenuAudioHandler never plays MateEngineX boot chime
                    var fPlayed = typeof(MenuAudioHandler).GetField("s_startupPlayed", BindingFlags.Static | BindingFlags.Public | BindingFlags.NonPublic);
                    fPlayed?.SetValue(null, true);
                }
                catch { }
            }
            return true;
        }

        [RuntimeInitializeOnLoadMethod(RuntimeInitializeLoadType.BeforeSplashScreen)]
        public static void InitBeforeSplashScreen()
        {
            OnEarlySceneAwake();
        }

        [RuntimeInitializeOnLoadMethod(RuntimeInitializeLoadType.AfterSceneLoad)]
        public static void InitAfterSceneLoad()
        {
            if (_booted) return;
            _booted = true;

            string eventPortStr = Environment.GetEnvironmentVariable("HAGEMI_BRIDGE_PORT");
            string cmdPortStr = Environment.GetEnvironmentVariable("HAGEMI_CMD_PORT");
            if (string.IsNullOrEmpty(eventPortStr) || !int.TryParse(eventPortStr, out int eventPort) || eventPort <= 0)
            {
                // Standalone launch (not started by Ha-Gemi): leave MateEngineX 100% untouched!
                _active = false;
                return;
            }

            OnEarlySceneAwake();

            int.TryParse(cmdPortStr, out int cmdPort);
            int.TryParse(Environment.GetEnvironmentVariable("HAGEMI_PARENT_PID"), out int parentPid);

            var go = new GameObject("HaGemiMateBridgeController");
            UnityEngine.Object.DontDestroyOnLoad(go);
            _controller = go.AddComponent<HaGemiBridgeController>();
            _active = true;
            _controller.Initialize(eventPort, cmdPort, parentPid);
            Debug.Log($"[HaGemiBridge] Active! eventPort={eventPort}, cmdPort={cmdPort}, parentPid={parentPid}");
        }

        // Hooked at top of LLMUnitySamples.ChatBot.Start()
        public static bool TryHandleChatBotStart(ChatBot bot)
        {
            if (!_active || _controller == null) return false;
            return _controller.HandleChatBotStart(bot);
        }

        // Hooked at top of LLMUnitySamples.ChatBot.onInputFieldSubmit(string)
        public static bool TryHandleChatBotSubmit(ChatBot bot, string newText)
        {
            if (!_active || _controller == null) return false;
            return _controller.HandleChatBotSubmit(bot, newText);
        }
    }

    public class HaGemiBridgeController : MonoBehaviour
    {
        private struct ChatRecord
        {
            public bool IsUser;
            public string Text;
        }

        private struct NormalFloatItem
        {
            public bool IsUser;
            public string Text;
            public float ExpireAt;
        }

        private int _eventPort;
        private int _cmdPort;
        private int _parentPid;
        private string _petName = "哈Gemi";

        private Socket _sendSocket;
        private Socket _recvSocket;
        private Thread _recvThread;
        private volatile bool _running;
        private readonly ConcurrentQueue<string> _cmdQueue = new ConcurrentQueue<string>();

        private MenuActions _mainMenuActions;
        private CircleSelector _mainRadialMenu;
        private RectTransform _mainRadialRect;

        // Native In-Unity Ha-Gemi Primary Radial Menu (Cloned CircleSelector, always IN FRONT of 3D model!)
        private CircleSelector _haGemiRadialMenu;
        private RectTransform _haGemiRadialRect;
        private GameObject _haGemiTemplateHolder;
        private Sprite _transparentSprite;
        private Font _cjkFont;
        private Vector3 _radialScreenPos;
        private bool _ttsEnabledState = true;
        private bool _autoEnabledState = true;
        private bool _visibleRequested = true;
        private bool _windowRevealed = false;
        private bool _menuPatched = false;
        private int _patchRetries = 0;

        // Native MateEngineX ChatBot & BigScreen integration
        private ChatBot _chatBot;
        private GameObject _chatPanelRoot;
        private bool _chatBotInitialized = false;
        private bool _lastChatOpenState = false;
        private bool _lastBigScreenState = false;
        private bool _lastRenderedBigScreenMode = false;
        private readonly List<ChatRecord> _chatHistory = new List<ChatRecord>();
        private readonly List<ChatRecord> _pendingRenderQueue = new List<ChatRecord>();
        private object _pendingAiBubble = null;
        private float _chatWaitUnlockAt = 0f;
        private Coroutine _chatLayoutCo = null;

        // Normal-mode In-Unity Compact Floating Bubbles (STRICTLY MAX 2 MESSAGES, always IN FRONT of 3D model!)
        private RectTransform _normalBubbleRoot;
        private Sprite _roundedBubbleSprite;
        private readonly List<NormalFloatItem> _normalFloatItems = new List<NormalFloatItem>();
        private readonly List<GameObject> _normalFloatObjects = new List<GameObject>();
        private bool _normalFloatDirty = false;
        private Vector3 _normalBubbleScreenPos;

        // Cached reflection handles
        private static readonly BindingFlags BF = BindingFlags.Instance | BindingFlags.Public | BindingFlags.NonPublic;
        private static readonly Type T_Bubble = typeof(ChatBot).Assembly.GetType("LLMUnitySamples.Bubble");
        private static readonly Type T_BubbleUI = typeof(ChatBot).Assembly.GetType("LLMUnitySamples.BubbleUI");
        private static readonly Type T_InputBubble = typeof(ChatBot).Assembly.GetType("LLMUnitySamples.InputBubble");
        private static readonly MethodInfo M_b_SetText = T_Bubble?.GetMethod("SetText", BF);
        private static readonly MethodInfo M_b_Destroy = T_Bubble?.GetMethod("Destroy", BF);
        private static readonly MethodInfo M_ib_AddSubmit = T_InputBubble?.GetMethod("AddSubmitListener", BF);
        private static readonly MethodInfo M_ib_AddValueChanged = T_InputBubble?.GetMethod("AddValueChangedListener", BF);
        private static readonly MethodInfo M_ib_SetInteractable = T_InputBubble?.GetMethod("setInteractable", BF);
        private static readonly MethodInfo M_ib_SetPlaceholder = T_InputBubble?.GetMethod("SetPlaceHolderText", BF);
        private static readonly MethodInfo M_ib_Activate = T_InputBubble?.GetMethod("ActivateInputField", BF);
        private static readonly MethodInfo M_ib_ReActivate = T_InputBubble?.GetMethod("ReActivateInputField", BF);
        private static readonly MethodInfo M_ib_GetText = T_InputBubble?.GetMethod("GetText", BF);
        private static readonly MethodInfo M_ib_SetText = T_InputBubble?.GetMethod("SetText", BF);

        private static readonly FieldInfo F_cb_avatarAnimator = typeof(ChatBot).GetField("avatarAnimator", BF);
        private static readonly FieldInfo F_cb_playerUI = typeof(ChatBot).GetField("playerUI", BF);
        private static readonly FieldInfo F_cb_aiUI = typeof(ChatBot).GetField("aiUI", BF);
        private static readonly FieldInfo F_cb_inputBubble = typeof(ChatBot).GetField("inputBubble", BF);
        private static readonly FieldInfo F_cb_blockInput = typeof(ChatBot).GetField("blockInput", BF);
        private static readonly FieldInfo F_cb_warmUpDone = typeof(ChatBot).GetField("warmUpDone", BF);
        private static readonly FieldInfo F_cb_layoutDirty = typeof(ChatBot).GetField("layoutDirty", BF);
        private static readonly FieldInfo F_cb_chatBubbles = typeof(ChatBot).GetField("chatBubbles", BF);
        private static readonly FieldInfo F_cb_lastOutside = typeof(ChatBot).GetField("lastBubbleOutsideFOV", BF);
        private static readonly FieldInfo F_cb_isTalkingHash = typeof(ChatBot).GetField("isTalkingHash", BF);
        private static readonly MethodInfo M_cb_AddBubble = typeof(ChatBot).GetMethod("AddBubble", BF);
        private static readonly MethodInfo M_cb_AllowInput = typeof(ChatBot).GetMethod("AllowInput", BF);
        private static readonly MethodInfo M_cb_FindAvatarSmart = typeof(ChatBot).GetMethod("FindAvatarSmart", BF);
        private static readonly MethodInfo M_cb_UpdateBubblePositions = typeof(ChatBot).GetMethod("UpdateBubblePositions", BF);
        private static readonly MethodInfo M_cb_onInputFieldSubmit = typeof(ChatBot).GetMethod("onInputFieldSubmit", BF);
        private static readonly MethodInfo M_cb_onValueChanged = typeof(ChatBot).GetMethod("onValueChanged", BF);
        private static readonly MethodInfo M_cb_ScrollToBottomNextFrame = typeof(ChatBot).GetMethod("ScrollToBottomNextFrame", BF);

        private static readonly FieldInfo F_cs_opened = typeof(CircleSelector).GetField("opened", BF);
        private static readonly FieldInfo F_cs_buttonsInstances = typeof(CircleSelector).GetField("buttonsInstances", BF);
        private static readonly FieldInfo F_cs_rotateButtons = typeof(CircleSelector).GetField("rotateButtons", BF);
        private static readonly FieldInfo F_bs_isBigScreenActive = typeof(AvatarBigScreenHandler).GetField("isBigScreenActive", BF);

        private IntPtr _unityHwnd = IntPtr.Zero;
        private float _nextAnchorTime = 0f;
        private float _nextWatchdogTime = 0f;
        private float _nextPatchCheckTime = 0f;
        private int _lastHeadX = int.MinValue, _lastHeadY = int.MinValue;
        private float _lastAnchorSendTime = 0f;

        // Right-click short-press (Ha-Gemi in-Unity radial wheel) vs long-press (Ha-Gemi voice input)
        private bool _rightDown = false;
        private float _rightDownTime = 0f;
        private POINT _rightDownCursor;
        private bool _rightLongTriggered = false;
        private bool _rightClosedMenu = false;

        // Lip-sync & Expression sync (WordBoundary + pypinyin 5-vowel visemes + NAudio 20ms RMS envelope)
        private struct VisemeSeg
        {
            public float StartSec;
            public float EndSec;
            public int Code;   // 0=closed, 1=aa, 2=ih, 3=ou, 4=ee, 5=oh
            public float Amp;  // 0..1 target openness
        }

        private float _speakStartTime = 0f;
        private float _speakUntilTime = 0f;
        private bool _wasTalking = false;
        private readonly List<VisemeSeg> _visemeTimeline = new List<VisemeSeg>();
        private volatile float[] _rmsEnvelope = null;
        private int _speakSessionId = 0;
        private AudioSource _ttsAudioSource;
        private AudioClip _ttsLoadedClip;
        private WasapiOut _wasapiOut;
        private RawSourceWaveStream _wasapiStream;
        private MemoryStream _wasapiMem;
        private int _wasapiOutBps = 0;
        private bool _useWasapiClock = false;
        private float _activeAudioDurSec = 0f;
        private Coroutine _syncSpeakCo;
        private bool _useAudioSourceClock = false;
        private bool _speechDoneSent = false;
        private bool _chatClampLogged = false;
        private int _lastAudibleVisemeCode = 1;
        private readonly float[] _smoothedViseme = new float[6];
        private static readonly ExpressionKey[] VrmVowelKeys = new ExpressionKey[]
        {
            default,
            ExpressionKey.Aa,
            ExpressionKey.Ih,
            ExpressionKey.Ou,
            ExpressionKey.Ee,
            ExpressionKey.Oh,
        };
        private float _emotionUntilTime = 0f;
        private ExpressionKey _activeEmotionKey = default;
        private bool _hasActiveEmotion = false;
        private Vrm10Instance _cachedVrm;
        private float _nextVrmScanTime = 0f;

        private static readonly HashSet<string> PruneTargets = new HashSet<string>(StringComparer.OrdinalIgnoreCase)
        {
            "chibi", "macaroon", "macaron", "food", "alarm"
        };

        // Win32 interop
        [StructLayout(LayoutKind.Sequential)]
        private struct POINT { public int X; public int Y; }

        [DllImport("user32.dll")] private static extern bool GetCursorPos(out POINT lpPoint);
        [DllImport("user32.dll")] private static extern bool ClientToScreen(IntPtr hWnd, ref POINT lpPoint);
        [DllImport("user32.dll")] private static extern bool SetForegroundWindow(IntPtr hWnd);
        [DllImport("user32.dll")] private static extern bool AllowSetForegroundWindow(int dwProcessId);
        [DllImport("user32.dll")] private static extern bool ShowWindow(IntPtr hWnd, int nCmdShow);
        [DllImport("user32.dll")] private static extern bool SetWindowPos(IntPtr hWnd, IntPtr hWndInsertAfter, int X, int Y, int cx, int cy, uint uFlags);

        private const int SW_HIDE = 0;
        private const int SW_SHOWNOACTIVATE = 4;
        private const int ASFW_ANY = -1;

        public void Initialize(int eventPort, int cmdPort, int parentPid)
        {
            _eventPort = eventPort;
            _cmdPort = cmdPort;
            _parentPid = parentPid;

            string pn = Environment.GetEnvironmentVariable("HAGEMI_PET_NAME");
            if (!string.IsNullOrWhiteSpace(pn)) _petName = pn.Trim();

            _unityHwnd = BridgeBootstrap.FindOwnUnityWindowStatic();
            if (_unityHwnd != IntPtr.Zero) ShowWindow(_unityHwnd, SW_HIDE);

            // Create crisp CJK OS dynamic font & transparent 1x1 sprite once
            InitSharedUiAssets();

            // Synchronously preload Ha-Gemi persistent conversation history from memory.json (zero UDP drop/race!)
            LoadInitialHistoryFromMemoryFile();

            try
            {
                _sendSocket = new Socket(AddressFamily.InterNetwork, SocketType.Dgram, ProtocolType.Udp);
                _sendSocket.Connect(IPAddress.Loopback, _eventPort);
                if (_cmdPort > 0)
                {
                    _recvSocket = new Socket(AddressFamily.InterNetwork, SocketType.Dgram, ProtocolType.Udp);
                    _recvSocket.Bind(new IPEndPoint(IPAddress.Loopback, _cmdPort));
                    _running = true;
                    _recvThread = new Thread(RecvLoop) { IsBackground = true, Name = "HaGemiBridgeRecv" };
                    _recvThread.Start();
                }
            }
            catch (Exception ex)
            {
                Debug.LogError($"[HaGemiBridge] UDP init error: {ex}");
            }

            StartCoroutine(InitialSetupAndRevealRoutine());
        }

        private void InitSharedUiAssets()
        {
            if (_cjkFont == null)
                _cjkFont = Resources.GetBuiltinResource<Font>("LegacyRuntime.ttf");

            _transparentSprite = null;
            _roundedBubbleSprite = null; // resolved lazily from ChatBot.roundedSprite32
        }

        private void LoadInitialHistoryFromMemoryFile()
        {
            string memPath = Environment.GetEnvironmentVariable("HAGEMI_MEMORY_PATH");
            if (string.IsNullOrEmpty(memPath) || !File.Exists(memPath))
                return;

            try
            {
                string rawJson = File.ReadAllText(memPath, Encoding.UTF8);
                var extracted = ExtractAllTextFieldsFromMemoryJson(rawJson);
                int start = Mathf.Max(0, extracted.Count - 30);
                for (int i = start; i < extracted.Count; i++)
                {
                    string raw = (extracted[i] ?? "").Trim();
                    if (string.IsNullOrEmpty(raw)) continue;

                    bool isUser = false;
                    string clean = raw;
                    if (raw.StartsWith("主人:", StringComparison.Ordinal) || raw.StartsWith("主人：", StringComparison.Ordinal))
                    {
                        isUser = true;
                        clean = raw.Substring(3).Trim();
                    }
                    else if (raw.StartsWith(_petName + ":", StringComparison.Ordinal) || raw.StartsWith(_petName + "：", StringComparison.Ordinal))
                    {
                        clean = raw.Substring(_petName.Length + 1).Trim();
                    }
                    else
                    {
                        int ci = raw.IndexOf(':');
                        int ci2 = raw.IndexOf('：');
                        int sep = (ci >= 0 && ci2 >= 0) ? Math.Min(ci, ci2) : Math.Max(ci, ci2);
                        if (sep > 0 && sep <= 14)
                            clean = raw.Substring(sep + 1).Trim();
                    }

                    clean = StripEmotionPrefix(clean);
                    if (!string.IsNullOrEmpty(clean))
                        RecordHistory(isUser, clean);
                }
                Debug.Log($"[HaGemiBridge] Preloaded {_chatHistory.Count} persistent memory entries from memory.json!");
            }
            catch (Exception ex)
            {
                Debug.LogWarning($"[HaGemiBridge] Memory preload warning: {ex.Message}");
            }
        }

        private static string StripEmotionPrefix(string s)
        {
            if (string.IsNullOrEmpty(s)) return "";
            s = s.Trim();
            if (s.StartsWith("[", StringComparison.Ordinal))
            {
                int close = s.IndexOf(']');
                if (close > 1 && close < 24)
                    return s.Substring(close + 1).Trim();
            }
            return s;
        }

        private static List<string> ExtractAllTextFieldsFromMemoryJson(string json)
        {
            var list = new List<string>();
            if (string.IsNullOrEmpty(json)) return list;
            int pos = 0;
            const string key = "\"text\"";
            while (pos < json.Length)
            {
                int idx = json.IndexOf(key, pos, StringComparison.Ordinal);
                if (idx < 0) break;
                int colon = json.IndexOf(':', idx + key.Length);
                if (colon < 0) break;
                int q1 = json.IndexOf('"', colon + 1);
                if (q1 < 0) break;

                string val = ReadJsonStringAt(json, q1, out int endIdx);
                list.Add(val);
                pos = endIdx + 1;
            }
            return list;
        }

        private void GrantForegroundToHaGemi()
        {
            try { AllowSetForegroundWindow(_parentPid > 0 ? _parentPid : ASFW_ANY); } catch { }
        }

        private IEnumerator InitialSetupAndRevealRoutine()
        {
            yield return new WaitForSeconds(0.25f);
            while (!_menuPatched && _patchRetries < 40)
            {
                _patchRetries++;
                TryPatchMenusAndBuildHaGemiWheel();
                if (!_menuPatched)
                    yield return new WaitForSeconds(0.25f);
            }

            // Wait cleanly until VRMLoader finishes swapping default girl -> custom Nagato model (max 2.8s)
            float waitStart = Time.unscaledTime;
            while (Time.unscaledTime - waitStart < 2.8f)
            {
                var loader = FindFirstObjectByType<VRMLoader>();
                bool loading = false;
                if (loader != null)
                {
                    try
                    {
                        var fLoad = typeof(VRMLoader).GetField("isLoading", BF);
                        if (fLoad != null && fLoad.GetValue(loader) is bool b) loading = b;
                    }
                    catch { }
                }
                var vrm = FindFirstObjectByType<Vrm10Instance>();
                if (!loading && vrm != null && vrm.gameObject.name.IndexOf("CustomVRM", StringComparison.OrdinalIgnoreCase) >= 0)
                    break;
                yield return new WaitForSeconds(0.12f);
            }

            // Skip MateEngineX avatar Intro animation cleanly so Nagato appears calmly in Idle!
            SkipIntroAnimationIfPlaying();
            yield return null;

            // Reveal window cleanly without stealing focus (unless Ha-Gemi requested hidden)
            _windowRevealed = true;
            if (_unityHwnd == IntPtr.Zero) _unityHwnd = BridgeBootstrap.FindOwnUnityWindowStatic();
            if (_unityHwnd != IntPtr.Zero && _visibleRequested)
            {
                ShowWindow(_unityHwnd, SW_SHOWNOACTIVATE);
            }

            SendEvent(
                "{\"event\":\"ready\",\"patched\":" + (_menuPatched ? "true" : "false") +
                ",\"has_chat_bot\":" + (_chatBot != null ? "true" : "false") +
                ",\"preloaded\":" + _chatHistory.Count + "}"
            );
            PushUIStateIfChanged(force: true);
        }

        private void SkipIntroAnimationIfPlaying()
        {
            try
            {
                var anim = FindActiveAnimator();
                if (anim == null) return;
                var st = anim.GetCurrentAnimatorStateInfo(0);
                if (st.IsName("Intro") || st.IsName("Base Layer.Intro"))
                {
                    // Jump cleanly past Intro into Idle immediately (bypassing ExitTime)
                    anim.SetBool("isIdle", true);
                    anim.CrossFadeInFixedTime("Base Layer.Idle", 0f, 0);
                    anim.Update(0f);
                }
            }
            catch { }
        }

        // =========================================================================
        // Radial Menu Patching + Cloned Native In-Unity Ha-Gemi Radial Menu
        // =========================================================================
        private void TryPatchMenusAndBuildHaGemiWheel()
        {
            var allMenus = FindObjectsByType<MenuActions>(FindObjectsInactive.Include, FindObjectsSortMode.None);
            if (allMenus == null || allMenus.Length == 0) return;

            foreach (var ma in allMenus)
            {
                if (ma == null) continue;
                ma.radialMenuKey = KeyCode.None;
            }

            MenuActions mainMa = null;
            CircleSelector mainCs = null;

            foreach (var ma in allMenus)
            {
                if (ma == null || ma.radialMenuObject == null) continue;
                var cs = ma.radialMenuObject.GetComponent<CircleSelector>();
                if (cs == null || cs.Buttons == null) continue;

                bool looksMain = false;
                if (ma.transform.parent != null && ma.transform.parent.name.IndexOf("CircleMenu", StringComparison.OrdinalIgnoreCase) >= 0)
                    looksMain = true;
                else
                {
                    foreach (var bgo in cs.Buttons)
                    {
                        if (bgo != null && (bgo.name.Equals("Chat", StringComparison.OrdinalIgnoreCase) ||
                                            bgo.name.Equals("Chibi", StringComparison.OrdinalIgnoreCase) ||
                                            bgo.name.Equals("Alarm", StringComparison.OrdinalIgnoreCase)))
                        {
                            looksMain = true;
                            break;
                        }
                    }
                }

                if (looksMain)
                {
                    mainMa = ma;
                    mainCs = cs;
                    break;
                }
            }

            if (mainMa == null || mainCs == null) return;

            _mainMenuActions = mainMa;
            _mainRadialMenu = mainCs;
            _mainRadialRect = mainMa.radialMenuObject.GetComponent<RectTransform>();

            // 1. Prune Chibi, Macaroon (Food), and Alarm from MateEngineX's native wheel (keep 7 buttons incl. Chat & BigScreen)
            int pruned = 0;
            var kept = new List<GameObject>();
            foreach (var bgo in mainCs.Buttons)
            {
                if (bgo == null) continue;
                var xb = bgo.GetComponent<Xamin.Button>();
                string bName = (bgo.name ?? "").Trim();
                string bId = (xb != null && xb.id != null) ? xb.id.Trim() : "";

                if (IsPruneTarget(bName) || IsPruneTarget(bId))
                {
                    bgo.SetActive(false);
                    pruned++;
                    Debug.Log($"[HaGemiBridge] Pruned radial button: name='{bName}', id='{bId}'");
                    continue;
                }
                kept.Add(bgo);
            }
            mainCs.Buttons = kept;
            try
            {
                typeof(CircleSelector).GetMethod("BuildButtons", BF)?.Invoke(mainCs, null);
            }
            catch (Exception ex)
            {
                Debug.LogWarning($"[HaGemiBridge] BuildButtons invoke warning: {ex.Message}");
            }

            // 2. Locate native ChatBot & ChatMenuPanel (keep alive!) and destroy ONLY local Llama backend components!
            LocateChatBotAndStripLocalLLM();

            // 3. Normal-mode bubble container first (so both radial wheels render above it)
            BuildNormalModeBubbleContainer();

            // 4. Build Ha-Gemi's Primary Native Radial Wheel right inside MateEngineX's Canvas!
            BuildHaGemiPrimaryRadialWheel();

            _menuPatched = true;
            Debug.Log($"[HaGemiBridge] Patched! mateKept={kept.Count}, pruned={pruned}, haGemiWheel={(_haGemiRadialMenu != null)}, chatBot={(_chatBot != null)}");
        }

        private void BuildHaGemiPrimaryRadialWheel()
        {
            if (_mainRadialMenu == null || _haGemiRadialMenu != null) return;
            try
            {
                var parentTf = _mainRadialMenu.transform.parent;
                var cloneGo = Instantiate(_mainRadialMenu.gameObject, parentTf);
                cloneGo.name = "HaGemiPrimaryRadialMenu";

                _haGemiRadialMenu = cloneGo.GetComponent<CircleSelector>();
                _haGemiRadialRect = cloneGo.GetComponent<RectTransform>();

                // Signature Ha-Gemi pink-rose highlight so user instantly distinguishes Ha-Gemi wheel vs MateEngineX wheel!
                _haGemiRadialMenu.AccentColor = new Color(1.0f, 0.31f, 0.53f, 0.96f);
                _haGemiRadialMenu.BackgroundColor = new Color(0.11f, 0.11f, 0.16f, 0.90f);
                F_cs_rotateButtons?.SetValue(_haGemiRadialMenu, false);

                // Create hidden holder for our 9 clean Chinese radial slice templates
                _haGemiTemplateHolder = new GameObject("HaGemiRadialButtonTemplates");
                _haGemiTemplateHolder.transform.SetParent(transform, false);
                _haGemiTemplateHolder.SetActive(false);

                var templates = new List<GameObject>
                {
                    CreateHaGemiRadialButtonTemplate("hg_critique", "锐评"),
                    CreateHaGemiRadialButtonTemplate("hg_chat", "对话"),
                    CreateHaGemiRadialButtonTemplate("hg_bigscreen", "大头"),
                    CreateHaGemiRadialButtonTemplate("hg_mate_radial", "3D轮盘"),
                    CreateHaGemiRadialButtonTemplate("hg_settings", "控制台"),
                    CreateHaGemiRadialButtonTemplate("hg_tts", "语音"),
                    CreateHaGemiRadialButtonTemplate("hg_auto", "感知"),
                    CreateHaGemiRadialButtonTemplate("hg_sleep", "睡眠"),
                    CreateHaGemiRadialButtonTemplate("hg_quit", "退出"),
                };

                _haGemiRadialMenu.Buttons = templates;
                _haGemiRadialMenu.Close();
                cloneGo.transform.localScale = Vector3.zero;
                Debug.Log("[HaGemiBridge] Built in-Unity Ha-Gemi primary radial wheel (9 Chinese slices)!");
            }
            catch (Exception ex)
            {
                Debug.LogError($"[HaGemiBridge] BuildHaGemiPrimaryRadialWheel error: {ex}");
            }
        }

        private GameObject CreateHaGemiRadialButtonTemplate(string id, string label)
        {
            var go = new GameObject("Btn_" + id, typeof(RectTransform), typeof(CanvasRenderer), typeof(Image), typeof(Xamin.Button));
            go.transform.SetParent(_haGemiTemplateHolder.transform, false);

            var rt = go.GetComponent<RectTransform>();
            rt.sizeDelta = new Vector2(96f, 44f);
            rt.pivot = new Vector2(0.5f, 0.5f);

            // Invisible 1x1 transparent sprite so Xamin.Button.SetColor never draws an opaque square
            var img = go.GetComponent<Image>();
            img.color = Color.clear;
            img.raycastTarget = false;
            img.enabled = false;

            var xb = go.GetComponent<Xamin.Button>();
            xb.id = id;
            xb.image = null;
            xb.unlocked = true;
            xb.useCustomColor = false;
            xb.hideIfAnimatorBool = Array.Empty<string>();
            xb.hideIfStateName = Array.Empty<string>();
            xb.showOnlyIfAnimatorBool = Array.Empty<string>();
            xb.showOnlyIfStateName = Array.Empty<string>();
            xb.action = new UnityEvent();

            // Crisp Chinese Text child (stays upright and crystal clear over the dark translucent ring)
            var txtGo = new GameObject("Label", typeof(RectTransform), typeof(CanvasRenderer), typeof(Text), typeof(Outline));
            txtGo.transform.SetParent(go.transform, false);
            var trt = txtGo.GetComponent<RectTransform>();
            trt.anchorMin = Vector2.zero;
            trt.anchorMax = Vector2.one;
            trt.offsetMin = Vector2.zero;
            trt.offsetMax = Vector2.zero;

            var txt = txtGo.GetComponent<Text>();
            txt.text = label;
            txt.font = _cjkFont;
            txt.fontSize = 21;
            txt.fontStyle = FontStyle.Bold;
            txt.alignment = TextAnchor.MiddleCenter;
            txt.color = new Color(0.97f, 0.96f, 1.0f, 1.0f);
            txt.horizontalOverflow = HorizontalWrapMode.Overflow;
            txt.verticalOverflow = VerticalWrapMode.Overflow;
            txt.raycastTarget = false;

            var outline = txtGo.GetComponent<Outline>();
            outline.effectColor = new Color(0.05f, 0.04f, 0.09f, 0.92f);
            outline.effectDistance = new Vector2(1.4f, -1.4f);

            return go;
        }

        private void BindHaGemiRadialActions()
        {
            if (_haGemiRadialMenu == null) return;
            try
            {
                if (F_cs_buttonsInstances?.GetValue(_haGemiRadialMenu) is List<Xamin.Button> list)
                {
                    foreach (var xb in list)
                    {
                        if (xb == null) continue;
                        string id = (xb.id ?? "").Trim();
                        var txt = xb.GetComponentInChildren<Text>(true);
                        if (txt != null)
                        {
                            switch (id)
                            {
                                case "hg_chat": txt.text = IsNativeChatOpen() ? "关对话" : "对话"; break;
                                case "hg_bigscreen": txt.text = IsBigScreenActive() ? "退大头" : "大头"; break;
                                case "hg_tts": txt.text = _ttsEnabledState ? "语音开" : "语音关"; break;
                                case "hg_auto": txt.text = _autoEnabledState ? "感知开" : "感知关"; break;
                            }
                        }

                        xb.action = new UnityEvent();
                        string capturedId = id;
                        xb.action.AddListener(() => OnHaGemiRadialSliceClicked(capturedId));
                    }
                }
            }
            catch (Exception ex)
            {
                Debug.LogWarning($"[HaGemiBridge] BindHaGemiRadialActions warning: {ex.Message}");
            }
        }

        private void OnHaGemiRadialSliceClicked(string id)
        {
            switch (id)
            {
                case "hg_critique":
                    SendEvent("{\"event\":\"menu_action\",\"action\":\"critique\"}");
                    break;
                case "hg_chat":
                    OpenNativeChatPanel(toggleIfOpen: true);
                    break;
                case "hg_bigscreen":
                    ToggleBigScreenMode();
                    break;
                case "hg_mate_radial":
                    // Open MateEngineX's pruned 7-button native wheel on next frame right after Ha-Gemi wheel closes!
                    StartCoroutine(OpenMateRadialNextFrame());
                    break;
                case "hg_settings":
                    GrantForegroundToHaGemi();
                    SetUnityTopmost(false);
                    SendEvent("{\"event\":\"menu_action\",\"action\":\"settings\"}");
                    break;
                case "hg_tts":
                    SendEvent("{\"event\":\"menu_action\",\"action\":\"toggle_tts\"}");
                    break;
                case "hg_auto":
                    SendEvent("{\"event\":\"menu_action\",\"action\":\"toggle_auto\"}");
                    break;
                case "hg_sleep":
                    SendEvent("{\"event\":\"menu_action\",\"action\":\"sleep\"}");
                    break;
                case "hg_quit":
                    SendEvent("{\"event\":\"menu_action\",\"action\":\"quit\"}");
                    break;
            }
        }

        private IEnumerator OpenMateRadialNextFrame()
        {
            yield return null;
            OpenPrunedMateRadial();
        }

        private void OpenHaGemiPrimaryRadial()
        {
            if (_haGemiRadialMenu == null)
            {
                TryPatchMenusAndBuildHaGemiWheel();
                if (_haGemiRadialMenu == null) return;
            }

            try
            {
                if (_mainRadialMenu != null) _mainRadialMenu.Close();
                if (_unityHwnd == IntPtr.Zero) _unityHwnd = BridgeBootstrap.FindOwnUnityWindowStatic();
                if (_unityHwnd != IntPtr.Zero) SetForegroundWindow(_unityHwnd);

                PositionRadialOnAvatar(_haGemiRadialRect, instant: true);
                _haGemiRadialMenu.Open();
                BindHaGemiRadialActions();

                typeof(MenuActions).GetMethod("PlayMenuOpenSound", BF)?.Invoke(_mainMenuActions, null);
            }
            catch (Exception ex)
            {
                Debug.LogError($"[HaGemiBridge] OpenHaGemiPrimaryRadial error: {ex}");
            }
        }

        private void PositionRadialOnAvatar(RectTransform radialRect, bool instant)
        {
            var cam = Camera.main;
            var anim = FindActiveAnimator();
            if (cam == null || radialRect == null || !(radialRect.parent is RectTransform parentRt))
                return;

            Vector3 targetScreen = Input.mousePosition;
            if (anim != null)
            {
                var bone = IsBigScreenActive()
                    ? (anim.GetBoneTransform(HumanBodyBones.Head) ?? anim.GetBoneTransform(HumanBodyBones.Neck))
                    : (anim.GetBoneTransform(HumanBodyBones.Chest) ?? anim.GetBoneTransform(HumanBodyBones.Spine) ?? anim.GetBoneTransform(HumanBodyBones.Hips));
                if (bone != null)
                    targetScreen = cam.WorldToScreenPoint(bone.position);
            }

            if (instant || _radialScreenPos == Vector3.zero)
                _radialScreenPos = targetScreen;
            else
                _radialScreenPos = Vector3.Lerp(_radialScreenPos, targetScreen, Mathf.Clamp01(Time.unscaledDeltaTime * 14f));

            if (RectTransformUtility.ScreenPointToWorldPointInRectangle(parentRt, _radialScreenPos, cam, out Vector3 worldPt))
                radialRect.position = worldPt;
        }

        private bool IsWheelOpen(CircleSelector cs)
        {
            if (cs == null) return false;
            try
            {
                if (F_cs_opened != null && F_cs_opened.GetValue(cs) is bool b) return b;
            }
            catch { }
            return false;
        }

        // =========================================================================
        // Normal-Mode In-Unity Compact Floating Bubbles (STRICTLY MAX 2 MESSAGES!)
        // =========================================================================
        private void BuildNormalModeBubbleContainer()
        {
            if (_normalBubbleRoot != null || _mainRadialRect == null) return;
            try
            {
                var parentTf = _mainRadialRect.parent;
                var go = new GameObject("HaGemiNormalBubbles", typeof(RectTransform));
                go.transform.SetParent(parentTf, false);

                _normalBubbleRoot = go.GetComponent<RectTransform>();
                _normalBubbleRoot.pivot = new Vector2(1f, 0f);
                _normalBubbleRoot.sizeDelta = new Vector2(390f, 10f);


            }
            catch (Exception ex)
            {
                Debug.LogWarning($"[HaGemiBridge] BuildNormalModeBubbleContainer warning: {ex.Message}");
            }
        }

        private void PushNormalFloatBubble(bool isUser, string text, int durationMs)
        {
            if (string.IsNullOrWhiteSpace(text)) return;
            float dur = Mathf.Clamp(durationMs / 1000f, 4.0f, 30.0f);
            _normalFloatItems.Add(new NormalFloatItem
            {
                IsUser = isUser,
                Text = text.Trim(),
                ExpireAt = Time.unscaledTime + dur
            });
            // STRICT REQUIREMENT: Normal mode shows AT MOST 2 messages!
            while (_normalFloatItems.Count > 2)
                _normalFloatItems.RemoveAt(0);

            _normalFloatDirty = true;
        }

        private void ClearNormalFloatBubbles()
        {
            _normalFloatItems.Clear();
            for (int i = 0; i < _normalFloatObjects.Count; i++)
            {
                if (_normalFloatObjects[i] != null) Destroy(_normalFloatObjects[i]);
            }
            _normalFloatObjects.Clear();
            _normalFloatDirty = false;
        }

        private void UpdateNormalFloatBubbles()
        {
            if (_normalBubbleRoot == null) return;

            // Hide normal-mode floating bubbles whenever native ChatMenuPanel is open (e.g. BigScreen chat)
            if (IsNativeChatOpen() || !_visibleRequested)
            {
                if (_normalBubbleRoot.gameObject.activeSelf)
                    _normalBubbleRoot.gameObject.SetActive(false);
                return;
            }

            float now = Time.unscaledTime;
            bool removedAny = false;
            for (int i = _normalFloatItems.Count - 1; i >= 0; i--)
            {
                if (now >= _normalFloatItems[i].ExpireAt)
                {
                    _normalFloatItems.RemoveAt(i);
                    removedAny = true;
                }
            }
            if (removedAny) _normalFloatDirty = true;

            if (_normalFloatItems.Count == 0)
            {
                if (_normalBubbleRoot.gameObject.activeSelf)
                    _normalBubbleRoot.gameObject.SetActive(false);
                return;
            }

            if (!_normalBubbleRoot.gameObject.activeSelf)
                _normalBubbleRoot.gameObject.SetActive(true);

            if (_normalFloatDirty)
            {
                _normalFloatDirty = false;
                RebuildNormalFloatBubbleVisuals();
            }

            // Smoothly follow Nagato's head on screen, clamped safely inside viewport!
            PositionNormalBubbleNearAvatar();
        }

        private void RebuildNormalFloatBubbleVisuals()
        {
            for (int i = 0; i < _normalFloatObjects.Count; i++)
            {
                if (_normalFloatObjects[i] != null) Destroy(_normalFloatObjects[i]);
            }
            _normalFloatObjects.Clear();

            float y = 0f;
            float maxW = 360f;
            // Stack from bottom (newest) upward (older), max 2 bubbles!
            for (int i = _normalFloatItems.Count - 1; i >= 0; i--)
            {
                var item = _normalFloatItems[i];
                var bGo = new GameObject("FloatBubble_" + i, typeof(RectTransform), typeof(CanvasRenderer), typeof(Image), typeof(UnityEngine.UI.Button));
                bGo.transform.SetParent(_normalBubbleRoot, false);

                var img = bGo.GetComponent<Image>();
                if (_roundedBubbleSprite == null && _chatBot != null)
                    _roundedBubbleSprite = _chatBot.roundedSprite32 ?? _chatBot.roundedSprite16 ?? _chatBot.sprite;
                img.sprite = _roundedBubbleSprite;
                img.type = Image.Type.Sliced;
                img.color = item.IsUser
                    ? new Color(0.98f, 0.98f, 1.0f, 0.95f)
                    : new Color(0.11f, 0.12f, 0.19f, 0.92f);

                var btn = bGo.GetComponent<UnityEngine.UI.Button>();
                btn.transition = Selectable.Transition.None;
                btn.onClick.AddListener(() => OpenNativeChatPanel(toggleIfOpen: false));

                var txtGo = new GameObject("Text", typeof(RectTransform), typeof(CanvasRenderer), typeof(Text));
                txtGo.transform.SetParent(bGo.transform, false);
                var txt = txtGo.GetComponent<Text>();
                txt.text = item.Text;
                txt.font = _cjkFont;
                txt.fontSize = 18;
                txt.lineSpacing = 1.15f;
                txt.alignment = TextAnchor.MiddleLeft;
                txt.horizontalOverflow = HorizontalWrapMode.Wrap;
                txt.verticalOverflow = VerticalWrapMode.Overflow;
                txt.color = item.IsUser ? new Color(0.10f, 0.10f, 0.15f, 1f) : new Color(0.97f, 0.97f, 1.0f, 1f);
                txt.raycastTarget = false;

                // Measure wrapped text dimensions cleanly
                float padX = 16f, padY = 12f;
                var gen = new TextGenerator();
                var settings = txt.GetGenerationSettings(new Vector2(maxW - padX * 2f, 0f));
                float prefW = Mathf.Min(maxW - padX * 2f, gen.GetPreferredWidth(item.Text, settings) / Mathf.Max(1f, txt.pixelsPerUnit));
                float textW = Mathf.Clamp(prefW + 6f, 80f, maxW - padX * 2f);
                settings = txt.GetGenerationSettings(new Vector2(textW, 0f));
                float textH = Mathf.Max(26f, gen.GetPreferredHeight(item.Text, settings) / Mathf.Max(1f, txt.pixelsPerUnit));

                float boxW = textW + padX * 2f;
                float boxH = textH + padY * 2f;

                var brt = bGo.GetComponent<RectTransform>();
                brt.anchorMin = new Vector2(1f, 0f);
                brt.anchorMax = new Vector2(1f, 0f);
                brt.pivot = new Vector2(1f, 0f);
                brt.sizeDelta = new Vector2(boxW, boxH);
                brt.anchoredPosition = new Vector2(0f, y);

                var trt = txtGo.GetComponent<RectTransform>();
                trt.anchorMin = Vector2.zero;
                trt.anchorMax = Vector2.one;
                trt.offsetMin = new Vector2(padX, padY);
                trt.offsetMax = new Vector2(-padX, -padY);

                _normalFloatObjects.Add(bGo);
                y += boxH + 10f;
            }
        }

        private void PositionNormalBubbleNearAvatar()
        {
            var cam = Camera.main;
            var anim = FindActiveAnimator();
            if (cam == null || anim == null || !(_normalBubbleRoot.parent is RectTransform parentRt))
                return;

            var head = anim.GetBoneTransform(HumanBodyBones.Head);
            if (head == null) return;

            Vector3 headSp = cam.WorldToScreenPoint(head.position + Vector3.up * 0.08f);
            if (headSp.z <= 0f) return;

            // Place cleanly beside her head and clamp strictly inside the Unity viewport!
            float bubbleMaxW = 376f;
            float marginX = 16f;
            float targetX = headSp.x - 110f;
            if (targetX < bubbleMaxW + marginX)
            {
                _normalBubbleRoot.pivot = new Vector2(0f, 0f);
                targetX = Mathf.Clamp(headSp.x + 110f, marginX, Mathf.Max(marginX, Screen.width - bubbleMaxW - marginX));
            }
            else
            {
                _normalBubbleRoot.pivot = new Vector2(1f, 0f);
                targetX = Mathf.Clamp(targetX, bubbleMaxW + marginX, Mathf.Max(bubbleMaxW + marginX, Screen.width - marginX));
            }
            float targetY = Mathf.Clamp(headSp.y - 40f, 70f, Mathf.Max(80f, Screen.height - 230f));
            Vector3 desired = new Vector3(targetX, targetY, 0f);

            if (_normalBubbleScreenPos == Vector3.zero)
                _normalBubbleScreenPos = desired;
            else
                _normalBubbleScreenPos = Vector3.Lerp(_normalBubbleScreenPos, desired, Mathf.Clamp01(Time.unscaledDeltaTime * 10f));

            if (RectTransformUtility.ScreenPointToWorldPointInRectangle(parentRt, _normalBubbleScreenPos, cam, out Vector3 worldPt))
                _normalBubbleRoot.position = worldPt;
        }

        // =========================================================================
        // Native MateEngineX ChatBot Hijack (BigScreen Full History vs Normal Max 2)
        // =========================================================================
        private static bool IsPruneTarget(string s)
        {
            if (string.IsNullOrEmpty(s)) return false;
            if (PruneTargets.Contains(s)) return true;
            string low = s.ToLowerInvariant();
            return low.Contains("chibi") || low.Contains("macaroon") || low.Contains("macaron") || low.Contains("alarm") || low == "food";
        }

        private void LocateChatBotAndStripLocalLLM()
        {
            try
            {
                var bots = FindObjectsByType<ChatBot>(FindObjectsInactive.Include, FindObjectsSortMode.None);
                if (bots != null && bots.Length > 0)
                    _chatBot = bots[0];

                if (_mainMenuActions != null && _mainMenuActions.menuEntries != null)
                {
                    foreach (var entry in _mainMenuActions.menuEntries)
                    {
                        if (entry == null || entry.menu == null) continue;
                        if (_chatBot != null && (_chatBot.gameObject == entry.menu || _chatBot.transform.IsChildOf(entry.menu.transform)))
                        {
                            _chatPanelRoot = entry.menu;
                            break;
                        }
                        if (entry.menu.name.IndexOf("Chat", StringComparison.OrdinalIgnoreCase) >= 0)
                            _chatPanelRoot = entry.menu;
                    }
                }
                if (_chatPanelRoot == null && _chatBot != null)
                {
                    Transform cur = _chatBot.transform;
                    while (cur != null)
                    {
                        if (cur.name.IndexOf("ChatMenu", StringComparison.OrdinalIgnoreCase) >= 0 ||
                            cur.name.IndexOf("ChatPanel", StringComparison.OrdinalIgnoreCase) >= 0)
                        {
                            _chatPanelRoot = cur.gameObject;
                            break;
                        }
                        cur = cur.parent;
                    }
                    if (_chatPanelRoot == null)
                        _chatPanelRoot = _chatBot.gameObject;
                }

                // Destroy ONLY local Llama backend components so llama.cpp NEVER spawns!
                var toDestroy = new List<MonoBehaviour>();
                foreach (var mb in FindObjectsByType<MonoBehaviour>(FindObjectsInactive.Include, FindObjectsSortMode.None))
                {
                    if (mb == null) continue;
                    string fn = mb.GetType().FullName ?? "";
                    if (fn.StartsWith("LLMUnity.LLM", StringComparison.Ordinal) || fn == "AISystemPromptBinder")
                        toDestroy.Add(mb);
                }
                toDestroy.Sort((a, b) =>
                {
                    int pa = (a.GetType().FullName == "LLMUnity.LLM") ? 2 : 1;
                    int pb = (b.GetType().FullName == "LLMUnity.LLM") ? 2 : 1;
                    return pa.CompareTo(pb);
                });

                int removed = 0;
                foreach (var mb in toDestroy)
                {
                    if (mb == null) continue;
                    try { mb.enabled = false; DestroyImmediate(mb); removed++; }
                    catch { try { Destroy(mb); removed++; } catch { } }
                }
                Debug.Log($"[HaGemiBridge] Stripped {removed} local Llama backend component(s); native ChatBot UI preserved!");
            }
            catch (Exception ex)
            {
                Debug.LogWarning($"[HaGemiBridge] LocateChatBotAndStripLocalLLM warning: {ex}");
            }
        }

        private static object MakeBubbleUI(
            Sprite spr, Font fnt, int fSize, Color fCol, Color bCol,
            float bottomPos, float leftPos, float pad, float offset, float width, float height)
        {
            object ui = Activator.CreateInstance(T_BubbleUI);
            T_BubbleUI.GetField("sprite", BF)?.SetValue(ui, spr);
            T_BubbleUI.GetField("font", BF)?.SetValue(ui, fnt);
            T_BubbleUI.GetField("fontSize", BF)?.SetValue(ui, fSize);
            T_BubbleUI.GetField("fontColor", BF)?.SetValue(ui, fCol);
            T_BubbleUI.GetField("bubbleColor", BF)?.SetValue(ui, bCol);
            T_BubbleUI.GetField("bottomPosition", BF)?.SetValue(ui, bottomPos);
            T_BubbleUI.GetField("leftPosition", BF)?.SetValue(ui, leftPos);
            T_BubbleUI.GetField("textPadding", BF)?.SetValue(ui, pad);
            T_BubbleUI.GetField("bubbleOffset", BF)?.SetValue(ui, offset);
            T_BubbleUI.GetField("bubbleWidth", BF)?.SetValue(ui, width);
            T_BubbleUI.GetField("bubbleHeight", BF)?.SetValue(ui, height);
            return ui;
        }

        public bool HandleChatBotStart(ChatBot bot)
        {
            if (bot == null) return false;
            _chatBot = bot;
            try
            {
                F_cb_avatarAnimator?.SetValue(bot, bot.GetComponent<Animator>());

                // CRITICAL FIX: Disable ChatBot.enableOffscreenTrim!
                // In level0 enableOffscreenTrim=true destroys ALL seeded history bubbles on frame 2 when chatContainer height is 0!
                bot.enableOffscreenTrim = false;
                F_cb_lastOutside?.SetValue(bot, -1);
                bot.maxMessages = 40;
                if (bot.scrollRect == null && bot.chatContainer != null)
                    bot.scrollRect = bot.chatContainer.GetComponentInParent<ScrollRect>();

                if (bot.font == null)
                    bot.font = _cjkFont ?? Resources.GetBuiltinResource<Font>("LegacyRuntime.ttf");

                if (bot.cornerRadius <= 16) bot.sprite = bot.roundedSprite16;
                else if (bot.cornerRadius <= 32) bot.sprite = bot.roundedSprite32;
                else bot.sprite = bot.roundedSprite64;

                object pUI = MakeBubbleUI(
                    bot.sprite, bot.font, bot.fontSize, bot.playerFontColor, bot.playerColor,
                    0f, 0f, bot.textPadding, bot.bubbleSpacing, bot.bubbleWidth, -1f
                );
                object aUI = MakeBubbleUI(
                    bot.sprite, bot.font, bot.fontSize, bot.aiFontColor, bot.aiColor,
                    0f, 1f, bot.textPadding, bot.bubbleSpacing, bot.bubbleWidth, -1f
                );
                F_cb_playerUI?.SetValue(bot, pUI);
                F_cb_aiUI?.SetValue(bot, aUI);

                Transform inputParent = bot.inputContainer != null ? bot.inputContainer : bot.chatContainer;
                string placeholder = "和哈Gemi聊点什么… (Enter发送)";
                object ib = Activator.CreateInstance(
                    T_InputBubble, BF, null,
                    new object[] { inputParent, pUI, "InputBubble", placeholder, 4 },
                    null
                );
                F_cb_inputBubble?.SetValue(bot, ib);

                if (M_cb_onInputFieldSubmit != null)
                {
                    var subDel = (UnityAction<string>)Delegate.CreateDelegate(typeof(UnityAction<string>), bot, M_cb_onInputFieldSubmit);
                    M_ib_AddSubmit?.Invoke(ib, new object[] { subDel });
                }
                if (M_cb_onValueChanged != null)
                {
                    var valDel = (UnityAction<string>)Delegate.CreateDelegate(typeof(UnityAction<string>), bot, M_cb_onValueChanged);
                    M_ib_AddValueChanged?.Invoke(ib, new object[] { valDel });
                }

                M_ib_SetInteractable?.Invoke(ib, new object[] { true });
                M_ib_SetPlaceholder?.Invoke(ib, new object[] { placeholder });
                F_cb_warmUpDone?.SetValue(bot, true);
                F_cb_blockInput?.SetValue(bot, false);

                M_cb_FindAvatarSmart?.Invoke(bot, null);

                _chatBotInitialized = true;

                // Render history respecting BigScreen (ALL history!) vs Normal mode (MAX 2 messages!)
                RebuildChatBubblesForCurrentMode();
                M_ib_ReActivate?.Invoke(ib, null);

                Debug.Log($"[HaGemiBridge] Native ChatBot initialized! totalHistory={_chatHistory.Count}, bigScreen={IsBigScreenActive()}, offscreenTrim={bot.enableOffscreenTrim}");
                PushUIStateIfChanged(force: true);
                return true;
            }
            catch (Exception ex)
            {
                Debug.LogError($"[HaGemiBridge] HandleChatBotStart error: {ex}");
                return false;
            }
        }

        private void ClearChatBotVisualBubbles(ChatBot bot)
        {
            if (bot == null) return;
            _pendingAiBubble = null;
            try
            {
                if (F_cb_chatBubbles?.GetValue(bot) is IList list)
                {
                    for (int i = 0; i < list.Count; i++)
                    {
                        try { M_b_Destroy?.Invoke(list[i], null); } catch { }
                    }
                    list.Clear();
                }
                F_cb_lastOutside?.SetValue(bot, -1);
            }
            catch { }
        }

        private void RebuildChatBubblesForCurrentMode()
        {
            if (_chatBot == null || !_chatBotInitialized) return;
            _chatBot.enableOffscreenTrim = false;
            F_cb_lastOutside?.SetValue(_chatBot, -1);

            bool bigScreen = IsBigScreenActive();
            _lastRenderedBigScreenMode = bigScreen;
            _pendingRenderQueue.Clear();

            ClearChatBotVisualBubbles(_chatBot);

            // BigScreen (大头模式): full scrollable history (up to 30 messages, identical to native MateEngineX!)
            // Normal mode (普通模式): strictly AT MOST 2 latest messages!
            int limit = bigScreen ? 30 : 2;
            int start = Mathf.Max(0, _chatHistory.Count - limit);
            for (int i = start; i < _chatHistory.Count; i++)
            {
                AddBubbleSafe(_chatBot, _chatHistory[i].Text, _chatHistory[i].IsUser);
            }

            ScheduleChatLayoutRefresh(_chatBot);
        }

        private void EnforceNormalModeChatCapIfNeeded()
        {
            if (_chatBot == null || !_chatBotInitialized || IsBigScreenActive()) return;
            try
            {
                if (F_cb_chatBubbles?.GetValue(_chatBot) is IList list)
                {
                    while (list.Count > 2)
                    {
                        try { M_b_Destroy?.Invoke(list[0], null); } catch { }
                        list.RemoveAt(0);
                    }
                    F_cb_layoutDirty?.SetValue(_chatBot, true);
                }
            }
            catch { }
        }

        private void ScheduleChatLayoutRefresh(ChatBot bot)
        {
            if (bot == null) return;
            F_cb_layoutDirty?.SetValue(bot, true);
            if (!gameObject.activeInHierarchy) return;
            if (_chatLayoutCo != null) StopCoroutine(_chatLayoutCo);
            _chatLayoutCo = StartCoroutine(ChatLayoutRefreshRoutine(bot));
        }

        private IEnumerator ChatLayoutRefreshRoutine(ChatBot bot)
        {
            // Multi-frame rebuild guarantees ContentSizeFitter measures every Chinese line accurately
            // before UpdateBubblePositions() stacks bubbles bottom-to-top and scrolls to bottom!
            for (int pass = 0; pass < 3; pass++)
            {
                yield return null;
                if (bot == null || !bot.gameObject.activeInHierarchy) yield break;
                try
                {
                    bot.enableOffscreenTrim = false;
                    F_cb_lastOutside?.SetValue(bot, -1);
                    Canvas.ForceUpdateCanvases();
                    if (bot.chatContainer is RectTransform crt)
                        LayoutRebuilder.ForceRebuildLayoutImmediate(crt);
                    M_cb_UpdateBubblePositions?.Invoke(bot, null);
                    Canvas.ForceUpdateCanvases();
                    if (bot.scrollRect != null)
                        bot.scrollRect.verticalNormalizedPosition = 0f;
                }
                catch { }
            }
        }

        public bool HandleChatBotSubmit(ChatBot bot, string newText)
        {
            if (bot == null) return false;
            _chatBot = bot;
            try
            {
                object ib = F_cb_inputBubble?.GetValue(bot);
                if (ib != null) M_ib_Activate?.Invoke(ib, null);

                bool blocked = F_cb_blockInput != null && (bool)F_cb_blockInput.GetValue(bot);
                if (blocked) return true;

                string raw = ib != null ? ((M_ib_GetText?.Invoke(ib, null) as string) ?? "") : (newText ?? "");
                if (string.IsNullOrWhiteSpace(raw)) return true;

                if (Input.GetKey(KeyCode.LeftShift) || Input.GetKey(KeyCode.RightShift))
                    return true;

                string cleanMsg = raw.Replace("\r", "").Trim();
                if (string.IsNullOrEmpty(cleanMsg)) return true;

                F_cb_blockInput?.SetValue(bot, true);
                _chatWaitUnlockAt = Time.unscaledTime + 45f;

                RecordHistory(true, cleanMsg);
                AddBubbleSafe(bot, cleanMsg, true);
                _pendingAiBubble = AddBubbleSafe(bot, "思考中…", false);
                EnforceNormalModeChatCapIfNeeded();
                ScheduleChatLayoutRefresh(bot);

                if (ib != null) M_ib_SetText?.Invoke(ib, new object[] { "" });

                SendEvent("{\"event\":\"chat_submit\",\"text\":\"" + EscapeJsonString(cleanMsg) + "\"}");
                return true;
            }
            catch (Exception ex)
            {
                Debug.LogError($"[HaGemiBridge] HandleChatBotSubmit error: {ex}");
                return true;
            }
        }

        private void RecordHistory(bool isUser, string text)
        {
            if (string.IsNullOrWhiteSpace(text)) return;
            _chatHistory.Add(new ChatRecord { IsUser = isUser, Text = text });
            if (_chatHistory.Count > 45)
                _chatHistory.RemoveAt(0);
        }

        private object AddBubbleSafe(ChatBot bot, string text, bool isUser)
        {
            if (bot == null || M_cb_AddBubble == null) return null;
            try
            {
                bot.enableOffscreenTrim = false;
                F_cb_lastOutside?.SetValue(bot, -1);
                var b = M_cb_AddBubble.Invoke(bot, new object[] { text, isUser });
                F_cb_layoutDirty?.SetValue(bot, true);
                return b;
            }
            catch (Exception ex)
            {
                Debug.LogWarning($"[HaGemiBridge] AddBubbleSafe error: {ex.Message}");
                return null;
            }
        }

        private void UnlockChatBotInput(ChatBot bot)
        {
            if (bot == null) return;
            _chatWaitUnlockAt = 0f;
            try
            {
                F_cb_blockInput?.SetValue(bot, false);
                if (bot.gameObject.activeInHierarchy && M_cb_AllowInput != null)
                    M_cb_AllowInput.Invoke(bot, null);
            }
            catch { }
        }

        private void OnReceiveChatUserMessage(string text)
        {
            if (string.IsNullOrWhiteSpace(text)) return;
            RecordHistory(true, text);

            if (!IsNativeChatOpen())
                PushNormalFloatBubble(true, text, 14000);

            if (_chatBot != null && _chatBotInitialized)
            {
                if (_chatBot.gameObject.activeInHierarchy)
                {
                    AddBubbleSafe(_chatBot, text, true);
                    EnforceNormalModeChatCapIfNeeded();
                    ScheduleChatLayoutRefresh(_chatBot);
                }
                else
                {
                    _pendingRenderQueue.Add(new ChatRecord { IsUser = true, Text = text });
                }
            }
        }

        private void OnReceiveChatAiMessage(string text, int durationMs, bool recordInHistory, bool showFloatBubble = true)
        {
            if (string.IsNullOrWhiteSpace(text)) return;
            if (recordInHistory)
                RecordHistory(false, text);

            if (showFloatBubble && !IsNativeChatOpen())
                PushNormalFloatBubble(false, text, durationMs > 0 ? durationMs : 12000);

            if (!recordInHistory) return;

            if (_chatBot != null && _chatBotInitialized)
            {
                if (_pendingAiBubble != null)
                {
                    try
                    {
                        M_b_SetText?.Invoke(_pendingAiBubble, new object[] { text });
                        _pendingAiBubble = null;
                        EnforceNormalModeChatCapIfNeeded();
                        ScheduleChatLayoutRefresh(_chatBot);
                        UnlockChatBotInput(_chatBot);
                        return;
                    }
                    catch
                    {
                        _pendingAiBubble = null;
                    }
                }

                if (_chatBot.gameObject.activeInHierarchy)
                {
                    AddBubbleSafe(_chatBot, text, false);
                    EnforceNormalModeChatCapIfNeeded();
                    ScheduleChatLayoutRefresh(_chatBot);
                    UnlockChatBotInput(_chatBot);
                }
                else
                {
                    _pendingRenderQueue.Add(new ChatRecord { IsUser = false, Text = text });
                    UnlockChatBotInput(_chatBot);
                }
            }
        }

        private void OnReceiveChatUnlock(string fallbackText)
        {
            if (_chatBot != null && _chatBotInitialized)
            {
                if (_pendingAiBubble != null)
                {
                    if (!string.IsNullOrWhiteSpace(fallbackText))
                    {
                        try { M_b_SetText?.Invoke(_pendingAiBubble, new object[] { fallbackText }); } catch { }
                    }
                    else
                    {
                        try { M_b_Destroy?.Invoke(_pendingAiBubble, null); } catch { }
                    }
                    _pendingAiBubble = null;
                    ScheduleChatLayoutRefresh(_chatBot);
                }
                UnlockChatBotInput(_chatBot);
            }
        }

        private void FlushPendingChatRenderIfActive()
        {
            if (_chatBot == null || !_chatBotInitialized || !_chatBot.gameObject.activeInHierarchy)
                return;

            // If BigScreen mode changed since last render, rebuild entire list cleanly (2 msgs vs full history!)
            bool bigNow = IsBigScreenActive();
            if (bigNow != _lastRenderedBigScreenMode)
            {
                RebuildChatBubblesForCurrentMode();
                return;
            }

            if (_pendingRenderQueue.Count == 0) return;
            foreach (var rec in _pendingRenderQueue)
            {
                AddBubbleSafe(_chatBot, rec.Text, rec.IsUser);
            }
            _pendingRenderQueue.Clear();
            EnforceNormalModeChatCapIfNeeded();
            ScheduleChatLayoutRefresh(_chatBot);
        }

        private bool IsNativeChatOpen()
        {
            if (_chatPanelRoot != null && _chatPanelRoot.activeInHierarchy) return true;
            if (_chatBot != null && _chatBot.gameObject.activeInHierarchy) return true;
            return false;
        }

        private bool IsBigScreenActive()
        {
            try
            {
                if (AvatarBigScreenHandler.ActiveHandlers != null)
                {
                    foreach (var h in AvatarBigScreenHandler.ActiveHandlers)
                    {
                        if (h != null && F_bs_isBigScreenActive != null && (bool)F_bs_isBigScreenActive.GetValue(h))
                            return true;
                    }
                }
            }
            catch { }
            return false;
        }

        private void OpenNativeChatPanel(bool toggleIfOpen)
        {
            if (_chatPanelRoot == null)
                LocateChatBotAndStripLocalLLM();
            if (_chatPanelRoot == null) return;

            try
            {
                if (_haGemiRadialMenu != null) _haGemiRadialMenu.Close();
                if (_mainRadialMenu != null) _mainRadialMenu.Close();
                bool currentlyOpen = _chatPanelRoot.activeSelf;
                bool targetOpen = toggleIfOpen ? !currentlyOpen : true;
                _chatPanelRoot.SetActive(targetOpen);
                if (targetOpen)
                {
                    if (_chatBot != null && !_chatBot.gameObject.activeSelf)
                        _chatBot.gameObject.SetActive(true);
                    if (_unityHwnd == IntPtr.Zero) _unityHwnd = BridgeBootstrap.FindOwnUnityWindowStatic();
                    if (_unityHwnd != IntPtr.Zero) SetForegroundWindow(_unityHwnd);
                    if (_chatBot != null && _chatBotInitialized)
                    {
                        RebuildChatBubblesForCurrentMode();
                        object ib = F_cb_inputBubble?.GetValue(_chatBot);
                        if (ib != null) M_ib_ReActivate?.Invoke(ib, null);
                    }
                }
                PushUIStateIfChanged(force: true);
            }
            catch (Exception ex)
            {
                Debug.LogError($"[HaGemiBridge] OpenNativeChatPanel error: {ex}");
            }
        }

        private void ToggleBigScreenMode()
        {
            try
            {
                if (_haGemiRadialMenu != null) _haGemiRadialMenu.Close();
                if (_mainRadialMenu != null) _mainRadialMenu.Close();
                if (AvatarBigScreenHandler.ActiveHandlers != null && AvatarBigScreenHandler.ActiveHandlers.Count > 0)
                {
                    foreach (var h in AvatarBigScreenHandler.ActiveHandlers)
                        if (h != null) h.ToggleBigScreenFromUI();
                }
                else
                {
                    foreach (var h in FindObjectsByType<AvatarBigScreenHandler>(FindObjectsInactive.Exclude, FindObjectsSortMode.None))
                        if (h != null) h.ToggleBigScreenFromUI();
                }
                PushUIStateIfChanged(force: true);
            }
            catch (Exception ex)
            {
                Debug.LogError($"[HaGemiBridge] ToggleBigScreenMode error: {ex}");
            }
        }

        private void SetUnityTopmost(bool topmost)
        {
            try
            {
                var uwc = FindFirstObjectByType<UniWindowController>();
                if (uwc != null)
                {
                    uwc.isTopmost = topmost;
                    return;
                }
            }
            catch { }

            try
            {
                if (_unityHwnd == IntPtr.Zero) _unityHwnd = BridgeBootstrap.FindOwnUnityWindowStatic();
                if (_unityHwnd != IntPtr.Zero)
                    SetWindowPos(_unityHwnd, topmost ? new IntPtr(-1) : new IntPtr(-2), 0, 0, 0, 0, 0x0001 | 0x0002 | 0x0010);
            }
            catch { }
        }

        private void PushUIStateIfChanged(bool force = false)
        {
            bool chatOpen = IsNativeChatOpen();
            bool bigScreen = IsBigScreenActive();
            bool bigChanged = bigScreen != _lastBigScreenState;

            if (!force && chatOpen == _lastChatOpenState && !bigChanged)
                return;

            _lastChatOpenState = chatOpen;
            _lastBigScreenState = bigScreen;

            if (chatOpen)
            {
                if (bigChanged && _chatBotInitialized)
                    RebuildChatBubblesForCurrentMode();
                else
                    FlushPendingChatRenderIfActive();
            }

            SendEvent(
                "{\"event\":\"ui_state\",\"chat_open\":" + (chatOpen ? "true" : "false") +
                ",\"big_screen\":" + (bigScreen ? "true" : "false") + "}"
            );
        }

        private void CloseMateMenus(bool includeChat = true)
        {
            try
            {
                if (_haGemiRadialMenu != null) _haGemiRadialMenu.Close();
                if (_mainRadialMenu != null) _mainRadialMenu.Close();
                if (_mainMenuActions != null)
                {
                    if (includeChat)
                    {
                        _mainMenuActions.CloseAllMenus();
                    }
                    else if (_mainMenuActions.menuEntries != null)
                    {
                        foreach (var e in _mainMenuActions.menuEntries)
                        {
                            if (e != null && e.menu != null && e.menu != _chatPanelRoot)
                                e.menu.SetActive(false);
                        }
                    }
                }
            }
            catch { }
        }

        private void OpenPrunedMateRadial()
        {
            if (_mainMenuActions == null || _mainRadialMenu == null)
            {
                TryPatchMenusAndBuildHaGemiWheel();
                if (_mainMenuActions == null || _mainRadialMenu == null) return;
            }

            try
            {
                if (_haGemiRadialMenu != null) _haGemiRadialMenu.Close();
                if (_unityHwnd == IntPtr.Zero) _unityHwnd = BridgeBootstrap.FindOwnUnityWindowStatic();
                if (_unityHwnd != IntPtr.Zero) SetForegroundWindow(_unityHwnd);

                _mainMenuActions.radialMenuKey = KeyCode.None;
                PositionRadialOnAvatar(_mainRadialRect, instant: true);

                _mainRadialMenu.Open();
                typeof(MenuActions).GetMethod("PlayMenuOpenSound", BF)?.Invoke(_mainMenuActions, null);
            }
            catch (Exception ex)
            {
                Debug.LogError($"[HaGemiBridge] OpenPrunedMateRadial error: {ex}");
            }
        }

        private void Update()
        {
            // 1. Process incoming commands from Ha-Gemi
            while (_cmdQueue.TryDequeue(out string msg))
            {
                HandleCommandJson(msg);
            }

            // 2. Periodically keep radialMenuKey disabled & disable offscreen trim
            if (Time.unscaledTime >= _nextPatchCheckTime)
            {
                _nextPatchCheckTime = Time.unscaledTime + 1.0f;
                if (_mainMenuActions != null && _mainMenuActions.radialMenuKey != KeyCode.None)
                    _mainMenuActions.radialMenuKey = KeyCode.None;
                if (_chatBot != null && _chatBot.enableOffscreenTrim)
                    _chatBot.enableOffscreenTrim = false;
            }

            if (_chatWaitUnlockAt > 0f && Time.unscaledTime >= _chatWaitUnlockAt)
            {
                OnReceiveChatUnlock("喵呜，回复超时了，请再试一次~");
            }

            // 3. Follow Nagato smoothly when either radial wheel is open (ALWAYS in front of 3D model!)
            if (IsWheelOpen(_haGemiRadialMenu))
            {
                PositionRadialOnAvatar(_haGemiRadialRect, instant: false);
                if (Input.GetKeyDown(KeyCode.Escape))
                    _haGemiRadialMenu.Close();
            }
            else if (IsWheelOpen(_mainRadialMenu))
            {
                PositionRadialOnAvatar(_mainRadialRect, instant: false);
                if (Input.GetKeyDown(KeyCode.Escape))
                    _mainRadialMenu.Close();
            }

            // 4. Update normal-mode in-Unity compact floating bubbles (max 2 messages)
            UpdateNormalFloatBubbles();

            // 5. Track Chat UI & BigScreen state changes + flush/rebuild on mode switch
            PushUIStateIfChanged(force: false);
            if (_pendingRenderQueue.Count > 0 && IsNativeChatOpen())
                FlushPendingChatRenderIfActive();

            // 6. Right-click -> opens Ha-Gemi's native in-Unity radial wheel (long-press -> voice input)
            HandleRightClickDelegation();

            // 7. Stream 3D head/hips screen coordinates to Ha-Gemi
            if (Time.unscaledTime >= _nextAnchorTime)
            {
                _nextAnchorTime = Time.unscaledTime + 0.15f;
                StreamAnchorIfChanged();
            }

            // 8. VRM 1.0 lip-sync & facial expressions
            UpdateVrmLipSyncAndExpression();

            // 9. Parent process watchdog
            if (_parentPid > 0 && Time.unscaledTime >= _nextWatchdogTime)
            {
                _nextWatchdogTime = Time.unscaledTime + 1.5f;
                if (!IsProcessAlive(_parentPid))
                {
                    Debug.Log("[HaGemiBridge] Parent Ha-Gemi exited; shutting down MateEngineX cleanly.");
                    Application.Quit();
                }
            }
        }

        private void LateUpdate()
        {
            // Keep native ChatMenuPanel (visible scroll viewport + input box) strictly inside the Unity window
            // so head sway in BigScreen or Normal mode NEVER clips off the left/right/top/bottom edges!
            ClampChatPanelInsideScreen();
        }

        private void ClampChatPanelInsideScreen()
        {
            if (_chatPanelRoot == null || !_chatPanelRoot.activeInHierarchy)
            {
                _chatClampLogged = false;
                return;
            }
            var panelRt = _chatPanelRoot.GetComponent<RectTransform>();
            if (panelRt == null || !(panelRt.parent is RectTransform parentRt))
                return;

            var canvas = panelRt.GetComponentInParent<Canvas>();
            Camera uiCam = null;
            if (canvas != null && canvas.renderMode != RenderMode.ScreenSpaceOverlay)
                uiCam = canvas.worldCamera != null ? canvas.worldCamera : Camera.main;

            float minX = float.MaxValue, maxX = float.MinValue;
            float minY = float.MaxValue, maxY = float.MinValue;
            var corners = new Vector3[4];

            void Accumulate(RectTransform rt)
            {
                if (rt == null || !rt.gameObject.activeInHierarchy) return;
                rt.GetWorldCorners(corners);
                for (int i = 0; i < 4; i++)
                {
                    Vector2 sp = RectTransformUtility.WorldToScreenPoint(uiCam, corners[i]);
                    if (sp.x < minX) minX = sp.x;
                    if (sp.x > maxX) maxX = sp.x;
                    if (sp.y < minY) minY = sp.y;
                    if (sp.y > maxY) maxY = sp.y;
                }
            }

            // Measure visible panel + scroll viewport + input box (NOT scrolled chatContainer content!)
            Accumulate(panelRt);
            if (_chatBot != null)
            {
                if (_chatBot.scrollRect != null)
                {
                    var vp = _chatBot.scrollRect.viewport != null
                        ? _chatBot.scrollRect.viewport
                        : _chatBot.scrollRect.GetComponent<RectTransform>();
                    Accumulate(vp);
                }
                if (_chatBot.inputContainer != null)
                    Accumulate(_chatBot.inputContainer.GetComponent<RectTransform>());
            }

            if (minX > maxX || minY > maxY) return;

            float padX = 18f;
            float padY = 18f;
            float sw = Screen.width;
            float sh = Screen.height;
            float dx = 0f, dy = 0f;

            float panelW = maxX - minX;
            if (panelW >= sw - padX * 2f)
            {
                dx = padX - minX;
            }
            else
            {
                if (minX < padX) dx = padX - minX;
                else if (maxX > sw - padX) dx = (sw - padX) - maxX;
            }

            float panelH = maxY - minY;
            if (panelH >= sh - padY * 2f)
            {
                dy = padY - minY;
            }
            else
            {
                if (minY < padY) dy = padY - minY;
                else if (maxY > sh - padY) dy = (sh - padY) - maxY;
            }

            if (!_chatClampLogged)
            {
                _chatClampLogged = true;
                string rm = canvas != null ? canvas.renderMode.ToString() : "null";
                Debug.Log($"[HaGemiBridge] ChatPanel clamp active: mode={rm}, screen={sw}x{sh}, rect=[{minX:F0}..{maxX:F0}, {minY:F0}..{maxY:F0}], shift=({dx:F0},{dy:F0})");
            }

            if (Mathf.Abs(dx) < 0.5f && Mathf.Abs(dy) < 0.5f) return;

            Vector2 curPivotSp = RectTransformUtility.WorldToScreenPoint(uiCam, panelRt.position);
            Vector2 targetPivotSp = new Vector2(curPivotSp.x + dx, curPivotSp.y + dy);
            if (RectTransformUtility.ScreenPointToWorldPointInRectangle(parentRt, targetPivotSp, uiCam, out Vector3 newWorld))
            {
                panelRt.position = newWorld;
            }
        }

        private void HandleRightClickDelegation()
        {
            if (Input.GetMouseButtonDown(1))
            {
                // If Ha-Gemi radial wheel, MateEngineX radial wheel, or a non-chat sub-panel is open, right-click closes it!
                if (IsWheelOpen(_haGemiRadialMenu) || IsNonChatMateMenuOpen())
                {
                    CloseMateMenus(includeChat: false);
                    typeof(MenuActions).GetMethod("PlayMenuCloseSound", BF)?.Invoke(_mainMenuActions, null);
                    _rightClosedMenu = true;
                    _rightDown = false;
                    return;
                }

                var anim = FindActiveAnimator();
                if (anim != null)
                {
                    try { if (anim.GetBool("isDragging")) return; } catch { }
                }

                _rightClosedMenu = false;
                _rightDown = true;
                _rightLongTriggered = false;
                _rightDownTime = Time.unscaledTime;
                GetCursorPos(out _rightDownCursor);
            }

            if (_rightDown && Input.GetMouseButton(1) && !_rightLongTriggered)
            {
                if (Time.unscaledTime - _rightDownTime >= 0.42f)
                {
                    GetCursorPos(out POINT nowPt);
                    if (Math.Abs(nowPt.X - _rightDownCursor.X) <= 18 && Math.Abs(nowPt.Y - _rightDownCursor.Y) <= 18)
                    {
                        _rightLongTriggered = true;
                        SendEvent("{\"event\":\"voice_start\"}");
                    }
                }
            }

            if (Input.GetMouseButtonUp(1))
            {
                if (_rightClosedMenu)
                {
                    _rightClosedMenu = false;
                    return;
                }
                if (!_rightDown) return;
                _rightDown = false;

                if (_rightLongTriggered)
                {
                    _rightLongTriggered = false;
                    SendEvent("{\"event\":\"voice_stop\"}");
                }
                else
                {
                    // Short right-click -> Open Ha-Gemi's native in-Unity radial wheel right in front of Nagato!
                    OpenHaGemiPrimaryRadial();
                }
            }
        }

        private bool IsNonChatMateMenuOpen()
        {
            try
            {
                if (IsWheelOpen(_mainRadialMenu)) return true;
                if (_mainMenuActions != null && _mainMenuActions.menuEntries != null)
                {
                    foreach (var e in _mainMenuActions.menuEntries)
                    {
                        if (e != null && e.menu != null && e.menu != _chatPanelRoot && e.menu.activeInHierarchy)
                            return true;
                    }
                }
            }
            catch { }
            return false;
        }

        private void StreamAnchorIfChanged()
        {
            var cam = Camera.main;
            var anim = FindActiveAnimator();
            if (cam == null || anim == null) return;

            var head = anim.GetBoneTransform(HumanBodyBones.Head);
            var hips = anim.GetBoneTransform(HumanBodyBones.Hips);
            var foot = anim.GetBoneTransform(HumanBodyBones.LeftFoot) ?? hips;
            if (head == null || hips == null) return;

            Vector3 headSp = cam.WorldToScreenPoint(head.position + Vector3.up * 0.14f);
            Vector3 hipsSp = cam.WorldToScreenPoint(hips.position);
            Vector3 footSp = cam.WorldToScreenPoint(foot.position);
            if (headSp.z <= 0f) return;

            if (_unityHwnd == IntPtr.Zero) _unityHwnd = BridgeBootstrap.FindOwnUnityWindowStatic();

            var headPt = new POINT { X = Mathf.RoundToInt(headSp.x), Y = Mathf.RoundToInt(Screen.height - headSp.y) };
            var hipsPt = new POINT { X = Mathf.RoundToInt(hipsSp.x), Y = Mathf.RoundToInt(Screen.height - hipsSp.y) };
            if (_unityHwnd != IntPtr.Zero)
            {
                ClientToScreen(_unityHwnd, ref headPt);
                ClientToScreen(_unityHwnd, ref hipsPt);
            }

            int charH = Mathf.Max(120, Mathf.RoundToInt(Mathf.Abs(headSp.y - footSp.y)));
            bool moved = Math.Abs(headPt.X - _lastHeadX) >= 4 || Math.Abs(headPt.Y - _lastHeadY) >= 4;
            bool heartbeat = (Time.unscaledTime - _lastAnchorSendTime) >= 1.5f;
            if (!moved && !heartbeat) return;

            _lastHeadX = headPt.X;
            _lastHeadY = headPt.Y;
            _lastAnchorSendTime = Time.unscaledTime;

            SendEvent(
                "{\"event\":\"anchor\",\"head_x\":" + headPt.X +
                ",\"head_y\":" + headPt.Y +
                ",\"hips_x\":" + hipsPt.X +
                ",\"hips_y\":" + hipsPt.Y +
                ",\"h\":" + charH + "}"
            );
        }

        private void UpdateVrmLipSyncAndExpression()
        {
            if (Time.unscaledTime >= _nextVrmScanTime || _cachedVrm == null)
            {
                _nextVrmScanTime = Time.unscaledTime + 1.5f;
                _cachedVrm = FindFirstObjectByType<Vrm10Instance>();
            }

            float now = Time.unscaledTime;
            bool talkingNow;
            float elapsed = 0f;

            if (_useWasapiClock && _wasapiOut != null)
            {
                try
                {
                    bool playing = _wasapiOut.PlaybackState == PlaybackState.Playing;
                    float posSec = _wasapiOutBps > 0
                        ? (float)(_wasapiOut.GetPosition() / (double)_wasapiOutBps)
                        : Mathf.Max(0f, now - _speakStartTime);

                    if (playing && (_activeAudioDurSec <= 0f || posSec < _activeAudioDurSec + 0.06f) && now < _speakUntilTime + 1.0f)
                    {
                        talkingNow = true;
                        // +25ms visual lookahead cancels exponential smoothing lag so mouth hits peak ON the sound!
                        elapsed = Mathf.Max(0f, posSec + 0.025f);
                    }
                    else if (now - _speakStartTime < 0.08f)
                    {
                        talkingNow = true;
                        elapsed = Mathf.Max(0f, now - _speakStartTime);
                    }
                    else
                    {
                        StopTtsAudioSource();
                        talkingNow = false;
                        if (!_speechDoneSent)
                        {
                            _speechDoneSent = true;
                            SendEvent("{\"event\":\"speech_done\"}");
                        }
                        if (_speakUntilTime > now) _speakUntilTime = now;
                    }
                }
                catch
                {
                    StopTtsAudioSource();
                    talkingNow = false;
                }
            }
            else if (_useAudioSourceClock && _ttsAudioSource != null)
            {
                if (_ttsAudioSource.isPlaying)
                {
                    talkingNow = true;
                    // +25ms visual lookahead cancels exponential smoothing lag so mouth hits peak ON the sound!
                    elapsed = Mathf.Max(0f, _ttsAudioSource.time + 0.025f);
                }
                else if (now - _speakStartTime < 0.08f)
                {
                    talkingNow = true;
                    elapsed = Mathf.Max(0f, now - _speakStartTime);
                }
                else
                {
                    _useAudioSourceClock = false;
                    talkingNow = false;
                    if (!_speechDoneSent)
                    {
                        _speechDoneSent = true;
                        SendEvent("{\"event\":\"speech_done\"}");
                    }
                    if (_speakUntilTime > now) _speakUntilTime = now;
                }
            }
            else
            {
                talkingNow = now < _speakUntilTime;
                if (talkingNow)
                    elapsed = Mathf.Max(0f, now - _speakStartTime + 0.025f);
            }

            if (talkingNow != _wasTalking)
            {
                _wasTalking = talkingNow;
                var anim = FindActiveAnimator();
                if (anim != null)
                {
                    try
                    {
                        int hash = F_cb_isTalkingHash != null ? (int)F_cb_isTalkingHash.GetValue(null) : Animator.StringToHash("isTalking");
                        anim.SetBool(hash, talkingNow);
                    }
                    catch { }
                }
            }

            if (_cachedVrm == null || _cachedVrm.Runtime == null || _cachedVrm.Runtime.Expression == null)
                return;

            var expr = _cachedVrm.Runtime.Expression;

            float dt = Mathf.Clamp(Time.unscaledDeltaTime, 0.001f, 0.1f);
            bool anyVowelActive = false;

            if (talkingNow)
            {
                float[] envArr = _rmsEnvelope;
                bool hasEnv = envArr != null && envArr.Length > 0;
                float env = hasEnv ? SampleEnvelope(envArr, elapsed) : -1f;

                int targetCode = 0;
                float targetAmp = 0f;

                if (_visemeTimeline.Count > 0)
                {
                    SampleVisemeTimeline(elapsed, out targetCode, out targetAmp);
                }
                else
                {
                    // Legacy fallback if no viseme timeline was sent
                    float t = elapsed * 12.5f;
                    targetCode = 1;
                    targetAmp = (Mathf.Sin(t) * 0.5f + 0.5f) * 0.65f;
                }

                if (targetCode >= 1 && targetCode <= 5 && targetAmp > 0.05f)
                    _lastAudibleVisemeCode = targetCode;

                // Gate & modulate vowel openness with real decoded audio RMS envelope!
                float[] targets = new float[6];
                if (hasEnv)
                {
                    if (env < 0.05f)
                    {
                        // True silence / punctuation pause -> close mouth cleanly
                        targetCode = 0;
                        targetAmp = 0f;
                    }
                    else if (targetCode >= 1 && targetCode <= 5)
                    {
                        float modulated = Mathf.Clamp01(targetAmp * Mathf.Lerp(0.35f, 1.05f, env));
                        targets[targetCode] = modulated;
                    }
                    else if (env > 0.14f)
                    {
                        // Audible sound during a tiny gap between word boundaries -> gentle hold
                        targets[_lastAudibleVisemeCode] = Mathf.Clamp01(env * 0.52f);
                    }
                }
                else if (targetCode >= 1 && targetCode <= 5)
                {
                    // Envelope decoding in progress or unavailable -> use timeline amplitude directly
                    targets[targetCode] = Mathf.Clamp01(targetAmp * 0.85f);
                }

                // Slight softening when strong facial emotion is active so mesh doesn't over-deform
                float emoScale = _hasActiveEmotion ? 0.88f : 1.0f;

                for (int k = 1; k <= 5; k++)
                {
                    float tgt = targets[k] * emoScale;
                    float speed = tgt > _smoothedViseme[k] ? 30.0f : 20.0f;
                    float alpha = 1f - Mathf.Exp(-speed * dt);
                    _smoothedViseme[k] = Mathf.Lerp(_smoothedViseme[k], tgt, alpha);
                    if (_smoothedViseme[k] < 0.004f) _smoothedViseme[k] = 0f;
                    else anyVowelActive = true;
                    expr.SetWeight(VrmVowelKeys[k], _smoothedViseme[k]);
                }
            }
            else if (_speakUntilTime > 0f)
            {
                // Smoothly close mouth down to 0 after speech ends
                float alpha = 1f - Mathf.Exp(-24.0f * dt);
                for (int k = 1; k <= 5; k++)
                {
                    _smoothedViseme[k] = Mathf.Lerp(_smoothedViseme[k], 0f, alpha);
                    if (_smoothedViseme[k] < 0.004f) _smoothedViseme[k] = 0f;
                    else anyVowelActive = true;
                    expr.SetWeight(VrmVowelKeys[k], _smoothedViseme[k]);
                }
                if (!anyVowelActive)
                {
                    _speakUntilTime = 0f;
                    _visemeTimeline.Clear();
                    _rmsEnvelope = null;
                }
            }

            if (_hasActiveEmotion)
            {
                if (now < _emotionUntilTime)
                {
                    float remain = _emotionUntilTime - now;
                    float w = remain < 0.6f ? Mathf.Clamp01(remain / 0.6f) * 0.72f : 0.72f;
                    expr.SetWeight(_activeEmotionKey, w);
                }
                else
                {
                    expr.SetWeight(_activeEmotionKey, 0f);
                    _hasActiveEmotion = false;
                }
            }
        }

        private void EnsureTtsAudioSource()
        {
            if (_ttsAudioSource == null)
            {
                _ttsAudioSource = gameObject.AddComponent<AudioSource>();
                _ttsAudioSource.playOnAwake = false;
                _ttsAudioSource.loop = false;
                _ttsAudioSource.spatialBlend = 0f;
            }
        }

        private void StopTtsAudioSource()
        {
            if (_syncSpeakCo != null)
            {
                try { StopCoroutine(_syncSpeakCo); } catch { }
                _syncSpeakCo = null;
            }
            _useWasapiClock = false;
            _wasapiOutBps = 0;
            _activeAudioDurSec = 0f;
            if (_wasapiOut != null)
            {
                try { _wasapiOut.Stop(); } catch { }
                try { _wasapiOut.Dispose(); } catch { }
                _wasapiOut = null;
            }
            if (_wasapiStream != null)
            {
                try { _wasapiStream.Dispose(); } catch { }
                _wasapiStream = null;
            }
            if (_wasapiMem != null)
            {
                try { _wasapiMem.Dispose(); } catch { }
                _wasapiMem = null;
            }
            _useAudioSourceClock = false;
            if (_ttsAudioSource != null)
            {
                try { _ttsAudioSource.Stop(); _ttsAudioSource.clip = null; } catch { }
            }
            if (_ttsLoadedClip != null)
            {
                try { Destroy(_ttsLoadedClip); } catch { }
                _ttsLoadedClip = null;
            }
        }

        private static void ScalePcmBytesInPlace(byte[] pcm, WaveFormat wf, float scale)
        {
            if (pcm == null || wf == null || scale >= 0.995f) return;
            if (wf.Encoding == WaveFormatEncoding.IeeeFloat && wf.BitsPerSample == 32)
            {
                for (int i = 0; i <= pcm.Length - 4; i += 4)
                {
                    float s = BitConverter.ToSingle(pcm, i) * scale;
                    byte[] b = BitConverter.GetBytes(s);
                    pcm[i] = b[0]; pcm[i + 1] = b[1]; pcm[i + 2] = b[2]; pcm[i + 3] = b[3];
                }
            }
            else if (wf.BitsPerSample == 16)
            {
                for (int i = 0; i <= pcm.Length - 2; i += 2)
                {
                    short v = BitConverter.ToInt16(pcm, i);
                    int sc = (int)Math.Round(v * scale);
                    if (sc > 32767) sc = 32767;
                    else if (sc < -32768) sc = -32768;
                    pcm[i] = (byte)(sc & 0xFF);
                    pcm[i + 1] = (byte)((sc >> 8) & 0xFF);
                }
            }
        }

        private static float[] ComputeRmsEnvelope50HzFromPcm(byte[] pcm, WaveFormat wf)
        {
            if (pcm == null || pcm.Length == 0 || wf == null || wf.AverageBytesPerSecond <= 0) return null;
            int blockAlign = Math.Max(1, wf.BlockAlign);
            int bytesPerFrame = Math.Max(blockAlign, wf.AverageBytesPerSecond / 50);
            bytesPerFrame -= (bytesPerFrame % blockAlign);
            if (bytesPerFrame <= 0) bytesPerFrame = blockAlign;

            bool isFloat = wf.Encoding == WaveFormatEncoding.IeeeFloat && wf.BitsPerSample == 32;
            bool isPcm16 = wf.BitsPerSample == 16;
            if (!isFloat && !isPcm16) return null;

            int frameCount = (pcm.Length + bytesPerFrame - 1) / bytesPerFrame;
            var rawRms = new List<float>(frameCount);
            for (int off = 0; off < pcm.Length; off += bytesPerFrame)
            {
                int end = Math.Min(pcm.Length, off + bytesPerFrame);
                double sumSq = 0.0;
                int samples = 0;
                if (isFloat)
                {
                    for (int i = off; i <= end - 4; i += 4)
                    {
                        float s = BitConverter.ToSingle(pcm, i);
                        sumSq += s * s;
                        samples++;
                    }
                }
                else
                {
                    for (int i = off; i <= end - 2; i += 2)
                    {
                        float s = BitConverter.ToInt16(pcm, i) / 32768f;
                        sumSq += s * s;
                        samples++;
                    }
                }
                rawRms.Add(samples > 0 ? (float)Math.Sqrt(sumSq / samples) : 0f);
            }

            if (rawRms.Count == 0) return null;
            var sorted = new List<float>(rawRms);
            sorted.Sort();
            int pIdx = Math.Min(sorted.Count - 1, Math.Max(0, (int)(sorted.Count * 0.92f)));
            float refPeak = Math.Max(0.035f, sorted[pIdx]);
            float noiseFloor = Math.Max(0.008f, refPeak * 0.09f);

            float[] norm = new float[rawRms.Count];
            for (int i = 0; i < rawRms.Count; i++)
            {
                float v = rawRms[i];
                if (v <= noiseFloor) norm[i] = 0f;
                else
                {
                    float x = (v - noiseFloor) / Math.Max(0.01f, refPeak - noiseFloor);
                    norm[i] = Mathf.Clamp01(Mathf.Sqrt(Mathf.Clamp01(x)));
                }
            }

            float[] smooth = new float[norm.Length];
            for (int i = 0; i < norm.Length; i++)
            {
                float a = i > 0 ? norm[i - 1] : norm[i];
                float b = norm[i];
                float c = i < norm.Length - 1 ? norm[i + 1] : norm[i];
                smooth[i] = a * 0.2f + b * 0.6f + c * 0.2f;
            }
            return smooth;
        }

        private IEnumerator PlaySyncedSpeechRoutine(
            int sessionId,
            string audioPath,
            int fallbackDurMs,
            int volPct,
            string visemesStr,
            string text,
            int bubbleDurMs,
            bool record,
            bool showBubble,
            string emotion
        )
        {
            // 1. Decode MP3/WAV into RAM PCM + 50Hz RMS envelope in ONE pass on ThreadPool (~40ms, zero file lock!)
            byte[] decodedPcm = null;
            WaveFormat decodedFormat = null;
            float[] decodedEnv = null;
            float decodedDurSec = 0f;
            bool decodeDone = false;
            bool hasAudioFile = !string.IsNullOrEmpty(audioPath) && File.Exists(audioPath);
            float volScale = Mathf.Clamp01(volPct / 100f);

            if (hasAudioFile)
            {
                ThreadPool.QueueUserWorkItem(_ =>
                {
                    WaveStream reader = null;
                    try
                    {
                        bool isWav = audioPath.EndsWith(".wav", StringComparison.OrdinalIgnoreCase);
                        reader = isWav ? (WaveStream)new WaveFileReader(audioPath) : new MediaFoundationReader(audioPath);
                        var wf = reader.WaveFormat;
                        using (var ms = new MemoryStream(131072))
                        {
                            byte[] tmp = new byte[16384];
                            int n;
                            while ((n = reader.Read(tmp, 0, tmp.Length)) > 0)
                                ms.Write(tmp, 0, n);
                            byte[] pcm = ms.ToArray();
                            if (pcm.Length > 0 && wf.AverageBytesPerSecond > 0)
                            {
                                decodedFormat = wf;
                                decodedDurSec = Mathf.Clamp((float)pcm.Length / wf.AverageBytesPerSecond, 0.25f, 30f);
                                decodedEnv = ComputeRmsEnvelope50HzFromPcm(pcm, wf);
                                if (volScale < 0.995f)
                                    ScalePcmBytesInPlace(pcm, wf, volScale);
                                decodedPcm = pcm;
                            }
                        }
                    }
                    catch (Exception ex)
                    {
                        Debug.LogWarning($"[HaGemiBridge] Synced NAudio decode error: {ex.Message}");
                    }
                    finally
                    {
                        try { reader?.Dispose(); } catch { }
                        decodeDone = true;
                    }
                });
            }
            else
            {
                decodeDone = true;
            }

            float waitStart = Time.unscaledTime;
            while (!decodeDone && Time.unscaledTime - waitStart < 1.5f)
            {
                if (Volatile.Read(ref _speakSessionId) != sessionId)
                    yield break;
                yield return null;
            }

            if (Volatile.Read(ref _speakSessionId) != sessionId)
                yield break;

            // 2. Prepare playback BEFORE revealing text/lip-sync so audio + text + mouth ALWAYS fire together!
            //    Try NAudio WasapiOut first; if Unity Mono rejects WasapiOut, load Unity AudioClip via UnityWebRequest!
            bool startedWasapi = false;
            if (decodedPcm != null && decodedFormat != null)
            {
                try
                {
                    _wasapiMem = new MemoryStream(decodedPcm, writable: false);
                    _wasapiStream = new RawSourceWaveStream(_wasapiMem, decodedFormat);
                    _wasapiOut = new WasapiOut(AudioClientShareMode.Shared, 50);
                    _wasapiOut.Init(_wasapiStream);
                    _wasapiOutBps = _wasapiOut.OutputWaveFormat != null ? _wasapiOut.OutputWaveFormat.AverageBytesPerSecond : 0;
                    startedWasapi = true; // initialized OK; call Play() below on exact reveal frame
                }
                catch (Exception ex)
                {
                    Debug.LogWarning($"[HaGemiBridge] WasapiOut init failed ({ex.GetType().Name}: {ex.Message}), using Unity AudioSource");
                    try { _wasapiOut?.Dispose(); } catch { }
                    _wasapiOut = null;
                    try { _wasapiStream?.Dispose(); } catch { }
                    _wasapiStream = null;
                    try { _wasapiMem?.Dispose(); } catch { }
                    _wasapiMem = null;
                    _wasapiOutBps = 0;
                }
            }

            AudioClip loadedClip = null;
            if (!startedWasapi && hasAudioFile)
            {
                string fileUri = new Uri(audioPath).AbsoluteUri;
                AudioType audioType = audioPath.EndsWith(".wav", StringComparison.OrdinalIgnoreCase)
                    ? AudioType.WAV
                    : AudioType.MPEG;
                using (var uwr = UnityWebRequestMultimedia.GetAudioClip(fileUri, audioType))
                {
                    yield return uwr.SendWebRequest();
                    if (Volatile.Read(ref _speakSessionId) != sessionId)
                        yield break;
                    if (uwr.result == UnityWebRequest.Result.Success)
                    {
                        try { loadedClip = DownloadHandlerAudioClip.GetContent(uwr); }
                        catch (Exception ex) { Debug.LogWarning($"[HaGemiBridge] AudioClip get error: {ex.Message}"); }
                    }
                    else
                    {
                        Debug.LogWarning($"[HaGemiBridge] AudioClip load failed ({uwr.result}): {uwr.error}");
                    }
                }
            }

            if (Volatile.Read(ref _speakSessionId) != sessionId)
            {
                if (loadedClip != null) Destroy(loadedClip);
                yield break;
            }

            // 3. ATOMIC SINGLE-FRAME FIRE: Audio + Text + Emotion + 5-Vowel LipSync start TOGETHER!
            float durSec = decodedDurSec > 0.05f
                ? decodedDurSec
                : ((loadedClip != null && loadedClip.length > 0.05f) ? loadedClip.length : Mathf.Clamp(fallbackDurMs / 1000f, 0.35f, 30f));

            ParseVisemeTimeline(visemesStr);
            _rmsEnvelope = decodedEnv;
            _speechDoneSent = false;
            _activeAudioDurSec = durSec;

            if (startedWasapi && _wasapiOut != null)
            {
                try
                {
                    _wasapiOut.Play();
                    _useWasapiClock = true;
                }
                catch (Exception ex)
                {
                    Debug.LogWarning($"[HaGemiBridge] WasapiOut Play() failed ({ex.GetType().Name}: {ex.Message})");
                    startedWasapi = false;
                    _useWasapiClock = false;
                }
            }

            if (!startedWasapi && loadedClip != null)
            {
                EnsureTtsAudioSource();
                _ttsLoadedClip = loadedClip;
                _ttsAudioSource.clip = loadedClip;
                _ttsAudioSource.volume = volScale;
                _ttsAudioSource.time = 0f;
                _ttsAudioSource.Play();
                _useAudioSourceClock = true;
            }

            _speakStartTime = Time.unscaledTime;
            _speakUntilTime = _speakStartTime + durSec + 0.12f;

            if (!string.IsNullOrEmpty(emotion))
                ApplyEmotion(emotion);

            if (!string.IsNullOrWhiteSpace(text))
            {
                int effBubbleMs = Math.Max(bubbleDurMs, (int)(durSec * 1000f) + 2200);
                OnReceiveChatAiMessage(text, effBubbleMs, record, showBubble);
            }

            Debug.Log($"[HaGemiBridge] SyncedSpeech fired! dur={durSec:F2}s, wasapi={startedWasapi}, clipFallback={(!startedWasapi && loadedClip != null)}, envFrames={(decodedEnv != null ? decodedEnv.Length : 0)}, visemes={_visemeTimeline.Count}");
            _syncSpeakCo = null;
        }

        private void ParseVisemeTimeline(string encoded)
        {
            _visemeTimeline.Clear();
            if (string.IsNullOrEmpty(encoded)) return;
            string[] parts = encoded.Split(';');
            for (int i = 0; i < parts.Length; i++)
            {
                string p = parts[i];
                if (string.IsNullOrEmpty(p)) continue;
                string[] f = p.Split(':');
                if (f.Length < 4) continue;
                if (int.TryParse(f[0], NumberStyles.Integer, CultureInfo.InvariantCulture, out int t0) &&
                    int.TryParse(f[1], NumberStyles.Integer, CultureInfo.InvariantCulture, out int t1) &&
                    int.TryParse(f[2], NumberStyles.Integer, CultureInfo.InvariantCulture, out int code) &&
                    int.TryParse(f[3], NumberStyles.Integer, CultureInfo.InvariantCulture, out int amp))
                {
                    if (t1 > t0 && code >= 0 && code <= 5)
                    {
                        _visemeTimeline.Add(new VisemeSeg
                        {
                            StartSec = t0 / 1000f,
                            EndSec = t1 / 1000f,
                            Code = code,
                            Amp = Mathf.Clamp01(amp / 100f)
                        });
                    }
                }
            }
        }

        private void SampleVisemeTimeline(float elapsedSec, out int code, out float amp)
        {
            code = 0;
            amp = 0f;
            int n = _visemeTimeline.Count;
            if (n == 0) return;

            // Binary search for segment containing elapsedSec
            int lo = 0, hi = n - 1, idx = -1;
            while (lo <= hi)
            {
                int mid = (lo + hi) >> 1;
                var seg = _visemeTimeline[mid];
                if (elapsedSec < seg.StartSec) hi = mid - 1;
                else if (elapsedSec > seg.EndSec) lo = mid + 1;
                else { idx = mid; break; }
            }
            if (idx < 0) return;

            var s = _visemeTimeline[idx];
            code = s.Code;
            if (code == 0) { amp = 0f; return; }

            // Gentle natural syllable contour (slight rise/hold/soften inside each segment)
            float len = Mathf.Max(0.015f, s.EndSec - s.StartSec);
            float u = Mathf.Clamp01((elapsedSec - s.StartSec) / len);
            float contour = 1.0f;
            if (u < 0.15f) contour = Mathf.Lerp(0.65f, 1.0f, u / 0.15f);
            else if (u > 0.85f) contour = Mathf.Lerp(1.0f, 0.72f, (u - 0.85f) / 0.15f);
            amp = s.Amp * contour;
        }

        private static float SampleEnvelope(float[] env, float elapsedSec)
        {
            if (env == null || env.Length == 0) return 0f;
            float fIdx = elapsedSec * 50.0f; // 20ms hop = 50 Hz
            int i0 = Mathf.FloorToInt(fIdx);
            if (i0 < 0) return env[0];
            if (i0 >= env.Length - 1) return env[env.Length - 1];
            float frac = fIdx - i0;
            return Mathf.Lerp(env[i0], env[i0 + 1], frac);
        }

        private void StartAudioEnvelopeDecode(string path, int sessionId)
        {
            ThreadPool.QueueUserWorkItem(_ =>
            {
                try
                {
                    float[] env = DecodeAudioRmsEnvelope50Hz(path);
                    if (env != null && env.Length > 0 && Volatile.Read(ref _speakSessionId) == sessionId)
                    {
                        _rmsEnvelope = env;
                    }
                }
                catch (Exception ex)
                {
                    Debug.LogWarning($"[HaGemiBridge] Audio RMS decode skipped: {ex.Message}");
                }
            });
        }

        private static float[] DecodeAudioRmsEnvelope50Hz(string path)
        {
            if (string.IsNullOrEmpty(path) || !File.Exists(path)) return null;
            WaveStream reader = null;
            try
            {
                bool isWav = path.EndsWith(".wav", StringComparison.OrdinalIgnoreCase);
                reader = isWav ? (WaveStream)new WaveFileReader(path) : new MediaFoundationReader(path);
                var wf = reader.WaveFormat;
                int blockAlign = Math.Max(1, wf.BlockAlign);
                int bytesPerFrame = Math.Max(blockAlign, (wf.AverageBytesPerSecond / 50));
                bytesPerFrame -= (bytesPerFrame % blockAlign);
                if (bytesPerFrame <= 0) bytesPerFrame = blockAlign;

                byte[] buf = new byte[bytesPerFrame];
                var rawRms = new List<float>(256);
                bool isFloat = wf.Encoding == WaveFormatEncoding.IeeeFloat && wf.BitsPerSample == 32;
                bool isPcm16 = wf.BitsPerSample == 16;

                int read;
                while ((read = reader.Read(buf, 0, buf.Length)) > 0)
                {
                    double sumSq = 0.0;
                    int samples = 0;
                    if (isFloat)
                    {
                        for (int i = 0; i <= read - 4; i += 4)
                        {
                            float s = BitConverter.ToSingle(buf, i);
                            sumSq += s * s;
                            samples++;
                        }
                    }
                    else if (isPcm16)
                    {
                        for (int i = 0; i <= read - 2; i += 2)
                        {
                            float s = BitConverter.ToInt16(buf, i) / 32768f;
                            sumSq += s * s;
                            samples++;
                        }
                    }
                    else
                    {
                        break;
                    }
                    float rms = samples > 0 ? (float)Math.Sqrt(sumSq / samples) : 0f;
                    rawRms.Add(rms);
                }

                if (rawRms.Count == 0) return null;

                // Robust normalization using 92nd percentile so single peaks don't crush speech dynamics
                var sorted = new List<float>(rawRms);
                sorted.Sort();
                int pIdx = Math.Min(sorted.Count - 1, Math.Max(0, (int)(sorted.Count * 0.92f)));
                float refPeak = Math.Max(0.035f, sorted[pIdx]);
                float noiseFloor = Math.Max(0.008f, refPeak * 0.09f);

                float[] norm = new float[rawRms.Count];
                for (int i = 0; i < rawRms.Count; i++)
                {
                    float v = rawRms[i];
                    if (v <= noiseFloor)
                    {
                        norm[i] = 0f;
                    }
                    else
                    {
                        float x = (v - noiseFloor) / Math.Max(0.01f, refPeak - noiseFloor);
                        // Gentle sqrt compression makes softer syllables clearly visible
                        norm[i] = Mathf.Clamp01(Mathf.Sqrt(Mathf.Clamp01(x)));
                    }
                }

                // 3-tap light smoothing (0.2, 0.6, 0.2) to eliminate frame-to-frame jitter
                float[] smooth = new float[norm.Length];
                for (int i = 0; i < norm.Length; i++)
                {
                    float a = i > 0 ? norm[i - 1] : norm[i];
                    float b = norm[i];
                    float c = i < norm.Length - 1 ? norm[i + 1] : norm[i];
                    smooth[i] = a * 0.2f + b * 0.6f + c * 0.2f;
                }
                return smooth;
            }
            finally
            {
                try { reader?.Dispose(); } catch { }
            }
        }

        private Animator FindActiveAnimator()
        {
            if (_cachedVrm != null)
            {
                var a = _cachedVrm.GetComponentInChildren<Animator>();
                if (a != null && a.isHuman) return a;
            }
            if (_mainMenuActions != null)
            {
                try
                {
                    var f = typeof(MenuActions).GetField("currentAnimator", BF);
                    if (f != null && f.GetValue(_mainMenuActions) is Animator a && a != null) return a;
                }
                catch { }
            }
            foreach (var a in FindObjectsByType<Animator>(FindObjectsInactive.Exclude, FindObjectsSortMode.None))
            {
                if (a != null && a.isHuman && a.gameObject.activeInHierarchy)
                    return a;
            }
            return null;
        }

        private void HandleCommandJson(string json)
        {
            if (string.IsNullOrEmpty(json)) return;
            string cmd = ExtractJsonString(json, "cmd");
            switch (cmd)
            {
                case "open_radial":
                    OpenPrunedMateRadial();
                    break;
                case "open_hagemi_radial":
                    OpenHaGemiPrimaryRadial();
                    break;
                case "close_menus":
                    CloseMateMenus(includeChat: true);
                    break;
                case "open_native_chat":
                    OpenNativeChatPanel(toggleIfOpen: false);
                    break;
                case "toggle_native_chat":
                    OpenNativeChatPanel(toggleIfOpen: true);
                    break;
                case "toggle_big_screen":
                    ToggleBigScreenMode();
                    break;
                case "chat_user_msg":
                    OnReceiveChatUserMessage(ExtractJsonString(json, "text"));
                    break;
                case "chat_ai_msg":
                {
                    string text = ExtractJsonString(json, "text");
                    int durMs = ExtractJsonInt(json, "duration_ms", 12000);
                    bool record = json.IndexOf("\"record\":false", StringComparison.OrdinalIgnoreCase) < 0 &&
                                  json.IndexOf("\"record\": false", StringComparison.OrdinalIgnoreCase) < 0;
                    OnReceiveChatAiMessage(text, durMs, record);
                    break;
                }
                case "chat_unlock":
                    OnReceiveChatUnlock(ExtractJsonString(json, "text"));
                    break;
                case "sync_toggles":
                    _ttsEnabledState = json.IndexOf("\"tts\":false", StringComparison.OrdinalIgnoreCase) < 0 &&
                                       json.IndexOf("\"tts\": false", StringComparison.OrdinalIgnoreCase) < 0;
                    _autoEnabledState = json.IndexOf("\"auto\":false", StringComparison.OrdinalIgnoreCase) < 0 &&
                                        json.IndexOf("\"auto\": false", StringComparison.OrdinalIgnoreCase) < 0;
                    break;
                case "set_topmost":
                {
                    bool tm = json.IndexOf("\"topmost\":false", StringComparison.OrdinalIgnoreCase) < 0 &&
                              json.IndexOf("\"topmost\": false", StringComparison.OrdinalIgnoreCase) < 0;
                    SetUnityTopmost(tm);
                    break;
                }
                case "allow_foreground":
                    GrantForegroundToHaGemi();
                    break;
                case "set_visible":
                {
                    bool vis = json.IndexOf("\"visible\":false", StringComparison.OrdinalIgnoreCase) < 0 &&
                               json.IndexOf("\"visible\": false", StringComparison.OrdinalIgnoreCase) < 0;
                    _visibleRequested = vis;
                    if (!vis) ClearNormalFloatBubbles();
                    if (_windowRevealed)
                    {
                        if (_unityHwnd == IntPtr.Zero) _unityHwnd = BridgeBootstrap.FindOwnUnityWindowStatic();
                        if (_unityHwnd != IntPtr.Zero) ShowWindow(_unityHwnd, vis ? SW_SHOWNOACTIVATE : SW_HIDE);
                    }
                    break;
                }
                case "speak":
                {
                    int durMs = ExtractJsonInt(json, "duration_ms", 2500);
                    string audioPath = ExtractJsonString(json, "audio_path");
                    string visemesStr = ExtractJsonString(json, "visemes");
                    int sess = Interlocked.Increment(ref _speakSessionId);

                    if (durMs <= 0)
                    {
                        StopTtsAudioSource();
                        _visemeTimeline.Clear();
                        _rmsEnvelope = null;
                        _speakUntilTime = Time.unscaledTime;
                    }
                    else
                    {
                        float durSec = Mathf.Clamp(durMs / 1000f, 0.35f, 30f);
                        _speakStartTime = Time.unscaledTime;
                        _speakUntilTime = _speakStartTime + durSec;
                        ParseVisemeTimeline(visemesStr);
                        _rmsEnvelope = null;
                        if (!string.IsNullOrEmpty(audioPath) && File.Exists(audioPath))
                        {
                            StartAudioEnvelopeDecode(audioPath, sess);
                        }
                        Debug.Log($"[HaGemiBridge] LipSync start: durMs={durMs}, visemes={_visemeTimeline.Count}, audio={(!string.IsNullOrEmpty(audioPath) ? Path.GetFileName(audioPath) : "none")}");
                    }

                    // Also extend currently visible normal-mode bubble to outlast TTS cleanly!
                    if (_normalFloatItems.Count > 0 && durMs > 0)
                    {
                        var last = _normalFloatItems[_normalFloatItems.Count - 1];
                        last.ExpireAt = Mathf.Max(last.ExpireAt, Time.unscaledTime + durMs / 1000f + 2.5f);
                        _normalFloatItems[_normalFloatItems.Count - 1] = last;
                    }
                    break;
                }
                case "speak_sync":
                {
                    int durMs = ExtractJsonInt(json, "duration_ms", 2500);
                    int bubbleDurMs = ExtractJsonInt(json, "bubble_duration_ms", 12000);
                    int volPct = ExtractJsonInt(json, "volume", 100);
                    string audioPath = ExtractJsonString(json, "audio_path");
                    string visemesStr = ExtractJsonString(json, "visemes");
                    string text = ExtractJsonString(json, "text");
                    string emotion = (ExtractJsonString(json, "emotion") ?? "").ToLowerInvariant();
                    bool record = json.IndexOf("\"record\":false", StringComparison.OrdinalIgnoreCase) < 0 &&
                                  json.IndexOf("\"record\": false", StringComparison.OrdinalIgnoreCase) < 0;
                    bool showBubble = json.IndexOf("\"show_bubble\":false", StringComparison.OrdinalIgnoreCase) < 0 &&
                                      json.IndexOf("\"show_bubble\": false", StringComparison.OrdinalIgnoreCase) < 0;

                    int sess = Interlocked.Increment(ref _speakSessionId);
                    StopTtsAudioSource();
                    _syncSpeakCo = StartCoroutine(PlaySyncedSpeechRoutine(
                        sess, audioPath, durMs, volPct, visemesStr, text, bubbleDurMs, record, showBubble, emotion
                    ));
                    break;
                }
                case "emotion":
                    ApplyEmotion((ExtractJsonString(json, "name") ?? "").ToLowerInvariant());
                    break;
                case "ping":
                {
                    int cbCount = 0;
                    try
                    {
                        if (_chatBot != null && F_cb_chatBubbles?.GetValue(_chatBot) is IList l) cbCount = l.Count;
                    }
                    catch { }
                    SendEvent(
                        "{\"event\":\"pong\",\"patched\":" + (_menuPatched ? "true" : "false") +
                        ",\"chat_open\":" + (IsNativeChatOpen() ? "true" : "false") +
                        ",\"big_screen\":" + (IsBigScreenActive() ? "true" : "false") +
                        ",\"hagemi_wheel_open\":" + (IsWheelOpen(_haGemiRadialMenu) ? "true" : "false") +
                        ",\"history_count\":" + _chatHistory.Count +
                        ",\"chat_bubbles\":" + cbCount +
                        ",\"normal_bubbles\":" + _normalFloatItems.Count + "}"
                    );
                    break;
                }
                case "quit":
                    Application.Quit();
                    break;
            }
        }

        private void ApplyEmotion(string emo)
        {
            if (_cachedVrm != null && _cachedVrm.Runtime != null && _cachedVrm.Runtime.Expression != null && _hasActiveEmotion)
                _cachedVrm.Runtime.Expression.SetWeight(_activeEmotionKey, 0f);

            switch (emo)
            {
                case "happy":
                case "confident":
                    _activeEmotionKey = ExpressionKey.Happy;
                    _hasActiveEmotion = true;
                    break;
                case "shocked":
                case "surprised":
                case "curious":
                    _activeEmotionKey = ExpressionKey.Surprised;
                    _hasActiveEmotion = true;
                    break;
                case "angry":
                    _activeEmotionKey = ExpressionKey.Angry;
                    _hasActiveEmotion = true;
                    break;
                case "sad":
                    _activeEmotionKey = ExpressionKey.Sad;
                    _hasActiveEmotion = true;
                    break;
                case "relieved":
                case "relaxed":
                    _activeEmotionKey = ExpressionKey.Relaxed;
                    _hasActiveEmotion = true;
                    break;
                default:
                    _hasActiveEmotion = false;
                    return;
            }
            _emotionUntilTime = Time.unscaledTime + 4.2f;
        }

        private static string EscapeJsonString(string s)
        {
            if (string.IsNullOrEmpty(s)) return "";
            var sb = new StringBuilder(s.Length + 16);
            foreach (char c in s)
            {
                switch (c)
                {
                    case '"': sb.Append("\\\""); break;
                    case '\\': sb.Append("\\\\"); break;
                    case '\b': sb.Append("\\b"); break;
                    case '\f': sb.Append("\\f"); break;
                    case '\n': sb.Append("\\n"); break;
                    case '\r': sb.Append("\\r"); break;
                    case '\t': sb.Append("\\t"); break;
                    default:
                        if (c < 0x20) sb.AppendFormat("\\u{0:x4}", (int)c);
                        else sb.Append(c);
                        break;
                }
            }
            return sb.ToString();
        }

        private static string ReadJsonStringAt(string json, int openQuoteIndex, out int closeQuoteIndex)
        {
            var sb = new StringBuilder();
            int i = openQuoteIndex + 1;
            while (i < json.Length)
            {
                char c = json[i++];
                if (c == '"')
                {
                    closeQuoteIndex = i - 1;
                    return sb.ToString();
                }
                if (c == '\\' && i < json.Length)
                {
                    char esc = json[i++];
                    switch (esc)
                    {
                        case '"': sb.Append('"'); break;
                        case '\\': sb.Append('\\'); break;
                        case '/': sb.Append('/'); break;
                        case 'b': sb.Append('\b'); break;
                        case 'f': sb.Append('\f'); break;
                        case 'n': sb.Append('\n'); break;
                        case 'r': sb.Append('\r'); break;
                        case 't': sb.Append('\t'); break;
                        case 'u':
                            if (i + 4 <= json.Length &&
                                ushort.TryParse(json.Substring(i, 4), NumberStyles.HexNumber, CultureInfo.InvariantCulture, out ushort u))
                            {
                                sb.Append((char)u);
                                i += 4;
                            }
                            break;
                        default: sb.Append(esc); break;
                    }
                }
                else
                {
                    sb.Append(c);
                }
            }
            closeQuoteIndex = json.Length - 1;
            return sb.ToString();
        }

        private static string ExtractJsonString(string json, string key)
        {
            string pat = "\"" + key + "\"";
            int idx = json.IndexOf(pat, StringComparison.Ordinal);
            if (idx < 0) return "";
            int colon = json.IndexOf(':', idx + pat.Length);
            if (colon < 0) return "";
            int q1 = json.IndexOf('"', colon + 1);
            if (q1 < 0) return "";
            return ReadJsonStringAt(json, q1, out _);
        }

        private static int ExtractJsonInt(string json, string key, int defVal)
        {
            string pat = "\"" + key + "\"";
            int idx = json.IndexOf(pat, StringComparison.Ordinal);
            if (idx < 0) return defVal;
            int colon = json.IndexOf(':', idx + pat.Length);
            if (colon < 0) return defVal;
            int p = colon + 1;
            while (p < json.Length && (json[p] == ' ' || json[p] == '"')) p++;
            int start = p;
            if (p < json.Length && json[p] == '-') p++;
            while (p < json.Length && char.IsDigit(json[p])) p++;
            return int.TryParse(json.Substring(start, p - start), out int v) ? v : defVal;
        }

        private static bool IsProcessAlive(int pid)
        {
            try
            {
                var p = Process.GetProcessById(pid);
                return p != null && !p.HasExited;
            }
            catch { return false; }
        }

        private void RecvLoop()
        {
            byte[] buf = new byte[65535];
            while (_running && _recvSocket != null)
            {
                try
                {
                    int n = _recvSocket.Receive(buf, 0, buf.Length, SocketFlags.None);
                    if (n > 0)
                        _cmdQueue.Enqueue(Encoding.UTF8.GetString(buf, 0, n));
                }
                catch (SocketException)
                {
                    if (!_running) break;
                }
                catch
                {
                    if (!_running) break;
                }
            }
        }

        private void SendEvent(string json)
        {
            if (_sendSocket == null || _eventPort <= 0) return;
            try
            {
                byte[] bytes = Encoding.UTF8.GetBytes(json);
                _sendSocket.Send(bytes);
            }
            catch { }
        }

        private void OnDestroy()
        {
            StopTtsAudioSource();
            _running = false;
            try { _recvSocket?.Close(); } catch { }
            try { _sendSocket?.Close(); } catch { }
        }
    }
}

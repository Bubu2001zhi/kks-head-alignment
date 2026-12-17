// Liangzai Maid R5.1 -> Somnia character assembly: apply Liangzai parts on KKStudioFemale,
// render QA screenshots, save a KKS card.
using System;
using System.Collections.Generic;
using System.IO;
using System.Linq;
using System.Text;
using KoikatsuStudio;
using Newtonsoft.Json.Linq;
using UnityEditor;
using UnityEditor.SceneManagement;
using UnityEngine;
using UnityEngine.Rendering;
using UnityEngine.Rendering.Universal;

namespace LiangzaiPort
{
    public static class LiangzaiCardAssembler
    {
        const string ModGuid = "liangzai.maid.port";
        static readonly string OutputDir = Path.Combine(Environment.GetEnvironmentVariable("LIANGZAI_SOMNIA_DIR") ?? "", "output");
        static readonly string QaDir = Path.Combine(Environment.GetEnvironmentVariable("LIANGZAI_SOMNIA_DIR") ?? "", "qa");
        static readonly string SomniaCompiledCards = Environment.GetEnvironmentVariable("SOMNIA_COMPILED_CARDS") ?? "";
        static readonly string SomniaSourceCards = Environment.GetEnvironmentVariable("SOMNIA_SOURCE_CARDS") ?? "";

        [MenuItem("Tools/LiangzaiPort/3. Assemble Liangzai Character + QA Renders + Card")]
        public static void Run()
        {
            Directory.CreateDirectory(OutputDir);
            Directory.CreateDirectory(QaDir);
            Directory.CreateDirectory(SomniaCompiledCards);
            Directory.CreateDirectory(SomniaSourceCards);
            var sb = new StringBuilder();

            EditorSceneManager.OpenScene("Assets/Scenes/KKStudioFemale.unity", OpenSceneMode.Single);
            var cc = UnityEngine.Object.FindFirstObjectByType<KKCharacterController>();
            if (cc == null) throw new InvalidOperationException("KKCharacterController not found");
            cc.Release();
            cc.Initialize();
            if (!cc.Ready) throw new InvalidOperationException("KK init failed: " + cc.status);
            sb.AppendLine("ready=" + cc.Ready + " status=" + cc.status);
            if (cc.Mods != null && cc.Mods.warnings != null)
                foreach (var w in cc.Mods.warnings.Take(20)) sb.AppendLine("W:" + w);

            var myParts = cc.Config.parts.Where(p => p.modGuid == ModGuid).ToArray();
            sb.AppendLine("myParts=" + myParts.Length);
            KKPart Find(int cat, string asset)
            {
                var p = myParts.FirstOrDefault(x => x.category == cat && x.asset == asset);
                if (p == null) throw new InvalidOperationException("Missing part " + cat + " " + asset);
                return p;
            }

            cc.BatchChanges(() =>
            {
                cc.SetNames("靓仔", "女仆 R5.1", "Liangzai");

                // Remove default clothing we replace
                foreach (var rm in new[] { "bottoms", "bra", "underwear", "gloves", "pantyhose" })
                    cc.RemovePart(rm);

                // Hair
                cc.HairSameSetting = false;
                cc.HairAutoSetting = false;
                cc.HairAutoOutline = false;
                cc.HairAutoGloss = false;
                cc.RemovePart("hairSide");
                cc.RemovePart("hairExtension");
                cc.SelectPart(Find(101, "liangzai_hair_back"));
                cc.SelectPart(Find(102, "liangzai_hair_front"));
                foreach (var hg in new[] { "hairBack", "hairFront" })
                {
                    cc.SetMaterialColor(hg, "_Color", Color.white);
                    cc.SetMaterialColor(hg, "_RootColor", Color.white);
                    cc.SetMaterialColor(hg, "_TipColor", Color.white);
                    cc.SetMaterialColor(hg, "_GlossColor", new Color(0.85f, 0.80f, 0.75f, 1f));
                    cc.SetMaterialColor(hg, "_OutlineColor", new Color(0.25f, 0.20f, 0.15f, 1f));
                }

                // Tops (coat + skirt + apron etc. merged in one prefab)
                cc.SelectPart(Find(105, "liangzai_top"));
                cc.SetColor("tops", Color.white);

                // Socks
                cc.SelectPart(Find(111, "liangzai_socks"));
                cc.SetColor("socks", Color.white);

                // Accessories
                for (int s = 0; s < 20; s++) cc.ClearAccessorySlot(s);
                void EquipAcc(int slot, int cat, string asset, string parentKey)
                {
                    var p = Find(cat, asset);
                    cc.AccessoryState(slot).parentKey = parentKey;
                    cc.SelectAccessory(slot, p);
                    cc.SetAccessoryParent(slot, parentKey);
                    cc.SetAccessoryTransform(slot, 0, 0, Vector3.zero);
                    cc.SetAccessoryTransform(slot, 0, 1, Vector3.zero);
                    cc.SetAccessoryTransform(slot, 0, 2, Vector3.one);
                    for (int c = 0; c < 4; c++) cc.SetAccessoryColor(slot, c, Color.white);
                }
                EquipAcc(0, 121, "liangzai_ears", "a_n_headtop");
                EquipAcc(1, 121, "liangzai_headdress", "a_n_headtop");
                EquipAcc(2, 121, "liangzai_ribbons", "a_n_headtop");
                EquipAcc(3, 122, "liangzai_tail", "a_n_waist");

                cc.ApplyShape(false);
            });
            sb.AppendLine("assembly done, active parts: " + string.Join(",", cc.Config.parts.Where(p => p.modGuid == ModGuid).Select(p => p.asset)));

            // Fix bounds for our Liangzai SMRs: their local bounds were computed in unit space,
            // but transforms are under rig anchors -> recenter to world character centre.
            foreach (var sr in UnityEngine.Object.FindObjectsByType<SkinnedMeshRenderer>(FindObjectsSortMode.None))
            {
                if (!sr.name.StartsWith("o_liangzai")) continue;
                Vector3 wc = new Vector3(0f, 1.25f, -0.02f);
                Vector3 lc = sr.transform.InverseTransformPoint(wc);
                sr.localBounds = new Bounds(lc, new Vector3(2.2f, 2.2f, 2.2f));
            }

            // Save card
            cc.EnableFrame(true, true);
            cc.EnableFrame(false, true);
            string cardPath = Path.Combine(OutputDir, "KKFemale_靓仔_女仆R5.1.png");
            string saved = cc.SaveCard(cardPath);
            sb.AppendLine("SaveCard=" + saved + " exists=" + File.Exists(cardPath));
            if (File.Exists(cardPath))
            {
                File.Copy(cardPath, Path.Combine(SomniaCompiledCards, Path.GetFileName(cardPath)), true);
                File.Copy(cardPath, Path.Combine(SomniaSourceCards, Path.GetFileName(cardPath)), true);
            }

            // QA renders
            var canvases = UnityEngine.Object.FindObjectsByType<Canvas>(FindObjectsSortMode.None).Where(c => c.enabled).ToArray();
            foreach (var c in canvases) c.enabled = false;
            var camGo = new GameObject("LiangzaiQaCam");
            var qaCam = camGo.AddComponent<Camera>();
            qaCam.clearFlags = CameraClearFlags.SolidColor;
            qaCam.backgroundColor = new Color(0.24f, 0.26f, 0.31f, 1f);
            qaCam.nearClipPlane = 0.05f; qaCam.farClipPlane = 50f;
            var qExtra = camGo.AddComponent<UniversalAdditionalCameraData>();
            qExtra.renderPostProcessing = false;

            void RenderView(string filename, Vector3 camPos, Vector3 targetPos, float fov, int w = 768, int h = 1024)
            {
                var rt = RenderTexture.GetTemporary(w, h, 24, RenderTextureFormat.ARGB32);
                var tex = new Texture2D(w, h, TextureFormat.RGBA32, false);
                var prev = RenderTexture.active;
                try
                {
                    qaCam.fieldOfView = fov;
                    qaCam.aspect = (float)w / h;
                    qaCam.ResetProjectionMatrix();
                    camGo.transform.position = camPos;
                    camGo.transform.LookAt(targetPos, Vector3.up);
                    RenderPipeline.SubmitRenderRequest(qaCam, new UniversalRenderPipeline.SingleCameraRequest { destination = rt });
                    RenderTexture.active = rt;
                    tex.ReadPixels(new Rect(0, 0, w, h), 0, 0);
                    tex.Apply();
                    File.WriteAllBytes(Path.Combine(QaDir, filename), tex.EncodeToPNG());
                    sb.AppendLine("rendered " + filename);
                }
                finally
                {
                    RenderTexture.active = prev;
                    RenderTexture.ReleaseTemporary(rt);
                    UnityEngine.Object.DestroyImmediate(tex);
                }
            }

            try
            {
                RenderView("verify_front.png", new Vector3(0f, 0.92f, 2.6f), new Vector3(0f, 0.88f, 0f), 30f);
                RenderView("verify_back.png", new Vector3(0f, 0.92f, -2.6f), new Vector3(0f, 0.88f, 0f), 30f);
                RenderView("verify_face.png", new Vector3(0.02f, 1.42f, 0.75f), new Vector3(0f, 1.40f, 0f), 32f);
                RenderView("verify_34.png", new Vector3(1.5f, 1.05f, 2.0f), new Vector3(0f, 0.88f, 0f), 30f);
            }
            catch (Exception e) { sb.AppendLine("RENDER_EXCEPTION: " + e); }
            finally { foreach (var c in canvases) if (c != null) c.enabled = true; }

            File.WriteAllText(Path.Combine(QaDir, "assemble_report.txt"), sb.ToString(), new UTF8Encoding(false));
            Debug.Log("[LiangzaiAssembler]\n" + sb);
        }
    }
}




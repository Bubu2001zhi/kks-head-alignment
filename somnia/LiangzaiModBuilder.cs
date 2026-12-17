// Liangzai Maid R5.1 -> Somnia Studio (KK) mod builder
using System;
using System.Collections.Generic;
using System.IO;
using System.IO.Compression;
using System.Linq;
using System.Text;
using KoikatsuStudio;
using Newtonsoft.Json.Linq;
using UnityEditor;
using UnityEngine;

namespace LiangzaiPort
{
    public static class LiangzaiModBuilder
    {
        static readonly string ExportDir = Path.Combine(Environment.GetEnvironmentVariable("LIANGZAI_SOMNIA_DIR") ?? "", "export");
        static readonly string OutputDir = Path.Combine(Environment.GetEnvironmentVariable("LIANGZAI_SOMNIA_DIR") ?? "", "output");
        static readonly string WorkDir = Path.Combine(Environment.GetEnvironmentVariable("LIANGZAI_SOMNIA_DIR") ?? "", "work");
        static readonly string SomniaSourceMods = Environment.GetEnvironmentVariable("SOMNIA_SOURCE_MODS") ?? "";
        static readonly string SomniaCompiledMods = Environment.GetEnvironmentVariable("SOMNIA_COMPILED_MODS") ?? "";
        static readonly string BuildAssetRoot = "Assets/LocalGenerated/LiangzaiPort/Build";
        const string BundleName = "chara/liangzai_maid.unity6";
        const string ModGuid = "liangzai.maid.port";

        [MenuItem("Tools/LiangzaiPort/1. Build Prefabs + unity6 + zipu6")]
        public static void Run()
        {
            Directory.CreateDirectory(OutputDir);
            Directory.CreateDirectory(WorkDir);
            var manifest = JObject.Parse(File.ReadAllText(Path.Combine(ExportDir, "parts_manifest.json")));
            string texAssetDir = BuildAssetRoot + "/Textures";
            string matAssetDir = BuildAssetRoot + "/Materials";
            string meshAssetDir = BuildAssetRoot + "/Meshes";
            string prefabAssetDir = BuildAssetRoot + "/Prefabs";
            foreach (var d in new[] { BuildAssetRoot, texAssetDir, matAssetDir, meshAssetDir, prefabAssetDir })
                Directory.CreateDirectory(Path.Combine(Directory.GetCurrentDirectory(), d));
            string bundleOutDir = Path.Combine(WorkDir, "unity6_build");
            Directory.CreateDirectory(bundleOutDir);

            var srcTexDir = Path.Combine(ExportDir, "textures");
            foreach (var srcFile in Directory.GetFiles(srcTexDir, "*.png"))
                File.Copy(srcFile, Path.Combine(Directory.GetCurrentDirectory(), texAssetDir, Path.GetFileName(srcFile)), true);
            AssetDatabase.Refresh(ImportAssetOptions.ForceSynchronousImport);

            var importedTextures = new Dictionary<string, Texture2D>(StringComparer.OrdinalIgnoreCase);
            foreach (var f in Directory.GetFiles(srcTexDir, "*.png"))
            {
                string name = Path.GetFileName(f);
                var tex = AssetDatabase.LoadAssetAtPath<Texture2D>(texAssetDir + "/" + name);
                if (tex == null) { AssetDatabase.ImportAsset(texAssetDir + "/" + name, ImportAssetOptions.ForceSynchronousImport); tex = AssetDatabase.LoadAssetAtPath<Texture2D>(texAssetDir + "/" + name); }
                if (tex != null) importedTextures[name] = tex;
            }
            Debug.Log("[LiangzaiBuilder] textures imported: " + importedTextures.Count);

            // thumbnail texture for the mod
            string thumbSrc = Environment.GetEnvironmentVariable("LIANGZAI_THUMB_SRC") ?? "";
            if (File.Exists(thumbSrc))
            {
                string thumbDst = Path.Combine(Directory.GetCurrentDirectory(), texAssetDir, "liangzai_thumb.png");
                File.Copy(thumbSrc, thumbDst, true);
                AssetDatabase.ImportAsset(texAssetDir + "/liangzai_thumb.png", ImportAssetOptions.ForceSynchronousImport);
            }
            Shader toonShader = Shader.Find("KK/Toon");
            Shader transShader = Shader.Find("KK/Toon Transparent");
            if (toonShader == null || transShader == null)
                throw new InvalidOperationException("Missing KK/Toon shader!");

            var prefabNames = new List<string>();
            var partEntries = new List<Tuple<string, int, string, string>>();

            foreach (JProperty prop in manifest["parts"].Children())
            {
                string pid = prop.Name;
                var pObj = (JObject)prop.Value;
                int category = (int)pObj["category"];
                string group = (string)pObj["group"];
                string binPath = Path.Combine(ExportDir, "meshes", (string)pObj["bin"]);
                byte[] raw = File.ReadAllBytes(binPath);

                int vc = BitConverter.ToInt32(raw, 0);
                int ic = BitConverter.ToInt32(raw, 4);
                int off = 8;
                var verts = new Vector3[vc];
                for (int i = 0; i < vc; i++, off += 12)
                    verts[i] = new Vector3(BitConverter.ToSingle(raw, off), BitConverter.ToSingle(raw, off + 4), BitConverter.ToSingle(raw, off + 8));
                var nrms = new Vector3[vc];
                for (int i = 0; i < vc; i++, off += 12)
                    nrms[i] = new Vector3(BitConverter.ToSingle(raw, off), BitConverter.ToSingle(raw, off + 4), BitConverter.ToSingle(raw, off + 8));
                var uvs = new Vector2[vc];
                for (int i = 0; i < vc; i++, off += 8)
                    uvs[i] = new Vector2(BitConverter.ToSingle(raw, off), BitConverter.ToSingle(raw, off + 4));
                var bidx = new int[vc * 4];
                Buffer.BlockCopy(raw, off, bidx, 0, vc * 16); off += vc * 16;
                var bws = new float[vc * 4];
                Buffer.BlockCopy(raw, off, bws, 0, vc * 16); off += vc * 16;
                var allTris = new int[ic];
                Buffer.BlockCopy(raw, off, allTris, 0, ic * 4);

                var boneWeights = new BoneWeight[vc];
                for (int i = 0; i < vc; i++)
                    boneWeights[i] = new BoneWeight
                    {
                        boneIndex0 = bidx[i * 4], boneIndex1 = bidx[i * 4 + 1], boneIndex2 = bidx[i * 4 + 2], boneIndex3 = bidx[i * 4 + 3],
                        weight0 = bws[i * 4], weight1 = bws[i * 4 + 1], weight2 = bws[i * 4 + 2], weight3 = bws[i * 4 + 3],
                    };

                var bonesArr = (JArray)pObj["bones"];
                var bindposes = new Matrix4x4[bonesArr.Count];
                for (int i = 0; i < bonesArr.Count; i++)
                {
                    var a = (JArray)bonesArr[i]["bindpose"];
                    var m = new Matrix4x4();
                    m.m00 = (float)a[0]; m.m01 = (float)a[1]; m.m02 = (float)a[2]; m.m03 = (float)a[3];
                    m.m10 = (float)a[4]; m.m11 = (float)a[5]; m.m12 = (float)a[6]; m.m13 = (float)a[7];
                    m.m20 = (float)a[8]; m.m21 = (float)a[9]; m.m22 = (float)a[10]; m.m23 = (float)a[11];
                    m.m30 = (float)a[12]; m.m31 = (float)a[13]; m.m32 = (float)a[14]; m.m33 = (float)a[15];
                    bindposes[i] = m;
                }

                var subArr = (JArray)pObj["submeshes"];
                var mesh = new Mesh { name = pid + "_mesh" };
                if (vc > 65535) mesh.indexFormat = UnityEngine.Rendering.IndexFormat.UInt32;
                mesh.vertices = verts;
                mesh.normals = nrms;
                mesh.uv = uvs;
                mesh.boneWeights = boneWeights;
                mesh.bindposes = bindposes;
                mesh.subMeshCount = subArr.Count;
                for (int s = 0; s < subArr.Count; s++)
                {
                    int ioff = (int)subArr[s]["indexOffset"];
                    int icnt = (int)subArr[s]["indexCount"];
                    var tris = new int[icnt];
                    Array.Copy(allTris, ioff, tris, 0, icnt);
                    mesh.SetTriangles(tris, s);
                }
                mesh.RecalculateTangents();
                mesh.RecalculateBounds();
                string meshPath = meshAssetDir + "/" + pid + "_mesh.asset";
                AssetDatabase.CreateAsset(mesh, meshPath);

                var holder = new GameObject(pid);
                var boneMap = new Dictionary<string, Transform>(StringComparer.Ordinal);
                var boneTransforms = new Transform[bonesArr.Count];
                // first create all transforms at their authored rest position
                var restPos = new Dictionary<string, Vector3>(StringComparer.Ordinal);
                for (int i = 0; i < bonesArr.Count; i++)
                {
                    string bname = (string)bonesArr[i]["name"];
                    var pa = (JArray)bonesArr[i]["pos"];
                    restPos[bname] = new Vector3((float)pa[0], (float)pa[1], (float)pa[2]);
                }
                for (int i = 0; i < bonesArr.Count; i++)
                {
                    string bname = (string)bonesArr[i]["name"];
                    var bgo = new GameObject(bname);
                    bgo.transform.SetParent(holder.transform, false);
                    bgo.transform.position = restPos[bname];
                    boneMap[bname] = bgo.transform;
                    boneTransforms[i] = bgo.transform;
                }
                // parent: give each bone a LOCAL offset relative to its parent's rest pos
                // (so that live rig scaling (0.89) applies through the hierarchy like native parts)
                for (int i = 0; i < bonesArr.Count; i++)
                {
                    string bname = (string)bonesArr[i]["name"];
                    string pname = (string)bonesArr[i]["parent"];
                    var bgo = boneMap[bname];
                    if (!string.IsNullOrEmpty(pname) && boneMap.ContainsKey(pname) && pname != bname)
                    {
                        var pgo = boneMap[pname];
                        bgo.transform.SetParent(pgo, false);
                        bgo.transform.localPosition = restPos[bname] - restPos[pname];
                        bgo.transform.localRotation = Quaternion.identity;
                    }
                    else
                    {
                        bgo.transform.localPosition = restPos[bname];
                    }
                }

                // materials
                var matList = new Material[subArr.Count];
                for (int s = 0; s < subArr.Count; s++)
                {
                    string tfile = (string)subArr[s]["texture"];
                    bool isTrans = (bool)subArr[s]["transparent"];
                    var mat = new Material(isTrans ? transShader : toonShader) { name = pid + "_mat_" + s };
                    if (!string.IsNullOrEmpty(tfile) && importedTextures.TryGetValue(tfile, out var tex))
                        mat.SetTexture("_MainTex", tex);
                    mat.SetColor("_Color", Color.white);
                    mat.SetFloat("_KKMode", 4f);
                    mat.SetFloat("_Cutoff", isTrans ? 0.01f : 0.45f);
                    mat.SetFloat("_Opacity", 1f);
                    string matPath = matAssetDir + "/" + mat.name + ".mat";
                    AssetDatabase.CreateAsset(mat, matPath);
                    matList[s] = mat;
                }

                var rendGo = new GameObject("o_" + pid);
                rendGo.transform.SetParent(holder.transform, false);
                var smr = rendGo.AddComponent<SkinnedMeshRenderer>();
                smr.sharedMesh = mesh;
                smr.sharedMaterials = matList;
                smr.bones = boneTransforms;
                smr.rootBone = boneTransforms.Length > 0 ? boneTransforms[0] : holder.transform;
                smr.localBounds = new Bounds(new Vector3(0f, 1.5f, 0f), new Vector3(2.5f, 2.5f, 2.5f));
                smr.updateWhenOffscreen = true;

                // accessories need ChaAccessoryClothes source bridge so Somnia's Bind() remaps bones to live rig
                if (group == "accessories")
                {
                    var nmove = new GameObject("N_move");
                    nmove.transform.SetParent(holder.transform, true);
                    var scs = holder.AddComponent<KKSourceComponent>();
                    scs.sourceClass = "ChaAccessoryClothes";
                    scs.referenceKeys = new string[0];
                    scs.references = new UnityEngine.Object[0];
                    scs.renderers = new Renderer[0];
                }

                string prefabPath = prefabAssetDir + "/" + pid + ".prefab";
                var saved = PrefabUtility.SaveAsPrefabAsset(holder, prefabPath);
                UnityEngine.Object.DestroyImmediate(holder);
                prefabNames.Add(pid);
                partEntries.Add(Tuple.Create(pid, category, group, (string)pObj["id"]));
                Debug.Log("[LiangzaiBuilder] prefab " + pid + " vc=" + vc + " ic=" + ic + " bones=" + bonesArr.Count + " subs=" + subArr.Count + " saved=" + (saved != null));
            }

            AssetDatabase.SaveAssets();
            AssetDatabase.Refresh();

            var buildAssets = prefabNames.Select(n => prefabAssetDir + "/" + n + ".prefab").ToList();
            buildAssets.Add(texAssetDir + "/liangzai_thumb.png");
            var builds = new[] { new AssetBundleBuild { assetBundleName = BundleName, assetNames = buildAssets.ToArray() } };
            var abManifest = BuildPipeline.BuildAssetBundles(bundleOutDir, builds,
                BuildAssetBundleOptions.ChunkBasedCompression | BuildAssetBundleOptions.ForceRebuildAssetBundle,
                BuildTarget.StandaloneWindows64);
            if (abManifest == null) throw new InvalidOperationException("BuildAssetBundles null");
            string builtBundleAbs = Path.Combine(bundleOutDir, BundleName);
            if (!File.Exists(builtBundleAbs)) throw new FileNotFoundException("bundle missing " + builtBundleAbs);
            Debug.Log("[LiangzaiBuilder] bundle: " + builtBundleAbs + " " + new FileInfo(builtBundleAbs).Length);

            string zipPath = Path.Combine(OutputDir, "Liangzai_Maid_R5.1.zipu6");
            if (File.Exists(zipPath)) File.Delete(zipPath);
            using (var zip = ZipFile.Open(zipPath, ZipArchiveMode.Create))
            {
                void AddText(string name, string content)
                {
                    var e = zip.CreateEntry(name, System.IO.Compression.CompressionLevel.Optimal);
                    using (var sw = new StreamWriter(e.Open(), new UTF8Encoding(false))) sw.Write(content);
                }
                AddText("manifest.xml",
                    "<manifest schema-ver=\"1\">\n" +
                    "  <guid>" + ModGuid + "</guid>\n" +
                    "  <name>靓仔女仆_R5.1_套装</name>\n" +
                    "  <version>5.1.0</version>\n" +
                    "  <author>LiangzaiPort</author>\n" +
                    "  <description>靓仔女仆 R5.1：女仆全套(外套/裙/围裙/袜) + 前后发 + 兽耳 + 头饰 + 发带 + 尾巴</description>\n" +
                    "  <game>KoikatsuSunshine</game>\n" +
                    "</manifest>\n");
                zip.CreateEntryFromFile(builtBundleAbs, "abdata/" + BundleName, System.IO.Compression.CompressionLevel.NoCompression);

                int nextId = 900000;
                int nextAcc = 1;
                foreach (var e in partEntries)
                {
                    string pid = e.Item1; int cat = e.Item2; string group = e.Item3;
                    string csvName, header, row;
                    if (cat == 105)
                    {
                        AddText("abdata/list/characustom/liangzai_top.csv",
                            "105,,,,,,,,,,,,,\n0,,,,,,,,,,,,,\nAssets/Illusion/assetbundle/chara/list/characustom/00/co_top_00.bytes,,,,,,,,,,,,,\n" +
                            "ID,Kind,Possess,Name,MainManifest,MainAB,MainData,NormalData,StateType,Coordinate,NotBra,Sex,ThumbAB,ThumbTex\n" +
                            (nextId) + ",0,1,靓仔_女仆_外套裙装,abdata," + BundleName + "," + pid + ",0,0,0,1,99," + BundleName + ",liangzai_thumb\n");
                        nextId += 10;
                    }
                    else if (cat == 101)
                    {
                        AddText("abdata/list/characustom/liangzai_hair_b.csv",
                            "101,,,,,,,,,\n0,,,,,,,,,\nAssets/Illusion/assetbundle/chara/list/characustom/00/bo_hair_b_00.bytes,,,,,,,,,\n" +
                            "ID,Kind,Possess,Name,MainManifest,MainAB,MainData,ThumbAB,ThumbTex,Sex\n" +
                            (nextId) + ",0,1,靓仔_女仆_后发,abdata," + BundleName + "," + pid + ",0,0,99\n");
                        nextId += 10;
                    }
                    else if (cat == 102)
                    {
                        AddText("abdata/list/characustom/liangzai_hair_f.csv",
                            "102,,,,,,,,,\n0,,,,,,,,,\nAssets/Illusion/assetbundle/chara/list/characustom/00/bo_hair_f_00.bytes,,,,,,,,,\n" +
                            "ID,Kind,Possess,Name,MainManifest,MainAB,MainData,ThumbAB,ThumbTex,Sex\n" +
                            (nextId) + ",0,1,靓仔_女仆_前发,abdata," + BundleName + "," + pid + ",0,0,99\n");
                        nextId += 10;
                    }
                    else if (cat == 111)
                    {
                        AddText("abdata/list/characustom/liangzai_socks.csv",
                            "111,,,,,,,,,,\n0,,,,,,,,,,\nAssets/Illusion/assetbundle/chara/list/characustom/00/co_socks_00.bytes,,,,,,,,,,\n" +
                            "ID,Kind,Possess,Name,MainManifest,MainAB,MainData,StateType,Sex,ThumbAB,ThumbTex\n" +
                            (nextId) + ",2,1,靓仔_女仆_白丝过膝袜,abdata," + BundleName + "," + pid + ",1,99," + BundleName + ",liangzai_thumb\n");
                        nextId += 10;
                    }
                    else if (cat == 121)
                    {
                        AddText("abdata/list/characustom/liangzai_acs_" + pid + ".csv",
                            "121,,,,,,,,,\n0,,,,,,,,,\nAssets/Illusion/assetbundle/chara/list/characustom/00/ao_hair_00.bytes,,,,,,,,,\n" +
                            "ID,Kind,Possess,Name,MainManifest,MainAB,MainData,Parent,ThumbAB,ThumbTex\n" +
                            (nextId + nextAcc) + ",0,1,靓仔_" + pid + ",abdata," + BundleName + "," + pid + ",a_n_headtop," + BundleName + ",liangzai_thumb\n");
                        nextAcc += 1; nextId += 10;
                    }
                    else if (cat == 122)
                    {
                        AddText("abdata/list/characustom/liangzai_acs_" + pid + ".csv",
                            "122,,,,,,,,,\n0,,,,,,,,,\nAssets/Illusion/assetbundle/chara/list/characustom/00/ao_head_00.bytes,,,,,,,,,\n" +
                            "ID,Kind,Possess,Name,MainManifest,MainAB,MainData,Parent,ThumbAB,ThumbTex\n" +
                            (nextId + nextAcc) + ",0,1,靓仔_" + pid + ",abdata," + BundleName + "," + pid + ",a_n_headtop," + BundleName + ",liangzai_thumb\n");
                        nextAcc += 1; nextId += 10;
                    }
                }
            }
            // install into source project & compiled player dirs
            foreach (var dir in new[] { SomniaSourceMods, SomniaCompiledMods })
            {
                if (Directory.Exists(dir))
                {
                    File.Copy(zipPath, Path.Combine(dir, "Liangzai_Maid_R5.1.zipu6"), true);
                    Debug.Log("[LiangzaiBuilder] installed: " + Path.Combine(dir, "Liangzai_Maid_R5.1.zipu6"));
                }
            }
            File.WriteAllText(Path.Combine(OutputDir, "build.done"),
                "Built & installed Liangzai_Maid_R5.1.zipu6 at " + DateTime.Now.ToString("O") + " bytes=" + new FileInfo(zipPath).Length + "\n");
            Debug.Log("[LiangzaiBuilder] SUCCESS " + zipPath + " (" + new FileInfo(zipPath).Length + " bytes)");
        }
    }
}


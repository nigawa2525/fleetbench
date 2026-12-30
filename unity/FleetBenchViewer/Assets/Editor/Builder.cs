using System.IO;
using UnityEditor;
using UnityEditor.Build.Reporting;
using UnityEditor.SceneManagement;
using UnityEngine;

/// <summary>素材とシーンの生成、およびビルド（メニュー FleetBench、またはコマンドラインから）。</summary>
public static class Builder
{
    const string ScenePath = "Assets/Viewer.unity", MatDir = "Assets/Resources/Materials", ShapeDir = "Assets/Resources/Shapes";

    static void Mat(string name, float r, float g, float b, float glow = 0)
    {
        var m = new Material(Shader.Find("Standard")) { color = new Color(r, g, b), enableInstancing = true };
        m.SetFloat("_Glossiness", 0.15f);
        if (glow > 0)
        {
            m.EnableKeyword("_EMISSION");
            m.globalIlluminationFlags = MaterialGlobalIlluminationFlags.RealtimeIndirectEmission;
            m.SetColor("_EmissionColor", new Color(r, g, b) * glow);
        }
        AssetDatabase.CreateAsset(m, $"{MatDir}/{name}.mat");
    }

    /// <summary>当たり判定のない形状。物理演算は使わないため、実行時に作らずプレハブにしておく。</summary>
    static void Shape(PrimitiveType type)
    {
        var go = GameObject.CreatePrimitive(type);
        Object.DestroyImmediate(go.GetComponent<Collider>());
        PrefabUtility.SaveAsPrefabAsset(go, $"{ShapeDir}/{type}.prefab");
        Object.DestroyImmediate(go);
    }

    [MenuItem("FleetBench/素材とシーンを作り直す")]
    public static void Setup()
    {
        Directory.CreateDirectory(MatDir);
        Directory.CreateDirectory(ShapeDir);
        AssetDatabase.Refresh();
        Shape(PrimitiveType.Cube);
        Shape(PrimitiveType.Sphere);
        Mat("Floor", 0.17f, 0.19f, 0.23f);
        Mat("HotZone", 0.42f, 0.28f, 0.16f);
        Mat("Station", 0.1f, 0.7f, 0.7f, 0.1f);
        Mat("Shelf", 0.4f, 0.44f, 0.5f);
        Mat("Request", 1f, 0.3f, 0.7f, 0.15f);
        Mat("Cargo", 0.75f, 0.58f, 0.38f);
        Mat("Robot", 0.93f, 0.94f, 0.96f);
        Mat("Nose", 0.1f, 0.1f, 0.12f);
        Mat("Idle", 0.82f, 0.85f, 0.9f, 0.05f);
        Mat("Parking", 0.2f, 0.55f, 1f, 0.15f);
        Mat("ToPick", 1f, 0.82f, 0.15f, 0.15f);
        Mat("Loaded", 0.25f, 0.8f, 0.4f, 0.15f);
        Mat("Blocked", 1f, 0.15f, 0.15f, 0.35f);

        var scene = EditorSceneManager.NewScene(NewSceneSetup.EmptyScene, NewSceneMode.Single);
        RenderSettings.ambientMode = UnityEngine.Rendering.AmbientMode.Flat;
        RenderSettings.ambientLight = new Color(0.4f, 0.42f, 0.46f);
        var sun = new GameObject("Sun").AddComponent<Light>();
        sun.type = LightType.Directional;
        sun.intensity = 0.62f;
        sun.shadows = LightShadows.Soft;
        sun.shadowStrength = 0.45f;
        sun.transform.rotation = Quaternion.Euler(50, -35, 0);
        new GameObject("Viewer").AddComponent<Viewer>();
        EditorSceneManager.SaveScene(scene, ScenePath);
        EditorBuildSettings.scenes = new[] { new EditorBuildSettingsScene(ScenePath, true) };
        PlayerSettings.productName = "FleetBench Viewer";
        PlayerSettings.companyName = "FleetBench";
        PlayerSettings.defaultScreenWidth = 1440;
        PlayerSettings.defaultScreenHeight = 860;
        PlayerSettings.fullScreenMode = FullScreenMode.Windowed;
        PlayerSettings.resizableWindow = true;
        PlayerSettings.runInBackground = true;
        QualitySettings.shadowDistance = 140;
        AssetDatabase.SaveAssets();
    }

    static void Build(BuildTarget target, string path)
    {
        Setup();
        var r = BuildPipeline.BuildPlayer(new[] { ScenePath }, path, target, BuildOptions.None);
        Debug.Log($"BUILD {r.summary.result} {r.summary.totalSize / 1e6:0.0}MB errors={r.summary.totalErrors}");
        if (Application.isBatchMode) EditorApplication.Exit(r.summary.result == BuildResult.Succeeded ? 0 : 1);
    }

    [MenuItem("FleetBench/Mac アプリをビルド")]
    public static void Mac() => Build(BuildTarget.StandaloneOSX, "Build/FleetBenchViewer.app");

    [MenuItem("FleetBench/WebGL をビルド")]
    public static void Web()
    {
        // GitHub Pages は圧縮ファイル用のヘッダーを付けられないため、展開処理を同梱する
        PlayerSettings.WebGL.compressionFormat = WebGLCompressionFormat.Gzip;
        PlayerSettings.WebGL.decompressionFallback = true;
        PlayerSettings.WebGL.dataCaching = true;
        PlayerSettings.WebGL.template = "PROJECT:Full";
        Build(BuildTarget.WebGL, "Build/Web");
    }
}

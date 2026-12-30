using System;
using System.Collections;
using System.Collections.Generic;
using UnityEngine;

/// <summary>6方式を同じ依頼列で並べて再生する画面と操作。</summary>
public class Viewer : MonoBehaviour
{
    const float TopBar = 64, BottomBar = 92, Caption = 50;
    static readonly float[] Speeds = { 2, 6, 15, 40 };
    static readonly (string, Color)[] Legend =
    {
        ("待機中", new Color(0.82f, 0.85f, 0.9f)), ("待機場所へ移動", new Color(0.25f, 0.6f, 1f)),
        ("棚を取りに移動", new Color(1f, 0.85f, 0.2f)), ("棚を搬送中", new Color(0.3f, 0.85f, 0.45f)),
        ("渋滞で停止", new Color(1f, 0.25f, 0.25f)), ("依頼待ちの棚", new Color(1f, 0.35f, 0.75f)),
        ("ステーション", new Color(0.1f, 0.75f, 0.75f)), ("依頼の集中エリア", new Color(0.55f, 0.36f, 0.2f)),
    };

    Replay replay;
    readonly List<WarehouseView> views = new List<WarehouseView>();
    int scenario = 1, speed = 1, focus = -1;
    float time, yaw = -22, pitch = 42, zoom = 1, scale = 1;
    bool playing = true;
    Font font;
    GUIStyle title, text, small, button, active;

    Scenario Current => replay.scenarios[scenario];

    void Start()
    {
        Application.targetFrameRate = 60;
        font = Resources.Load<Font>("NotoSansJP-Subset");
        replay = Replay.Load();
        for (int i = 0; i < Current.runs.Length; i++)
        {
            var go = new GameObject("Warehouse " + Current.runs[i].key);
            go.transform.position = new Vector3(i * 200, 0, 0);  // 互いのカメラに映らない間隔
            var v = go.AddComponent<WarehouseView>();
            v.Build(replay, Current.robots);
            views.Add(v);
        }
        var back = new GameObject("Background").AddComponent<Camera>();
        back.depth = -10;
        back.cullingMask = 0;
        back.clearFlags = CameraClearFlags.SolidColor;
        back.backgroundColor = new Color(0.05f, 0.06f, 0.08f);
        ReadArguments();
    }

    void Update()
    {
        if (playing)
        {
            time += Time.deltaTime * Speeds[speed];
            if (time >= Current.frames - 1) { time = Current.frames - 1; playing = false; }
        }
        scale = Mathf.Max(0.5f, Mathf.Min(Screen.width / 1440f, Screen.height / 860f));
        for (int i = 0; i < views.Count; i++)
        {
            bool visible = focus < 0 || focus == i;
            views[i].Cam.enabled = visible;
            if (!visible) continue;
            var r = Pane(i);
            r = new Rect(r.x, r.y + Caption, r.width, r.height - Caption);
            var px = new Rect(r.x * scale, Screen.height - r.yMax * scale, r.width * scale, r.height * scale);
            bool single = focus >= 0;
            views[i].Frame(px, single ? yaw : 0, single ? pitch : 62, single ? zoom : 1);
            views[i].Show(Current, Current.runs[i], time);
        }
    }

    /// <summary>方式 i の表示枠（左上原点、画面倍率を掛ける前の座標）。</summary>
    Rect Pane(int i)
    {
        float w = Screen.width / scale, h = Screen.height / scale - TopBar - BottomBar;
        if (focus >= 0) return new Rect(8, TopBar, w - 16, h - 4);
        float cw = (w - 8) / 3, ch = h / 2;
        return new Rect(8 + i % 3 * cw, TopBar + i / 3 * ch, cw - 8, ch - 6);
    }

    void Styles()
    {
        if (title != null) return;
        GUI.skin.font = font;
        title = new GUIStyle(GUI.skin.label) { fontSize = 19, normal = { textColor = Color.white }, wordWrap = false };
        text = new GUIStyle(title) { fontSize = 15 };
        small = new GUIStyle(title) { fontSize = 13, normal = { textColor = new Color(0.72f, 0.76f, 0.82f) } };
        button = new GUIStyle(GUI.skin.button) { fontSize = 14 };
        active = new GUIStyle(button) { normal = { textColor = new Color(1f, 0.85f, 0.2f) }, hover = { textColor = new Color(1f, 0.85f, 0.2f) } };
    }

    void Fill(Rect r, Color c)
    {
        var old = GUI.color;
        GUI.color = c;
        GUI.DrawTexture(r, Texture2D.whiteTexture);
        GUI.color = old;
    }

    void OnGUI()
    {
        if (replay == null) return;
        Styles();
        GUI.matrix = Matrix4x4.Scale(new Vector3(scale, scale, 1));
        float w = Screen.width / scale, h = Screen.height / scale;

        GUI.Label(new Rect(14, 2, 700, 34), "FleetBench  同じ依頼を6つの配車方式で処理する", title);
        GUI.Label(new Rect(14, 34, 900, 22), "この再生は1つの例です。方式の優劣は、3,240回の評価の平均で判断してください。", small);
        float x = w - 14 - replay.scenarios.Length * 112;
        for (int i = 0; i < replay.scenarios.Length; i++)
            if (GUI.Button(new Rect(x + i * 112, 14, 106, 34), replay.scenarios[i].label, i == scenario ? active : button))
            {
                scenario = i;
                time = 0;
                playing = true;
            }

        for (int i = 0; i < views.Count; i++)
            if (focus < 0 || focus == i) DrawPane(i);
        DrawControls(w, h);
        HandleKeys();
    }

    void DrawPane(int i)
    {
        var r = Pane(i);
        var run = Current.runs[i];
        int f = Mathf.Min((int)time, Current.frames - 1);
        Fill(new Rect(r.x, r.y, r.width, Caption), new Color(0.12f, 0.14f, 0.18f));
        GUI.Label(new Rect(r.x + 8, r.y + 1, r.width - 90, 28), $"{run.key}  {run.label}", text);
        string empty = run.delivered[f] > 0 ? ((float)run.empty[f] / run.delivered[f]).ToString("0.0") : "-";
        GUI.Label(new Rect(r.x + 8, r.y + 25, r.width - 90, 22),
            $"平均待ち {run.MeanWait(f):0.0}   納品 {run.delivered[f]}   空走/搬送 {empty}   停止 {run.blocked[f]}", small);
        if (GUI.Button(new Rect(r.xMax - 80, r.y + 10, 72, 30), focus < 0 ? "拡大" : "一覧へ", button))
        {
            focus = focus < 0 ? i : -1;
            yaw = -22; pitch = 42; zoom = 1;
        }
        if (focus < 0) return;
        var e = Event.current;
        var area = new Rect(r.x, r.y + Caption, r.width, r.height - Caption);
        if (!area.Contains(e.mousePosition)) return;
        if (e.type == EventType.MouseDrag)
        {
            yaw += e.delta.x * 0.3f;
            pitch = Mathf.Clamp(pitch + e.delta.y * 0.3f, 25, 89);
        }
        if (e.type == EventType.ScrollWheel) zoom = Mathf.Clamp(zoom * Mathf.Exp(-e.delta.y * 0.04f), 1, 6);
    }

    void DrawControls(float w, float h)
    {
        float y = h - BottomBar + 8;
        bool ended = time >= Current.frames - 1;
        if (GUI.Button(new Rect(14, y, 86, 32), playing ? "一時停止" : ended ? "最初から" : "再生", button))
        {
            if (!playing && ended) time = 0;
            playing = !playing;
        }
        for (int i = 0; i < Speeds.Length; i++)
            if (GUI.Button(new Rect(108 + i * 54, y, 50, 32), $"{Speeds[i]:0}/秒", i == speed ? active : button)) speed = i;
        float sx = 108 + Speeds.Length * 54 + 12;
        time = GUI.HorizontalSlider(new Rect(sx, y + 10, w - sx - 150, 20), time, 0, Current.frames - 1);
        GUI.Label(new Rect(w - 130, y + 5, 120, 24), $"{(int)time} / {Current.frames - 1} ステップ", small);

        float lx = 14, ly = y + 48;
        foreach (var (label, color) in Legend)
        {
            Fill(new Rect(lx, ly + 3, 14, 14), color);
            float lw = small.CalcSize(new GUIContent(label)).x;
            GUI.Label(new Rect(lx + 20, ly - 1, lw + 8, 22), label, small);
            lx += lw + 44;
        }
    }

    void HandleKeys()
    {
        var e = Event.current;
        if (e.type != EventType.KeyDown) return;
        if (e.keyCode == KeyCode.Space) playing = !playing;
        else if (e.keyCode == KeyCode.Escape) focus = -1;
        else if (e.keyCode == KeyCode.LeftArrow) time = Mathf.Max(0, time - 1);
        else if (e.keyCode == KeyCode.RightArrow) time = Mathf.Min(Current.frames - 1, time + 1);
        else return;
        e.Use();
    }

    /// <summary>画面の確認用: -shot 出力先.png -time 200 -scenario 2 -focus 5 で1枚撮って終了する。</summary>
    void ReadArguments()
    {
        string shot = null;
        var a = Environment.GetCommandLineArgs();
        for (int i = 0; i + 1 < a.Length; i++)
        {
            if (a[i] == "-shot") shot = a[i + 1];
            else if (a[i] == "-time") { time = float.Parse(a[i + 1]); playing = false; }
            else if (a[i] == "-scenario") scenario = int.Parse(a[i + 1]);
            else if (a[i] == "-focus") focus = int.Parse(a[i + 1]);
        }
        if (shot != null) StartCoroutine(Shoot(shot));
    }

    IEnumerator Shoot(string path)
    {
        yield return new WaitForSeconds(1.5f);
        ScreenCapture.CaptureScreenshot(path);
        yield return new WaitForSeconds(1.5f);
        Application.Quit();
    }
}

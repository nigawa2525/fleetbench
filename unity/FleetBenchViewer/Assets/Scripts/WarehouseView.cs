using System.Collections.Generic;
using UnityEngine;

/// <summary>1つの配車方式の倉庫を3Dで表示する。表示は時刻だけで決まり、巻き戻しもできる。</summary>
public class WarehouseView : MonoBehaviour
{
    class Robot { public Transform body, cargo; public Renderer beacon; }

    static readonly string[] MaterialNames = { "Idle", "Parking", "ToPick", "Loaded", "Blocked" };

    Replay replay;
    Material shelfMat, requestMat;
    readonly Dictionary<int, Renderer> shelves = new Dictionary<int, Renderer>();
    readonly List<Robot> robots = new List<Robot>();
    readonly HashSet<int> carried = new HashSet<int>(), waiting = new HashSet<int>();
    readonly Material[] beaconMats = new Material[5];
    Transform hotFloor;

    public Camera Cam { get; private set; }
    public Vector3 Center => transform.position + new Vector3((replay.width - 1) / 2f, 0, -(replay.height - 1) / 2f);

    static Material Mat(string name) => Resources.Load<Material>("Materials/" + name);

    Transform Box(string name, Transform parent, Vector3 pos, Vector3 size, Material mat, string shape = "Cube")
    {
        var go = Instantiate(Resources.Load<GameObject>("Shapes/" + shape), parent, false);
        go.name = name;
        go.transform.localPosition = pos;
        go.transform.localScale = size;
        go.GetComponent<Renderer>().sharedMaterial = mat;
        return go.transform;
    }

    public void Build(Replay data, int robotCount)
    {
        replay = data;
        shelfMat = Mat("Shelf");
        requestMat = Mat("Request");
        for (int i = 0; i < beaconMats.Length; i++) beaconMats[i] = Mat(MaterialNames[i]);

        var mid = new Vector3((data.width - 1) / 2f, 0, -(data.height - 1) / 2f);
        Box("Floor", transform, mid + Vector3.down * 0.1f, new Vector3(data.width + 0.6f, 0.1f, data.height + 0.6f), Mat("Floor"));
        hotFloor = Box("HotZone", transform, mid, Vector3.one, Mat("HotZone"));
        foreach (int c in data.stations)
            Box("Station", transform, data.Position(c), new Vector3(0.96f, 0.08f, 0.96f), Mat("Station"));
        foreach (int c in data.shelves)
            shelves[c] = Box("Shelf", transform, data.Position(c) + Vector3.up * 0.65f, new Vector3(0.82f, 0.5f, 0.82f), shelfMat).GetComponent<Renderer>();
        for (int i = 0; i < robotCount; i++)
        {
            var root = new GameObject("Robot " + i).transform;
            root.SetParent(transform, false);
            Box("Body", root, Vector3.up * 0.18f, new Vector3(0.66f, 0.22f, 0.74f), Mat("Robot"));
            Box("Nose", root, new Vector3(0, 0.2f, 0.36f), new Vector3(0.4f, 0.12f, 0.12f), Mat("Nose"));
            robots.Add(new Robot
            {
                body = root,
                cargo = Box("Cargo", root, Vector3.up * 0.75f, new Vector3(0.82f, 0.5f, 0.82f), Mat("Cargo")),
                beacon = Box("Beacon", root, Vector3.up * 1.25f, new Vector3(0.62f, 0.3f, 0.62f), beaconMats[0], "Sphere").GetComponent<Renderer>(),
            });
        }

        var camGo = new GameObject("Camera");
        camGo.transform.SetParent(transform, false);
        Cam = camGo.AddComponent<Camera>();
        Cam.orthographic = true;
        Cam.clearFlags = CameraClearFlags.SolidColor;
        Cam.backgroundColor = new Color(0.075f, 0.09f, 0.12f);
        Cam.nearClipPlane = 1;
        Cam.farClipPlane = 140;
    }

    /// <summary>倉庫全体が領域に収まるようにカメラを置く。</summary>
    public void Frame(Rect pixels, float yaw, float pitch, float zoom)
    {
        Cam.pixelRect = pixels;
        var rot = Quaternion.Euler(pitch, yaw, 0);
        Cam.transform.rotation = rot;
        Cam.transform.position = Center - rot * Vector3.forward * 60;
        float halfW = 0, halfH = 0;
        for (int i = 0; i < 4; i++)
        {
            var corner = new Vector3((i % 2 * 2 - 1) * (replay.width + 1) / 2f, 0, (i / 2 * 2 - 1) * (replay.height + 1) / 2f);
            var p = Quaternion.Inverse(rot) * corner;
            halfW = Mathf.Max(halfW, Mathf.Abs(p.x));
            halfH = Mathf.Max(halfH, Mathf.Abs(p.y));
        }
        Cam.orthographicSize = Mathf.Max(halfH + 0.8f, halfW / Mathf.Max(0.1f, Cam.aspect)) / zoom;
    }

    public void Show(Scenario sc, Run run, float time)
    {
        int f = Mathf.Clamp((int)time, 0, sc.frames - 1), g = Mathf.Min(f + 1, sc.frames - 1);
        float t = time - f;
        carried.Clear();
        waiting.Clear();
        for (int i = 0; i < run.reqT.Length; i++)
            if (run.Waiting(i, f)) waiting.Add(run.reqShelf[i]);

        for (int i = 0; i < sc.robots; i++)
        {
            int a = run.state[f * sc.robots + i], b = run.state[g * sc.robots + i];
            var phase = (Phase)(a % 8);
            bool loaded = phase >= Phase.ToStation;
            if (loaded) carried.Add(run.task[f * sc.robots + i]);
            var r = robots[i];
            r.body.localPosition = Vector3.Lerp(replay.Position(a / 32), replay.Position(b / 32), t);
            r.body.localRotation = Quaternion.Slerp(Heading(a), Heading(b), t);
            r.cargo.gameObject.SetActive(loaded);
            r.beacon.sharedMaterial = beaconMats[BeaconIndex(phase, a, b, g > f)];
        }
        foreach (var s in shelves)
        {
            s.Value.enabled = !carried.Contains(s.Key);
            s.Value.sharedMaterial = waiting.Contains(s.Key) ? requestMat : shelfMat;
        }
        PlaceHotZone(sc.hotZone[f]);
    }

    static Quaternion Heading(int state) => Quaternion.Euler(0, state / 8 % 4 * 90, 0);

    static int BeaconIndex(Phase phase, int now, int next, bool hasNext)
    {
        bool moving = phase == Phase.Parking || phase == Phase.ToPick || phase == Phase.ToStation || phase == Phase.ToHome;
        if (moving && hasNext && now == next) return 4;  // 進もうとして動けなかった
        if (phase == Phase.Idle) return 0;
        if (phase == Phase.Parking) return 1;
        return phase <= Phase.Lift ? 2 : 3;
    }

    /// <summary>集中エリアの範囲。境界の計算は Python の Layout.zone_of と同じ整数除算。</summary>
    void PlaceHotZone(int zone)
    {
        int zx = zone % replay.zonesX, zy = zone / replay.zonesX;
        float x0 = Ceil(zx * replay.width, replay.zonesX), x1 = Ceil((zx + 1) * replay.width, replay.zonesX);
        float y0 = Ceil(zy * replay.height, replay.zonesY), y1 = Ceil((zy + 1) * replay.height, replay.zonesY);
        hotFloor.localPosition = new Vector3((x0 + x1 - 1) / 2, -0.04f, -(y0 + y1 - 1) / 2);
        hotFloor.localScale = new Vector3(x1 - x0, 0.02f, y1 - y0);
    }

    static int Ceil(int a, int b) => (a + b - 1) / b;
}

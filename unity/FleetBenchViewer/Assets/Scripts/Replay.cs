using System;
using UnityEngine;

/// <summary>scripts/export_replay.py が書き出す再生データ。</summary>
[Serializable]
public class Replay
{
    public int width, height, zonesX, zonesY;
    public int[] shelves, stations;
    public Scenario[] scenarios;

    public static Replay Load() => JsonUtility.FromJson<Replay>(Resources.Load<TextAsset>("replay").text);

    /// <summary>セル番号をワールド座標に変換する（Pythonの y は下向き、Unityの z は上向き）。</summary>
    public Vector3 Position(int cell) => new Vector3(cell % width, 0, -(cell / width));
}

[Serializable]
public class Scenario
{
    public string label;
    public int robots, frames;
    public int[] hotZone;
    public Run[] runs;
}

public enum Phase { Idle, Parking, ToPick, Lift, ToStation, Work, ToHome, Drop }

[Serializable]
public class Run
{
    public string key, label;
    public int[] state;  // [フレーム * 台数 + ロボット] = (セル * 4 + 向き) * 8 + 動作
    public int[] task;   // 担当中の棚のセル。なければ -1
    public int[] reqT, reqShelf, reqLift;  // 依頼の時刻、棚、持ち上げた時刻（再生範囲内で未完了なら -1）
    public int[] empty, blocked, delivered;  // 再生開始からの累計

    public bool Waiting(int request, int frame) =>
        reqT[request] <= frame && (reqLift[request] < 0 || reqLift[request] > frame);

    /// <summary>再生開始後に届いた依頼の平均待ち。未処理の依頼も現時点までの待ちを含める。</summary>
    public float MeanWait(int frame)
    {
        int n = 0, sum = 0;
        for (int i = 0; i < reqT.Length; i++)
        {
            if (reqT[i] < 0 || reqT[i] > frame) continue;
            n++;
            sum += (Waiting(i, frame) ? frame : reqLift[i]) - reqT[i];
        }
        return n == 0 ? 0 : (float)sum / n;
    }
}

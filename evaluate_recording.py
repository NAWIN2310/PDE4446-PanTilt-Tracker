"""
Offline evaluation of a rig recording (no rig needed).

A recording made with the 'r' key in tracker_app.py is the raw camera view captured WHILE the
tracker was steering the rig, so the position of the object in each frame is the live centring
error the rig achieved. This tool replays such a recording through the same detector and Kalman
estimator the tracker uses and reports, per object segment:

  - detection rate (share of frames with a raw detection)
  - centring error of the raw detections (median, RMS, 95th percentile), in pixels and as a
    percentage of half the frame size, the same definition as telemetry.py
  - the effect of the Kalman filter: frame-to-frame jitter of the raw detections vs the filtered
    estimate, and how many missed frames the filter bridged by prediction

  python evaluate_recording.py recordings/rec_20261209_181140.mp4 \
      --segment pingpong:0:100 --segment football:105:190 --segment objectc:192:242

Writes docs/evaluation.json and docs/evaluation.png.
"""

import argparse
import json
import os

import cv2
import numpy as np

from ball_detector import BallDetectionPipeline, load_config
from control import ControlParams, KalmanEstimator

HERE = os.path.dirname(os.path.abspath(__file__))


def parse_segment(text):
    """'label:start_s:end_s' -> (label, start, end)."""
    label, a, b = text.split(":")
    return label, float(a), float(b)


def evaluate(path, segments):
    """Run each segment's detector + Kalman over its frames; return per-segment results."""
    cap = cv2.VideoCapture(path)
    if not cap.isOpened():
        raise SystemExit(f"Could not open {path}")
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    dt = 1.0 / fps
    cfg = load_config()
    params = ControlParams.load()
    pipes = {lbl: BallDetectionPipeline(cfg, [lbl], use_tracking=False) for lbl, _, _ in segments}
    filters = {lbl: KalmanEstimator(params) for lbl, _, _ in segments}
    rows = {lbl: [] for lbl, _, _ in segments}

    i = 0
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        t = i / fps
        i += 1
        for lbl, a, b in segments:
            if not a <= t < b:
                continue
            h, w = frame.shape[:2]
            dets = pipes[lbl].process(frame).get(lbl, [])
            meas = (dets[0].x, dets[0].y, dets[0].r) if dets else None
            status = filters[lbl].step(meas, dt)          # image coordinates (offline)
            est = filters[lbl].state[:2] if status != "lost" else None
            rows[lbl].append((t, w, h, meas, status, est))
    cap.release()
    return rows, fps


def summarise(rows):
    """Detection, centring-error and Kalman statistics for one segment."""
    n = len(rows)
    w, h = rows[0][1], rows[0][2]
    meas = [(t, m) for t, _, _, m, _, _ in rows if m is not None]
    err = np.array([np.hypot(m[0] - w / 2, m[1] - h / 2) for _, m in meas]) if meas else np.array([np.nan])
    err_norm = np.array([np.hypot((m[0] - w / 2) / (w / 2), (m[1] - h / 2) / (h / 2)) for _, m in meas]) \
        if meas else np.array([np.nan])
    status = [s for *_, s, _ in rows]

    # Jitter = RMS frame-to-frame change of the position's velocity (second difference), over
    # runs of consecutive measured frames, for raw detections and for the Kalman estimate.
    raw_j, kf_j = [], []
    for k in range(2, n):
        trio = rows[k - 2:k + 1]
        if all(r[3] is not None for r in trio) and all(r[5] is not None for r in trio):
            p = np.array([r[3][:2] for r in trio])
            q = np.array([r[5] for r in trio])
            raw_j.append(np.linalg.norm(p[2] - 2 * p[1] + p[0]))
            kf_j.append(np.linalg.norm(q[2] - 2 * q[1] + q[0]))
    raw_jit = float(np.sqrt(np.mean(np.square(raw_j)))) if raw_j else float("nan")
    kf_jit = float(np.sqrt(np.mean(np.square(kf_j)))) if kf_j else float("nan")
    missed = status.count("predicted") + status.count("lost")
    return {
        "frames": n,
        "duration_s": round(rows[-1][0] - rows[0][0], 1),
        "detection_rate": round(len(meas) / n, 3),
        "bridged_by_kalman_rate": round(status.count("predicted") / n, 3),
        "missed_frames_bridged_pct": round(100 * status.count("predicted") / missed, 1) if missed else None,
        "centring_err_px_median": round(float(np.nanmedian(err)), 1),
        "centring_err_px_rms": round(float(np.sqrt(np.nanmean(err ** 2))), 1),
        "centring_err_px_p95": round(float(np.nanpercentile(err, 95)), 1),
        "centring_err_pct_halfframe_rms": round(float(np.sqrt(np.nanmean(err_norm ** 2))) * 100, 1),
        "jitter_raw_px": round(raw_jit, 2),
        "jitter_kalman_px": round(kf_jit, 2),
        "jitter_reduction_pct": round(100 * (1 - kf_jit / raw_jit), 1) if raw_jit > 0 else None,
    }


def plot(rows, results, out_png):
    """Top: raw vs Kalman x-position for a stretch of each segment. Bottom: detection timeline."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    labels = list(rows)
    fig, axes = plt.subplots(2, len(labels), figsize=(5 * len(labels), 6.5), squeeze=False)
    for c, lbl in enumerate(labels):
        r = rows[lbl]
        t0 = r[0][0]
        win = [x for x in r if x[0] - t0 < 12]                # first 12 s of the segment
        tm = [x[0] for x in win if x[3] is not None]
        xm = [x[3][0] - x[1] / 2 for x in win if x[3] is not None]
        te = [x[0] for x in win if x[5] is not None]
        xe = [x[5][0] - x[1] / 2 for x in win if x[5] is not None]
        ax = axes[0, c]
        ax.plot(tm, xm, ".", ms=3, color="#888", label="raw detection")
        ax.plot(te, xe, "-", lw=1.6, color="#1f5fa8", label="Kalman estimate")
        ax.axhline(0, color="k", lw=0.6)
        ax.set_title(f"{lbl}: horizontal error (first 12 s)")
        ax.set_xlabel("time (s)"); ax.set_ylabel("x - centre (px)")
        ax.legend(fontsize=8, loc="lower right")
        res = results[lbl]
        ax.text(0.02, 0.93, f"jitter {res['jitter_raw_px']} -> {res['jitter_kalman_px']} px "
                f"({res['jitter_reduction_pct']}% less)", transform=ax.transAxes, fontsize=8)

        ax = axes[1, c]
        code = {"measured": 2, "predicted": 1, "lost": 0}
        ax.step([x[0] for x in r], [code[x[4]] for x in r], where="post", color="#e07b00", lw=0.8)
        ax.set_yticks([0, 1, 2], ["lost", "predicted", "measured"])
        ax.set_title(f"{lbl}: detected {res['detection_rate'] * 100:.0f}%, "
                     f"predicted {res['bridged_by_kalman_rate'] * 100:.0f}%")
        ax.set_xlabel("time in recording (s)")
    fig.tight_layout()
    fig.savefig(out_png, dpi=110)


def main():
    ap = argparse.ArgumentParser(description="Evaluate a rig recording offline")
    ap.add_argument("video")
    ap.add_argument("--segment", action="append", required=True,
                    help="label:start_s:end_s, label from pingpong/tennis/football/objectc")
    ap.add_argument("--out", default=os.path.join(HERE, "docs"))
    args = ap.parse_args()

    segments = [parse_segment(s) for s in args.segment]
    rows, fps = evaluate(args.video, segments)
    results = {lbl: summarise(r) for lbl, r in rows.items() if r}
    os.makedirs(args.out, exist_ok=True)
    with open(os.path.join(args.out, "evaluation.json"), "w") as f:
        json.dump({"video": os.path.basename(args.video), "fps": fps, "segments": results}, f, indent=2)
    plot(rows, results, os.path.join(args.out, "evaluation.png"))
    for lbl, res in results.items():
        print(f"\n{lbl}")
        for k, v in res.items():
            print(f"  {k:32s} {v}")
    print("\nSaved", os.path.join(args.out, "evaluation.json"), "and evaluation.png")


if __name__ == "__main__":
    main()

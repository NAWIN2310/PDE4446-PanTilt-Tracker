"""
Run logging and live plotting.

  RunLogger   one CSV row per frame (logs/run_<time>.csv) and a summary JSON at the end
              with the numbers the README asks for: centring error, frame rate,
              detection rate and serial link health.
  StripChart  scrolling OpenCV plot of pan/tilt commands and centring error, so the
              commands sent to the rig can be watched live (works for the mock rig too).
"""

import csv
import json
import os
import time
from collections import deque

import cv2
import numpy as np

LOG_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "logs")

FIELDS = ["t", "dt", "fps", "target", "status", "meas_x", "meas_y", "est_x", "est_y",
          "aim_x", "aim_y", "err_x_px", "err_y_px", "err_norm", "pan", "tilt",
          "link_ok", "link_timeouts"]


class RunLogger:
    def __init__(self, tag="run", meta=None):
        os.makedirs(LOG_DIR, exist_ok=True)
        stamp = time.strftime("%Y%m%d_%H%M%S")
        self.path = os.path.join(LOG_DIR, f"{tag}_{stamp}.csv")
        self.summary_path = self.path.replace(".csv", "_summary.json")
        self.f = open(self.path, "w", newline="")
        self.w = csv.DictWriter(self.f, fieldnames=FIELDS)
        self.w.writeheader()
        self.meta = meta or {}
        self.t0 = time.perf_counter()
        self.rows = 0
        self._err_px, self._err_norm, self._fps, self._status = [], [], [], []
        self._last_link = {}

    def log(self, **row):
        row.setdefault("t", round(time.perf_counter() - self.t0, 4))
        self.w.writerow({k: (round(v, 4) if isinstance(v, float) else v)
                         for k, v in row.items() if k in FIELDS})
        self.rows += 1
        self._status.append(row.get("status"))
        if row.get("fps"):
            self._fps.append(row["fps"])
        # Centring error is measured on the *raw detection*, not the filtered estimate,
        # so the filter can't flatter the result.
        if row.get("status") == "measured" and row.get("err_x_px") is not None:
            self._err_px.append(np.hypot(row["err_x_px"], row["err_y_px"]))
            self._err_norm.append(row["err_norm"])
        self._last_link = {"ok": row.get("link_ok"), "timeouts": row.get("link_timeouts")}

    def summary(self, link_stats=None):
        n = max(len(self._status), 1)
        e = np.array(self._err_px) if self._err_px else np.array([np.nan])
        en = np.array(self._err_norm) if self._err_norm else np.array([np.nan])
        s = {
            **self.meta,
            "frames": len(self._status),
            "duration_s": round(time.perf_counter() - self.t0, 2),
            "fps_mean": round(float(np.mean(self._fps)), 1) if self._fps else None,
            "fps_min_p5": round(float(np.percentile(self._fps, 5)), 1) if self._fps else None,
            "detection_rate": round(self._status.count("measured") / n, 3),
            "predicted_rate": round(self._status.count("predicted") / n, 3),
            "centring_err_px_rms": round(float(np.sqrt(np.nanmean(e ** 2))), 1),
            "centring_err_px_median": round(float(np.nanmedian(e)), 1),
            "centring_err_px_p95": round(float(np.nanpercentile(e, 95)), 1),
            "centring_err_pct_halfframe_rms": round(float(np.sqrt(np.nanmean(en ** 2))) * 100, 1),
        }
        if link_stats:
            sent = max(link_stats.get("sent", 0), 1)
            s.update({"cmds_sent": link_stats.get("sent"),
                      "ok_rate": round(link_stats.get("ok", 0) / sent, 3),
                      "ack_timeouts": link_stats.get("timeouts"),
                      "serial_errors": link_stats.get("errors"),
                      "ack_rtt_ms": round(link_stats.get("rtt_ms", 0.0), 1)})
        return s

    def close(self, link_stats=None):
        self.f.close()
        s = self.summary(link_stats)
        with open(self.summary_path, "w") as f:
            json.dump(s, f, indent=2)
        return s


class StripChart:
    """Scrolling plot: pan (cyan) and tilt (magenta) commands, error magnitude (yellow)."""

    def __init__(self, width=420, height=160, length=300):
        self.w, self.h = width, height
        self.data = deque(maxlen=length)

    def add(self, pan, tilt, err_norm):
        self.data.append((pan, tilt, err_norm if err_norm is not None else np.nan))

    def render(self):
        img = np.full((self.h, self.w, 3), 25, np.uint8)
        mid = self.h // 2
        cv2.line(img, (0, mid), (self.w, mid), (70, 70, 70), 1)
        for frac in (0.25, 0.75):
            y = int(self.h * frac)
            cv2.line(img, (0, y), (self.w, y), (45, 45, 45), 1)
        if len(self.data) > 1:
            arr = np.array(self.data, dtype=float)
            xs = np.linspace(0, self.w - 1, len(arr)).astype(int)
            for col, color in ((0, (255, 255, 0)), (1, (255, 0, 255)), (2, (0, 220, 255))):
                ys = mid - arr[:, col] * (self.h / 2 - 4)
                pts = [(int(x), int(y)) for x, y in zip(xs, ys) if np.isfinite(y)]
                if len(pts) > 1:
                    cv2.polylines(img, [np.array(pts, np.int32)], False, color, 1, cv2.LINE_AA)
        for i, (txt, color) in enumerate((("pan", (255, 255, 0)), ("tilt", (255, 0, 255)),
                                          ("|err|", (0, 220, 255)))):
            cv2.putText(img, txt, (6 + 55 * i, 14), cv2.FONT_HERSHEY_SIMPLEX, 0.42, color, 1)
        cv2.putText(img, "+1", (self.w - 22, 12), cv2.FONT_HERSHEY_SIMPLEX, 0.35, (150, 150, 150), 1)
        cv2.putText(img, "-1", (self.w - 22, self.h - 4), cv2.FONT_HERSHEY_SIMPLEX, 0.35, (150, 150, 150), 1)
        return img

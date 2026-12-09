

import argparse
import json
import os
import time
from dataclasses import dataclass, field

import cv2
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
CONFIG_PATH = os.path.join(HERE, "hsv_config.json")

DEFAULT_CONFIG = {
    # OpenCV hue range is 0-179
    "orange": {"h_min": 5, "h_max": 22, "s_min": 120, "s_max": 255, "v_min": 120, "v_max": 255},
    "tennis": {"h_min": 25, "h_max": 45, "s_min": 70, "s_max": 255, "v_min": 90, "v_max": 255},
    # Object C: a solid-colour, non-spherical object (default blue; retune with hsv_tuner.py key 3)
    "objectc": {"h_min": 100, "h_max": 130, "s_min": 120, "s_max": 255, "v_min": 60, "v_max": 255},
    "football": {
        "hough_perfectness": 0.7,  # HOUGH_GRADIENT_ALT circle quality 0-1: lower = more proposals
        "min_contrast": 40,     # min grey-level gap between light and dark panels
        "white_s_max": 90,      # light panels must be this unsaturated (white/grey, not coloured)
        "min_dark_frac": 0.06,  # dark panels must cover this share of the ball ...
        "max_dark_frac": 0.60,  # ... and no more than this
        "min_patches": 2,       # pentagon-like dark patches needed (a shadowed white ball has 0-1)
        "patch_min": 0.025,     # a pentagon covers this share of the visible ball ...
        "patch_max": 0.16,      # ... up to this share
        "min_solidity": 0.88,   # pentagons are convex; hair, shirts, hands are not (0.4-0.85)
        "max_radius_frac": 0.34,  # largest ball radius as a fraction of the frame height
        "min_score": 0.45,
    },
}

PROFILES = {  # label -> (config key, draw colour BGR)
    "pingpong": ("orange", (0, 140, 255)),
    "tennis": ("tennis", (0, 255, 200)),
    "football": ("football", (255, 255, 0)),
    "objectc": ("objectc", (255, 80, 0)),
}


def load_config(path=CONFIG_PATH):
    """Defaults, overridden by any matching keys in hsv_config.json."""
    cfg = json.loads(json.dumps(DEFAULT_CONFIG))
    if os.path.exists(path):
        with open(path) as f:
            user = json.load(f)
        for key, vals in user.items():
            if key in cfg and isinstance(vals, dict):
                cfg[key].update({k: v for k, v in vals.items() if k in cfg[key]})
    return cfg


def hsv_mask(hsv, rng):
    lo = np.array([rng["h_min"], rng["s_min"], rng["v_min"]], dtype=np.uint8)
    hi = np.array([rng["h_max"], rng["s_max"], rng["v_max"]], dtype=np.uint8)
    if rng["h_min"] <= rng["h_max"]:
        return cv2.inRange(hsv, lo, hi)
    # hue wrap-around (e.g. red: h_min=170, h_max=10)
    a = cv2.inRange(hsv, lo, np.array([179, rng["s_max"], rng["v_max"]], np.uint8))
    b = cv2.inRange(hsv, np.array([0, rng["s_min"], rng["v_min"]], np.uint8), hi)
    return cv2.bitwise_or(a, b)


@dataclass
class Detection:
    label: str
    x: float
    y: float
    r: float
    score: float
    extra: dict = field(default_factory=dict)

    def scaled(self, s):
        extra = dict(self.extra)
        if "box" in extra:  # Object C outline corners are in processing pixels too
            extra["box"] = [[px * s, py * s] for px, py in extra["box"]]
        return Detection(self.label, self.x * s, self.y * s, self.r * s, self.score, extra)


# --------------------------------------------------------------------------- #
#  Single-colour balls (tennis, ping pong): colour segmentation + shape filter
# --------------------------------------------------------------------------- #
class ColourBallDetector:
    # min_fill > 2/pi (0.64) rejects squares/rectangles; lower it if the ball is often half-occluded
    def __init__(self, label, cfg_key, cfg, min_radius=5, min_circularity=0.60, min_fill=0.60):
        self.label = label
        self.cfg_key = cfg_key
        self.cfg = cfg
        self.min_radius = min_radius
        self.min_circularity = min_circularity
        self.min_fill = min_fill
        self.kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
        self.last_mask = None

    def mask(self, hsv):
        m = hsv_mask(hsv, self.cfg[self.cfg_key])
        # Remove speckle noise, then close small holes (specular highlight, tennis ball seam)
        m = cv2.morphologyEx(m, cv2.MORPH_OPEN, self.kernel, iterations=1)
        m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, self.kernel, iterations=2)
        self.last_mask = m
        return m

    def detect(self, hsv):
        mask = self.mask(hsv)
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        dets = []
        for c in contours:
            area = cv2.contourArea(c)
            if area < np.pi * self.min_radius ** 2:
                continue
            perim = cv2.arcLength(c, True)
            if perim == 0:
                continue
            circularity = 4 * np.pi * area / (perim * perim)  # 1.0 for a perfect circle
            (x, y), r = cv2.minEnclosingCircle(c)
            fill = area / (np.pi * r * r + 1e-6)              # share of enclosing circle covered
            if circularity < self.min_circularity or fill < self.min_fill:
                continue
            score = 0.5 * min(circularity, 1.0) + 0.5 * min(fill, 1.0)
            dets.append(Detection(self.label, x, y, r, score, {"circ": round(circularity, 2),
                                                                "fill": round(fill, 2)}))
        dets.sort(key=lambda d: (d.score, d.r), reverse=True)
        return dets


# --------------------------------------------------------------------------- #
#  Object C (non-spherical): colour segmentation + rotation-invariant shape checks
# --------------------------------------------------------------------------- #
class ShapeObjectDetector(ColourBallDetector):
    """
    Object C is a solid-colour object that is NOT a sphere (e.g. a coloured sticky-note pad,
    whiteboard eraser or toy brick). Why this approach:
      - Colour segmentation costs ~1-2 ms per frame, so the tracker keeps its frame rate
        (a learned detector such as YOLO would need ~30-100 ms on a laptop CPU).
      - A sphere looks the same from every side, but this object's outline changes as it
        rotates: a rectangle seen at an angle becomes a parallelogram, then a thin strip
        when edge-on. So the checks used for the balls (circularity, fill of the enclosing
        circle) would reject it. Instead only rotation-invariant measures are used:
          solidity  = area / convex hull area   (high for any solid convex object, low for
                                                  ragged same-colour clutter)
          rect fill = area / minAreaRect area   (how box-like the outline is at ANY angle)
          aspect    = long / short side of the rotated box (capped: a thin edge-on view
                                                  is allowed, a long thin stripe is not)
      - The tracked point is the contour centroid (image moments), not the box centre:
        it moves smoothly while the outline changes shape, so the controller does not
        see the rotation as motion. The rotated box, angle and aspect are reported so the
        effect of rotation can be shown in the video and the logs.
    """

    def __init__(self, label, cfg_key, cfg, min_area=350, min_solidity=0.80,
                 min_rect_fill=0.55, max_aspect=6.0):
        super().__init__(label, cfg_key, cfg)
        self.min_area = min_area
        self.min_solidity = min_solidity
        self.min_rect_fill = min_rect_fill
        self.max_aspect = max_aspect

    def detect(self, hsv):
        mask = self.mask(hsv)
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        dets = []
        for c in contours:
            area = cv2.contourArea(c)
            if area < self.min_area:
                continue
            hull_area = cv2.contourArea(cv2.convexHull(c))
            solidity = area / hull_area if hull_area > 0 else 0.0
            (rx, ry), (rw, rh), angle = cv2.minAreaRect(c)
            fill = area / max(rw * rh, 1e-6)
            aspect = max(rw, rh) / max(min(rw, rh), 1e-6)
            if solidity < self.min_solidity or fill < self.min_rect_fill or aspect > self.max_aspect:
                continue
            M = cv2.moments(c)
            cx, cy = M["m10"] / M["m00"], M["m01"] / M["m00"]
            corners = len(cv2.approxPolyDP(c, 0.02 * cv2.arcLength(c, True), True))
            score = 0.6 * min(solidity, 1.0) + 0.4 * min(fill, 1.0)
            box = cv2.boxPoints(((rx, ry), (rw, rh), angle)).tolist()
            dets.append(Detection(self.label, cx, cy, float(np.sqrt(area / np.pi)), score,
                                  {"solidity": round(solidity, 2), "fill": round(fill, 2),
                                   "aspect": round(aspect, 2), "angle": round(angle, 1),
                                   "corners": corners, "box": box}))
        # Largest good blob first: the held object is normally the biggest patch of its colour
        dets.sort(key=lambda d: d.score * d.r * d.r, reverse=True)
        return dets


# --------------------------------------------------------------------------- #
#  Football: circle proposals + lighting-adaptive panel verification
# --------------------------------------------------------------------------- #
class FootballDetector:
    """
    1. Propose circles (HOUGH_GRADIENT_ALT + round low-saturation blobs). The ALT variant
       was chosen after profiling real frames: ~9 ms and ~6 candidates, versus ~60 ms and
       ~70 candidates for the classic HOUGH_GRADIENT in a cluttered room.
    2. Verify each proposal *relative to its own pixels*: Otsu splits the disc into light
       and dark panels, so it works whether whites look 230 or 140 on the camera.
       Checks: strong light/dark contrast, light part unsaturated (white, not coloured),
       dark share in range, >= N pentagon-like dark patches, and NO irregular dark mass.
       The last two are what separate a ball from a face/hair/shirt against a white wall:
       measured on real frames, pentagon patches have solidity 0.91-0.96, while dark
       regions inside false circles (hair, shirt, hand creases) score 0.37-0.85.
    """

    def __init__(self, cfg, min_radius=10):
        self.cfg = cfg
        self.min_radius = min_radius
        self.kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
        self.rejected = []      # (x, y, r, reason) for debug display
        self.last_mask = None

    @property
    def p(self):
        return self.cfg["football"]

    def _proposals(self, gray, hsv):
        h, w = gray.shape
        self.max_radius = int(min(h, w) * self.p["max_radius_frac"])  # also bounds Hough cost
        cands = []
        blur = cv2.GaussianBlur(gray, (5, 5), 1.5)
        circles = cv2.HoughCircles(
            blur, cv2.HOUGH_GRADIENT_ALT, dp=1.5, minDist=max(15, min(h, w) // 10),
            param1=300, param2=self.p["hough_perfectness"],
            minRadius=self.min_radius, maxRadius=self.max_radius)
        if circles is not None:
            cands += [(float(x), float(y), float(r), "outline") for x, y, r in circles[0][:25]]

        # Round blobs of unsaturated (white/grey/black) pixels: the ball body as a whole
        achrom = cv2.inRange(hsv, (0, 0, 40), (179, self.p["white_s_max"], 255))
        achrom = cv2.morphologyEx(achrom, cv2.MORPH_OPEN, self.kernel, iterations=2)
        achrom = cv2.morphologyEx(achrom, cv2.MORPH_CLOSE, self.kernel, iterations=3)
        self.last_mask = achrom
        contours, _ = cv2.findContours(achrom, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        for c in contours:
            area = cv2.contourArea(c)
            if area < np.pi * self.min_radius ** 2:
                continue
            (x, y), r = cv2.minEnclosingCircle(c)
            if r <= self.max_radius and area / (np.pi * r * r + 1e-6) > 0.55:
                cands.append((x, y, r, "outline"))

        cands += self._pentagon_proposals(gray)

        # Note: re-proposing last frame's position was tried and removed: a stale circle
        # still passes verification when the ball has moved slightly, which freezes the
        # measurement for several frames while the camera pans (bad input for the filter).
        return cands

    def _pentagon_proposals(self, gray, max_clusters=8):
        """
        Outline-free proposals from the ball's own texture: find small, compact, locally-dark
        blobs (pentagon candidates), group neighbours of similar size, then run a classic
        Hough search only in a small window around each group. Catches balls whose outline is
        weak or flips polarity against the background (lighter on top, darker underneath),
        which HOUGH_GRADIENT_ALT rejects.
        """
        h, w = gray.shape
        dark = cv2.adaptiveThreshold(gray, 255, cv2.ADAPTIVE_THRESH_MEAN_C,
                                     cv2.THRESH_BINARY_INV, 21, 25)
        num, _, stats, cents = cv2.connectedComponentsWithStats(dark, connectivity=8)
        blobs = []
        for i in range(1, num):
            bx, by, bw, bh, a = stats[i]
            if not (6 <= a <= 2500) or not (0.5 <= bw / bh <= 2.0):
                continue
            if 0.45 <= a / (bw * bh) <= 0.9:          # a pentagon fills ~0.7 of its box
                blobs.append((cents[i][0], cents[i][1], np.sqrt(a)))
        if len(blobs) < 2:
            return []

        # Group: blobs closer than ~3 blob sizes, with similar sizes (union-find)
        parent = list(range(len(blobs)))

        def find(i):
            while parent[i] != i:
                parent[i] = parent[parent[i]]
                i = parent[i]
            return i

        for i in range(len(blobs)):
            xi, yi, si = blobs[i]
            for j in range(i + 1, len(blobs)):
                xj, yj, sj = blobs[j]
                if max(si, sj) / min(si, sj) < 2.5 and np.hypot(xi - xj, yi - yj) < 3.2 * (si + sj) / 2:
                    parent[find(i)] = find(j)
        groups = {}
        for i in range(len(blobs)):
            groups.setdefault(find(i), []).append(blobs[i])
        clusters = sorted((g for g in groups.values() if 2 <= len(g) <= 8),
                          key=lambda g: -sum(b[2] for b in g))[:max_clusters]

        cands = []
        for g in clusters:
            gx = float(np.mean([b[0] for b in g]))
            gy = float(np.mean([b[1] for b in g]))
            R = 2.4 * float(np.mean([b[2] for b in g]))   # pentagon sqrt(area) ~ 0.42 R
            if R < self.min_radius * 0.7 or R > self.max_radius:
                continue
            m = int(2.0 * R)
            x0, y0 = max(int(gx) - m, 0), max(int(gy) - m, 0)
            x1, y1 = min(int(gx) + m, w), min(int(gy) + m, h)
            roi = cv2.GaussianBlur(gray[y0:y1, x0:x1], (5, 5), 1.2)
            if roi.shape[0] < 12 or roi.shape[1] < 12:
                continue
            found = cv2.HoughCircles(roi, cv2.HOUGH_GRADIENT, dp=1, minDist=R,
                                     param1=80, param2=12,
                                     minRadius=max(5, int(0.6 * R)), maxRadius=int(1.6 * R))
            if found is not None:
                for cx, cy, cr in found[0][:2]:
                    cands.append((x0 + float(cx), y0 + float(cy), float(cr), "texture"))
            cands.append((gx, gy, R, "cluster"))          # fallback: the cluster itself
        return cands

    def _verify(self, x, y, r, gray, sat, colour_mask):
        """Return (score, info) or a rejection reason string."""
        h, w = gray.shape
        ri = int(r * 0.85)  # stay inside the rim to avoid background bleed
        if ri < 6:
            return "too small"
        x0, y0 = max(int(x) - ri, 0), max(int(y) - ri, 0)
        x1, y1 = min(int(x) + ri + 1, w), min(int(y) + ri + 1, h)
        disk = np.zeros((y1 - y0, x1 - x0), np.uint8)
        cv2.circle(disk, (int(x) - x0, int(y) - y0), ri, 255, -1)
        inside = disk > 0
        n = int(inside.sum())
        if n < 80:
            return "off frame"

        g = gray[y0:y1, x0:x1]
        s = sat[y0:y1, x0:x1]
        if colour_mask is not None and (colour_mask[y0:y1, x0:x1][inside] > 0).mean() > 0.3:
            return "coloured ball"

        vals = g[inside].reshape(-1, 1)
        t, _ = cv2.threshold(vals, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        light = inside & (g > t)
        dark = inside & (g <= t)
        if light.sum() == 0 or dark.sum() == 0:
            return "flat"
        contrast = float(g[light].mean() - g[dark].mean())
        if contrast < self.p["min_contrast"]:
            return f"contrast {contrast:.0f}"
        dark_frac = dark.sum() / n
        if not (self.p["min_dark_frac"] <= dark_frac <= self.p["max_dark_frac"]):
            return f"dark {dark_frac:.2f}"
        light_sat = float(np.median(s[light]))
        if light_sat > self.p["white_s_max"]:
            return f"sat {light_sat:.0f}"

        # Dark patch shape analysis. Specks (<2% of the disc) are ignored. Every larger patch
        # must look like a (possibly rim-clipped) pentagon: right size and convex.
        num, labels, stats, _ = cv2.connectedComponentsWithStats(dark.astype(np.uint8), connectivity=8)
        patches = 0
        for i in range(1, num):
            a = stats[i, cv2.CC_STAT_AREA] / n
            if a < 0.02:
                continue
            bx, by, bw, bh = stats[i, :4]
            comp = (labels[by:by + bh, bx:bx + bw] == i).astype(np.uint8)
            cnts, _ = cv2.findContours(comp, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            c = max(cnts, key=cv2.contourArea)
            hull = cv2.contourArea(cv2.convexHull(c))
            solidity = cv2.contourArea(c) / hull if hull > 0 else 0.0
            if self.p["patch_min"] <= a <= self.p["patch_max"] and solidity >= self.p["min_solidity"]:
                patches += 1
            else:
                return f"irregular {a:.2f}/{solidity:.2f}"
        if patches < self.p["min_patches"]:
            return f"patches {patches}"

        balance = 1.0 - min(abs(dark_frac - 0.25) / 0.35, 1.0)
        score = (0.35 * min(contrast / 100, 1.0) + 0.25 * balance
                 + 0.25 * min(patches / 4, 1.0) + 0.15 * (1 - light_sat / 255))
        if score < self.p["min_score"]:
            return f"score {score:.2f}"
        return score, {"contrast": round(contrast), "dark": round(float(dark_frac), 2),
                       "patches": patches, "sat": round(light_sat)}

    def detect(self, hsv, gray, colour_mask=None):
        sat = hsv[:, :, 1]
        self.rejected = []
        dets = []
        for x, y, r, src in self._proposals(gray, hsv):
            # Hough radii are often a bit off: try the proposal at three sizes, keep the best
            # (larger sizes get a small bonus, since a smaller disc always looks "cleaner")
            best, reason = None, None
            for k in (0.85, 1.0, 1.15):
                res = self._verify(x, y, r * k, gray, sat, colour_mask)
                if isinstance(res, tuple):
                    if best is None or res[0] + 0.1 * k > best[0] + 0.1 * best[3]:
                        best = (res[0], res[1], r * k, k)
                elif k == 1.0:
                    reason = res
            if best is None:
                self.rejected.append((x, y, r, reason))
            else:
                info = dict(best[1], src=src)
                dets.append(Detection("football", x, y, best[2], best[0], info))
        # When several proposals hit the same ball, prefer the most precise source: a fitted
        # outline beats a texture-window fit, which beats the rough cluster estimate.
        return nms_circles(dets, key=lambda d: d.score + SOURCE_BONUS[d.extra["src"]])


SOURCE_BONUS = {"outline": 0.10, "texture": 0.05, "cluster": 0.0}


def nms_circles(dets, overlap=1.0, key=None):
    """Non-maximum suppression: drop a detection whose centre lies inside a better one."""
    dets = sorted(dets, key=key or (lambda d: d.score), reverse=True)
    keep = []
    for d in dets:
        if all(np.hypot(d.x - k.x, d.y - k.y) > overlap * max(d.r, k.r) for k in keep):
            keep.append(d)
    return keep


# --------------------------------------------------------------------------- #
#  Constant-velocity Kalman tracker: smooths jitter and bridges missed frames
# --------------------------------------------------------------------------- #
class BallTracker:
    def __init__(self, max_missed=8):
        self.kf = cv2.KalmanFilter(4, 2)
        self.kf.transitionMatrix = np.array(
            [[1, 0, 1, 0], [0, 1, 0, 1], [0, 0, 1, 0], [0, 0, 0, 1]], np.float32)
        self.kf.measurementMatrix = np.array([[1, 0, 0, 0], [0, 1, 0, 0]], np.float32)
        self.kf.processNoiseCov = np.eye(4, dtype=np.float32) * 1e-2
        self.kf.measurementNoiseCov = np.eye(2, dtype=np.float32) * 1e-1
        self.initialised = False
        self.missed = 0
        self.max_missed = max_missed
        self.r = 0.0
        self.trail = []

    def reset(self):
        self.initialised = False
        self.missed = 0
        self.trail.clear()

    def update(self, det):
        if det is not None:
            if not self.initialised:
                self.kf.statePost = np.array([[det.x], [det.y], [0], [0]], np.float32)
                self.initialised = True
                self.r = det.r
            else:
                self.kf.predict()
                self.kf.correct(np.array([[det.x], [det.y]], np.float32))
                self.r = 0.7 * self.r + 0.3 * det.r
            self.missed = 0
        elif self.initialised:
            self.kf.predict()
            self.kf.statePost = self.kf.statePre.copy()
            self.missed += 1
            if self.missed > self.max_missed:
                self.reset()
                return None
        else:
            return None

        x, y = float(self.kf.statePost[0, 0]), float(self.kf.statePost[1, 0])
        self.trail.append((int(x), int(y)))
        self.trail = self.trail[-30:]
        return x, y, self.r, self.missed > 0


# --------------------------------------------------------------------------- #
#  Pipeline + drawing
# --------------------------------------------------------------------------- #
class BallDetectionPipeline:
    def __init__(self, cfg=None, targets=("pingpong", "tennis", "football", "objectc"),
                 use_tracking=True, proc_width=640):
        self.cfg = cfg or load_config()
        self.targets = list(targets)
        self.use_tracking = use_tracking
        self.proc_width = proc_width  # detect on a downscaled copy for speed
        self.colour = {lbl: ColourBallDetector(lbl, PROFILES[lbl][0], self.cfg)
                       for lbl in ("pingpong", "tennis")}
        self.football = FootballDetector(self.cfg)
        self.objectc = ShapeObjectDetector("objectc", PROFILES["objectc"][0], self.cfg)
        self.trackers = {lbl: BallTracker() for lbl in PROFILES}
        self.scale = 1.0

    def set_targets(self, targets):
        self.targets = list(targets)
        for t in self.trackers.values():
            t.reset()

    def process(self, frame):
        h, w = frame.shape[:2]
        self.scale = w / self.proc_width if w > self.proc_width else 1.0
        small = cv2.resize(frame, (int(w / self.scale), int(h / self.scale)),
                           interpolation=cv2.INTER_AREA) if self.scale > 1 else frame
        hsv = cv2.cvtColor(cv2.GaussianBlur(small, (5, 5), 0), cv2.COLOR_BGR2HSV)
        gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)

        results = {}
        colour_union = None
        # Colour masks are always computed so the football can reject coloured balls
        for lbl, det in self.colour.items():
            dets = det.detect(hsv)
            colour_union = det.last_mask if colour_union is None else cv2.bitwise_or(colour_union, det.last_mask)
            if lbl in self.targets:
                results[lbl] = [d.scaled(self.scale) for d in dets]
        if "football" in self.targets:
            results["football"] = [d.scaled(self.scale)
                                   for d in self.football.detect(hsv, gray, colour_union)]
        if "objectc" in self.targets:
            results["objectc"] = [d.scaled(self.scale) for d in self.objectc.detect(hsv)]
        return results

    def draw(self, frame, results, debug=False):
        out = frame.copy()
        if debug and "football" in self.targets:
            for x, y, r, reason in self.football.rejected[:15]:
                c = (int(x * self.scale), int(y * self.scale))
                cv2.circle(out, c, int(r * self.scale), (128, 128, 128), 1)
                cv2.putText(out, reason, (c[0] - 20, c[1]), cv2.FONT_HERSHEY_SIMPLEX,
                            0.45, (200, 200, 200), 1, cv2.LINE_AA)
        for label, dets in results.items():
            color = PROFILES[label][1]
            best = dets[0] if dets else None
            if self.use_tracking:
                tr = self.trackers[label].update(best)
                if tr is not None:
                    x, y, r, predicted = tr
                    pts = self.trackers[label].trail
                    for i in range(1, len(pts)):
                        cv2.line(out, pts[i - 1], pts[i], color, 2)
                    if predicted:  # no detection this frame: show Kalman prediction
                        cv2.circle(out, (int(x), int(y)), int(r), color, 1, cv2.LINE_AA)
            for i, d in enumerate(dets):
                c = (int(d.x), int(d.y))
                if "box" in d.extra:   # Object C: rotated outline box, angle and aspect
                    cv2.polylines(out, [np.array(d.extra["box"], np.int32)], True, color,
                                  3 if i == 0 else 1, cv2.LINE_AA)
                else:
                    cv2.circle(out, c, int(d.r), color, 3 if i == 0 else 1, cv2.LINE_AA)
                cv2.circle(out, c, 3, (0, 0, 255), -1)
                text = f"{label} {d.score:.2f}"
                if "box" in d.extra:
                    text += f"  {d.extra['angle']:.0f}deg  {d.extra['aspect']:.1f}:1"
                org = (c[0] - int(d.r), c[1] - int(d.r) - 8)
                cv2.putText(out, text, org, cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 0, 0), 3, cv2.LINE_AA)
                cv2.putText(out, text, org, cv2.FONT_HERSHEY_SIMPLEX, 0.55, color, 1, cv2.LINE_AA)
        return out

    def debug_view(self):
        """Side-by-side masks (processing resolution)."""
        tiles = [self.colour[l].last_mask for l in ("pingpong", "tennis")]
        if self.football.last_mask is not None:
            tiles.append(self.football.last_mask)
        if "objectc" in self.targets and self.objectc.last_mask is not None:
            tiles.append(self.objectc.last_mask)
        tiles = [t for t in tiles if t is not None]
        return np.hstack(tiles) if tiles else None


def open_source(src):
    if src.isdigit():
        cap = cv2.VideoCapture(int(src), cv2.CAP_DSHOW if os.name == "nt" else cv2.CAP_V4L2)
        cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
        cap.set(cv2.CAP_PROP_FPS, 30)
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
        return cap
    return cv2.VideoCapture(src)


def print_results(results):
    for label, dets in results.items():
        for d in dets:
            print(f"{label:9s} x={d.x:7.1f} y={d.y:7.1f} r={d.r:6.1f} score={d.score:.2f} {d.extra}")


def run_image(path, pipe, debug, save=None):
    frame = cv2.imread(path)
    if frame is None:
        raise SystemExit(f"Could not read image: {path}")
    pipe.use_tracking = False
    results = pipe.process(frame)
    out = pipe.draw(frame, results, debug)
    print_results(results)
    if debug:
        for x, y, r, reason in pipe.football.rejected:
            s = pipe.scale
            print(f"  rejected football candidate x={x*s:.0f} y={y*s:.0f} r={r*s:.0f}: {reason}")
    if save:
        cv2.imwrite(save, out)
        print("Saved", save)
        return
    cv2.imshow("Ball Detector", out)
    if debug and pipe.debug_view() is not None:
        cv2.imshow("masks: pingpong | tennis | football body | Object C", pipe.debug_view())
    cv2.waitKey(0)
    cv2.destroyAllWindows()


TARGET_KEYS = {ord("0"): ("pingpong", "tennis", "football", "objectc"), ord("1"): ("pingpong",),
               ord("2"): ("tennis",), ord("3"): ("football",), ord("4"): ("objectc",)}


def run_stream(src, pipe, debug):
    cap = open_source(src)
    if not cap.isOpened():
        raise SystemExit(f"Could not open source: {src}")
    prev, fps = time.time(), 0.0
    mask_win = "masks: pingpong | tennis | football body | Object C"
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        results = pipe.process(frame)
        out = pipe.draw(frame, results, debug)

        now = time.time()
        fps = 0.9 * fps + 0.1 * (1.0 / max(now - prev, 1e-6))
        prev = now
        cv2.putText(out, f"FPS {fps:4.1f}  targets: {','.join(pipe.targets)}", (10, 25),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
        cv2.imshow("Ball Detector", out)
        if debug and pipe.debug_view() is not None:
            cv2.imshow(mask_win, pipe.debug_view())

        key = cv2.waitKey(1) & 0xFF
        if key in (ord("q"), 27):
            break
        if key in TARGET_KEYS:
            pipe.set_targets(TARGET_KEYS[key])
        if key == ord("d"):
            debug = not debug
            if not debug:
                try:
                    cv2.destroyWindow(mask_win)
                except cv2.error:
                    pass
        if key == ord("s"):
            stamp = int(time.time())
            cv2.imwrite(os.path.join(HERE, f"snapshot_{stamp}_raw.png"), frame)
            cv2.imwrite(os.path.join(HERE, f"snapshot_{stamp}_annotated.png"), out)
            print("Saved snapshot", stamp)
    cap.release()
    cv2.destroyAllWindows()


def main():
    ap = argparse.ArgumentParser(description="Classical OpenCV tennis / football / ping pong detector")
    ap.add_argument("--source", default="0", help="webcam index, video path, or image path")
    ap.add_argument("--targets", default="pingpong,tennis,football,objectc",
                    help="comma list from: pingpong, tennis, football, objectc")
    ap.add_argument("--debug", action="store_true", help="show masks and rejected candidates")
    ap.add_argument("--no-track", action="store_true", help="disable Kalman smoothing")
    ap.add_argument("--save", help="(images only) write annotated result here instead of showing it")
    args = ap.parse_args()

    targets = [t.strip() for t in args.targets.split(",") if t.strip()]
    bad = [t for t in targets if t not in PROFILES]
    if bad:
        raise SystemExit(f"Unknown target(s): {bad}. Choose from {list(PROFILES)}")
    pipe = BallDetectionPipeline(load_config(), targets, use_tracking=not args.no_track)
    if os.path.splitext(args.source)[1].lower() in (".jpg", ".jpeg", ".png", ".bmp", ".webp"):
        run_image(args.source, pipe, args.debug, args.save)
    else:
        run_stream(args.source, pipe, args.debug)


if __name__ == "__main__":
    main()

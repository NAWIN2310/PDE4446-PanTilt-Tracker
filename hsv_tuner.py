"""
Live HSV threshold tuner. Adjust sliders until only the target is white in the mask,
then press 's' to save into hsv_config.json (used by ball_detector.py).

  python hsv_tuner.py                      # webcam 0
  python hsv_tuner.py --source photo.jpg   # tune on a still image

Keys:  1 = orange (ping pong),  2 = tennis ball (Object A),  3 = Object C,
       s = save,  q / Esc = quit
The football (Object B) is not colour-based; its parameters live in the "football"
section of hsv_config.json (see ball_detector.py for what each one does).
"""

import argparse
import json
import os

import cv2
import numpy as np

from ball_detector import CONFIG_PATH, hsv_mask, load_config, open_source

WIN = "HSV Tuner"
KEYS = ["h_min", "h_max", "s_min", "s_max", "v_min", "v_max"]
TARGETS = {ord("1"): "orange", ord("2"): "tennis", ord("3"): "objectc"}


def set_sliders(rng):
    for k in KEYS:
        cv2.setTrackbarPos(k, WIN, rng[k])


def read_sliders():
    return {k: cv2.getTrackbarPos(k, WIN) for k in KEYS}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--source", default="0")
    args = ap.parse_args()

    cfg = load_config()
    target = "orange"

    still = None
    if os.path.splitext(args.source)[1].lower() in (".jpg", ".jpeg", ".png", ".bmp", ".webp"):
        still = cv2.imread(args.source)
        if still is None:
            raise SystemExit(f"Could not read {args.source}")
        cap = None
    else:
        cap = open_source(args.source)
        if not cap.isOpened():
            raise SystemExit(f"Could not open {args.source}")

    cv2.namedWindow(WIN, cv2.WINDOW_NORMAL)
    for k in KEYS:
        cv2.createTrackbar(k, WIN, 0, 179 if k.startswith("h") else 255, lambda _v: None)
    set_sliders(cfg[target])

    while True:
        if cap is not None:
            ok, frame = cap.read()
            if not ok:
                break
        else:
            frame = still.copy()

        hsv = cv2.cvtColor(cv2.GaussianBlur(frame, (7, 7), 0), cv2.COLOR_BGR2HSV)
        cfg[target] = read_sliders()
        mask = hsv_mask(hsv, cfg[target])
        masked = cv2.bitwise_and(frame, frame, mask=mask)

        h = 360
        scale = h / frame.shape[0]
        a = cv2.resize(frame, None, fx=scale, fy=scale)
        b = cv2.resize(cv2.cvtColor(mask, cv2.COLOR_GRAY2BGR), None, fx=scale, fy=scale)
        c = cv2.resize(masked, None, fx=scale, fy=scale)
        view = np.hstack([a, b, c])
        cv2.putText(view, f"target: {target}  (1/2/3 switch, s save, q quit)", (10, 25),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
        cv2.imshow(WIN, view)

        key = cv2.waitKey(30) & 0xFF
        if key in (ord("q"), 27):
            break
        if key in TARGETS:
            target = TARGETS[key]
            set_sliders(cfg[target])
        if key == ord("s"):
            # Save only the colour ranges tuned here; leave any other sections in the file
            # alone, so stale football defaults are never frozen into hsv_config.json.
            saved = {}
            if os.path.exists(CONFIG_PATH):
                with open(CONFIG_PATH) as f:
                    saved = json.load(f)
            for key in TARGETS.values():
                saved[key] = cfg[key]
            with open(CONFIG_PATH, "w") as f:
                json.dump(saved, f, indent=2)
            print("Saved", CONFIG_PATH)

    if cap is not None:
        cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()

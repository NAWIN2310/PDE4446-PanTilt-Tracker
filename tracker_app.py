"""
Pan-tilt ball tracker: camera -> detection -> Kalman estimate -> PID -> serial rig.

  python tracker_app.py --rig serial --target tennis --source 1      # the real rig (port auto)
  python tracker_app.py --rig virtual --target football                # webcam, simulated rig
  python tracker_app.py --rig virtual --source recordings/x.mp4        # replay a recording
  python tracker_app.py --rig mock --source x.mp4 --no-ui              # batch replay + log

Rigs:  serial  = Arduino with PanTiltSerial firmware
       virtual = digital pan-tilt (moving crop window) - full closed loop without hardware
       mock    = commands only logged/plotted (the image does not react)

Keys:  1 ping pong  2 tennis (A)  3 football (B)  4 Object C
       space  tracking on/off (rig holds)      c  centre the rig
       k  Kalman+lead on/off (shows its effect) r  start/stop recording raw video
       w  save tuning to tracker_config.json    d  detector debug view
       x  flip pan direction                     y  flip tilt direction
          (if the camera turns AWAY from the ball on the real rig: flip that axis, then w)
       q / Esc  quit (prints and saves the performance summary)

Every run writes logs/<tag>_<time>.csv and a _summary.json (centring error, FPS, ...).
"""

import argparse
import os
import time

import cv2
import numpy as np

from ball_detector import BallDetectionPipeline, load_config, open_source
from control import ControlParams, KalmanEstimator, PanTiltController, PointingModel
from rig import MockRig, SerialRig, VirtualRig
from telemetry import RunLogger, StripChart

HERE = os.path.dirname(os.path.abspath(__file__))
REC_DIR = os.path.join(HERE, "recordings")
WIN, CTRL_WIN = "Pan-Tilt Tracker", "Controls"
TARGET_KEYS = {ord("1"): "pingpong", ord("2"): "tennis", ord("3"): "football",
               ord("4"): "objectc"}

# Trackbar name -> (param, scale, max slider value). value = slider / scale
SLIDERS = {
    "Kp x10": ("kp", 10, 200),
    "Ki x100": ("ki", 100, 100),
    "Kd x100": ("kd", 100, 50),
    "Deadband x1000": ("deadband", 1000, 150),
    "FF gain x100": ("ff_gain", 100, 150),
    "Lead ms": ("lead_s", 1000, 300),
    "Cam delay ms": ("cam_delay_s", 1000, 300),
    "Servo tau ms": ("servo_tau", 1000, 300),
    "MaxRate x10": ("max_rate", 10, 50),
    "KF meas px": ("kf_meas", 1, 30),
    "KF accel /100": ("kf_accel", 0.01, 60),
}


def build_controls(params, skip=()):
    cv2.namedWindow(CTRL_WIN, cv2.WINDOW_NORMAL)
    cv2.resizeWindow(CTRL_WIN, 420, 420)
    for name, (attr, scale, vmax) in SLIDERS.items():
        if attr in skip:
            continue
        cv2.createTrackbar(name, CTRL_WIN, int(round(getattr(params, attr) * scale)), vmax,
                           lambda _v: None)


def read_controls(params, skip=()):
    for name, (attr, scale, _vmax) in SLIDERS.items():
        if attr in skip:
            continue
        v = cv2.getTrackbarPos(name, CTRL_WIN)
        if v >= 0:
            setattr(params, attr, max(v / scale, 1e-3 if attr in ("kf_meas", "kf_accel", "max_rate") else 0.0))


def make_rig(args, params):
    if args.rig == "serial":
        print("Opening the rig (the board restarts, ~2 s) ...")
        return SerialRig(args.port, rate_hz=args.rate)
    if args.rig == "virtual":
        return VirtualRig(crop_frac=args.crop, rate_hz=args.rate)
    return MockRig(rate_hz=args.rate)


def draw_overlay(img, info, chart, rig):
    h, w = img.shape[:2]
    cx, cy = w // 2, h // 2
    # Frame centre + deadband zone
    cv2.drawMarker(img, (cx, cy), (255, 255, 255), cv2.MARKER_CROSS, 30, 1)
    cv2.circle(img, (cx, cy), int(info["deadband"] * w / 2), (90, 90, 90), 1)

    if info.get("box") is not None:       # Object C: rotated outline of the raw detection
        cv2.polylines(img, [np.array(info["box"], np.int32)], True, info["color"], 2, cv2.LINE_AA)
    elif info["meas"] is not None:        # raw detection (thin)
        mx, my, mr = info["meas"]
        cv2.circle(img, (int(mx), int(my)), int(mr), info["color"], 1, cv2.LINE_AA)
    if info["est"] is not None:           # filtered estimate (dot) + lead point (arrow)
        ex, ey = info["est"]
        cv2.circle(img, (int(ex), int(ey)), 5, (0, 255, 0), -1)
        if info["aim"] is not None:
            ax, ay = info["aim"]
            cv2.arrowedLine(img, (int(ex), int(ey)), (int(ax), int(ay)), (0, 255, 0), 2,
                            tipLength=0.3)
            cv2.line(img, (cx, cy), (int(ax), int(ay)), (0, 200, 255), 1, cv2.LINE_AA)
        if info["status"] == "predicted":
            cv2.circle(img, (int(ex), int(ey)), int(info["r"]), (0, 255, 0), 1, cv2.LINE_AA)

    ls = rig.stats()
    sent = max(ls["sent"], 1)
    lines = [
        f"target: {info['target']}   status: {info['status']}   FPS {info['fps']:.1f}"
        + (f"   angle {info['angle']:.0f}  aspect {info['aspect']:.1f}" if info.get("angle") is not None else ""),
        f"err: {info['err_px'][0]:+5.0f},{info['err_px'][1]:+5.0f} px" if info["err_px"] else "err: --",
        f"cmd: pan {info['pan']:+.3f}  tilt {info['tilt']:+.3f}   "
        f"dir pan {info['pan_sign']:+d} tilt {info['tilt_sign']:+d} (x/y flip)",
        f"rig: {ls['mode']}  OK {ls['ok'] / sent * 100:5.1f}%  timeouts {ls['timeouts']}"
        f"  rtt {ls['rtt_ms']:.0f}ms" + ("" if ls["connected"] else f"  DISCONNECTED {ls['last_error']}"),
        f"tracking {'ON' if info['tracking'] else 'OFF (holding)'}   Kalman+lead "
        f"{'ON' if info['kalman'] else 'OFF'}" + ("   REC" if info["recording"] else ""),
    ]
    pad = 8
    box_h = 20 * len(lines) + pad
    overlay = img.copy()
    cv2.rectangle(overlay, (0, 0), (min(w, 560), box_h), (0, 0, 0), -1)
    cv2.addWeighted(overlay, 0.55, img, 0.45, 0, img)
    for i, t in enumerate(lines):
        col = (0, 0, 255) if ("DISCONNECTED" in t or "REC" in t and i == 4) else (230, 230, 230)
        cv2.putText(img, t, (pad, 18 + 20 * i), cv2.FONT_HERSHEY_SIMPLEX, 0.5, col, 1, cv2.LINE_AA)

    # Command / error strip chart, bottom-right
    ch = chart.render()
    chh, chw = ch.shape[:2]
    if chh < h and chw < w:
        img[h - chh:h, w - chw:w] = ch
    return img


def main():
    ap = argparse.ArgumentParser(description="Pan-tilt ball tracker")
    ap.add_argument("--source", default="0", help="webcam index or video file")
    ap.add_argument("--target", default="tennis", choices=["pingpong", "tennis", "football", "objectc"])
    ap.add_argument("--rig", default="virtual", choices=["serial", "virtual", "mock"])
    ap.add_argument("--port", default="auto", help="serial port for --rig serial (default: auto)")
    ap.add_argument("--rate", type=float, default=30.0, help="commands per second (20-50)")
    ap.add_argument("--invert-pan", action="store_true", help="flip pan direction (real rig)")
    ap.add_argument("--invert-tilt", action="store_true", help="flip tilt direction (real rig)")
    ap.add_argument("--hfov", type=float, help="camera horizontal FOV in degrees")
    ap.add_argument("--vfov", type=float, help="camera vertical FOV in degrees")
    ap.add_argument("--crop", type=float, default=0.45, help="virtual rig view size (fraction)")
    ap.add_argument("--no-ui", action="store_true", help="headless (batch replay)")
    ap.add_argument("--no-kalman", action="store_true", help="start with Kalman+lead off")
    ap.add_argument("--tag", default="run", help="log file name prefix")
    ap.add_argument("--max-frames", type=int, default=0)
    args = ap.parse_args()

    params = ControlParams.load()
    if args.hfov:
        params.pan_map = args.hfov / 170.0
    if args.vfov:
        params.tilt_map = args.vfov / 110.0
    if args.invert_pan:
        params.pan_sign = -params.pan_sign
    if args.invert_tilt:
        params.tilt_sign = -params.tilt_sign
    rig = make_rig(args, params)
    overrides = {}   # in-memory only: never written to tracker_config.json
    if isinstance(rig, VirtualRig):
        # The virtual rig has its own exact geometry, sign convention and servo dynamics
        overrides = {"pan_map": rig.cmd_per_norm_error(), "tilt_map": rig.cmd_per_norm_error(),
                     "pan_sign": 1, "tilt_sign": 1, "cam_delay_s": rig.delay_s,
                     "servo_tau": rig.tau, "servo_speed": rig.max_speed}
    saved = {k: getattr(params, k) for k in overrides}
    for k, v in overrides.items():
        setattr(params, k, v)

    pipe = BallDetectionPipeline(load_config(), [args.target], use_tracking=False)
    kf = KalmanEstimator(params)
    ctrl = PanTiltController(params)
    chart = StripChart()
    log = RunLogger(args.tag, meta={"target": args.target, "rig": args.rig,
                                    "source": args.source})

    cap = open_source(args.source)
    if not cap.isOpened():
        raise SystemExit(f"Could not open source {args.source}")
    is_file = not args.source.isdigit()
    file_dt = 1.0 / (cap.get(cv2.CAP_PROP_FPS) or 30.0)

    ui = not args.no_ui
    if ui:
        cv2.namedWindow(WIN, cv2.WINDOW_NORMAL)
        build_controls(params, skip=overrides)

    target = args.target
    use_kalman = not args.no_kalman
    sim_t = 0.0
    pointing = PointingModel(params)
    debug = False
    writer = None
    prev_t = time.perf_counter()
    fps = 0.0
    frame_i = 0
    summary = None

    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            frame_i += 1
            now = time.perf_counter()
            real_dt = now - prev_t
            prev_t = now
            fps = 0.9 * fps + 0.1 / max(real_dt, 1e-6) if frame_i > 1 else 0.0
            # Replayed files use their own frame interval so results are repeatable
            dt = file_dt if is_file else real_dt

            if writer is not None:
                writer.write(frame)
            view = rig.apply(frame, dt) if isinstance(rig, VirtualRig) else frame
            if ui:
                read_controls(params, skip=overrides)

            # 1. Detect
            dets = pipe.process(view).get(target, [])
            meas = (dets[0].x, dets[0].y, dets[0].r) if dets else None
            shape = dets[0].extra if dets and "box" in dets[0].extra else None

            # 2. Convert to world pixels using the aim point the frame was captured at,
            #    then estimate (Kalman + lead), or use the raw detection if Kalman is off
            h, w = view.shape[:2]
            sim_t += dt
            pan_c, tilt_c = pointing.step(sim_t, dt)
            kx, ky = ctrl.px_per_cmd(w, h)
            to_world = lambda x, y: (x + kx * pan_c, y + ky * tilt_c)   # noqa: E731
            to_image = lambda x, y: (x - kx * pan_c, y - ky * tilt_c)   # noqa: E731
            est = aim = world_aim = vel = None
            r = meas[2] if meas else 0.0
            if use_kalman:
                status = kf.step((*to_world(meas[0], meas[1]), meas[2]) if meas else None, dt)
                if status != "lost":
                    x, y, vx, vy = kf.state
                    world_aim, vel, r = kf.lead_point(), (vx, vy), kf.r
                    est, aim = to_image(x, y), to_image(*world_aim)
            else:
                status = "measured" if meas else "lost"
                if meas:
                    est = aim = (meas[0], meas[1])
                    world_aim = to_world(meas[0], meas[1])

            # 3. Control: absolute aim that centres the (predicted) ball
            pan, tilt = ctrl.update(world_aim, vel, (w, h), dt)
            pointing.record(sim_t, pan, tilt)

            # 4. Send (the rig thread rate-limits and waits for OK)
            rig.command(pan, tilt)

            # 5. Log: centring error uses the raw detection
            err_px = (meas[0] - w / 2, meas[1] - h / 2) if meas else None
            err_norm = float(np.hypot(err_px[0] / (w / 2), err_px[1] / (h / 2))) if meas else None
            ls = rig.stats()
            log.log(dt=dt, fps=fps, target=target, status=status,
                    meas_x=meas[0] if meas else None, meas_y=meas[1] if meas else None,
                    est_x=est[0] if est else None, est_y=est[1] if est else None,
                    aim_x=aim[0] if aim else None, aim_y=aim[1] if aim else None,
                    err_x_px=err_px[0] if err_px else None, err_y_px=err_px[1] if err_px else None,
                    err_norm=err_norm, pan=pan, tilt=tilt,
                    link_ok=ls["ok"], link_timeouts=ls["timeouts"])
            chart.add(pan, tilt, err_norm)

            if args.max_frames and frame_i >= args.max_frames:
                break
            if not ui:
                continue

            # 6. Display + UI
            out = view.copy()
            info = {"target": target, "status": status, "fps": fps, "meas": meas, "est": est,
                    "aim": aim, "r": r, "err_px": err_px, "pan": pan, "tilt": tilt,
                    "deadband": params.deadband, "tracking": ctrl.enabled,
                    "kalman": use_kalman, "recording": writer is not None,
                    "color": (0, 140, 255),
                    "pan_sign": params.pan_sign, "tilt_sign": params.tilt_sign,
                    "box": shape["box"] if shape else None,
                    "angle": shape["angle"] if shape else None,
                    "aspect": shape["aspect"] if shape else None}
            out = draw_overlay(out, info, chart, rig)
            if isinstance(rig, VirtualRig):   # mini-map: where the virtual camera points
                fh, fw = frame.shape[:2]
                s = 200 / fw
                mini = cv2.resize(frame, (200, int(fh * s)))
                x0, y0, cw, chh = rig.view_rect
                cv2.rectangle(mini, (int(x0 * s), int(y0 * s)),
                              (int((x0 + cw) * s), int((y0 + chh) * s)), (0, 255, 255), 1)
                oh, ow = out.shape[:2]
                if mini.shape[0] < oh - 120 and mini.shape[1] < ow:
                    out[oh - mini.shape[0]:oh, 0:200] = mini
            cv2.imshow(WIN, out)
            if debug and pipe.debug_view() is not None:
                cv2.imshow("detector masks", pipe.debug_view())

            key = cv2.waitKey(1) & 0xFF
            if key in (ord("q"), 27):
                break
            if key in TARGET_KEYS:
                target = TARGET_KEYS[key]
                pipe.set_targets([target])
                kf.reset()
            elif key == ord(" "):
                ctrl.enabled = not ctrl.enabled
            elif key == ord("c"):
                ctrl.centre()
                kf.reset()
            elif key in (ord("x"), ord("y")):
                axis = "pan_sign" if key == ord("x") else "tilt_sign"
                if axis in overrides:
                    print("The virtual rig has a fixed direction - flip only on the real rig")
                else:
                    # Flip the direction live. The Kalman state is in rig coordinates that
                    # depend on this sign, so restart it, and re-centre so the camera doesn't
                    # carry on from a position reached with the wrong direction.
                    setattr(params, axis, -getattr(params, axis))
                    ctrl.centre()
                    pointing.reset()
                    kf.reset()
                    print(f"{axis} = {getattr(params, axis):+d}  (press w to save)")
            elif key == ord("k"):
                use_kalman = not use_kalman
                kf.reset()
            elif key == ord("d"):
                debug = not debug
                if not debug:
                    try:
                        cv2.destroyWindow("detector masks")
                    except cv2.error:
                        pass
            elif key == ord("w"):
                cur = {k: getattr(params, k) for k in overrides}
                for k, v in saved.items():
                    setattr(params, k, v)
                params.save()
                for k, v in cur.items():
                    setattr(params, k, v)
                print("Saved tracker_config.json")
            elif key == ord("r"):
                if writer is None:
                    os.makedirs(REC_DIR, exist_ok=True)
                    path = os.path.join(REC_DIR, f"rec_{time.strftime('%Y%m%d_%H%M%S')}.mp4")
                    fh, fw = frame.shape[:2]
                    writer = cv2.VideoWriter(path, cv2.VideoWriter_fourcc(*"mp4v"),
                                             max(fps, 15.0), (fw, fh))
                    print("Recording", path)
                else:
                    writer.release()
                    writer = None
                    print("Recording stopped")
    finally:
        if writer is not None:
            writer.release()
        cap.release()
        summary = log.close(rig.stats())
        rig.close()
        cv2.destroyAllWindows()
        print("\nRun summary  ->", log.summary_path)
        for k, v in summary.items():
            print(f"  {k:32s} {v}")


if __name__ == "__main__":
    main()

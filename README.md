# PDE4446 Sensing and Control: Pan-Tilt Object Tracker

LINK FOR THE EXPLANATION VIDEO IN YOUTUBE
LINK ; https://youtu.be/RXGVZz0tDpw?si=pQcsMSa9MJ1mlzzg

A Python vision system that detects an object in the camera image and steers a pan-tilt rig so that the object stays centred while it is moved by hand. It runs on the laptop and talks to the unmodified **PanTiltSerial** firmware over USB serial. All sensing comes from the rig's camera.

| Object | What it is | Detection method |
|---|---|---|
| **A** | Tennis ball (assessed). Tested with an **orange ping pong ball** as a stand-in, because no tennis ball was available during the lab sessions. | HSV colour segmentation + contour shape check |
| **B** | Small stress-ball football (black pentagons on white) | Circle proposals + black/white pentagon verification |
| **C** | **Teal Logitech C270 webcam box** (own choice, not spherical) | HSV colour segmentation + rotation-invariant shape check |

Tested on the lab rig: Logitech C270 camera, two hobby servos, and an Arduino running PanTiltSerial, connected to an Ubuntu 24.04 laptop.

---

## Quick start: how to run the project (for assessment)

Requires **Python 3.10 or newer**. Tested with Python 3.12 on Ubuntu 24.04; it also runs on Windows.

### Step 1: get the code and install the libraries
```bash
git clone https://github.com/NAWIN2310/PDE4446-PanTilt-Tracker.git
cd PDE4446-PanTilt-Tracker
python3 -m venv .venv               # Ubuntu: if this fails, first run  sudo apt install python3-venv
source .venv/bin/activate            # Windows: .venv\Scripts\activate
pip install -r requirements.txt      # opencv-python, numpy, pyserial, matplotlib
```

### Step 2 (Ubuntu only, once): serial port and display
```bash
sudo usermod -aG dialout $USER       # allow access to /dev/ttyACM0, then log out and back in
export QT_QPA_PLATFORM=xcb           # OpenCV windows crash under Wayland without this
```
On Windows, skip this step.

### Step 3: run it on the pan-tilt rig
Plug in **both** USB cables (the camera and the Arduino). The Arduino's port is found automatically.
```bash
python3 rig.py --test                # the camera sweeps left/right/up/down; checks the link
python3 tracker_app.py --rig serial --source 0 --target pingpong
```
- `--target` can be `pingpong`, `tennis`, `football` or `objectc` (the webcam box). You can also switch while it runs with keys **1–4**.
- `--source 0` is the camera number. If it says "Could not open source 0", try `1` or `2`; on Ubuntu, `ls /dev/video*` lists the cameras.
- Press **q** in the camera window to quit. The performance summary is printed and saved in `logs/`.
- The committed `tracker_config.json` already holds the directions, gains and delays calibrated on the lab rig. To re-calibrate a different rig: `python3 calibrate_rig.py --source 0 --show`.

### Step 4: run it without the rig (webcam or recorded video only)
```bash
python3 tracker_app.py --rig virtual --source 0 --target football     # any webcam: simulated pan-tilt
python3 ball_detector.py --source 0                                    # detection only, all objects
python3 tracker_app.py --rig virtual --source path/to/video.mp4 --target pingpong   # recorded video
```
The **virtual rig** simulates the pan-tilt: it crops a moving window out of the camera image, with servo lag and delay, so the whole closed loop can be checked on any laptop.

### What you should see
The camera window shows the following:
- the **detected object** (a circle, or a rotated box for Object C) and the **green Kalman estimate**
- a **white cross** at the frame centre, with its deadband circle
- the **pan/tilt commands** being sent and the **link status** (OK %, timeouts, round-trip time)
- a **strip chart** of the commands and the error, in the bottom right

A second **Controls** window has the tuning sliders. All keys are listed in [Section 3.3](#33-keys-and-tuning-window-tracker_apppy).

### Troubleshooting

| Message | Fix |
|---|---|
| `Permission denied: '/dev/ttyACM0'` | `sudo chmod a+rw /dev/ttyACM0`, or do Step 2 and log out and back in |
| `No USB serial device found` | Check the Arduino's USB cable; on Ubuntu, `ls /dev/ttyACM*`. Pass it with `--port /dev/ttyACM0` (Windows: `--port COM5`) |
| `Could not open source 0` / `Device is busy` | Use a different `--source` number, or close any other program using the camera |
| Window crashes with `GLib-GIO-ERROR` or `QSocketNotifier` (Ubuntu) | Run from the normal Terminal app, not the VS Code snap terminal, with `QT_QPA_PLATFORM=xcb` |
| Camera moves **away** from the object | Press **x** (pan) or **y** (tilt) to flip that axis, then **w** to save; or run `calibrate_rig.py` |
| Object not detected | Re-tune its colour under the room's lighting: `python3 hsv_tuner.py --source 0`, choose with 1/2/3, then **s** to save |
| Only about 10 FPS | The camera isn't in MJPG mode; on Linux, check the OpenCV build has V4L2 (`open_source()` in `ball_detector.py` requests MJPG at 30 FPS) |

---

## 1. Design and architecture

### 1.1 Flow of information

```mermaid
flowchart LR
    CAM["USB camera<br/>1280x720 MJPG, 30 FPS"] --> PRE["Pre-processing<br/>downscale to 640 px,<br/>blur, HSV + grey"]
    PRE --> DET["Detector for the<br/>selected object<br/>(A / B / C)"]
    DET -->|"raw (x, y, r)<br/>or nothing"| WORLD["To rig coordinates<br/>PointingModel: where the<br/>camera pointed at capture"]
    WORLD --> KF["Kalman filter<br/>[x, y, vx, vy]<br/>smooth, gate outliers,<br/>bridge misses"]
    KF -->|"estimate + velocity"| CTRL["Controller<br/>goal aim + PID + feed-forward,<br/>deadband, slew limit, clamp ±1"]
    CTRL -->|"pan, tilt in [-1, 1]"| RIG["SerialRig thread<br/>'pan tilt\n' at 30 Hz,<br/>waits for 'OK'"]
    RIG -->|USB serial 115200| ARD["Arduino<br/>PanTiltSerial"]
    ARD --> SERVO["Pan / tilt servos"] -.->|"camera moves"| CAM
    CTRL --> LOG["Telemetry<br/>CSV per frame + summary JSON"]
    DET --> UI["Overlay, strip chart,<br/>tuning sliders"]
    KF --> UI
    CTRL --> UI
```

**Each frame goes through these steps in `tracker_app.py`:**

1. **Capture.** OpenCV reads a frame from the rig camera. The camera is opened in **MJPG** mode with the V4L2 backend. In the default YUYV mode, the C270 delivers only about 10 FPS at 1280×720; MJPG gives 30 FPS (measured: 9.9 → 28–30 FPS).
2. **Detection** (`ball_detector.py`). The frame is downscaled to 640 px wide for speed and converted to HSV and greyscale. The detector for the selected object returns candidate detections; the best one is used as the **raw measurement** `(x, y, radius)`, or nothing if the object isn't found.
3. **Conversion to rig coordinates** (`control.py`, `PointingModel`). The rig takes *absolute* aim points, so the object's direction is "where the camera points + where the object is in the image". The camera's actual pointing at the moment of capture is estimated from the commands already sent: each command arrives after the **measured 101 ms delay**, and the servo follows with a **109 ms first-order lag**. In these coordinates, the camera's own movement no longer looks like object movement.
4. **Kalman filter** (`control.py`, `KalmanEstimator`). This is a constant-velocity filter on `[x, y, vx, vy]` that uses the real frame interval. It smooths noisy detections, rejects outliers (a Mahalanobis gate, with up to 3 consecutive rejections), and **predicts through missed frames for up to 0.4 s**. It can also aim ahead by a configurable lead time.
5. **Control** (`control.py`, `PanTiltController`). The goal is the pan/tilt that would centre the predicted object. Each axis moves towards the goal using **PID on (goal − current aim)** plus **velocity feed-forward** from the Kalman velocity. A **deadband** stops the camera hunting when the object is already centred, a **slew-rate limit** (`max_rate`) prevents jerky jumps, and the output is **clamped to [−1, 1]**. When the object is lost, the controller **holds** its last aim (the brief's "hold steady" requirement); it can optionally return home after 3 s.
6. **Serial link** (`rig.py`, `SerialRig`). A background thread sends the latest aim point as `"<pan> <tilt>\n"` at **30 Hz**, then reads exactly two bytes and expects `b"OK"` (100 ms timeout). It never uses `readline()`, because the firmware's reply has no newline. The next command is only sent after the "OK" or the timeout, so the board is never flooded. The same point is re-sent continuously because the firmware only holds servo torque for about 1 s after each command. Cable or port errors are caught, shown in the overlay, and retried every second without crashing the app.
7. **Display and logging** (`tracker_app.py`, `telemetry.py`). The overlay draws the raw detection, the Kalman estimate and lead arrow, the frame centre and deadband, the commands being sent, the link health (OK %, timeouts, round-trip time), and a scrolling chart of pan, tilt and error. Every frame is logged to `logs/<tag>_<time>.csv`, and a summary JSON is written on exit.

### 1.2 Files

| File | Responsibility |
|---|---|
| `tracker_app.py` | Main loop: capture → detect → estimate → control → send; overlay; tuning window; keys; recording; logging |
| `ball_detector.py` | Detectors for the ping pong / tennis ball, football and Object C; HSV config loading; standalone detector viewer |
| `control.py` | `ControlParams` (all tunable values, saved to `tracker_config.json`), `PointingModel`, `KalmanEstimator`, `AxisPID`, `PanTiltController` |
| `rig.py` | `SerialRig` (real Arduino), `MockRig` (logs commands), `VirtualRig` (simulated pan-tilt for closed-loop tests); `python rig.py --test` direction sweep |
| `calibrate_rig.py` | Automatic calibration: moves each servo and measures the image shift (directions, gain, delay, lag) |
| `telemetry.py` | Per-frame CSV logger, run summary JSON, live strip chart |
| `hsv_tuner.py` | Live HSV slider tool; saves colour ranges to `hsv_config.json` |
| `evaluate_recording.py` | Replays a rig recording offline: detection rate, centring error and Kalman effect per object (Section 4.3) |
| `hsv_config.json`, `tracker_config.json` | The colour ranges and control/calibration values tuned on the lab rig |

---

## 2. Approach and justification

### 2.1 Why classical computer vision, not a learned detector

All three objects have a **strong, simple visual signature**: a solid colour, or a black-and-white pentagon pattern. Classical OpenCV methods detect them in a few milliseconds per frame on a laptop CPU, keeping the loop near the camera's 30 FPS. A YOLO-type detector would need roughly 30–100 ms per frame on the same CPU. That would cut the frame rate and add latency, and in a closed visual loop latency directly causes lag and overshoot. A learned model would also need a training set for Object C. Classical methods give the best accuracy per millisecond here.

### 2.2 Object A: tennis ball / ping pong ball

- **HSV colour segmentation.** Hue separates the ball's colour from the background far better than RGB under changing brightness. The colour ranges are tuned live with `hsv_tuner.py` and stored in `hsv_config.json`. The committed `orange` range (H 5–35, S ≥ 50, V ≥ 120) was tuned on the lab rig, whose C270 camera produces strongly washed-out colours.
- **Morphology.** An opening removes speckles, and a closing fills the specular highlight and the tennis ball's seam.
- **Shape check.** Each blob must be round (circularity ≥ 0.60) and fill its enclosing circle (≥ 0.60). These thresholds are deliberately looser than for a perfect circle because the ball is **held in the fingers**, which cut into its outline.
- The tennis ball uses exactly the same method, with its own range in `hsv_config.json` (H 25–45). Only the colour range changes between the two balls.

### 2.3 Object B: stress-ball football

The football is white and black, so colour alone can't separate it from a white wall or shirt. Detection has two stages:

1. **Circle proposals** from three sources: `HOUGH_GRADIENT_ALT`, which was chosen after profiling (about 9 ms and 6 candidates per frame, against about 60 ms and 70 candidates for the classic Hough transform in a cluttered room); round blobs of unsaturated pixels; and clusters of small pentagon-like dark blobs. The last source catches a ball whose outline is weak.
2. **Verification inside each candidate disc.** Otsu's threshold splits the disc into light and dark parts relative to its own pixels, so this works whether the whites look 230 or 140 on the camera. The checks are: light/dark **contrast**, an **unsaturated** light part (white, not coloured), the **dark share** of the disc, at least **2 pentagon-sized, convex dark patches** (solidity ≥ 0.88), and **no irregular dark region**. Hair, faces, shirts and hand creases produce dark regions with a solidity of 0.37–0.85, while real pentagons measure 0.91–0.96.

### 2.4 Object C: teal webcam box (not spherical)

**Why this object:** it's a rigid, palm-sized, mostly **single-colour** object. Its teal colour doesn't appear in the lab background, but it is **flat and rectangular**, so its outline changes a lot as it rotates: a rectangle face-on, a parallelogram at an angle, and a thin strip edge-on. That makes it a good test of how shape affects detection.

**Method and how shape affects it:**
- Colour segmentation in HSV (teal, H 78–98) finds the box, with the same real-time cost as the balls. The dark printing on the box shows up as holes in the mask, but the detector uses the **outer contour**, so the holes don't matter.
- The balls' checks (circularity, fill of the enclosing circle) would reject a rectangle. So the box is checked only with **rotation-invariant** measures:
  - **solidity** = area / convex hull area (high for any solid convex object, low for ragged clutter of the same colour);
  - **rectangle fill** = area / `minAreaRect` area (how box-like the outline is at *any* angle);
  - **aspect** = long side / short side of the rotated box, capped at 6:1.
- The tracked point is the **contour centroid** from image moments, not the box centre. The centroid moves smoothly while the outline changes shape, so the controller doesn't mistake rotation for movement.
- The **rotated box, angle and aspect** are drawn on screen to show the effect of rotation.
- **Known limitation:** when the box is turned almost edge-on (thinner than 1:6), it's rejected on purpose, because a thin strip of colour is indistinguishable from clutter. The Kalman filter bridges these short moments by prediction.

### 2.5 Filtering and control

- **Why rig coordinates:** if the filter worked in image coordinates, every camera movement would look like object movement and the filter would chase the camera's own motion. Testing that showed a self-excited wobble. Converting detections with the `PointingModel` (step 3 above) removes this.
- **Kalman filter:** this is the predictive estimator the brief asks for. The **measured** effect is shown in Section 4.3: 30–50% less jitter on the balls, and 76–95% of missed frames bridged by prediction.
- **Delay compensation:** the 101 ms camera-plus-serial delay and the 109 ms servo lag were measured by `calibrate_rig.py` and are used by the `PointingModel`. The filter can also aim ahead (`lead_s`) and add velocity feed-forward (`ff_gain`). On the real rig, a large lead and feed-forward made the camera overshoot, so the final tuning uses a small feed-forward (0.2) and no extra lead.
- **PID tuning** was done live with the sliders on the real rig:

| Parameter | Final value | Reason |
|---|---|---|
| `kp` | 5.0 | Fast enough to follow; higher values overshot |
| `ki` | 0.1 | 0.5 made the integral build up and overshoot (a zig-zag on the strip chart) |
| `kd` | 0 | Not needed once Ki and the slew limit were set |
| `ff_gain` | 0.2 | 0.4–1.0 pushed the camera ahead of the ball |
| `deadband` | 0.03 | Holds still when the object is nearly centred, with no hunting |
| `max_rate` | 1.0 units/s | Limits motion blur and jerky jumps |
| `kf_meas` | 8 px | Trusts single detections less, for smoother aiming |

### 2.6 Calibration (`calibrate_rig.py`)

This tool steps each servo by ±0.08 and measures the global image shift with **phase correlation** on a static, textured scene. Results on the lab rig:

| Quantity | Result |
|---|---|
| Pan direction | +pan turns the camera **left**, so `pan_sign = -1` |
| Tilt direction | +tilt turns the camera **up**, so `tilt_sign = -1` |
| Pan gain | 2301 px per command unit (implied HFOV 47°), `pan_map = 0.278` |
| Tilt gain | `tilt_map = 0.26`, taken from the −step. The +step barely moved (servo backlash), so the automatic average was halved by hand. |
| Delay / servo lag | 101 ms / 109 ms |

Before calibration, both directions were wrong and the camera ran away from the ball to the end of its range (first row of Section 4.1).

---

## 3. Running the project

### 3.1 Install
```bash
pip install -r requirements.txt          # opencv-python, numpy, pyserial, matplotlib
```

**On Ubuntu, once:**
```bash
sudo usermod -aG dialout $USER           # serial port access; then log out and back in
# Quick alternative until the Arduino is unplugged:  sudo chmod a+rw /dev/ttyACM0
```
OpenCV's windows can crash under Wayland, so on Ubuntu put `QT_QPA_PLATFORM=xcb` in front of the commands below.

### 3.2 Commands
```bash
# 1. Check the link and see which way each axis moves
python rig.py --test

# 2. Calibrate (camera on the rig, pointing at a still, textured scene)
python calibrate_rig.py --source 0 --show

# 3. Track (the serial port is found automatically; --port COM5 on Windows if needed)
python tracker_app.py --rig serial --source 0 --target pingpong --tag pingpong
python tracker_app.py --rig serial --source 0 --target football --tag football
python tracker_app.py --rig serial --source 0 --target objectc  --tag objectc

# Tune a colour (1 = orange/ping pong, 2 = tennis, 3 = Object C; s saves)
python hsv_tuner.py --source 0
```

### 3.3 Keys and tuning window (`tracker_app.py`)

| Key | Action |
|---|---|
| `1` / `2` / `3` / `4` | Ping pong / tennis / football / Object C |
| `space` | Tracking on/off (the rig holds its position) |
| `c` | Re-centre the rig |
| `k` | Kalman + lead on/off, to show the filter's effect live |
| `x` / `y` | Flip the pan / tilt direction |
| `r` | Start/stop recording the raw camera video to `recordings/` |
| `w` | Save the current tuning to `tracker_config.json` |
| `d` | Detector debug view (masks, rejected candidates with reasons) |
| `q` | Quit and print the run summary |

The **Controls** window has sliders for Kp, Ki, Kd, deadband, feed-forward, lead, camera delay, servo lag, maximum rate and the Kalman noise values. They all take effect immediately.

### 3.4 Testing without the rig
```bash
# Closed loop with a simulated pan-tilt (a moving crop window with servo lag and delay)
python tracker_app.py --rig virtual --source 0 --target football
# Replay a recording made on the rig through the whole pipeline
python tracker_app.py --rig virtual --source recordings/rec_20261209_181140.mp4 --target pingpong
# Batch replay, commands only logged, no window
python tracker_app.py --rig mock --source recordings/rec_20261209_181140.mp4 --no-ui
# Self-test of the calibration on the virtual rig
python calibrate_rig.py --rig virtual --source some_image.png
# Offline evaluation of a rig recording (Section 4.3)
python evaluate_recording.py recordings/rec_20261209_181140.mp4 \
    --segment pingpong:0:100 --segment football:105:190 --segment objectc:192:242
```

---

## 4. Performance

### 4.1 How the measurements were obtained

- **Live runs:** `telemetry.py` logs every frame while the tracker drives the real rig.
  - **Centring error** is the distance from the **raw detection**, not the filtered estimate (so the filter can't flatter the result), to the frame centre. It's reported in pixels and as a percentage of half the frame size, on the 1280×720 image.
  - **FPS** is the measured loop rate. **Detection rate** is the share of frames with a raw detection; **predicted** frames are bridged by the Kalman filter.
  - The **link figures** are counted by the serial thread.
- **Recording analysis:** the raw camera video recorded with the `r` key *during* live tracking shows exactly what the camera saw while the rig was steering. `evaluate_recording.py` runs the same detector and Kalman filter over it, separately for each object's part of the session.

### 4.2 Live runs on the rig

| Run | Duration | FPS mean (5th percentile) | Detected | Kalman-predicted | Error median / 95th percentile | Error RMS (% of half frame) |
|---|---|---|---|---|---|---|
| Ping pong, 9 Dec | 358 s | 29.3 (24.4) | 67% | 17% | 137 / 325 px | 36.9% |
| Ping pong, 8 Dec | 123 s | 30.0 | 53% | 20% | 72 px | **24.8%** |
| Football, 8 Dec | 406 s | 28.4 (20.3) | 56% | 23% | 127 / 328 px | 34.8% |

- **Serial link, every run:** 100% OK replies, 0 timeouts, 0 serial errors, 3.4–4.5 ms round-trip time, at about 30 commands per second.
- The live detection rates include the time when the object was deliberately taken out of view or when objects were being swapped. Section 4.3 gives the rates for the time when each object was actually presented.

**Tuning progress** (from the committed `logs/`, all on the real rig):

| Stage | FPS | Detected | Error RMS | Change |
|---|---|---|---|---|
| First run | 9.9 | 3% | 47.0% | Default directions wrong: the camera ran away from the ball |
| After calibration | 9.9 | 21% | 51.0% | Directions correct; the camera's 10 FPS caused blur and misses |
| MJPG camera mode | 27.2 | 22% | 54.7% | 3× the frame rate, but the gains were still too aggressive |
| Gentler gains | 25.4 | 29% | 45.7% | Lower Kp and slew limit, less feed-forward |
| Final tuning, ping pong | **30.0** | **53%** | **24.8%** | Ki 0.1, FF 0.2, `kf_meas` 8 |
| Final tuning, football | 28.4 | 56% | 34.8% | Same settings |

### 4.3 Per-object results from the 4-minute rig recording (9 Dec)

Produced by `evaluate_recording.py` from `recordings/rec_20261209_181140.mp4`: ping pong for 0–100 s, football for 105–190 s, box for 192–242 s.

| Object | Detected | Missed frames bridged by Kalman | Error median / 95th percentile | Error RMS (% of half frame) | Jitter raw → Kalman |
|---|---|---|---|---|---|
| Ping pong (A) | **96%** | 95% | 137 / 307 px | 35.7% | 96.6 → 48.1 px (**−50%**) |
| Football (B) | 69% | 76% | 138 / 331 px | 38.0% | 84.4 → 59.1 px (**−30%**) |
| Webcam box (C) | **90%** | 82% | 166 / 339 px | 40.6% | 4.8 → 4.4 px (−8%) |

*Jitter* is the RMS frame-to-frame change in velocity (the second difference of the position) over runs of consecutive detections.

![Evaluation of the rig recording](docs/evaluation.png)

**Interpretation:**
- The **median error of about 140 px** is about **22% of half the frame width**, so the object stays inside the central part of the image while being moved. The **95th-percentile errors (about 310–340 px)** come from deliberately fast movements: the camera lags behind because of the measured ~100 ms delay plus servo lag, and because of the 1.0 units/s slew limit chosen for smoothness. This is the trade-off between responsiveness and jitter/overshoot.
- The **Kalman filter halves the jitter** of the ping pong ball and cuts the football's by 30%. It also bridges 76–95% of missed frames, so the camera keeps moving smoothly instead of stopping at every miss. The box's colour mask is already very stable, so its filtering gain is small.
- The **football** has the lowest detection rate. In the frames where it's missed, the ball is **motion-blurred** during fast moves or **out of view** (the pentagon check needs sharp patches), and fingers over the ball create an irregular dark region that the verification rejects. A finger-tolerant variant was tested on this recording: it raised football detection from 67% to 71% but doubled the false detections (4% → 9.5%), so it wasn't adopted.
- The **box** is lost only when it's almost edge-on (aspect over 6:1), which is the expected effect of its shape.

---

## 5. Limitations and future work

- **Object A:** no tennis ball was available during the lab sessions, so the ping pong ball was used. The tennis colour range is included, and it needs a quick `hsv_tuner.py` check under the lab lighting.
- **Bright light** washes out the orange ball's colour on the C270. Raising the camera's saturation with `v4l2-ctl -c saturation=…`, or reducing its exposure, would help.
- **Fast movements** are limited by the ~210 ms total delay (camera, serial and servo), plus motion blur at the camera's exposure. A shorter exposure and an adaptive slew limit would allow faster tracking.
- **Football detection under motion blur** could be made more robust with a tracker-guided search window around the Kalman prediction.

---

## 6. Libraries used

| Library | Used for | Why it fits |
|---|---|---|
| **OpenCV** (`opencv-python`) | Camera capture, colour conversion, morphology, contours, Hough circles, `KalmanFilter`, phase correlation, GUI windows and sliders | Fast C++ implementations of exactly these classical operations, running in real time on a CPU |
| **NumPy** | Array maths, statistics | Standard numerical base for OpenCV |
| **pyserial** | USB serial link to the Arduino | Simple, reliable, cross-platform serial access with timeouts |
| **matplotlib** | Plot in `evaluate_recording.py` only | Offline figures for this report |

No pre-trained models are used.

---

## 7. Development process (git)

- **First prototype (20 Nov):** a modular `src/` package. Its serial driver sent `<PAN:…,TILT:…>`, which does not match the firmware's `pan tilt` protocol (see `usage.md`), so it was replaced.
- **Rig-tested tracker (6–9 Dec):** developed and tested on the real rig, then committed on the **`rig-tested-tracker` branch** in independent, logical commits: vision, control, rig, app, removal of the prototype, and lab logs. It was then merged into `main` with `--no-ff`, so the branch remains visible in the history.
- **Documentation and evaluation:** added on a separate `docs-evaluation` branch and merged the same way.

# G1 face detection + hand gestures

Real-time face detection and hand-gesture recognition for the person the Unitree G1 is following, on its
onboard Jetson (Orin NX 16 GB, JetPack 5.1.1), from the head camera. **YuNet** finds faces, a C++ **OC-SORT**
keeps their IDs and one face is followed; around that person, Google's **MediaPipe** palm detector and hand
landmark model find their hands, and geometric rules turn the 21 landmarks per hand into **15 gestures**.
Lightweight first: C++ only, everything as TensorRT fp16, nothing installed on the robot (CUDA 11.4, TensorRT
8.5.2, OpenCV 4.2 and GStreamer are already there). A small **face memory** (SFace embeddings of up to 4
people) gives a person who leaves the picture and comes back the same ID. With several people in view a
**skeleton per person** (MediaPipe BlazePose) tells whose hand a hand is, the person who **gestures to the robot
keeps the focus** while they do (nobody else's gestures count), and the program says which way the robot would
**turn** to face them ("turn left 12 deg").

```
head camera, RealSense D435i colour sensor read directly (/dev/video4, 1280x720 @ 30; Unitree's videohub_pc4
  is stopped on the same command line)
  -> camera thread (newest frame wins), frames straight into pinned memory, uploaded to the GPU once
  -> faces: GPU letterbox -> YuNet 640x384 (TensorRT) -> decoding, best 100, NMS (CPU) -> OC-SORT
            -> followed face (largest at start, ID kept, re-locked by overlap)
  -> people: a new face track -> aligned 112x112 crop (GPU) -> SFace embedding (TensorRT) -> compared with the
            remembered people -> person ID (the ID that is shown and logged)
  -> bodies (2+ faces in view): a crop below each face (GPU) -> BlazePose skeleton (TensorRT) -> whose hand
  -> hands of the followed person only:
       followed hands:  rotated crop from last frame's landmarks (GPU) -> 21 landmarks (TensorRT)
       fewer than 2:    palm detector on a region around the face (GPU letterbox, TensorRT) -> new hands
       not theirs (another person's wrist is on it): dropped
       landmarks -> finger states -> 15 gestures -> smoothed (4 of the last 7 frames) -> events
  -> talking: while the followed person gestures (and 5 s after) the focus is theirs; afterwards the next
            person who gestures gets it
  -> turn: angle from straight ahead to the followed face ("turn left 12 deg")
  -> stdout / CSV per frame, gesture events, live view in a browser, annotated MP4, run summary
```

## Status

| | State |
|---|---|
| Models | **done** on the laptop: exported for TensorRT 8.5 and checked (below) |
| C++ app (`build/face_gesture`) | **written and checked on the laptop**: every input tensor, decoder, crop, landmark mapping and gesture rule compared with an independent Python reference; all sources compile against the real TensorRT 8.5 / CUDA 11.4 / OpenCV 4.2 headers |
| On the robot | face + gestures confirmed working (2026-11-13); face memory, focus, whose hand (skeletons), talking and turn angle not run on the robot yet ([docs/RUNBOOK.md](docs/RUNBOOK.md)) |
| Gesture accuracy on real hands | **open**: needs a clip of you making the gestures (your existing clips have no hands) |
| Person tracking (YOLO26n) | moved, unchanged, to [extras/person_yolo/](extras/person_yolo/README.md) (not built by default) |

## Models

From OpenCV Zoo, downloaded by `scripts/export_face_hand.py` (checksums checked):

| model | job | input | compute | licence |
|---|---|---|---|---|
| YuNet (`face_detection_yunet_2023mar`) | faces: box + 5 points (eyes, nose, mouth corners) | 640x384 (also 416x256, 320x192) | 0.41 GFLOPs (0.18, 0.10) every frame | MIT |
| MediaPipe palm detector (`palm_detection_mediapipe_2023feb`) | palms (box + 7 points) | 192x192, region around the followed face | 0.57 GFLOPs, only while fewer than 2 hands are followed | Apache-2.0 |
| MediaPipe hand landmarks (`handpose_estimation_mediapipe_2023feb`) | 21 points per hand, presence, left/right | 224x224 rotated hand crop | 0.29 GFLOPs per followed hand | Apache-2.0 |
| SFace (`face_recognition_sface_2021dec`) | 128 numbers describing a face, to recognise it again | 112x112 aligned face crop | not every frame: a new face every 3rd frame until recognised, a known face once per 30 frames | Apache-2.0 |
| MediaPipe BlazePose (`pose_estimation_mediapipe_2023mar`) | 33 body points per person (shoulders, elbows, wrists, ...), to tell whose hand it is | 256x256 crop below the face | 0.31 GFLOPs per person, only while 2+ faces are in view (at most 4) | Apache-2.0 |

Typical work per frame: 0.4 GFLOPs with no hands, about 1 GFLOP with two hands followed, plus 0.57 on frames
that search for a hand; the previous YOLO26n person detector alone was 3.26.

`scripts/export_face_hand.py` makes each model one-input, one-output and fixed-size for TensorRT 8.5:
YuNet's 12 heads come out side by side (1 x 5040 x 16 at 640x384) and are decoded on the CPU (grid offsets, exp,
score = sqrt(cls x obj); well under a millisecond). The decoding used to run inside the graph, but on the robot
TensorRT 8.5 computed it wrongly: right scores, boxes near 0 (fp16 and fp32 alike, checked with trtexec on a camera
frame, 2026-11-20), so the app saw ~15 "faces" a frame that the tracker never followed. The palm detector carries its anchors and keeps
its best 32; the hand model's 4 outputs become one vector; BlazePose keeps only its landmarks and score (its
segmentation mask, heatmap and world-landmark heads are cut off: 0.31 instead of 0.40 GFLOPs). All ops are in the
TensorRT 8.5 parser's list.

## Gestures

Open palm, Fist, Thumbs up, Thumbs down, Pointing up / down / left / right, Victory, Three, OK, Pinch, Rock,
I love you, Call me (`src/gestures.cpp`). Each finger is straight, half or curled from its joint angles and
distances in the model's 3-D world landmarks (metres, so the same at any distance or hand rotation); thumb
and index tips together make OK / Pinch; directions (thumbs, pointing) come from the image, as the camera sees
them. A gesture is reported when it is the label of at least 4 of the last 7 frames, and printed as an event
when it changes: `[   12.34 s] target 3, right hand: Thumbs up`. "left/right hand" is the person's own
side; the hand model assumes a mirrored (selfie) image, so for the robot's unmirrored camera its output is
swapped (`--mirrored` if a camera is mirrored).

Only the followed person's hands count: palms are searched in a region around their face (6 face widths
wide, from 1 face height above to 3.5 below, `--region`), and a followed hand that wanders more than 6 face
widths from the face is dropped. With several people in view, whose hand it is comes from their skeletons (next
section), not from which face is nearest.

## Whose hand: a skeleton per person

The nearest face is the wrong answer when you hold your hand next to someone else's face. So with 2 or more
faces in view, each face (the 4 largest at most) gets a skeleton from MediaPipe BlazePose (`src/pose.hpp`), and a
hand belongs to the person whose wrist is on it (`hand_owner` in `src/focus.hpp`):

- BlazePose looks at one person per crop. The crop is placed from that person's face, the way MediaPipe places
  it from its own person detector: a square centred on the hips, 3.2 face heights below the face, 10.5 face
  heights wide (measured on the laptop clips, where BlazePose's own hip and size points converged to 3.24 and
  10.9 standing). So every skeleton belongs to a known face; it is used only when its nose lies on that face.
- A hand belongs to the person with a wrist within 1 of their face heights of the hand's wrist (the nearest such
  wrist if several). This is the palm detector's wrist point for a new palm and landmark 0 for a followed hand.
- No wrist there (the pose model missed the arm): the nearest face counts, but not a person whose skeleton shows
  both wrists clearly elsewhere (visible, more than 2 face heights away). If that rules everyone out, the hand
  is nobody's (someone whose face is not in view).
- A followed hand that another person's wrist claims 3 frames in a row is dropped (one bad frame changes nothing).
- With one face in view nothing runs: every hand is theirs. `--no-pose` (or no `pose_256` engine) goes back to
  the nearest face. Cost: one BlazePose inference (0.31 GFLOPs, like the hand model) per face per frame, only
  while 2+ faces are in view.
- Live view: each person's shoulders and arms are drawn (green: the followed person, grey: the others), so you
  can see whose arm a hand is on.

## Talking to the robot (with gestures)

A person "talks" to the robot with gestures. While the followed person gestures, the focus is theirs
(`Conversation` in `src/focus.hpp`):

- Their gesture starts a conversation: `[  12.30 s] id 1 is talking (gesturing): the focus stays on them, other
  people's gestures are ignored` (and `TALKING` in the live view's status line, `talking` = 1 in the CSV).
- It lasts until 5 s after their last gesture (`--hold`), so short pauses between gestures do not end it. During it
  nobody else's hands are even looked at (no extra cost), and nobody else can take the focus.
- Then `id 1 stopped talking (no gesture for 5 s): the next person who gestures gets the focus`. The focus stays
  on them until someone else gestures; that person then has the floor in the same way.
- If the person leaves the picture (longer than a brief loss of the face), the conversation ends at once.
- `--hold 0`: no conversations, whoever gestures last gets the focus.

## Turn angle: showing the tracking without moving

The program never moves the robot. Instead it says which way the robot would turn to face the followed person
(`src/turn.hpp`): the angle from straight ahead to the face's centre, from the head camera's field of view
(69.4 x 42.5 degrees, `--hfov`; pinhole model).

- Printed when the followed face changes and then whenever the angle moved by 3 degrees (at most twice a
  second; `--turn-step`, 0 = never): `[   8.37 s] target 1: turn left 13 deg`, or `centred` within 4 degrees.
- Live view: the same text on the large second line, after the followed person's current gestures.
- CSV: `turn_deg` (+ = left, - = right) and `tilt_deg` (+ = up), every frame.

## Face memory: the same ID when someone comes back

The tracker's IDs only last while a face stays in view. On top of them `src/face_memory.hpp` remembers up to
4 people (`--people`) by their face, and every ID that is printed, drawn or logged is that person ID:

- A new face track is embedded with SFace (one face per frame at most) and compared with the remembered
  people who are not in view. Cosine similarity >= 0.363 (`--face-match`, SFace's own value): the track gets
  that person's ID back. This usually takes a few frames; until then the face is shown as `id ?` (`0` in the CSV).
- Like nobody after 8 tries (about 1 s): a new person, stored under the next ID. With 4 stored, the one seen
  longest ago who is not in view is forgotten. A 5th person in view at the same time stays `?`.
- Only good views are embedded: at least 40 px wide, score >= 0.75, not cut off by the picture's edge, and
  looking roughly at the camera (judged from the 5 face points). Turned-away or half-hidden faces gave
  unusable embeddings in the test clips.
- A known face is embedded again once per 30 frames to keep its stored face current. If it looks like a
  *different* remembered person 3 times in a row, the tracker has swapped two people and both are identified again.
- The memory lasts for one run of the program; nothing is written to disk. `--no-face-id` turns it off.

## Focus on the person who gestures

With several faces and nobody gesturing, the followed face is chosen as before (the largest, then kept).
When somebody gestures, the focus moves to them and **stays** with them, also after their hand goes down,
until somebody else gestures (`src/focus.hpp`, the loop in `src/main.cpp`):

- Every 3rd frame (`--scan-every`) the palm detector also looks around **one** face that is not followed
  (round robin over the others). A hand found there is watched for up to 15 frames (`--watch`), shown as a
  grey skeleton labelled `id N?` in the live view.
- If that hand shows a stable gesture (the same 4-of-7 rule), that face becomes the target:
  `[   15.20 s] focus: face 1 -> face 4`, and `switched` in the CSV's event column.
- If both people keep gesturing, the focus does not jump back and forth: the person who just lost it must
  first be seen without a gesture before a new gesture of theirs can take it back.
- Cost: one extra palm inference every 3rd frame and one hand inference per watched frame, only while more
  than one face is in view. `--no-focus` turns it off.

## Live view in a browser

While the program runs, open **http://192.168.123.164:8090/** in a browser on the laptop: the camera picture
with the followed face in green (and its 5 points), other faces in grey, the followed person's hands as orange
skeletons labelled with side and gesture, everyone's shoulders and arms (2+ faces), a large line with the followed person's gestures and the turn angle, and a status
line (frame, results per second, latency, faces, hands, target ID, `TALKING`). Also `/stream` (the MJPEG stream
itself) and `/snapshot.jpg`. POSIX sockets + OpenCV's JPEG encoder,
nothing extra. Frames are handed over (at most
`--view-fps`, default 15) only while a browser is open, and drawn and encoded on the view's own thread, so with
no browser open it costs nothing. `--view-port 0` turns it off; if the port is taken the tracker runs without it.
Checked on the laptop with real sockets (`tests/desktop/check_live_view.sh`: page, stream rate, snapshot,
viewer count, clean shutdown with a browser connected).

## Analytics from the robot

`scripts/run_live.sh` gives every run its own folder on the robot, `~/aayush_person_track/runs/<NNN>_<TAG>/`:

| file | contents |
|---|---|
| `frames.csv` | every frame: time, followed face ID and box, faces and hands in view, each hand's gesture, time of each stage, latency, skeletons, turn angle, talking |
| `summary.md`, `summary.md.json` | the run's totals: results per second, latency percentiles, followed-face ID changes, frames with hands, gestures recognised, skeletons, hands given to their real owner, conversations, mean turn angle, memory |
| `tegrastats.log` | whole robot once a second: CPU per core, GPU, RAM, power, memory bus |
| `run.txt` | settings: command, engine, camera mode, your `NOTE`, app build, start times |
| `console.log` | what the app printed, including every gesture event |
| `video.mp4` | annotated video (only with `VIDEO=<seconds>`) |

On the laptop, `scripts/get_runs.sh` copies all of them into `results/runs/` (not in git: the repository is
public and the videos show people) and runs `scripts/analyze_runs.py`, which writes `comparison.md` /
`comparison.csv` (one row per run) and `comparison.png` (runs side by side), plus `analysis.png` in each run
folder (results per second, latency, target presence and ID changes, CPU/GPU load and power over time). The
comparison table also shows, per run, the share of frames with a hand and how often each gesture was recognised.

## What was checked on the laptop

**Models** (`scripts/export_face_hand.py`, `models/face_hand_report.json`): each exported graph gives the
original model's numbers (YuNet decoded: max difference 6e-5 px; palm and hand: identical), YuNet's decoding
matches OpenCV's own `FaceDetectorYN` on frames of your clips (16 of 16 faces, box IoU 0.9999996), the palm
anchors match OpenCV Zoo's table, and every graph passes the TensorRT 8.5 op check (`scripts/trt85_check.py`).

**C++ vs an independent Python reference** (`tests/desktop/check_facehand.py`, `scripts/facehand_ref.py`): face
input tensors bit-exact with OpenCV (640x384, 320x192; 416x256 within one 8-bit level), palm-region tensors
within one level, rotated hand crops within 0.005 levels, for BGR and NV12 frames; face decoding (5e-7 px) and
palm decoding + hand crop (1e-4) on real model outputs; hand landmarks to the frame, next crop, finger states
and gestures on 40 real hand-model outputs: identical. Gesture rules on synthetic 3-D hands: all 15 gestures
recognised, each turned 3 ways and at 2 sizes (90 of 90). On your webcam clip the pipeline finds the face in 142
of 150 frames and, correctly, no hands.

**Whose hand, talking, turn** (`tests/desktop/test_focus.cpp`): a hand held next to another person's face goes
to the person whose wrist is on it (the nearest face would say the other person), the fallbacks (arm missed,
wrists elsewhere, nobody), conversations (pauses, brief loss of the face, a new person, `--hold 0`), the turn angle
at the picture's centre and corners, the printing rule, and the skeleton's crop and decoding.
`laptop/check_against_cpp.py`: the laptop version gives the same decisions as the C++ on ~4,800 random cases of
these rules per run. BlazePose (`pose_256.onnx`) gives the original model's numbers exactly and passes the
TensorRT 8.5 op check; on the laptop clips its nose lands within 0.1-0.16 face heights of the face's own nose point.

**Not checked yet:** gesture accuracy on real hands, the left/right swap, whose hand with two real people
(the clips have one person and no raised hands), and everything new on the robot.

**Also:** `tests/desktop/syntax_check.sh` (all sources against the real headers, no warnings),
`tests/desktop/check_live_view.sh` (live view over real sockets).

## Running

On the robot (details and the order: [docs/RUNBOOK.md](docs/RUNBOOK.md)):

```bash
sudo pkill -f videohub_pc4; build/face_gesture --print-every 30          # live view: http://192.168.123.164:8090/
sudo pkill -f videohub_pc4; TAG=walk NOTE="2 m, gestures" scripts/run_live.sh   # logged run -> runs/<NNN>_walk/
build/face_gesture --face-engine models/yunet_320x192.fp16.engine         # smallest face model
build/face_gesture --no-hands                                             # faces only
build/face_gesture --no-pose                                              # whose hand = nearest face
build/face_gesture --hold 3                                               # conversations end 3 s after a gesture
build/face_gesture --help
```
(`pkill` and the program on one line, no pause: Unitree's `master_service` restarts `videohub_pc4` within
~2-3 s, and the program opens the camera before loading its engines.)

Per-frame output: `frame,timestamp,target_id,x1,y1,x2,y2,conf,n_faces,n_hands,left_hand,right_hand,wait_ms,
upload_ms,pre_ms,infer_ms,hand_ms,post_ms,track_ms,total_ms,pose_ms,n_poses,turn_deg,tilt_deg,talking,event`; boxes
in camera pixels (1280x720); `left_hand` / `right_hand` hold that hand's gesture (`-` = hand seen, no gesture);
`target_id` -1 = nobody; `n_poses` usable skeletons; `turn_deg` + = left; `talking` 1 during a conversation.

On the laptop, the same pipeline on a video file (ONNX Runtime), e.g. for tuning the gesture rules:
```bash
~/Downloads/benchmark_face/.venv/bin/python scripts/facehand_ref.py ~/Downloads/benchmark_face/gestures.mov --out /tmp/g.mp4
```

## What runs

**On the robot** (all preinstalled with JetPack 5.1.1, nothing added): TensorRT 8.5.2 (`libnvinfer`; `trtexec`
to build engines), CUDA 11.4 (`libcudart`; `nvcc` for the two input kernels), OpenCV 4.2 (`core`, `imgproc`,
`videoio`, `imgcodecs`: camera, MP4 writer, drawing, JPEG for the live view), GStreamer 1.16 (only for `.h264`
files and `--format nv12`), g++ 9.4, the C++17 standard library and pthreads; `tegrastats` and Python 3.8's
standard library for the measurement scripts.

**On the laptop** (the existing venv, nothing installed): onnx, onnxruntime, numpy, opencv-python, matplotlib
(charts); the three models are downloaded from OpenCV Zoo.

## Layout

```
src/                 C++ app (build/face_gesture)
  main.cpp           loop, options, CSV, gesture events, summary (.md + .json)
  camera.*           V4L2 / GStreamer / file reader thread into pinned memory
  preprocess.cu/.hpp, preprocess_math.hpp   GPU letterbox (region) and rotated crop (+ the shared per-pixel code)
  trt_engine.*       TensorRT 8.5 engine (bindings, enqueueV2, CUDA graph; NCHW or NHWC input)
  face_detector.hpp  YuNet output -> faces (NMS, back to frame pixels)
  hands.hpp          palm output -> palms, hand crops, landmarks -> frame, next crop, search region
  gestures.*         finger states, 15 gesture rules, smoothing
  ocsort.*           OC-SORT (port of Ultralytics 8.4; validated in extras/person_yolo)
  target.hpp         followed-face choice: largest at start, keep ID, IoU re-lock, focus_on()
  face_memory.hpp    remembered people: aligned face crop, when to embed, matching, person IDs
  pose.hpp           a person's skeleton (BlazePose): crop from the face, decoding, is it this face's body
  focus.hpp          whose hand it is (skeletons), who is talking (gesturing), which other face to look at next
  turn.hpp           the angle to turn to face the followed person, and when to print it
  video_sink.*       annotated MP4 writer thread + drawing (faces, points, hand skeletons, labels)
  live_view.*        live view in a browser (MJPEG over HTTP, port 8090)
Makefile             make -j4 -> build/face_gesture (or scripts/build.sh without make)
laptop/              the same behaviour with the laptop's camera (Python + ONNX Runtime), to try it before the
                     robot; delete the folder afterwards, nothing depends on it
scripts/             export_face_hand.py, trt85_check.py, facehand_ref.py (laptop); deploy.sh, get_runs.sh,
                     fetch_results.sh, g1_env.sh, phase1_verify.sh (laptop -> robot); build.sh, build_engines.sh,
                     record_clip.sh, run_live.sh, make_results.py (robot); analyze_runs.py (both)
tests/desktop/       laptop checks: C++ vs Python reference, live view, compile check
models/              ONNX files (generated, not in git), face_hand_report.json
extras/person_yolo/  the YOLO26n person tracker, self-contained (own src/, scripts/, tests/, models/)
docs/RUNBOOK.md      robot-day steps
```

## Reproducing the laptop checks

```bash
PY=~/Downloads/benchmark_face/.venv/bin/python
CLIPS="$HOME/Downloads/benchmark_face/bench_results/webcam_clip.mp4 $HOME/Downloads/benchmark_face/tilt_results/tilt.mp4"
$PY scripts/export_face_hand.py                   # models/*.onnx + face_hand_report.json
mkdir -p build/desktop
clang++ -std=c++17 -O2 tests/desktop/test_facehand.cpp src/gestures.cpp -o build/desktop/test_facehand
$PY tests/desktop/check_facehand.py --clips $CLIPS
clang++ -std=c++17 tests/desktop/test_focus.cpp -o build/desktop/test_focus && build/desktop/test_focus
$PY laptop/check_against_cpp.py                   # laptop version's rules == the robot's C++, frame by frame
$PY laptop/face_gesture_laptop.py                 # try it with the laptop's camera (q quits; --mirror)
```

## Notes

- Licences: YuNet MIT; MediaPipe palm / hand / pose models and SFace Apache-2.0; the OC-SORT port comes from Ultralytics
  (AGPL-3.0), so keep that in mind when choosing a licence for this repository.
- Everything in `src/` was written for this repository; the lab's FaceHandTrack was not used.

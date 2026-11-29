"""Laptop version of the robot app (build/face_gesture), to try the behaviour with the laptop's camera before
going to the robot: faces with remembered IDs, whose hand it is (a skeleton per person with 2+ faces), gestures,
the person who gestures keeps the focus while they are "talking", and the turn angle towards the followed face.
Same models (ONNX Runtime on the CPU instead of TensorRT) and the same rules, written to follow src/main.cpp,
src/target.hpp, src/focus.hpp, src/pose.hpp, src/turn.hpp and src/face_memory.hpp step by step. It is slower
than the robot. This whole folder can be deleted once the behaviour is accepted; nothing else depends on it.

    PY=~/Downloads/benchmark_face/.venv/bin/python
    $PY laptop/face_gesture_laptop.py                    # camera 0, window; q or Esc quits
    $PY laptop/face_gesture_laptop.py --mirror           # selfie view
    $PY laptop/face_gesture_laptop.py --source clip.mp4 --out annotated.mp4 --no-window

Needs models/*.onnx (scripts/export_face_hand.py) and the packages already in that venv (onnxruntime, opencv,
numpy, ultralytics for its OC-SORT, the tracker the robot's C++ tracker is a port of).
"""
import argparse
import math
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import facehand_ref as ref  # noqa: E402  (decoders, crops' geometry, gesture rules: checked against the C++)

HAND_IN, PALM_IN, FACE_IN, FACE_DIM, POSE_IN = 224, 192, 112, 128, 256
f32 = np.float32


# ----------------------------------------------------------------- crops (preprocess_math.hpp: rotcrop_pixel)

def rotcrop_bgr(frame, r, out):
    """Rotated square r = (cx, cy, size, angle) -> out x out BGR floats 0..255: bilinear, n x n samples per
    output pixel when shrinking, black outside (the robot's sampling, done with OpenCV for speed)."""
    step = r[2] / out
    n = int(min(4, max(1, math.ceil(step - 0.01))))
    k = r[2] / (out * n)
    c, s = math.cos(r[3]), math.sin(r[3])
    o = 0.5 * k - 0.5 * r[2]  # offset of sample 0's centre from the square's centre
    m = np.array([[k * c, -k * s, r[0] + o * c - o * s - 0.5], [k * s, k * c, r[1] + o * s + o * c - 0.5]])
    img = cv2.warpAffine(frame, m, (out * n, out * n), flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP,
                         borderMode=cv2.BORDER_CONSTANT, borderValue=0).astype(np.float32)
    return img.reshape(out, n, out, n, 3).mean(axis=(1, 3)) if n > 1 else img


def hand_input(frame, r, size=HAND_IN):  # MediaPipe (hands, body): RGB, 0..1, interleaved
    return (rotcrop_bgr(frame, r, size)[..., ::-1] / 255.0).astype(np.float32)[None]


def face_input(frame, r):  # SFace: RGB, 0..255, planar
    return np.ascontiguousarray(rotcrop_bgr(frame, r, FACE_IN)[..., ::-1].transpose(2, 0, 1))[None]


# ----------------------------------------------------------------- face_memory.hpp

FACE_REF = np.array([38.2946, 51.6963, 73.5318, 51.5014, 56.0252, 71.7366, 41.5493, 92.3655, 70.7299, 92.2041],
                    np.float32).reshape(5, 2)


def face_align_roi(pts):
    p = np.asarray(pts, np.float32).reshape(5, 2).astype(np.float64)
    q = FACE_REF.astype(np.float64)
    sm, rm = p.mean(0), q.mean(0)
    x, y, u, v = p[:, 0] - sm[0], p[:, 1] - sm[1], q[:, 0] - rm[0], q[:, 1] - rm[1]
    n = float((x * x + y * y).sum())
    a, b = float((x * u + y * v).sum()), float((x * v - y * u).sum())
    if n <= 0 or (a == 0 and b == 0):
        return (float(sm[0]), float(sm[1]), 1.0, 0.0)
    a, b = a / n, b / n
    s2 = a * a + b * b
    du, dv = FACE_IN / 2.0 - rm[0], FACE_IN / 2.0 - rm[1]
    return (float(np.float32(sm[0] + (a * du + b * dv) / s2)), float(np.float32(sm[1] + (-b * du + a * dv) / s2)),
            float(np.float32(FACE_IN / math.sqrt(s2))), float(np.float32(-math.atan2(b, a))))


def face_pose(pts):
    p = np.asarray(pts, np.float32)
    ex, ey = p[2] - p[0], p[3] - p[1]
    d2 = ex * ex + ey * ey
    if d2 <= 0:
        return 1e9, 1e9
    mx, my = (p[0] + p[2]) / 2, (p[1] + p[3]) / 2
    return (((p[4] - mx) * ex + (p[5] - my) * ey) / d2,
            math.hypot((p[6] + p[8]) / 2 - mx, (p[7] + p[9]) / 2 - my) / math.sqrt(d2))


class FaceMemory:
    def __init__(self, capacity=4, match=0.363, enroll_after=8, drop_after=3, retry_every=3, refresh_every=30,
                 update=0.1, min_face=40.0, min_score=0.75, forget_track=60, max_side=0.35, min_height=0.75,
                 max_height=1.35):
        self.max_side, self.min_height, self.max_height = max_side, min_height, max_height
        self.capacity, self.match, self.enroll_after, self.drop_after = capacity, np.float32(match), enroll_after, drop_after
        self.retry_every, self.refresh_every, self.update = retry_every, refresh_every, np.float32(update)
        self.min_face, self.min_score, self.forget_track = min_face, min_score, forget_track
        self.people, self.tracks = [], {}  # people: dicts id, face, last_seen; tracks: id -> dict
        self.frame, self.next_id, self.recognised, self.forgotten = 0, 1, 0, 0

    @staticmethod
    def _new_track(last_try=0, last_seen=0):
        return dict(person=0, misses=0, bad=0, sum=np.zeros(FACE_DIM, np.float32), last_try=last_try, last_seen=last_seen)

    @staticmethod
    def _normalize(v):
        n = float(np.dot(v.astype(np.float64), v.astype(np.float64)))
        if not n > 0:
            return None
        return v.astype(np.float32) * np.float32(1.0 / math.sqrt(n))

    @staticmethod
    def _dot(a, b):
        return np.float32(np.dot(a.astype(np.float64), b.astype(np.float64)))

    def _blend(self, p, e):
        p["face"] = self._normalize((np.float32(1) - self.update) * p["face"] + self.update * e)

    def _find(self, pid):
        return next((p for p in self.people if pid and p["id"] == pid), None)

    def _in_view(self, pid, except_track):
        return any(k != except_track and t["person"] == pid and t["last_seen"] == self.frame for k, t in self.tracks.items())

    def begin_frame(self, tracks, faces, fw, fh, frame):
        self.frame = frame
        for k in [k for k, t in self.tracks.items() if frame - t["last_seen"] > self.forget_track]:
            del self.tracks[k]
        pick, pick_rank = -1, 0
        for i, t in enumerate(tracks):
            s = self.tracks.setdefault(t.id, self._new_track(last_try=frame - 1000000))
            s["last_seen"] = frame
            p = self._find(s["person"])
            if p:
                p["last_seen"] = frame
            if t.x2 - t.x1 < self.min_face or t.score < self.min_score:
                continue
            if t.x1 < 2 or t.y1 < 2 or t.x2 > fw - 2 or t.y2 > fh - 2:
                continue
            if not 0 <= t.det < len(faces):
                continue
            side, height = face_pose(faces[t.det][5:15])
            if abs(side) > self.max_side or height < self.min_height or height > self.max_height:
                continue
            settled = s["person"] != 0 and s["bad"] == 0
            due = frame - s["last_try"] - (self.refresh_every if settled else self.retry_every)
            if due < 0:
                continue
            rank = due + (0 if settled else 1000000000)
            if pick < 0 or rank > pick_rank:
                pick, pick_rank = i, rank
        return pick

    def add(self, track_id, emb):
        s = self.tracks.get(track_id)
        if s is None:
            return
        s["last_try"] = self.frame
        e = self._normalize(np.asarray(emb, np.float32))
        if e is None:
            return
        own = self._find(s["person"])
        if own:
            if self._dot(own["face"], e) >= self.match:
                s["bad"] = 0
                self._blend(own, e)
                return
            other, other_sim = None, self.match
            for p in self.people:
                sim = self._dot(p["face"], e)
                if p["id"] != own["id"] and sim >= other_sim:
                    other, other_sim = p, sim
            if other is None:
                return
            s["bad"] += 1
            if s["bad"] < self.drop_after:
                return
            for k, o in self.tracks.items():
                if k != track_id and o["person"] == other["id"] and o["last_seen"] == self.frame:
                    o["bad"] = o["bad"] or 1
                    o["last_try"] = self.frame - 1000000
            self.tracks[track_id] = self._new_track(self.frame - 1000000, self.frame)
            return
        best, best_sim = None, np.float32(-2)
        for p in self.people:
            if self._in_view(p["id"], track_id):
                continue
            sim = self._dot(p["face"], e)
            if sim > best_sim:
                best, best_sim = p, sim
        if best is not None and best_sim >= self.match:
            for o in self.tracks.values():
                if o["person"] == best["id"]:
                    o["person"] = 0
            s["person"], s["misses"], s["bad"] = best["id"], 0, 0
            best["last_seen"] = self.frame
            self._blend(best, e)
            self.recognised += 1
            return
        s["sum"] = s["sum"] + e
        s["misses"] += 1
        if s["misses"] < self.enroll_after:
            return
        face = self._normalize(s["sum"])
        s["misses"], s["sum"] = 0, np.zeros(FACE_DIM, np.float32)
        if face is None:
            return
        if len(self.people) >= self.capacity:
            free = [p for p in self.people if not self._in_view(p["id"], track_id)]
            if not free:
                return
            old = min(free, key=lambda p: p["last_seen"])  # the first of equals, like the C++
            for o in self.tracks.values():
                if o["person"] == old["id"]:
                    o["person"] = 0
            self.people.remove(old)
            self.forgotten += 1
        self.people.append(dict(id=self.next_id, face=face, last_seen=self.frame))
        s["person"] = self.next_id
        self.next_id += 1

    def person(self, track_id):
        t = self.tracks.get(track_id)
        return t["person"] if t else 0


# ----------------------------------------------------------------- focus.hpp, target.hpp

def owner_face(tracks, x, y, allowed=None):
    best, best_d = -1, 0.0
    for i, t in enumerate(tracks):
        w = t.x2 - t.x1
        if w <= 0 or (allowed is not None and not allowed[i]):
            continue
        d = math.hypot(x - (t.x1 + t.x2) / 2, y - (t.y1 + t.y2) / 2) / w
        if best < 0 or d < best_d:
            best, best_d = i, d
    return best


# ----------------------------------------------------------------- pose.hpp

NOSE, L_SHOULDER, R_SHOULDER, L_WRIST, R_WRIST = 0, 11, 12, 15, 16
POSE_BONES = [(11, 12), (11, 13), (13, 15), (12, 14), (14, 16), (11, 23), (12, 24), (23, 24)]


def pose_roi_from_face(x1, y1, x2, y2, hip_below=3.2, crop=10.5):
    fh = f32(y2) - f32(y1)
    return (float((f32(x1) + f32(x2)) / f32(2)), float((f32(y1) + f32(y2)) / f32(2) + f32(hip_below) * fh),
            float(f32(crop) * fh), 0.0)


def decode_pose(out, r, min_score=0.5):
    lm = np.asarray(out[:195], np.float32).reshape(39, 5)[:33]
    xy = np.array([ref.crop_to_frame(r, POSE_IN, float(u), float(v)) for u, v in lm[:, :2]], np.float32)
    score = float(out[195])
    return dict(ok=score >= min_score, score=score, xy=xy, vis=(1 / (1 + np.exp(-lm[:, 3]))).astype(np.float32),
                pres=(1 / (1 + np.exp(-lm[:, 4]))).astype(np.float32))


def pose_fits_face(p, nx, ny, face_h, nose_on_face=0.6):
    return bool(p["ok"]) and face_h > 0 and math.hypot(p["xy"][NOSE, 0] - nx, p["xy"][NOSE, 1] - ny) <= nose_on_face * face_h


# ----------------------------------------------------------------- focus.hpp: whose hand, who is talking

def hand_owner(tracks, poses, wx, wy, cx, cy, claim=1.0, far=2.0, min_vis=0.5, min_pres=0.3):
    """-> (index into tracks or -1, how: 0 nearest face, 1 skeleton, 2 nobody's). poses: None or one per track."""
    if poses is None or len(poses) != len(tracks):
        return owner_face(tracks, cx, cy), 0
    best, best_d = -1, f32(0)
    allowed, any_allowed = [True] * len(tracks), False
    for i, (t, p) in enumerate(zip(tracks, poses)):
        fh = f32(t.y2) - f32(t.y1)
        if p is None or not p["ok"] or not fh > 0:
            any_allowed = True
            continue
        near, all_far = f32(np.inf), True
        for k in (L_WRIST, R_WRIST):
            d = np.hypot(f32(p["xy"][k, 0]) - f32(wx), f32(p["xy"][k, 1]) - f32(wy)) / fh
            if p["pres"][k] >= f32(min_pres):
                near = min(near, d)
            if not (p["vis"][k] >= f32(min_vis) and d > f32(far)):
                all_far = False
        if near <= f32(claim) and (best < 0 or near < best_d):
            best, best_d = i, near
        allowed[i] = not all_far
        any_allowed |= not all_far
    if best >= 0:
        return best, 1
    if not any_allowed:
        return -1, 2
    return owner_face(tracks, cx, cy, allowed), 0


class Conversation:
    """Changes: 0 none, 1 started, 2 ended."""

    def __init__(self, hold):
        self.hold, self.last, self.on, self.started = hold, -1e18, False, 0

    def _set(self, now):
        c = 0 if now == self.on else (1 if now else 2)
        self.started += c == 1
        self.on = now
        return c

    def update(self, has, event, gesturing, t):
        if event == "acquired" or (not has and event != "lost"):
            self.last = -1e18
        if not has and event == "lost":
            return 0
        if has and gesturing:
            self.last = t
        return self._set(bool(has and t - self.last < self.hold))

    def switched(self, t):
        self.last = t
        return self._set(self.hold > 0)


# ----------------------------------------------------------------- turn.hpp

DEG = f32(57.29577951308232)


def focal_px(width, hfov):
    return f32(0.5) * f32(width) / np.tan(f32(0.5) * f32(hfov) / DEG)


def turn_angles(x, y, w, h, focal, mirrored):
    turn = np.arctan((f32(0.5) * f32(w) - f32(x)) / focal) * DEG
    tilt = np.arctan((f32(0.5) * f32(h) - f32(y)) / focal) * DEG
    return (-turn if mirrored else turn), tilt


def lround(x):
    return int(math.floor(abs(float(x)) + 0.5)) * (1 if x >= 0 else -1)


def turn_text(deg):
    return "centred" if deg == 0 else "turn %s %d deg" % ("left" if deg > 0 else "right", abs(deg))


class TurnReporter:
    def __init__(self, centred=4.0, step=3.0, gap=0.5, smooth=0.3):
        self.centred, self.step, self.gap, self.smooth = f32(centred), f32(step), gap, f32(smooth)
        self.id, self.s, self.shown, self.t_shown = -1, f32(0), 0, -1e18

    def update(self, target_id, turn, t):
        fresh = target_id != self.id
        self.s = f32(turn) if fresh else f32(self.s + self.smooth * (f32(turn) - self.s))
        self.id = target_id
        lim = self.centred + f32(1) if self.shown == 0 else self.centred
        deg = 0 if abs(self.s) < lim else lround(self.s)
        if self.step <= 0:
            self.shown = deg
            return False
        if fresh or (abs(deg - self.shown) >= self.step and t - self.t_shown >= self.gap):
            self.shown, self.t_shown = deg, t
            return True
        return False

    def lost(self):
        self.id = -1

    def current(self):
        return 0 if abs(self.s) < self.centred else lround(self.s)


def next_to_scan(tracks, target_id, last_id):
    above = lowest = -1
    for i, t in enumerate(tracks):
        if t.id == target_id:
            continue
        if lowest < 0 or t.id < tracks[lowest].id:
            lowest = i
        if t.id > last_id and (above < 0 or t.id < tracks[above].id):
            above = i
    return above if above >= 0 else lowest


class TargetSelector:
    def __init__(self, relock_min_iou=0.3, reacquire_after=30):
        self.relock_min_iou, self.reacquire_after = relock_min_iou, reacquire_after
        self.id, self.last, self.missing, self.event = -1, None, 0, "-"
        self.relocks = self.reacquires = self.switches = 0
        self.had = False

    def _keep(self, t, event):
        self.last, self.missing, self.event = (t.x1, t.y1, t.x2, t.y2), 0, event
        return t

    def update(self, tracks):
        self.event = "-"
        if self.id >= 0:
            for t in tracks:
                if t.id == self.id:
                    return self._keep(t, "kept")
            self.missing += 1
            best, best_iou = None, 0.0
            for t in tracks:
                v = ref.iou(self.last, (t.x1, t.y1, t.x2, t.y2))
                if v > best_iou:
                    best, best_iou = t, v
            if best is not None and best_iou >= self.relock_min_iou:
                self.id = best.id
                self.relocks += 1
                return self._keep(best, "relocked")
            if self.missing <= self.reacquire_after:
                self.event = "lost"
                return None
            self.id = -1
        if not tracks:
            return None
        f32 = np.float32  # the robot computes in 32-bit floats: the same ties
        area = lambda t: max(f32(0), f32(t.x2) - f32(t.x1)) * max(f32(0), f32(t.y2) - f32(t.y1))  # noqa: E731
        big = tracks[0]
        for t in tracks:
            if area(t) > area(big):
                big = t
        if self.had:
            self.reacquires += 1
        self.id, self.had = big.id, True
        return self._keep(big, "acquired")

    def focus_on(self, t):
        self.id, self.had = t.id, True
        self.switches += 1
        self._keep(t, "switched")


# ----------------------------------------------------------------- tracker (Ultralytics OC-SORT, ocsort.yaml defaults)

class _Dets:
    def __init__(self, xyxy, conf):
        self.xyxy, self.conf = xyxy.reshape(-1, 4), conf.reshape(-1)
        self.cls = np.zeros(len(self.conf), np.float32)

    @property
    def xywh(self):
        b = self.xyxy
        return np.stack([(b[:, 0] + b[:, 2]) / 2, (b[:, 1] + b[:, 3]) / 2, b[:, 2] - b[:, 0], b[:, 3] - b[:, 1]], 1)

    def __len__(self):
        return len(self.conf)

    def __getitem__(self, i):
        return _Dets(self.xyxy[i], self.conf[i])


def make_tracker():
    from ultralytics.trackers.oc_sort import OCSORT
    cfg = SimpleNamespace(tracker_type="ocsort", track_high_thresh=0.25, track_low_thresh=0.1, new_track_thresh=0.25,
                          track_buffer=30, match_thresh=0.8, fuse_score=True, delta_t=3, inertia=0.2, use_byte=False)
    return OCSORT(cfg)


# ----------------------------------------------------------------- the loop (main.cpp)

MAX_POSES, FOREIGN_FRAMES = 4, 3


class App:
    def __init__(self, a):
        import onnxruntime as ort
        so = ort.SessionOptions()
        so.log_severity_level = 3
        ses = lambda n: ort.InferenceSession(str(ROOT / "models" / n), so, providers=["CPUExecutionProvider"])  # noqa: E731
        self.face, self.palm, self.hand = ses(a.face), ses("palm_192.onnx"), ses("handpose_224.onnx")
        self.sface = ses("sface_112.onnx") if a.face_id else None
        self.pose = None
        if a.pose:
            if (ROOT / "models/pose_256.onnx").exists():
                self.pose = ses("pose_256.onnx")
            else:
                print("models/pose_256.onnx not found (scripts/export_face_hand.py): a hand belongs to the nearest face")
        shp = self.face.get_inputs()[0].shape
        self.fin = (shp[3], shp[2])
        self.a = a
        self.tracker, self.target = make_tracker(), TargetSelector()
        self.mem = FaceMemory(capacity=a.people, match=a.face_match)
        self.conv = Conversation(a.hold)
        self.turn_rep = TurnReporter(step=a.turn_step)
        self.focal = None
        self.hands, self.cand, self.scan_last, self.poses = [], None, -1, None
        self.frames, self.next_hand_id, self.embeddings, self.scans = 0, 1, 0, 0
        self.conv_track, self.hands_to_owner, self.pose_frames = -1, 0, 0
        self.gesture_counts = {}

    def pid(self, track_id):
        return self.mem.person(track_id) if self.sface else track_id

    def id_text(self, track_id):
        p = self.pid(track_id)
        return str(p) if p > 0 else "?"

    def run_hand(self, f, roi):
        return ref.decode_hand(self.hand.run(None, {"input_1": hand_input(f, roi)})[0][0], roi)

    def run_palm(self, f, t, W, H):
        a = self.a
        x0, y0, rw, rh = ref.search_region((t.x1, t.y1, t.x2, t.y2), W, H, a.region[0], a.region[1], a.region[2])
        lb = ref.make_letterbox(x0, y0, rw, rh, PALM_IN, PALM_IN)
        return ref.decode_palms(self.palm.run(None, {"input_1": ref.letterbox(f, lb, True, True, 1 / 255)})[0][0], lb)

    @staticmethod
    def new_hand(roi, lm):
        return dict(id=0, roi=roi, lm=lm, side=lm["handedness"], age=0, sm=ref.Smoother(), rep="", foreign=0)

    def step(self, f, ts):
        a = self.a
        H, W = f.shape[:2]
        if self.focal is None:
            self.focal = focal_px(W, a.hfov)
        events = []
        lb = ref.make_letterbox(0, 0, W, H, *self.fin)
        faces = ref.decode_faces(self.face.run(None, {"input": ref.letterbox(f, lb, False, False, 1.0)})[0][0], lb, W, H)
        fa = np.array([r[:5] for r in faces], np.float32).reshape(-1, 5)
        rows = self.tracker.update(_Dets(fa[:, :4], fa[:, 4]))
        tracks = [SimpleNamespace(id=int(r[4]), x1=float(r[0]), y1=float(r[1]), x2=float(r[2]), y2=float(r[3]),
                                  score=float(r[5]), det=int(r[7])) for r in np.asarray(rows).reshape(-1, 8)]
        if self.sface:  # who is it? at most one face is embedded per frame
            k = self.mem.begin_frame(tracks, faces, W, H, self.frames)
            if k >= 0 and 0 <= tracks[k].det < len(faces):
                roi = face_align_roi(faces[tracks[k].det][5:15])
                self.mem.add(tracks[k].id, self.sface.run(None, {"data": face_input(f, roi)})[0][0])
                self.embeddings += 1
        tgt = self.target.update(tracks)
        has = tgt is not None
        tgt_idx = next((i for i, t in enumerate(tracks) if has and t.id == tgt.id), -1)

        # ---- skeletons, to tell whose hand a hand is. Only with 2+ faces: alone, every hand is theirs.
        self.poses = None
        if self.pose is not None and has and len(tracks) >= 2:
            order = sorted(range(len(tracks)), key=lambda i: -(f32(tracks[i].y2) - f32(tracks[i].y1)))[:MAX_POSES]
            poses = [None] * len(tracks)
            for i in order:
                t = tracks[i]
                r = pose_roi_from_face(t.x1, t.y1, t.x2, t.y2)
                p = decode_pose(self.pose.run(None, {"input_1": hand_input(f, r, POSE_IN)})[0][0], r)
                det = 0 <= t.det < len(faces)
                nx, ny = (faces[t.det][9], faces[t.det][10]) if det else ((t.x1 + t.x2) / 2, (t.y1 + t.y2) / 2)
                if not pose_fits_face(p, nx, ny, t.y2 - t.y1):
                    p["ok"] = False  # not this face's body
                poses[i] = p
            self.poses = poses
            self.pose_frames += 1
        own = lambda wx, wy, cx, cy: hand_owner(tracks, self.poses, wx, wy, cx, cy)[0]  # noqa: E731

        # ---- hands of the followed person
        cand_batched = self.cand is not None
        if not has:
            self.hands = []
        else:
            fw, fcx, fcy = tgt.x2 - tgt.x1, (tgt.x1 + tgt.x2) / 2, (tgt.y1 + tgt.y2) / 2
            kept = []
            for h in self.hands:
                lm = self.run_hand(f, h["roi"])
                if lm["presence"] < a.hand_keep:
                    continue
                hx, hy = lm["xy"][9, 0], lm["xy"][9, 1]
                if math.hypot(hx - fcx, hy - fcy) > a.region[0] * fw:
                    continue
                h["lm"] = lm
                if self.poses is not None:  # another person's arm ends here (a few frames in a row): not theirs
                    h["foreign"] = 0 if own(lm["xy"][0, 0], lm["xy"][0, 1], hx, hy) == tgt_idx else h["foreign"] + 1
                    if h["foreign"] >= FOREIGN_FRAMES:
                        self.hands_to_owner += 1
                        continue
                else:
                    h["foreign"] = 0
                kept.append(h)
            if len(kept) == 2:
                r0, r1 = kept[0]["roi"], kept[1]["roi"]
                if math.hypot(r0[0] - r1[0], r0[1] - r1[1]) < 0.5 * min(r0[2], r1[2]):
                    kept.pop(1 if kept[0]["lm"]["presence"] >= kept[1]["lm"]["presence"] else 0)
            self.hands = kept
            if len(self.hands) < 2 and (not self.hands or self.frames % a.search_every == 0):
                fresh = []
                for p in self.run_palm(f, tgt, W, H):
                    if len(self.hands) + len(fresh) >= 2:
                        break
                    pcx, pcy = (p[0] + p[2]) / 2, (p[1] + p[3]) / 2
                    if own(p[5], p[6], pcx, pcy) != tgt_idx:  # somebody else's hand
                        if self.poses is not None and owner_face(tracks, pcx, pcy) == tgt_idx:
                            self.hands_to_owner += 1
                        continue
                    if any(math.hypot(pcx - h["roi"][0], pcy - h["roi"][1]) < 0.5 * h["roi"][2] for h in self.hands):
                        continue
                    fresh.append(ref.roi_from_palm(p))
                for roi in fresh:
                    lm = self.run_hand(f, roi)
                    if lm["presence"] < a.hand_new:
                        continue
                    h = self.new_hand(roi, lm)
                    h["id"], self.next_hand_id = self.next_hand_id, self.next_hand_id + 1
                    self.hands.append(h)
            for h in self.hands:
                h["side"] = h["lm"]["handedness"] if h["age"] == 0 else 0.8 * h["side"] + 0.2 * h["lm"]["handedness"]
                h["age"] += 1
                st = h["sm"].update(ref.classify(h["lm"]))
                if st != h["rep"]:
                    h["rep"] = st
                    if st:
                        self.gesture_counts[st] = self.gesture_counts.get(st, 0) + 1
                        events.append("[%8.2f s] target %s, %s hand: %s" % (
                            ts, self.id_text(tgt.id), ref.person_side(h["side"], a.mirror), st))
                h["roi"] = ref.roi_from_landmarks(h["lm"])

        # ---- talking (with gestures): while the followed person gestures, the focus is theirs
        def report(change, tgt_now):
            if change == 1:
                self.conv_track = tgt_now.id
                events.append("[%8.2f s] id %s is talking (gesturing): the focus stays on them, other people's "
                              "gestures are ignored" % (ts, self.id_text(self.conv_track)))
            elif change == 2:
                why = ("no gesture for %.0f s" % a.hold) if tgt_now is not None and tgt_now.id == self.conv_track else "out of view"
                events.append("[%8.2f s] id %s stopped talking (%s): the next person who gestures gets the focus" % (
                    ts, self.id_text(self.conv_track), why))

        report(self.conv.update(has, self.target.event, any(h["rep"] for h in self.hands), ts), tgt)

        # ---- focus: does somebody else gesture? Not looked at while the followed person is talking.
        if not a.focus or not has or len(tracks) < 2 or self.conv.on:
            self.cand = None
        elif self.cand is not None and cand_batched:  # the hand we are watching
            c = self.cand
            h = c["hand"]
            ci = next((i for i, t in enumerate(tracks) if t.id == c["face_id"]), -1)
            drop = ci < 0 or ci == tgt_idx
            if not drop:
                h["lm"] = self.run_hand(f, h["roi"])
                drop = h["lm"]["presence"] < a.hand_keep
                if not drop:  # still that person's hand?
                    xy = h["lm"]["xy"]
                    h["foreign"] = 0 if own(xy[0, 0], xy[0, 1], xy[9, 0], xy[9, 1]) == ci else h["foreign"] + 1
                    drop = h["foreign"] >= (1 if self.poses is None else FOREIGN_FRAMES)
            if not drop:
                h["side"] = h["lm"]["handedness"] if h["age"] == 0 else 0.8 * h["side"] + 0.2 * h["lm"]["handedness"]
                h["age"] += 1
                st = h["sm"].update(ref.classify(h["lm"]))
                h["roi"] = ref.roi_from_landmarks(h["lm"])
                if st:  # they gesture: the focus moves to them
                    nt = tracks[ci]
                    events.append("[%8.2f s] focus: face %s -> face %s" % (ts, self.id_text(tgt.id), self.id_text(nt.id)))
                    events.append("[%8.2f s] target %s, %s hand: %s" % (
                        ts, self.id_text(nt.id), ref.person_side(h["side"], a.mirror), st))
                    self.gesture_counts[st] = self.gesture_counts.get(st, 0) + 1
                    h["rep"], h["foreign"] = st, 0
                    self.target.focus_on(nt)
                    tgt, tgt_idx = nt, ci
                    self.hands = [h]
                    self.cand = None
                    report(self.conv.switched(ts), tgt)
                else:
                    c["frames"] += 1
                    if c["frames"] >= a.watch:
                        drop = True
            if drop:
                self.cand = None
        elif self.cand is None and self.frames % a.scan_every == 0:  # look around one other face
            si = next_to_scan(tracks, tgt.id, self.scan_last)
            sf = tracks[si]
            self.scan_last = sf.id
            self.scans += 1
            for p in self.run_palm(f, sf, W, H):  # best first
                if own(p[5], p[6], (p[0] + p[2]) / 2, (p[1] + p[3]) / 2) != si:
                    continue
                roi = ref.roi_from_palm(p)
                lm = self.run_hand(f, roi)
                if lm["presence"] >= a.hand_new:
                    h = self.new_hand(ref.roi_from_landmarks(lm), lm)
                    self.cand = dict(face_id=sf.id, frames=0, hand=h)
                break

        # ---- which way to turn to face the followed person
        turn = tilt = None
        if has:
            turn, tilt = turn_angles((tgt.x1 + tgt.x2) / 2, (tgt.y1 + tgt.y2) / 2, W, H, self.focal, a.mirror)
            if self.turn_rep.update(tgt.id, turn, ts):
                events.append("[%8.2f s] target %s: %s" % (ts, self.id_text(tgt.id), turn_text(self.turn_rep.shown)))
        else:
            self.turn_rep.lost()
        self.frames += 1
        return faces, tracks, tgt, events


BONES = [(0, 1), (1, 2), (2, 3), (3, 4), (0, 5), (5, 6), (6, 7), (7, 8), (5, 9), (9, 10), (10, 11), (11, 12), (9, 13),
         (13, 14), (14, 15), (15, 16), (13, 17), (0, 17), (17, 18), (18, 19), (19, 20)]


def draw(img, app, faces, tracks, tgt, fps):
    green, grey, orange, yellow = (0, 220, 0), (160, 160, 160), (0, 160, 255), (0, 255, 255)
    if app.poses is not None:  # shoulders and arms: whose hand is whose
        for t, p in zip(tracks, app.poses):
            if p is None or not p["ok"]:
                continue
            col = green if tgt is not None and t.id == tgt.id else grey
            for i, j in POSE_BONES:
                if p["vis"][i] >= 0.5 and p["vis"][j] >= 0.5:
                    cv2.line(img, tuple(int(v) for v in p["xy"][i]), tuple(int(v) for v in p["xy"][j]), col, 2)
    for t in tracks:
        is_t = tgt is not None and t.id == tgt.id
        col = green if is_t else grey
        cv2.rectangle(img, (int(t.x1), int(t.y1)), (int(t.x2), int(t.y2)), col, 4 if is_t else 2)
        cv2.putText(img, ("TARGET id " if is_t else "id ") + app.id_text(t.id), (int(t.x1) + 2, max(int(t.y1) - 6, 14)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, col, 2)
    if tgt is not None and 0 <= tgt.det < len(faces):
        for x, y in np.asarray(faces[tgt.det][5:15]).reshape(5, 2):
            cv2.circle(img, (int(x), int(y)), 2, yellow, cv2.FILLED)
    shown = [(h, orange, ref.person_side(h["side"], app.a.mirror) + (": " + h["rep"] if h["rep"] else "")) for h in app.hands]
    if app.cand is not None:
        shown.append((app.cand["hand"], grey, "id %s: gesture?" % app.id_text(app.cand["face_id"])))
    for h, col, label in shown:
        xy = h["lm"]["xy"]
        for i, j in BONES:
            cv2.line(img, (int(xy[i, 0]), int(xy[i, 1])), (int(xy[j, 0]), int(xy[j, 1])), col, 2)
        for x, y in xy:
            cv2.circle(img, (int(x), int(y)), 2, col, cv2.FILLED)
        cv2.putText(img, label, (int(xy[:, 0].min()), max(int(xy[:, 1].min()) - 8, 14)), cv2.FONT_HERSHEY_SIMPLEX, 0.7, col, 4)
    status = "frame %d  %.1f FPS  faces %d  hands %d  %s  remembered %d%s" % (
        app.frames, fps, len(faces), len(app.hands), "target id " + app.id_text(tgt.id) if tgt is not None else "no target",
        len(app.mem.people), "  TALKING" if app.conv.on else "")
    cv2.putText(img, status, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, yellow, 2)
    if tgt is not None:  # big line: what the followed person shows, and the turn angle from the camera
        g = ", ".join("%s hand: %s" % (ref.person_side(h["side"], app.a.mirror), h["rep"]) for h in app.hands if h["rep"])
        cv2.putText(img, "id %s  %s   |   camera: %s" % (app.id_text(tgt.id), g or "no gesture",
                                                         turn_text(app.turn_rep.current())),
                    (10, 72), cv2.FONT_HERSHEY_SIMPLEX, 1.1, orange, 4)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--source", default="0", help="camera number or a video file (default 0)")
    ap.add_argument("--size", default="1280x720", help="frame size worked on (the robot's camera mode)")
    ap.add_argument("--mirror", action="store_true", help="flip the picture left-right (selfie view)")
    ap.add_argument("--out", help="write the annotated video here")
    ap.add_argument("--no-window", action="store_true")
    ap.add_argument("--max-frames", type=int, default=0)
    ap.add_argument("--face", default="yunet_640x384.onnx")
    ap.add_argument("--no-face-id", dest="face_id", action="store_false")
    ap.add_argument("--people", type=int, default=4)
    ap.add_argument("--face-match", type=float, default=0.363)
    ap.add_argument("--no-pose", dest="pose", action="store_false", help="whose hand: simply the nearest face")
    ap.add_argument("--hold", type=float, default=5.0, help="the person who gestures keeps the focus until this many s "
                    "after their last gesture (0: whoever gestures last)")
    ap.add_argument("--no-focus", dest="focus", action="store_false")
    ap.add_argument("--scan-every", type=int, default=3)
    ap.add_argument("--watch", type=int, default=15)
    ap.add_argument("--search-every", type=int, default=5)
    ap.add_argument("--hand-keep", type=float, default=0.5)
    ap.add_argument("--hand-new", type=float, default=0.7)
    ap.add_argument("--region", default="6,1,3.5")
    ap.add_argument("--hfov", type=float, default=69.4, help="camera's horizontal field of view (default: the robot's)")
    ap.add_argument("--turn-step", type=float, default=3.0, help="print the turn when it changed by this many degrees")
    a = ap.parse_args()
    a.region = [float(v) for v in a.region.split(",")]
    a.hold = max(0.0, a.hold)
    W, H = map(int, a.size.split("x"))
    live = a.source.isdigit()
    cap = cv2.VideoCapture(int(a.source) if live else a.source)
    if live:
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, W)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, H)
    if not cap.isOpened():
        sys.exit("cannot open %s (camera: allow the terminal to use it in System Settings > Privacy > Camera)" % a.source)
    src_fps = cap.get(cv2.CAP_PROP_FPS) or 30
    app = App(a)
    writer = cv2.VideoWriter(a.out, cv2.VideoWriter_fourcc(*"mp4v"), src_fps, (W, H)) if a.out else None
    t0, t_prev, fps, n = time.time(), 0.0, 0.0, 0
    while True:
        ok, f = cap.read()
        if not ok:
            break
        if f.shape[1] != W or f.shape[0] != H:
            f = cv2.resize(f, (W, H), interpolation=cv2.INTER_AREA)
        if a.mirror:
            f = cv2.flip(f, 1)
        n += 1
        ts = time.time() - t0 if live else n / src_fps
        faces, tracks, tgt, events = app.step(f, ts)
        for e in events:
            print(e, flush=True)
        now = time.time()
        if t_prev:
            inst = 1.0 / max(1e-6, now - t_prev)
            fps = 0.9 * fps + 0.1 * inst if fps else inst
        t_prev = now
        if writer or not a.no_window:
            draw(f, app, faces, tracks, tgt, fps)
        if writer:
            writer.write(f)
        if not a.no_window:
            cv2.imshow("face_gesture (laptop)   q = quit", f)
            if cv2.waitKey(1) & 0xFF in (ord("q"), 27):
                break
        if a.max_frames and n >= a.max_frames:
            break
    if writer:
        writer.release()
    m = app.mem
    print("\nframes %d, %.1f FPS on this laptop" % (n, n / max(1e-6, time.time() - t0)))
    print("face memory: %d people stored (%d remembered at the end, %d forgotten), recognised again %d times; faces "
          "embedded %d" % (m.next_id - 1, len(m.people), m.forgotten, m.recognised, app.embeddings))
    print("focus: moved %d times; looks at other faces %d; followed-face ID changes: re-locks %d, re-acquisitions %d" % (
        app.target.switches, app.scans, app.target.relocks, app.target.reacquires))
    print("whose hand: %s; skeletons on %d frames; a hand near the followed face was another person's %d times" % (
        "skeletons" if app.pose is not None else "nearest face", app.pose_frames, app.hands_to_owner))
    print("talking: %d conversations (hold %.1f s)" % (app.conv.started, a.hold))
    print("gestures: " + (", ".join("%s %d" % kv for kv in sorted(app.gesture_counts.items())) or "none"))
    if a.out:
        print("wrote", a.out)


if __name__ == "__main__":
    main()

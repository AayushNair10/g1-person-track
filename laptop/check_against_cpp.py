"""Checks that the laptop version's rules are the robot's: a random scenario (faces appearing, leaving, coming
back, swapping tracker IDs, poor views) is run through the Python classes of face_gesture_laptop.py and through
the robot's C++ (src/target.hpp, focus.hpp, face_memory.hpp via tests/desktop/test_focus.cpp); every decision in
every frame must be the same. Then random cases of the newer rules: whose hand (skeletons), who is talking, the
turn angle and when it is printed (src/focus.hpp, src/turn.hpp).

    ~/Downloads/benchmark_face/.venv/bin/python laptop/check_against_cpp.py
"""
import subprocess
import sys
import tempfile
from pathlib import Path
from types import SimpleNamespace

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "laptop"))
import face_gesture_laptop as L  # noqa: E402

EVENTS = {"-": 0, "acquired": 1, "kept": 2, "relocked": 3, "lost": 4, "switched": 5}


def scenario(seed, frames=3000, persons=7):
    rng = np.random.default_rng(seed)
    base = rng.standard_normal((persons, L.FACE_DIM))
    base /= np.linalg.norm(base, axis=1, keepdims=True)
    active, next_id, out = [], 1, []
    for f in range(frames):
        active = [t for t in active if rng.random() > 0.02]
        away = [p for p in range(persons) if all(t["who"] != p for t in active)]
        if len(active) < 5 and away and rng.random() < 0.08:
            w = float(rng.choice([30, 60, 100, 160]))
            active.append(dict(id=next_id, who=int(rng.choice(away)), cx=float(rng.uniform(100, 1180)),
                               cy=float(rng.uniform(150, 570)), w=w, score=float(rng.choice([0.6, 0.8, 0.9]))))
            next_id += 1
        if len(active) >= 2 and rng.random() < 0.01:  # the tracker swaps two IDs
            i, j = rng.choice(len(active), 2, replace=False)
            active[i]["who"], active[j]["who"] = active[j]["who"], active[i]["who"]
        if active and rng.random() < 0.02:            # the tracker's ID jumps (same person, new ID)
            active[int(rng.integers(len(active)))]["id"] = next_id
            next_id += 1
        rows = []
        for t in active:
            t["cx"] += float(rng.uniform(-4, 4))
            x1, y1, w = np.float32(t["cx"] - t["w"] / 2), np.float32(t["cy"] - t["w"] / 2), np.float32(t["w"])
            turned = rng.random() < 0.2
            rel = np.array([0.3, 0.4, 0.7, 0.4, 0.8 if turned else 0.5, 0.6, 0.35, 0.8, 0.65, 0.8], np.float32)
            pts = (rel * w + np.tile([x1, y1], 5)).astype(np.float32)
            e = base[t["who"]] + 0.03 * rng.standard_normal(L.FACE_DIM)
            if rng.random() < 0.15:                   # a poor view: looks like nobody
                e = rng.standard_normal(L.FACE_DIM)
            rows.append((t["id"], x1, y1, x1 + w, y1 + w, np.float32(t["score"]), pts, e.astype(np.float32)))
        out.append(dict(frame=f, rows=rows, x=np.float32(rng.uniform(0, 1280)), y=np.float32(rng.uniform(0, 720)),
                        last=int(rng.integers(-1, next_id + 1)),
                        focus=int(rng.integers(len(rows))) if rows and rng.random() < 0.03 else -1))
    return out


def run_python(sc):
    mem, sel, lines = L.FaceMemory(), L.TargetSelector(), []
    for fr in sc:
        tr = [SimpleNamespace(id=r[0], x1=float(r[1]), y1=float(r[2]), x2=float(r[3]), y2=float(r[4]), score=float(r[5]),
                              det=i) for i, r in enumerate(fr["rows"])]
        faces = [np.concatenate([np.array(r[1:6], np.float64), r[6].astype(np.float64)]) for r in fr["rows"]]
        k = mem.begin_frame(tr, faces, 1280, 720, fr["frame"])
        if k >= 0:
            mem.add(tr[k].id, fr["rows"][k][7])
        tgt = sel.update(tr)
        if 0 <= fr["focus"] < len(tr):
            sel.focus_on(tr[fr["focus"]])
            tgt = tr[fr["focus"]]
        tid = tgt.id if tgt is not None else -1
        lines.append(" ".join(map(str, [fr["frame"], tid, EVENTS[sel.event], L.owner_face(tr, float(fr["x"]), float(fr["y"])),
                                        L.next_to_scan(tr, tid, fr["last"]), k] + [mem.person(t.id) for t in tr])))
    lines.append("end %d %d %d %d %d %d %d" % (mem.next_id - 1, len(mem.people), mem.recognised, mem.forgotten,
                                                sel.relocks, sel.reacquires, sel.switches))
    return lines


def rule_cases(seed, n=4000):
    """Random cases for test_focus `rules` and the same through the Python functions: (input lines, results)."""
    rng = np.random.default_rng(100 + seed)
    g = lambda v: "%.9g" % float(v)  # noqa: E731
    lines, want = [], []
    ev_names = {v: k for k, v in EVENTS.items()}
    conv, reps, t_c, t_t = {}, {}, {}, {}
    for _ in range(n):
        kind = rng.choice(["O", "O", "C", "T", "A"])
        if kind == "O":
            m = int(rng.integers(1, 5))
            tr, poses, rows = [], [], []
            none = rng.random() < 0.1
            for i in range(m):
                cx, cy, w = np.float32(rng.uniform(100, 1180)), np.float32(rng.uniform(100, 500)), np.float32(rng.choice([40, 80, 120, 200]))
                x1, y1, x2, y2 = cx - w / 2, cy - w / 2, cx + w / 2, cy + w / 2
                ok = -1 if none else int(rng.random() < 0.85)
                xy = np.zeros((33, 2), np.float32)
                vis, pres = np.zeros(33, np.float32), np.zeros(33, np.float32)
                for k in (L.L_WRIST, L.R_WRIST):
                    xy[k] = (cx + rng.uniform(-3, 3) * w, cy + rng.uniform(-1, 5) * w)
                    vis[k], pres[k] = rng.choice([0.1, 0.4, 0.6, 0.95]), rng.choice([0.05, 0.25, 0.5, 0.95])
                tr.append(SimpleNamespace(id=i + 1, x1=float(x1), y1=float(y1), x2=float(x2), y2=float(y2)))
                poses.append(dict(ok=ok > 0, xy=xy, vis=vis, pres=pres))
                rows.append(" ".join([g(x1), g(y1), g(x2), g(y2), str(ok)] + [g(v) for v in (*xy[L.L_WRIST], *xy[L.R_WRIST])] +
                                     [g(vis[L.L_WRIST]), g(vis[L.R_WRIST]), g(pres[L.L_WRIST]), g(pres[L.R_WRIST])]))
            # the hand: often right on somebody's wrist
            if rng.random() < 0.5:
                j = int(rng.integers(m))
                k = L.L_WRIST if rng.random() < 0.5 else L.R_WRIST
                wx, wy = poses[j]["xy"][k] + np.float32(rng.normal(0, 0.4, 2) * (tr[j].y2 - tr[j].y1))
            else:
                wx, wy = rng.uniform(0, 1280), rng.uniform(0, 720)
            wx, wy = np.float32(wx), np.float32(wy)
            hx, hy = np.float32(wx + rng.uniform(-40, 40)), np.float32(wy - rng.uniform(0, 80))
            lines.append("O %d %s %s %s %s" % (m, g(wx), g(wy), g(hx), g(hy)))
            lines += rows
            o, how = L.hand_owner(tr, None if none else poses, float(wx), float(wy), float(hx), float(hy))
            want.append("%d %d" % (o, how))
        elif kind == "C":
            hold = float(rng.choice([0.0, 2.0, 5.0]))
            c = conv.setdefault(hold, L.Conversation(hold))
            t = t_c[hold] = t_c.get(hold, 0.0) + float(rng.choice([0.03, 0.5, 2.0]))
            has, gest, sw = int(rng.random() < 0.85), int(rng.random() < 0.3), int(rng.random() < 0.05)
            ev = int(rng.choice([0, 1, 2, 2, 2, 3, 4])) if has else int(rng.choice([0, 4, 4]))
            lines.append("C %s %d %d %d %r %d" % (g(hold), has, ev, gest, t, sw))  # times: every digit
            ch = c.switched(t) if sw else c.update(bool(has), ev_names[ev], bool(gest), t)
            want.append("%d %d %d" % (ch, int(c.on), c.started))
        elif kind == "T":
            step = float(rng.choice([0.0, 3.0]))
            r = reps.setdefault(step, L.TurnReporter(step=step))
            t = t_t[step] = t_t.get(step, 0.0) + float(rng.choice([0.03, 0.2, 0.6]))
            tid = int(rng.choice([-1, 1, 1, 1, 1, 2]))
            turn = np.float32(rng.choice([rng.uniform(-35, 35), rng.uniform(-6, 6)]))
            lines.append("T %s %d %s %r" % (g(step), tid, g(turn), t))
            pr = 0
            if tid < 0:
                r.lost()
            else:
                pr = int(r.update(tid, turn, t))
            want.append("%d %d %d" % (pr, r.shown, r.current()))
        else:
            x, y = np.float32(rng.uniform(0, 1280)), np.float32(rng.uniform(0, 720))
            mir = int(rng.random() < 0.3)
            lines.append("A %s %s 1280 720 69.4 %d" % (g(x), g(y), mir))
            turn, tilt = L.turn_angles(x, y, 1280, 720, L.focal_px(1280, 69.4), bool(mir))
            want.append((float(turn), float(tilt)))
    return lines, want


def main():
    exe = ROOT / "build/desktop/test_focus"
    exe.parent.mkdir(parents=True, exist_ok=True)
    subprocess.check_call(["clang++", "-std=c++17", "-O1", "-ffp-contract=off", str(ROOT / "tests/desktop/test_focus.cpp"),
                           "-o", str(exe)])
    subprocess.check_call([str(exe)])
    g = lambda v: "%.9g" % float(v)  # noqa: E731  (enough digits to give the C++ the same float)
    bad = 0
    with tempfile.TemporaryDirectory() as tmp:
        for seed in range(4):
            sc = scenario(seed)
            with open(Path(tmp) / "s.txt", "w") as fh:
                for fr in sc:
                    fh.write("F %d %d %s %s %d %d\n" % (fr["frame"], len(fr["rows"]), g(fr["x"]), g(fr["y"]), fr["last"], fr["focus"]))
                    for r in fr["rows"]:
                        fh.write(" ".join([str(r[0])] + [g(v) for v in r[1:6]] + [g(v) for v in r[6]] + [g(v) for v in r[7]]) + "\n")
            subprocess.check_call([str(exe), "replay", str(Path(tmp) / "s.txt"), str(Path(tmp) / "r.txt")])
            cpp, py = (Path(tmp) / "r.txt").read_text().split("\n")[:-1], run_python(sc)
            diff = [i for i, (a, b) in enumerate(zip(cpp, py)) if a != b]
            ok = not diff and len(cpp) == len(py)
            bad += not ok
            print("scenario %d: %d frames, totals (stored, remembered, recognised again, forgotten, re-locks, "
                  "re-acquisitions, focus moves) %s: %s" % (seed, len(sc), py[-1][4:], "identical" if ok else "DIFFERENT"))
            for i in diff[:3]:
                print("   C++   ", cpp[i], "\n   Python", py[i])
        for seed in range(3):
            lines, want = rule_cases(seed)
            (Path(tmp) / "c.txt").write_text("\n".join(lines) + "\n")
            subprocess.check_call([str(exe), "rules", str(Path(tmp) / "c.txt"), str(Path(tmp) / "c_out.txt")])
            got = (Path(tmp) / "c_out.txt").read_text().split("\n")[:-1]
            diff = []
            for i, (gl, w) in enumerate(zip(got, want)):
                if isinstance(w, tuple):  # angles: float32 atan/tan may differ in the last digit
                    if max(abs(float(v) - x) for v, x in zip(gl.split(), w)) > 1e-4:
                        diff.append(i)
                elif gl != w:
                    diff.append(i)
            ok = not diff and len(got) == len(want)
            bad += not ok
            kinds = {k: sum(1 for x in lines if x.startswith(k + " ")) for k in "OCTA"}
            print("rules %d: %d whose-hand, %d talking, %d turn-print, %d angle cases: %s" % (
                seed, kinds["O"], kinds["C"], kinds["T"], kinds["A"], "identical" if ok else "DIFFERENT"))
            for i in diff[:3]:
                print("   C++   ", got[i], "\n   Python", want[i])
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()

// Desktop check of the plain-C++ rules: whose hand, which face next, who is talking (src/focus.hpp), the
// skeleton's crop (src/pose.hpp), the turn angle (src/turn.hpp), the followed face (src/target.hpp) and the face
// memory (src/face_memory.hpp).
//   clang++ -std=c++17 tests/desktop/test_focus.cpp -o build/desktop/test_focus && build/desktop/test_focus
// With arguments it replays a scenario file and prints every decision, to compare with another implementation:
//   test_focus replay <scenario.txt> <result.txt>
//     scenario, per frame: "F <frame> <n> <x> <y> <last_scanned_id> <focus_index>" and n lines
//     "<id> <x1> <y1> <x2> <y2> <score> <10 face points> <128 embedding values>"
//     result, per frame: target id, event, owner_face(x, y), next_to_scan, embedded index, each track's person
//   test_focus rules <cases.txt> <result.txt>      (one result line per case)
//     "O <n> <wx> <wy> <cx> <cy>" + n lines "<x1> <y1> <x2> <y2> <ok> <lx> <ly> <rx> <ry> <lvis> <rvis> <lpres> <rpres>"
//         (ok -1: no skeletons at all)                      -> "<hand_owner> <how>"
//     "C <hold> <has> <event> <gesturing> <t> <switched>"  -> "<change> <talking> <conversations>"
//         (one Conversation per hold value, kept across lines; switched 1: switched(t) instead of update)
//     "T <step> <target_id> <turn> <t>" (target_id -1: lost())  -> "<print> <shown> <current>"
//     "A <x> <y> <w> <h> <hfov> <mirrored>"                -> "<turn> <tilt>"
#include <cmath>
#include <cstdio>
#include <cstring>
#include <map>
#include <memory>
#include <vector>

#include "../../src/face_memory.hpp"
#include "../../src/focus.hpp"
#include "../../src/pose.hpp"
#include "../../src/target.hpp"
#include "../../src/turn.hpp"

static int fails = 0;
#define CHECK(c)                                                         \
    do {                                                                 \
        if (!(c)) {                                                      \
            std::printf("FAIL line %d: %s\n", __LINE__, #c);             \
            ++fails;                                                     \
        }                                                                \
    } while (0)

static pt::TrackOut face(int id, float cx, float cy, float w) {
    return pt::TrackOut{id, cx - w / 2, cy - w / 2, cx + w / 2, cy + w / 2, 0.9f, 0, 0};
}

static int replay(const char* in_path, const char* out_path) {
    std::FILE* in = std::fopen(in_path, "r");
    std::FILE* out = std::fopen(out_path, "w");
    if (!in || !out) return 2;
    pt::TargetSelector sel;
    pt::FaceMemory mem;
    long frame;
    int n, last, focus;
    float x, y;
    while (std::fscanf(in, " F %ld %d %f %f %d %d", &frame, &n, &x, &y, &last, &focus) == 6) {
        std::vector<pt::TrackOut> tr(static_cast<size_t>(n));
        std::vector<pt::Face> faces(static_cast<size_t>(n));
        std::vector<std::vector<float>> emb(static_cast<size_t>(n), std::vector<float>(pt::kFaceDim));
        for (int i = 0; i < n; ++i) {
            pt::TrackOut& t = tr[static_cast<size_t>(i)];
            if (std::fscanf(in, "%d %f %f %f %f %f", &t.id, &t.x1, &t.y1, &t.x2, &t.y2, &t.score) != 6) return 2;
            t.cls = 0;
            t.det_index = i;
            for (float& v : faces[static_cast<size_t>(i)].pts)
                if (std::fscanf(in, "%f", &v) != 1) return 2;
            for (float& v : emb[static_cast<size_t>(i)])
                if (std::fscanf(in, "%f", &v) != 1) return 2;
        }
        const int k = mem.begin_frame(tr, faces, 1280, 720, frame);
        if (k >= 0) mem.add(tr[static_cast<size_t>(k)].id, emb[static_cast<size_t>(k)].data());
        pt::TrackOut tgt{};
        bool has = sel.update(tr, tgt);
        if (focus >= 0 && focus < n) {
            sel.focus_on(tr[static_cast<size_t>(focus)]);
            tgt = tr[static_cast<size_t>(focus)];
            has = true;
        }
        std::fprintf(out, "%ld %d %d %d %d %d", frame, has ? tgt.id : -1, static_cast<int>(sel.last_event()),
                     pt::owner_face(tr, x, y), pt::next_to_scan(tr, has ? tgt.id : -1, last), k);
        for (const auto& t : tr) std::fprintf(out, " %d", mem.person(t.id));
        std::fprintf(out, "\n");
    }
    std::fprintf(out, "end %d %d %d %d %d %d %d\n", mem.enrolled(), mem.remembered(), mem.recognised(), mem.forgotten(),
                 sel.relocks(), sel.reacquires(), sel.switches());
    std::fclose(in);
    std::fclose(out);
    return 0;
}

static int rules(const char* in_path, const char* out_path) {
    std::FILE* in = std::fopen(in_path, "r");
    std::FILE* out = std::fopen(out_path, "w");
    if (!in || !out) return 2;
    std::map<double, std::unique_ptr<pt::Conversation>> convs;
    std::map<float, std::unique_ptr<pt::TurnReporter>> reps;
    char kind;
    while (std::fscanf(in, " %c", &kind) == 1) {
        if (kind == 'O') {
            int n;
            float wx, wy, cx, cy;
            if (std::fscanf(in, "%d %f %f %f %f", &n, &wx, &wy, &cx, &cy) != 5) return 2;
            std::vector<pt::TrackOut> tr;
            std::vector<pt::BodyPose> poses;
            bool none = false;
            for (int i = 0; i < n; ++i) {
                pt::TrackOut t{};
                pt::BodyPose p{};
                int ok;
                float lx, ly, rx, ry, lv, rv, lp, rp;
                if (std::fscanf(in, "%f %f %f %f %d %f %f %f %f %f %f %f %f", &t.x1, &t.y1, &t.x2, &t.y2, &ok, &lx, &ly,
                                &rx, &ry, &lv, &rv, &lp, &rp) != 13)
                    return 2;
                t.id = i + 1;
                none |= ok < 0;
                p.ok = ok > 0;
                p.x[pt::kLeftWrist] = lx;
                p.y[pt::kLeftWrist] = ly;
                p.x[pt::kRightWrist] = rx;
                p.y[pt::kRightWrist] = ry;
                p.vis[pt::kLeftWrist] = lv;
                p.vis[pt::kRightWrist] = rv;
                p.pres[pt::kLeftWrist] = lp;
                p.pres[pt::kRightWrist] = rp;
                tr.push_back(t);
                poses.push_back(p);
            }
            if (none) poses.clear();
            pt::OwnerHow how;
            const int o = pt::hand_owner(tr, poses, wx, wy, cx, cy, pt::OwnerConfig(), &how);
            std::fprintf(out, "%d %d\n", o, static_cast<int>(how));
        } else if (kind == 'C') {
            double hold, t;
            int has, ev, gest, sw;
            if (std::fscanf(in, "%lf %d %d %d %lf %d", &hold, &has, &ev, &gest, &t, &sw) != 6) return 2;
            auto& c = convs[hold];
            if (!c) c.reset(new pt::Conversation(hold));
            const pt::Conversation::Change ch =
                sw ? c->switched(t) : c->update(has != 0, static_cast<pt::TargetSelector::Event>(ev), gest != 0, t);
            std::fprintf(out, "%d %d %d\n", static_cast<int>(ch), c->talking() ? 1 : 0, c->conversations());
        } else if (kind == 'T') {
            float step, turn;
            int id;
            double t;
            if (std::fscanf(in, "%f %d %f %lf", &step, &id, &turn, &t) != 4) return 2;
            auto& r = reps[step];
            if (!r) {
                pt::TurnConfig tc;
                tc.step = step;
                r.reset(new pt::TurnReporter(tc));
            }
            int pr = 0;
            if (id < 0) r->lost();
            else pr = r->update(id, turn, t) ? 1 : 0;
            std::fprintf(out, "%d %d %d\n", pr, r->shown(), r->current());
        } else if (kind == 'A') {
            float x, y, hfov;
            int w, h, mir;
            if (std::fscanf(in, "%f %f %d %d %f %d", &x, &y, &w, &h, &hfov, &mir) != 6) return 2;
            float turn, tilt;
            pt::turn_angles(x, y, w, h, pt::focal_px(w, hfov), mir != 0, turn, tilt);
            std::fprintf(out, "%.9g %.9g\n", turn, tilt);
        } else {
            return 2;
        }
    }
    std::fclose(in);
    std::fclose(out);
    return 0;
}

// A skeleton with only its wrists set (frame pixels), both visible and in the picture.
static pt::BodyPose arms(float lx, float ly, float rx, float ry, float vis = 0.9f) {
    pt::BodyPose p{};
    p.ok = true;
    p.score = 0.9f;
    p.x[pt::kLeftWrist] = lx;
    p.y[pt::kLeftWrist] = ly;
    p.x[pt::kRightWrist] = rx;
    p.y[pt::kRightWrist] = ry;
    p.vis[pt::kLeftWrist] = p.vis[pt::kRightWrist] = vis;
    p.pres[pt::kLeftWrist] = p.pres[pt::kRightWrist] = 0.95f;
    return p;
}

// a face looking at the camera, in a square box
static pt::Face front(const pt::TrackOut& t) {
    const float w = t.x2 - t.x1, h = t.y2 - t.y1;
    pt::Face f{t.x1, t.y1, t.x2, t.y2, t.score, {}};
    const float rel[10] = {0.3f, 0.4f, 0.7f, 0.4f, 0.5f, 0.6f, 0.35f, 0.8f, 0.65f, 0.8f};
    for (int i = 0; i < 5; ++i) {
        f.pts[2 * i] = t.x1 + rel[2 * i] * w;
        f.pts[2 * i + 1] = t.y1 + rel[2 * i + 1] * h;
    }
    return f;
}

// One frame of the face memory with every face embedded as its true person (axis `who[i]` of the 128).
static void mem_frame(pt::FaceMemory& mem, const std::vector<pt::TrackOut>& tr, const std::vector<int>& who, long frame) {
    std::vector<pt::Face> faces;
    std::vector<pt::TrackOut> t2 = tr;
    for (size_t i = 0; i < t2.size(); ++i) {
        t2[i].det_index = static_cast<int>(i);
        faces.push_back(front(t2[i]));
    }
    const int k = mem.begin_frame(t2, faces, 1280, 720, frame);
    if (k < 0) return;
    float e[pt::kFaceDim] = {};
    e[who[static_cast<size_t>(k)]] = 1.f;
    e[100] = 0.2f;  // something all faces share
    mem.add(t2[static_cast<size_t>(k)].id, e);
}

int main(int argc, char** argv) {
    using pt::TrackOut;
    if (argc == 4 && std::strcmp(argv[1], "replay") == 0) return replay(argv[2], argv[3]);
    if (argc == 4 && std::strcmp(argv[1], "rules") == 0) return rules(argv[2], argv[3]);
    // a large near face (id 1) on the left, a small far face (id 2) on the right, a third (id 5)
    std::vector<TrackOut> tr = {face(1, 300, 300, 200), face(2, 900, 300, 80), face(5, 1150, 300, 80)};

    // owner: nearest in the face's own widths
    CHECK(pt::owner_face({}, 10, 10) == -1);
    CHECK(pt::owner_face(tr, 320, 600) == 0);   // below the large face
    CHECK(pt::owner_face(tr, 880, 480) == 1);   // below the small face
    CHECK(pt::owner_face(tr, 700, 300) == 0);   // 400 px = 2 large widths from id 1, 200 px = 2.5 small widths from id 2
    CHECK(pt::owner_face(tr, 760, 300) == 1);
    CHECK(pt::owner_face(tr, 1100, 500) == 2);

    // round robin over the faces that are not followed
    CHECK(pt::next_to_scan(tr, 1, -1) == 1);
    CHECK(pt::next_to_scan(tr, 1, 2) == 2);
    CHECK(pt::next_to_scan(tr, 1, 5) == 1);
    CHECK(pt::next_to_scan(tr, 2, 1) == 2);
    CHECK(pt::next_to_scan(tr, 5, 2) == 0);
    CHECK(pt::next_to_scan({tr[0]}, 1, -1) == -1);

    // target: largest first, then the one named by focus_on, kept afterwards
    pt::TargetSelector sel;
    TrackOut out{};
    CHECK(sel.update(tr, out) && out.id == 1);
    sel.focus_on(tr[1]);
    CHECK(sel.target_id() == 2 && sel.switches() == 1);
    CHECK(sel.last_event() == pt::TargetSelector::Event::Switched);
    CHECK(sel.update(tr, out) && out.id == 2 && sel.last_event() == pt::TargetSelector::Event::Kept);
    // the tracker gives the same person a new ID: re-lock by place, not back to the largest
    std::vector<TrackOut> tr2 = {tr[0], face(9, 905, 300, 80), tr[2]};
    CHECK(sel.update(tr2, out) && out.id == 9 && sel.id_changes() == 1);

    // crop for the embedding: the standard points give the standard 112 x 112 square back, also turned and scaled
    {
        const float ref[10] = {38.2946f, 51.6963f, 73.5318f, 51.5014f, 56.0252f, 71.7366f,
                               41.5493f, 92.3655f, 70.7299f, 92.2041f};
        pt::RotRect r = pt::face_align_roi(ref);
        CHECK(std::fabs(r.cx - 56) < 1e-3 && std::fabs(r.cy - 56) < 1e-3 && std::fabs(r.size - 112) < 1e-3 &&
              std::fabs(r.angle) < 1e-5);
        float p[10];
        const float c = std::cos(0.5f), s = std::sin(0.5f);  // turned 0.5 rad clockwise, 3x larger, moved
        for (int i = 0; i < 5; ++i) {
            const float dx = ref[2 * i] - 56, dy = ref[2 * i + 1] - 56;
            p[2 * i] = 600 + 3 * (dx * c - dy * s);
            p[2 * i + 1] = 300 + 3 * (dx * s + dy * c);
        }
        r = pt::face_align_roi(p);
        CHECK(std::fabs(r.cx - 600) < 1e-2 && std::fabs(r.cy - 300) < 1e-2 && std::fabs(r.size - 336) < 1e-2 &&
              std::fabs(r.angle - 0.5f) < 1e-4);
        float side, height;
        pt::face_pose(front(face(1, 300, 300, 100)).pts, side, height);
        CHECK(std::fabs(side) < 1e-4 && std::fabs(height - 1.f) < 1e-4);
    }

    // face memory: a person who leaves and comes back under a new tracker ID keeps their person ID
    {
        pt::FaceMemory mem;
        long f = 0;
        const std::vector<TrackOut> ab = {face(1, 300, 300, 120), face(2, 900, 300, 120)};
        for (int i = 0; i < 40; ++i) mem_frame(mem, ab, {0, 1}, f++);
        CHECK(mem.person(1) == 1 && mem.person(2) == 2 && mem.enrolled() == 2);
        for (int i = 0; i < 200; ++i) mem_frame(mem, {ab[1]}, {1}, f++);            // person A is away
        const std::vector<TrackOut> back = {face(7, 500, 350, 90), ab[1]};           // A returns as track 7
        mem_frame(mem, back, {0, 1}, f++);
        CHECK(mem.person(7) == 1 && mem.person(2) == 2 && mem.recognised() == 1);
        // two people swap their tracker IDs: both are put right again
        for (int i = 0; i < 150; ++i) mem_frame(mem, back, {1, 0}, f++);
        CHECK(mem.person(7) == 2 && mem.person(2) == 1 && mem.enrolled() == 2);
        // a view that looks like nobody (all tries) never changes a known track
        for (int i = 0; i < 150; ++i) mem_frame(mem, back, {50, 51}, f++);
        CHECK(mem.person(7) == 2 && mem.person(2) == 1 && mem.enrolled() == 2);
        // 4 remembered at most: the 5th person replaces the one seen longest ago; 5 in view: one stays unknown
        for (int i = 0; i < 60; ++i) mem_frame(mem, {face(11, 300, 300, 120), face(12, 900, 300, 120)}, {2, 3}, f++);
        CHECK(mem.enrolled() == 4 && mem.remembered() == 4);
        for (int i = 0; i < 60; ++i) mem_frame(mem, {face(13, 300, 300, 120)}, {4}, f++);
        CHECK(mem.person(13) == 5 && mem.remembered() == 4 && mem.forgotten() == 1);
        std::vector<TrackOut> five;
        for (int i = 0; i < 5; ++i) five.push_back(face(20 + i, 150.f + 220.f * i, 300, 100));
        for (int i = 0; i < 200; ++i) mem_frame(mem, five, {4, 2, 3, 5, 6}, f++);
        int known = 0;
        for (const auto& t : five) known += mem.person(t.id) > 0;
        CHECK(known == 4 && mem.person(20) == 5);
        // small, unsure or cut-off faces are not embedded
        pt::FaceMemory m2;
        for (int i = 0; i < 60; ++i) mem_frame(m2, {face(1, 300, 300, 30), face(2, 30, 300, 100)}, {0, 1}, i);
        CHECK(m2.enrolled() == 0 && m2.person(1) == 0);
    }

    // whose hand: A (left, id 1) and B (right, id 2), same size and distance, side by side
    {
        const std::vector<TrackOut> ab = {face(1, 300, 300, 100), face(2, 700, 300, 100)};
        // A holds a hand up right next to B's face: the nearest face says B, A's skeleton says A
        const float wx = 610, wy = 345, cx = 615, cy = 290;
        CHECK(pt::owner_face(ab, cx, cy) == 1);
        pt::OwnerHow how;
        std::vector<pt::BodyPose> poses = {arms(605, 350, 250, 650), arms(650, 650, 760, 660)};
        CHECK(pt::hand_owner(ab, poses, wx, wy, cx, cy, pt::OwnerConfig(), &how) == 0 && how == pt::OwnerHow::Pose);
        // no skeletons (one face, or --no-pose): the nearest face, as before
        CHECK(pt::hand_owner(ab, {}, wx, wy, cx, cy, pt::OwnerConfig(), &how) == 1 && how == pt::OwnerHow::Nearest);
        // A's skeleton missed the arm (no wrist there) and B's wrists are clearly elsewhere: not B's, so A's
        poses[0] = arms(250, 650, 350, 650, 0.2f);  // A's wrists hidden (low visibility): A stays possible
        CHECK(pt::hand_owner(ab, poses, wx, wy, cx, cy, pt::OwnerConfig(), &how) == 0 && how == pt::OwnerHow::Nearest);
        poses[0].ok = false;  // no usable skeleton for A at all: A stays possible too
        CHECK(pt::hand_owner(ab, poses, wx, wy, cx, cy) == 0);
        // both skeletons show both wrists far from the hand: nobody's (somebody whose face is not in view)
        poses[0] = arms(250, 650, 350, 650);
        CHECK(pt::hand_owner(ab, poses, wx, wy, cx, cy, pt::OwnerConfig(), &how) == -1 && how == pt::OwnerHow::Nobody);
        // B's own hand next to B's face: B's
        poses[1] = arms(640, 340, 760, 660);
        CHECK(pt::hand_owner(ab, poses, wx, wy, cx, cy) == 1);
        // two wrists on it: the nearer one, in each person's own face heights
        poses[0] = arms(625, 345, 250, 650);
        CHECK(pt::hand_owner(ab, poses, wx, wy, cx, cy) == 0);
        // a wrist outside the picture (presence low) claims nothing
        poses[0].pres[pt::kLeftWrist] = 0.1f;
        CHECK(pt::hand_owner(ab, poses, wx, wy, cx, cy) == 1);
        // a near person (large face) and a far one (small face) behind them: the far person's hand in front of the
        // near face is the far person's; their wrist distance is measured in the small face's heights
        const std::vector<TrackOut> nf = {face(1, 400, 300, 200), face(2, 560, 250, 60)};
        std::vector<pt::BodyPose> p2 = {arms(300, 700, 520, 700), arms(470, 330, 640, 420)};
        CHECK(pt::owner_face(nf, 480, 320) == 0);
        CHECK(pt::hand_owner(nf, p2, 475, 335, 480, 320) == 1);
    }

    // who is talking: gestures hold the focus until `hold` s after the last one
    {
        using E = pt::TargetSelector::Event;
        using C = pt::Conversation::Change;
        pt::Conversation c(5.0);
        CHECK(c.update(true, E::Acquired, false, 0.0) == C::None && !c.talking());
        CHECK(c.update(true, E::Kept, true, 1.0) == C::Started && c.talking());
        CHECK(c.update(true, E::Kept, false, 5.9) == C::None && c.talking());   // a pause
        CHECK(c.update(false, E::Lost, false, 6.5) == C::None && c.talking());  // face lost for a moment
        CHECK(c.update(true, E::Relocked, false, 6.6) == C::Ended && !c.talking());  // 5.6 s without a gesture
        CHECK(c.switched(7.0) == C::Started && c.talking() && c.conversations() == 2);
        CHECK(c.update(true, E::Acquired, false, 7.1) == C::Ended);  // somebody new is followed
        CHECK(c.update(true, E::Kept, true, 8.0) == C::Started);
        CHECK(c.update(false, E::None, false, 8.5) == C::Ended);     // gone for good
        pt::Conversation off(0.0);                                   // --hold 0: never locked
        CHECK(off.update(true, E::Kept, true, 1.0) == C::None && !off.talking() && off.switched(2.0) == C::None);
    }

    // turn angle: D435i colour, 1280 x 720, 69.4 deg wide
    {
        const float f = pt::focal_px(1280, 69.4f);
        CHECK(std::fabs(f - 924.3f) < 0.5f);
        float turn, tilt;
        pt::turn_angles(640, 360, 1280, 720, f, false, turn, tilt);
        CHECK(std::fabs(turn) < 1e-5f && std::fabs(tilt) < 1e-5f);
        pt::turn_angles(0, 0, 1280, 720, f, false, turn, tilt);  // top-left corner: turn left, look up
        CHECK(std::fabs(turn - 34.7f) < 0.01f && std::fabs(tilt - 21.28f) < 0.05f);
        pt::turn_angles(1280, 720, 1280, 720, f, true, turn, tilt);  // mirrored picture: the other way round
        CHECK(std::fabs(turn - 34.7f) < 0.01f && std::fabs(tilt + 21.28f) < 0.05f);
        CHECK(pt::turn_text(12) == "turn left 12 deg" && pt::turn_text(-7) == "turn right 7 deg" &&
              pt::turn_text(0) == "centred");
        pt::TurnReporter r;
        CHECK(r.update(1, 12.f, 0.0) && r.shown() == 12);      // a new target is always announced
        CHECK(!r.update(1, 13.f, 0.1));                         // small change: quiet
        CHECK(!r.update(1, 30.f, 0.2));                         // big change, but within 0.5 s of the last line
        CHECK(r.update(1, 30.f, 0.7) && r.shown() > 15);        // then said (smoothed)
        for (int i = 0; i < 40; ++i) r.update(1, 3.f, 1.0 + 0.6 * i);
        CHECK(r.shown() == 0 && r.current() == 0);              // 3 deg: centred
        CHECK(!r.update(1, 4.5f, 30.0) && r.shown() == 0);      // just over 4 deg: still centred (hysteresis)
        CHECK(r.update(2, 4.5f, 30.1));                         // another target: announced at once
        r.lost();
        CHECK(r.update(2, -20.f, 30.2) && r.shown() == -20);    // after a lost frame: announced again
    }

    // skeleton crop from the face, decoding, and the check that it is this face's body
    {
        const pt::RotRect r = pt::pose_roi_from_face(100, 100, 200, 220);
        CHECK(std::fabs(r.cx - 150) < 1e-4f && std::fabs(r.cy - (160 + 3.2f * 120)) < 1e-3f &&
              std::fabs(r.size - 10.5f * 120) < 1e-3f && r.angle == 0.f);
        std::vector<float> po(pt::kPoseOut, 0.f);
        for (int i = 0; i < 39; ++i) {
            po[5 * i] = 128.f;
            po[5 * i + 1] = 128.f;
            po[5 * i + 3] = 2.f;   // visibility logit
            po[5 * i + 4] = -2.f;  // presence logit
        }
        po[0] = 128.f;  // nose: on the face centre, 3.2 face heights (of 10.5 per crop) above the crop centre
        po[1] = 128.f - (3.2f * 256 / 10.5f);
        po[pt::kPoseOut - 1] = 0.8f;
        pt::BodyPose p;
        pt::decode_pose(po.data(), r, pt::kPoseInput, p);
        CHECK(p.ok && std::fabs(p.score - 0.8f) < 1e-6f);
        CHECK(std::fabs(p.x[pt::kLeftWrist] - r.cx) < 1e-3f && std::fabs(p.y[pt::kLeftWrist] - r.cy) < 1e-3f);
        CHECK(std::fabs(p.x[pt::kNose] - 150) < 1e-2f && std::fabs(p.y[pt::kNose] - 160) < 1e-2f);
        CHECK(std::fabs(p.vis[3] - 0.8808f) < 1e-3f && std::fabs(p.pres[3] - 0.1192f) < 1e-3f);
        CHECK(pt::pose_fits_face(p, 150, 165, 120));            // the face's own nose point
        CHECK(!pt::pose_fits_face(p, 150 + 80, 165, 120));      // another face 2/3 of a face height away
        po[pt::kPoseOut - 1] = 0.3f;                           // unsure skeleton: not used
        pt::decode_pose(po.data(), r, pt::kPoseInput, p);
        CHECK(!p.ok && !pt::pose_fits_face(p, 150, 165, 120));
    }

    std::printf(fails ? "%d checks FAILED\n" : "focus, whose hand, talking, turn + face memory checks ok\n", fails);
    return fails ? 1 : 0;
}

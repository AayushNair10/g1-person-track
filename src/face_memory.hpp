// Remembers a few people by their face, so a person who leaves the picture and comes back gets the same ID.
// Plain C++ (desktop-testable); main.cpp runs the embedding model (models/sface_112.onnx, SFace: 128 numbers
// per face, compared by cosine similarity).
//
// The tracker's IDs (OC-SORT) are only stable while a face stays in view. On top of them:
//   new track        : its face is embedded (one face per frame at most, and only good views: large, sure,
//                      fully inside the picture, looking roughly at the camera) and compared with the
//                      remembered people who are not in view under another track. Similar enough -> the track
//                      gets that person's ID.
//   nobody similar   : after `enroll_after` such tries the track is a new person: stored under the next ID.
//                      When `capacity` people are stored, the one seen longest ago (and not in view) is forgotten.
//   known track      : embedded again every `refresh_every` frames. Similar: the stored face is updated a
//                      little (running mean). Not similar: nothing (a poor view), unless it looks like another
//                      remembered person `drop_after` times in a row: then the tracker has moved this track
//                      onto that person, and the track is identified again from scratch.
// person(track) is the person's ID, or 0 while the track is not recognised yet.
#pragma once

#include <cmath>
#include <iterator>
#include <map>
#include <vector>

#include "face_detector.hpp"
#include "ocsort.hpp"
#include "preprocess_math.hpp"

namespace pt {

constexpr int kFaceDim = 128;
constexpr int kFaceInput = 112;

// Where the aligned 112x112 face crop lies in the frame: the rotated square that puts the 5 face points
// (right eye, left eye, nose tip, right and left mouth corner; x, y) best onto the standard positions the
// embedding model was trained with (least squares over shift, turn and size).
inline RotRect face_align_roi(const float pts[10]) {
    static const float ref[10] = {38.2946f, 51.6963f, 73.5318f, 51.5014f, 56.0252f, 71.7366f,
                                  41.5493f, 92.3655f, 70.7299f, 92.2041f};
    double sx = 0, sy = 0, rx = 0, ry = 0;
    for (int i = 0; i < 5; ++i) {
        sx += pts[2 * i];
        sy += pts[2 * i + 1];
        rx += ref[2 * i];
        ry += ref[2 * i + 1];
    }
    sx /= 5, sy /= 5, rx /= 5, ry /= 5;
    double a = 0, b = 0, n = 0;  // crop = [a -b; b a] * frame + t
    for (int i = 0; i < 5; ++i) {
        const double x = pts[2 * i] - sx, y = pts[2 * i + 1] - sy, u = ref[2 * i] - rx, v = ref[2 * i + 1] - ry;
        a += x * u + y * v;
        b += x * v - y * u;
        n += x * x + y * y;
    }
    if (n <= 0 || (a == 0 && b == 0)) return RotRect{static_cast<float>(sx), static_cast<float>(sy), 1.f, 0.f};
    a /= n, b /= n;
    const double s2 = a * a + b * b;
    const double du = kFaceInput / 2.0 - rx, dv = kFaceInput / 2.0 - ry;  // crop centre, from the points' mean
    RotRect r;
    r.cx = static_cast<float>(sx + (a * du + b * dv) / s2);
    r.cy = static_cast<float>(sy + (-b * du + a * dv) / s2);
    r.size = static_cast<float>(kFaceInput / std::sqrt(s2));
    r.angle = static_cast<float>(-std::atan2(b, a));
    return r;
}

// How far the face is turned away, from its 5 points: `side` = the nose's offset from the middle of the eyes
// along the eye line, `height` = eye line to mouth line, both in eye distances (a face looking at the camera:
// about 0 and 1; turned, looking up or down, or half hidden: far from that).
inline void face_pose(const float pts[10], float& side, float& height) {
    const float ex = pts[2] - pts[0], ey = pts[3] - pts[1], d2 = ex * ex + ey * ey;
    side = height = 1e9f;
    if (d2 <= 0.f) return;
    const float mx = (pts[0] + pts[2]) / 2, my = (pts[1] + pts[3]) / 2;
    side = ((pts[4] - mx) * ex + (pts[5] - my) * ey) / d2;
    height = std::hypot((pts[6] + pts[8]) / 2 - mx, (pts[7] + pts[9]) / 2 - my) / std::sqrt(d2);
}

struct FaceMemoryConfig {
    int capacity = 4;         // people remembered
    float match = 0.363f;     // cosine similarity from which two faces are the same person (SFace's own value)
    int enroll_after = 8;     // tries without a match before a track is stored as a new person
    int drop_after = 3;       // refreshes in a row that look like another person before a track starts over
    int retry_every = 3;      // frames between tries of a track that is not recognised
    int refresh_every = 30;   // frames between refreshes of a recognised track
    float update = 0.1f;      // share of a new embedding in the stored face
    float min_face = 40.f;    // face width (frame pixels) below which a face is not embedded
    float min_score = 0.75f;  // detection score below which a face is not embedded
    float max_side = 0.35f;   // face_pose(): faces turned further sideways are not embedded
    float min_height = 0.75f, max_height = 1.35f;  // face_pose(): nor faces looking further up / down
    int forget_track = 60;    // frames after which an unseen track is forgotten (the person is not)
};

class FaceMemory {
public:
    explicit FaceMemory(const FaceMemoryConfig& cfg = FaceMemoryConfig()) : cfg_(cfg) {}

    // Call once per frame with the tracker's output (det_index: into `faces`). Returns the index (into
    // `tracks`) of the face to embed now, or -1; pass its embedding to add().
    int begin_frame(const std::vector<TrackOut>& tracks, const std::vector<Face>& faces, int frame_w, int frame_h,
                    long frame) {
        frame_ = frame;
        for (auto it = tracks_.begin(); it != tracks_.end();)
            it = frame - it->second.last_seen > cfg_.forget_track ? tracks_.erase(it) : std::next(it);
        int pick = -1;
        long pick_due = 0;
        for (size_t i = 0; i < tracks.size(); ++i) {
            const TrackOut& t = tracks[i];
            auto ins = tracks_.find(t.id);
            if (ins == tracks_.end()) {
                Track fresh;
                fresh.last_try = frame - 1000000;
                ins = tracks_.emplace(t.id, fresh).first;
            }
            Track& s = ins->second;
            s.last_seen = frame;
            if (Person* p = find_person(s.person)) p->last_seen = frame;
            if (t.x2 - t.x1 < cfg_.min_face || t.score < cfg_.min_score) continue;
            if (t.x1 < 2.f || t.y1 < 2.f || t.x2 > frame_w - 2.f || t.y2 > frame_h - 2.f) continue;  // cut off
            if (t.det_index < 0 || t.det_index >= static_cast<int>(faces.size())) continue;
            float side, height;
            face_pose(faces[static_cast<size_t>(t.det_index)].pts, side, height);
            if (std::fabs(side) > cfg_.max_side || height < cfg_.min_height || height > cfg_.max_height) continue;
            const bool settled = s.person != 0 && s.bad == 0;
            const long due = frame - s.last_try - (settled ? cfg_.refresh_every : cfg_.retry_every);
            if (due < 0) continue;
            // tracks that are not recognised go first; among equals the one waiting longest
            const long rank = due + (settled ? 0 : 1000000000L);
            if (pick < 0 || rank > pick_due) {
                pick = static_cast<int>(i);
                pick_due = rank;
            }
        }
        return pick;
    }

    // The embedding (kFaceDim numbers, any length) of track `track_id` in this frame.
    void add(int track_id, const float* emb) {
        auto it = tracks_.find(track_id);
        if (it == tracks_.end()) return;
        Track& s = it->second;
        s.last_try = frame_;
        float e[kFaceDim];
        if (!normalize(emb, e)) return;

        if (Person* own = find_person(s.person)) {  // refresh
            if (dot(own->face, e) >= cfg_.match) {
                s.bad = 0;
                blend(*own, e);
                return;
            }
            const Person* other = nullptr;
            float other_sim = cfg_.match;
            for (const auto& p : people_) {
                const float sim = dot(p.face, e);
                if (p.id != own->id && sim >= other_sim) {
                    other = &p;
                    other_sim = sim;
                }
            }
            if (!other) return;  // like nobody we know: a poor view
            if (++s.bad < cfg_.drop_after) return;
            for (auto& o : tracks_)  // the track that holds that person now: check it next
                if (o.first != track_id && o.second.person == other->id && o.second.last_seen == frame_) {
                    if (o.second.bad == 0) o.second.bad = 1;
                    o.second.last_try = frame_ - 1000000;
                }
            s = Track();
            s.last_seen = frame_;
            s.last_try = frame_ - 1000000;
            return;
        }
        Person* best = nullptr;
        float best_sim = -2.f;
        for (auto& p : people_) {
            if (in_view(p.id, track_id)) continue;
            const float sim = dot(p.face, e);
            if (sim > best_sim) {
                best_sim = sim;
                best = &p;
            }
        }
        if (best && best_sim >= cfg_.match) {
            for (auto& o : tracks_)  // an older, unseen track of the same person
                if (o.second.person == best->id) o.second.person = 0;
            s.person = best->id;
            s.misses = s.bad = 0;
            best->last_seen = frame_;
            blend(*best, e);
            ++recognised_;
            return;
        }
        for (int i = 0; i < kFaceDim; ++i) s.sum[i] += e[i];
        if (++s.misses < cfg_.enroll_after) return;
        Person np;
        np.last_seen = frame_;
        const bool ok = normalize(s.sum, np.face);
        s.misses = 0;
        for (float& v : s.sum) v = 0.f;
        if (!ok) return;
        if (static_cast<int>(people_.size()) >= cfg_.capacity) {  // forget the one seen longest ago
            int old = -1;
            for (size_t i = 0; i < people_.size(); ++i)
                if (!in_view(people_[i].id, track_id) &&
                    (old < 0 || people_[i].last_seen < people_[static_cast<size_t>(old)].last_seen))
                    old = static_cast<int>(i);
            if (old < 0) return;  // all remembered people are in view: this face stays unknown
            for (auto& o : tracks_)
                if (o.second.person == people_[static_cast<size_t>(old)].id) o.second.person = 0;
            people_.erase(people_.begin() + old);
            ++forgotten_;
        }
        np.id = next_id_++;
        people_.push_back(np);
        s.person = np.id;
    }

    // The person's ID of a track, 0 = not recognised (yet).
    int person(int track_id) const {
        const auto it = tracks_.find(track_id);
        return it == tracks_.end() ? 0 : it->second.person;
    }
    int remembered() const { return static_cast<int>(people_.size()); }
    int enrolled() const { return next_id_ - 1; }       // people stored so far
    int recognised() const { return recognised_; }      // times a new track got a remembered person's ID
    int forgotten() const { return forgotten_; }

private:
    struct Person {
        int id = 0;
        float face[kFaceDim] = {};  // unit length
        long last_seen = 0;
    };
    struct Track {
        int person = 0;
        int misses = 0, bad = 0;
        float sum[kFaceDim] = {};
        long last_try = 0, last_seen = 0;
    };

    static bool normalize(const float* in, float* out) {
        double n = 0;
        for (int i = 0; i < kFaceDim; ++i) n += static_cast<double>(in[i]) * in[i];
        if (!(n > 0)) return false;
        const float k = static_cast<float>(1.0 / std::sqrt(n));
        for (int i = 0; i < kFaceDim; ++i) out[i] = in[i] * k;
        return true;
    }
    static float dot(const float* a, const float* b) {
        double d = 0;
        for (int i = 0; i < kFaceDim; ++i) d += static_cast<double>(a[i]) * b[i];
        return static_cast<float>(d);
    }
    void blend(Person& p, const float* e) const {
        float m[kFaceDim];
        for (int i = 0; i < kFaceDim; ++i) m[i] = (1.f - cfg_.update) * p.face[i] + cfg_.update * e[i];
        normalize(m, p.face);
    }
    Person* find_person(int id) {
        if (id == 0) return nullptr;
        for (auto& p : people_)
            if (p.id == id) return &p;
        return nullptr;
    }
    // Is this person in the picture now under a track other than `except`?
    bool in_view(int person_id, int except) const {
        for (const auto& t : tracks_)
            if (t.first != except && t.second.person == person_id && t.second.last_seen == frame_) return true;
        return false;
    }

    FaceMemoryConfig cfg_;
    std::vector<Person> people_;
    std::map<int, Track> tracks_;
    long frame_ = 0;
    int next_id_ = 1, recognised_ = 0, forgotten_ = 0;
};

}  // namespace pt

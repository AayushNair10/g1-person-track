// Focus on the person who gestures to the robot, and whose hand a hand is: the plain-C++ parts
// (desktop-testable; the loop is in main.cpp).
//
//   nobody gestures      : the followed face is chosen as before (largest, see target.hpp)
//   somebody gestures    : they become the followed face ("they are talking to the robot")
//   while they gesture   : the focus is theirs. Nobody else's gestures count and nobody else is even looked at,
//                          also during short pauses: the conversation lasts until `hold` seconds after their
//                          last gesture (Conversation)
//   after that           : the focus stays on them, but the next person who gestures takes it
//
// To see the others' gestures when the conversation is over, main.cpp looks at one other face every few
// frames (round robin): palm detector around that face, then the hand found is followed for a short while
// ("candidate") to get a stable gesture.
//
// Whose hand (hand_owner): with one face in view every hand is theirs. With more, each face gets a skeleton
// (pose.hpp) and a hand belongs to the person whose wrist is on it, so a hand held next to someone else's face
// is still its owner's. When no skeleton's wrist is on the hand (the pose model missed the arm), the nearest
// face counts, leaving out every face whose skeleton clearly shows both wrists elsewhere.
#pragma once

#include <cmath>
#include <initializer_list>
#include <limits>
#include <vector>

#include "ocsort.hpp"
#include "pose.hpp"
#include "target.hpp"

namespace pt {

// Whose hand is at (x, y)? The face whose centre is nearest, measured in that face's own widths (so a small,
// far face does not lose its hands to a large, near one). Index into `tracks`, -1 when there are none.
// `allowed` (optional, one per track): only those faces.
inline int owner_face(const std::vector<TrackOut>& tracks, float x, float y, const std::vector<char>* allowed = nullptr) {
    int best = -1;
    float best_d = 0.f;
    for (size_t i = 0; i < tracks.size(); ++i) {
        const TrackOut& t = tracks[i];
        const float w = t.x2 - t.x1;
        if (w <= 0.f || (allowed && !(*allowed)[i])) continue;
        const float d = std::hypot(x - (t.x1 + t.x2) / 2, y - (t.y1 + t.y2) / 2) / w;
        if (best < 0 || d < best_d) {
            best = static_cast<int>(i);
            best_d = d;
        }
    }
    return best;
}

struct OwnerConfig {
    float claim = 1.0f;     // a skeleton's wrist within this many of its face heights of the hand's wrist: its hand
    float far = 2.0f;       // both wrists visible and further than this: certainly not that person's hand
    float min_vis = 0.5f;   // a wrist counts as visible from this visibility
    float min_pres = 0.3f;  // a wrist outside the picture (presence below this) claims nothing
};

enum class OwnerHow { Nearest = 0, Pose = 1, Nobody = 2 };

// Whose hand: index into `tracks`, or -1. (wx, wy): the hand's wrist; (cx, cy): its centre (for the nearest
// face rule). poses: empty (no skeletons: nearest face), or one per track (BodyPose::ok false = none for it);
// face_h: each track's face height. how (optional): which rule decided.
inline int hand_owner(const std::vector<TrackOut>& tracks, const std::vector<BodyPose>& poses, float wx, float wy,
                      float cx, float cy, const OwnerConfig& c = OwnerConfig(), OwnerHow* how = nullptr) {
    if (how) *how = OwnerHow::Nearest;
    if (poses.size() != tracks.size()) return owner_face(tracks, cx, cy);
    int best = -1;
    float best_d = 0.f;
    std::vector<char> allowed(tracks.size(), 1);
    bool any_allowed = false;
    for (size_t i = 0; i < tracks.size(); ++i) {
        const BodyPose& p = poses[i];
        const float fh = tracks[i].y2 - tracks[i].y1;
        if (!p.ok || fh <= 0.f) {
            any_allowed = true;
            continue;
        }
        float near = std::numeric_limits<float>::infinity();
        bool all_far = true;
        for (const int k : {kLeftWrist, kRightWrist}) {
            const float d = std::hypot(p.x[k] - wx, p.y[k] - wy) / fh;
            if (p.pres[k] >= c.min_pres) near = std::fmin(near, d);
            if (!(p.vis[k] >= c.min_vis && d > c.far)) all_far = false;
        }
        if (near <= c.claim && (best < 0 || near < best_d)) {
            best = static_cast<int>(i);
            best_d = near;
        }
        allowed[i] = !all_far;
        any_allowed |= !all_far;
    }
    if (best >= 0) {
        if (how) *how = OwnerHow::Pose;
        return best;
    }
    if (!any_allowed) {
        if (how) *how = OwnerHow::Nobody;
        return -1;
    }
    return owner_face(tracks, cx, cy, &allowed);
}

// Round robin over the faces that are not followed: the smallest ID above `last_id`, else the smallest ID.
// Index into `tracks`, -1 when there is no other face.
inline int next_to_scan(const std::vector<TrackOut>& tracks, int target_id, int last_id) {
    int above = -1, lowest = -1;
    for (size_t i = 0; i < tracks.size(); ++i) {
        const int id = tracks[i].id, k = static_cast<int>(i);
        if (id == target_id) continue;
        if (lowest < 0 || id < tracks[static_cast<size_t>(lowest)].id) lowest = k;
        if (id > last_id && (above < 0 || id < tracks[static_cast<size_t>(above)].id)) above = k;
    }
    return above >= 0 ? above : lowest;
}

// Is the followed person talking to the robot (with gestures)? From their gestures, until `hold` seconds after
// the last one. While the followed face is briefly lost (TargetSelector's Lost) nothing changes; a new person
// becoming the target (Acquired, or the old one gone for good) ends it.
class Conversation {
public:
    enum class Change { None = 0, Started = 1, Ended = 2 };

    explicit Conversation(double hold) : hold_(hold) {}

    // Once per frame, after the followed person's hands: has_target / ev from TargetSelector, gesturing = one
    // of their hands shows a gesture now, t = time (s).
    Change update(bool has_target, TargetSelector::Event ev, bool gesturing, double t) {
        if (ev == TargetSelector::Event::Acquired || (!has_target && ev != TargetSelector::Event::Lost)) last_ = kNever;
        if (!has_target && ev == TargetSelector::Event::Lost) return Change::None;  // back in a moment?
        if (has_target && gesturing) last_ = t;
        return set(has_target && t - last_ < hold_);
    }

    // The focus moved to somebody because they gestured (at time t): they are talking now.
    Change switched(double t) {
        last_ = t;
        return set(hold_ > 0.0);
    }

    bool talking() const { return on_; }
    int conversations() const { return started_; }
    double last_gesture() const { return last_; }

private:
    static constexpr double kNever = -1e18;

    Change set(bool now) {
        const Change c = now == on_ ? Change::None : (now ? Change::Started : Change::Ended);
        if (c == Change::Started) ++started_;
        on_ = now;
        return c;
    }

    double hold_;
    double last_ = kNever;
    bool on_ = false;
    int started_ = 0;
};

}  // namespace pt

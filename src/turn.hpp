// Which way the robot would turn to face the followed person: the angle between the camera's straight-ahead
// and the face, from the camera's field of view (pinhole model). The app never moves the robot; it prints
// "turn left 12 deg" lines and shows them in the live view, to show the tracking without moving. Plain C++
// (desktop-testable).
//   turn: + = left, - = right (the robot turning on the spot, seen from above: + is counter-clockwise)
//   tilt: + = up, - = down
// The head camera (RealSense D435i colour sensor) sees 69.4 x 42.5 degrees at 16:9; its pixels are square.
#pragma once

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <string>

namespace pt {

constexpr float kDegPerRad = 57.29577951308232f;

// Focal length in pixels of a picture `width` pixels wide with horizontal field of view hfov_deg.
inline float focal_px(int width, float hfov_deg) { return 0.5f * width / std::tan(0.5f * hfov_deg / kDegPerRad); }

// Angles to the frame point (x, y). mirrored: the picture is flipped left-right (selfie view).
inline void turn_angles(float x, float y, int width, int height, float focal, bool mirrored, float& turn, float& tilt) {
    turn = std::atan((0.5f * width - x) / focal) * kDegPerRad;
    if (mirrored) turn = -turn;
    tilt = std::atan((0.5f * height - y) / focal) * kDegPerRad;
}

// "turn left 12 deg", "turn right 3 deg" or "centred" (whole degrees; 0 = centred).
inline std::string turn_text(int deg) {
    if (deg == 0) return "centred";
    char b[40];
    std::snprintf(b, sizeof(b), "turn %s %d deg", deg > 0 ? "left" : "right", std::abs(deg));
    return b;
}

struct TurnConfig {
    float centred = 4.f;   // closer than this (degrees) to straight ahead: centred (leaves it again from centred + 1)
    float step = 3.f;      // print again when the angle changed by this much (0 = never print)
    double gap = 0.5;      // ... but at most every `gap` seconds
    float smooth = 0.3f;   // share of the new angle in the smoothed one (faces jitter a little)
};

// Smooths the turn angle of the followed face and says when a "turn ..." line is due: when the followed face
// changes, and then when the angle moved by `step` degrees.
class TurnReporter {
public:
    explicit TurnReporter(const TurnConfig& c = TurnConfig()) : c_(c) {}

    // Once per frame with a target (its ID and its raw turn angle). True: print turn_text(shown()) now.
    bool update(int target_id, float turn, double t) {
        const bool fresh = target_id != id_;
        s_ = fresh ? turn : s_ + c_.smooth * (turn - s_);
        id_ = target_id;
        const float lim = shown_ == 0 ? c_.centred + 1.f : c_.centred;
        const int deg = std::fabs(s_) < lim ? 0 : static_cast<int>(std::lround(s_));
        if (c_.step <= 0.f) {
            shown_ = deg;
            return false;
        }
        if (fresh || (std::abs(deg - shown_) >= c_.step && t - t_shown_ >= c_.gap)) {
            shown_ = deg;
            t_shown_ = t;
            return true;
        }
        return false;
    }
    void lost() { id_ = -1; }  // no target this frame: the next one is announced again

    float smoothed() const { return s_; }
    int current() const { return std::fabs(s_) < c_.centred ? 0 : static_cast<int>(std::lround(s_)); }  // now, whole degrees
    int shown() const { return shown_; }  // whole degrees last reported (0 = centred)

private:
    TurnConfig c_;
    int id_ = -1;
    float s_ = 0.f;
    int shown_ = 0;
    double t_shown_ = -1e18;
};

}  // namespace pt

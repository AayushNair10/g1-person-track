// Body pose of one person (MediaPipe BlazePose, models/pose_256.onnx), to tell whose hand a hand is: a hand
// belongs to the person whose arm ends there (focus.hpp: hand_owner). Plain C++ (desktop-testable).
//
// BlazePose looks at one person per crop. The crop is placed from that person's face (the face is found every
// frame anyway), the way MediaPipe places it from its own person detector: a square centred on the hips,
// upright, sized to hold the whole body. The person in the middle of the crop is the one the skeleton
// describes, so every skeleton belongs to a known face by construction; pose_fits_face() checks it (the
// skeleton's nose must be on that face). Hips and size, in face heights, measured on the laptop clips:
// BlazePose's own hip and body-size points, converged over several passes, lay 3.24 face heights below the face
// centre (standing; 2.58 sitting) and gave a crop of 10.9 face heights (9.5 sitting).
#pragma once

#include <cmath>

#include "preprocess_math.hpp"

namespace pt {

constexpr int kPoseInput = 256;
constexpr int kPoseOut = 196;   // 39 x (x y z visibility presence), then the pose score
constexpr int kPosePoints = 33; // the body points; 33..38 are MediaPipe's helper points for the next crop

// BlazePose point numbers (the person's own left / right).
enum PosePoint {
    kNose = 0,
    kLeftShoulder = 11, kRightShoulder = 12,
    kLeftElbow = 13, kRightElbow = 14,
    kLeftWrist = 15, kRightWrist = 16,
    kLeftHip = 23, kRightHip = 24,
};

struct PoseConfig {
    float hip_below = 3.2f;   // crop centre: this many face heights below the face centre
    float crop = 10.5f;       // crop side, in face heights
    float min_score = 0.5f;   // pose score below which the skeleton is not used
    float nose_on_face = 0.6f;  // the skeleton's nose within this many face heights of the face's nose
};

struct BodyPose {
    bool ok = false;     // a usable skeleton of this face's person
    float score = 0.f;
    float x[kPosePoints], y[kPosePoints];  // frame pixels
    float vis[kPosePoints];   // visible (in the picture, not hidden), 0..1
    float pres[kPosePoints];  // in the picture, 0..1
};

// Where to look for the body of the person with face box (x1, y1, x2, y2).
inline RotRect pose_roi_from_face(float x1, float y1, float x2, float y2, const PoseConfig& c = PoseConfig()) {
    const float fh = y2 - y1;
    return RotRect{(x1 + x2) / 2, (y1 + y2) / 2 + c.hip_below * fh, c.crop * fh, 0.f};
}

inline float sigmoid(float v) { return 1.f / (1.f + std::exp(-v)); }

// Model output (kPoseOut floats) of crop `roi` -> skeleton in frame pixels. ok = score high enough
// (pose_fits_face() decides the rest).
inline void decode_pose(const float* out, const RotRect& roi, int input, BodyPose& p, const PoseConfig& c = PoseConfig()) {
    for (int i = 0; i < kPosePoints; ++i) {
        const float* r = out + 5 * i;
        crop_to_frame(roi, input, r[0], r[1], p.x[i], p.y[i]);
        p.vis[i] = sigmoid(r[3]);
        p.pres[i] = sigmoid(r[4]);
    }
    p.score = out[kPoseOut - 1];
    p.ok = p.score >= c.min_score;
}

// Is this the skeleton of the face's person? Its nose must lie on the face: within nose_on_face face heights
// of the face's own nose point (nx, ny).
inline bool pose_fits_face(const BodyPose& p, float nx, float ny, float face_h, const PoseConfig& c = PoseConfig()) {
    return p.ok && face_h > 0.f && std::hypot(p.x[kNose] - nx, p.y[kNose] - ny) <= c.nose_on_face * face_h;
}

}  // namespace pt

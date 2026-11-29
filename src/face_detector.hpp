// YuNet face detections from models/yunet_<W>x<H>.onnx (scripts/export_face_hand.py). TensorRT runs only the
// model itself; its raw heads come out side by side, one row per anchor (strides 8, 16, 32; each grid row by
// row): cls obj | dx dy dw dh | 5 points (dx, dy). The decoding happens here on the CPU (OpenCV FaceDetectorYN's
// formulas): score = sqrt(cls * obj), centre = (grid + d) * stride, size = exp(d) * stride. It used to run inside
// TensorRT, but TensorRT 8.5 on the robot computed those steps wrongly (correct scores, boxes near 0), and the
// CPU needs well under a millisecond for it.
// Then: score threshold, the best 100, NMS (greedy, IoU) and the way back to frame pixels. Plain C++
// (desktop-testable). Points: right eye, left eye, nose tip, right and left mouth corner, as YuNet orders them.
#pragma once

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <initializer_list>
#include <vector>

#include "preprocess_math.hpp"

namespace pt {

struct Face {
    float x1, y1, x2, y2;  // frame pixels
    float score;
    float pts[10];         // 5 points (x, y), frame pixels
};

inline float iou(float ax1, float ay1, float ax2, float ay2, float bx1, float by1, float bx2, float by2) {
    const float iw = std::max(0.f, std::min(ax2, bx2) - std::max(ax1, bx1));
    const float ih = std::max(0.f, std::min(ay2, by2) - std::max(ay1, by1));
    const float inter = iw * ih;
    const float u = (ax2 - ax1) * (ay2 - ay1) + (bx2 - bx1) * (by2 - by1) - inter;
    return u > 0.f ? inter / u : 0.f;
}

class FaceDecoder {
public:
    static constexpr int kCols = 16, kMaxCandidates = 100;

    // Rows of the model output for an input of in_w x in_h.
    static int rows(int in_w, int in_h) {
        int n = 0;
        for (int s : {8, 16, 32}) n += (in_w / s) * (in_h / s);
        return n;
    }

    // lb: how the frame was put into the model input (its size is the model's); frame_w/h: to clip the boxes.
    FaceDecoder(const Letterbox& lb, int frame_w, int frame_h, float conf = 0.6f, float nms_iou = 0.3f)
        : lb_(lb), fw_(static_cast<float>(frame_w)), fh_(static_cast<float>(frame_h)), conf_(conf), nms_(nms_iou) {
        for (int s : {8, 16, 32}) {
            const int cols = lb.dst_w / s, rws = lb.dst_h / s;
            for (int y = 0; y < rws; ++y)
                for (int x = 0; x < cols; ++x) anchors_.push_back(Anchor{static_cast<float>(s), static_cast<float>(x),
                                                                       static_cast<float>(y)});
        }
    }
    int rows() const { return static_cast<int>(anchors_.size()); }

    void decode(const float* out, std::vector<Face>& faces) const {
        faces.clear();
        cand_.clear();
        for (int i = 0; i < rows(); ++i) {
            const float* r = out + static_cast<size_t>(i) * kCols;
            const float score = std::sqrt(clip01(r[0]) * clip01(r[1]));
            if (score >= conf_) cand_.push_back(Cand{score, i});
        }
        std::stable_sort(cand_.begin(), cand_.end(), [](const Cand& a, const Cand& b) { return a.score > b.score; });
        if (cand_.size() > static_cast<size_t>(kMaxCandidates)) cand_.resize(kMaxCandidates);
        kept_in_.clear();
        for (const Cand& c : cand_) {
            const float* r = out + static_cast<size_t>(c.row) * kCols;
            const Anchor& a = anchors_[static_cast<size_t>(c.row)];
            const float cx = (r[2] + a.gx) * a.s, cy = (r[3] + a.gy) * a.s;
            const float hw = std::exp(r[4]) * a.s * 0.5f, hh = std::exp(r[5]) * a.s * 0.5f;
            const float b[4] = {cx - hw, cy - hh, cx + hw, cy + hh};  // input pixels
            bool keep = true;
            for (const auto& k : kept_in_)
                if (iou(b[0], b[1], b[2], b[3], k.v[0], k.v[1], k.v[2], k.v[3]) > nms_) {
                    keep = false;
                    break;
                }
            if (!keep) continue;
            kept_in_.push_back(Box{{b[0], b[1], b[2], b[3]}});
            Face f;
            f.x1 = clampx(lb_to_frame_x(lb_, b[0]));
            f.y1 = clampy(lb_to_frame_y(lb_, b[1]));
            f.x2 = clampx(lb_to_frame_x(lb_, b[2]));
            f.y2 = clampy(lb_to_frame_y(lb_, b[3]));
            f.score = c.score;
            for (int p = 0; p < 5; ++p) {
                f.pts[2 * p] = lb_to_frame_x(lb_, (r[6 + 2 * p] + a.gx) * a.s);
                f.pts[2 * p + 1] = lb_to_frame_y(lb_, (r[7 + 2 * p] + a.gy) * a.s);
            }
            faces.push_back(f);
        }
    }

private:
    struct Anchor {
        float s, gx, gy;
    };
    struct Cand {
        float score;
        int row;
    };
    struct Box {
        float v[4];
    };
    static float clip01(float v) { return std::min(std::max(v, 0.f), 1.f); }
    float clampx(float x) const { return std::min(std::max(x, 0.f), fw_); }
    float clampy(float y) const { return std::min(std::max(y, 0.f), fh_); }

    Letterbox lb_;
    float fw_, fh_, conf_, nms_;
    std::vector<Anchor> anchors_;
    mutable std::vector<Cand> cand_;
    mutable std::vector<Box> kept_in_;
};

}  // namespace pt

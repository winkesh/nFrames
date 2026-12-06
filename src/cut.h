#pragma once
// cut.h: the scene cut rule of demo.py is_cut() on 120x68 planar B,G,R float thumbnails. Interpolating across a cut, menu
// or teleport gives a ghosted double image, so the real frame is shown instead. Fires on 1) a motion jump far above
// recent motion AND 2) changed colours (hue/saturation histogram correlation < 0.5): a fast camera turn passes 1) but
// keeps its colours. Plain C++, checked against the Python rule on every frame by cut_check.py.
#include <algorithm>
#include <cmath>
#include <deque>
#include <vector>

class CutDetector {
public:
    static constexpr int W = 120, H = 68, N = W * H;

    bool step(const float* t0, const float* t1) {
        double d = 0;
        for (int i = 0; i < 3 * N; ++i) d += std::fabs((double)t1[i] - t0[i]);
        d = d / (3 * N) * 255;
        const double med = recent.empty() ? d : median();
        recent.push_back(d);
        if (recent.size() > 30) recent.pop_front();
        if (!(d > 25 && d > 4 * med + 2)) return false;
        return correlation(hist(t0), hist(t1)) < 0.5;  // only computed on the rare motion jumps
    }

private:
    std::deque<double> recent;  // frame-to-frame motion of the last 30 pairs

    double median() const {
        std::vector<double> v(recent.begin(), recent.end());
        std::sort(v.begin(), v.end());
        const size_t n = v.size();
        return n % 2 ? v[n / 2] : (v[n / 2 - 1] + v[n / 2]) / 2;
    }

    static int u8(float v) { return (int)(std::min(std::max(v, 0.f), 1.f) * 255); }

    // like cv2.calcHist of cv2.cvtColor(BGR2HSV) with 16 hue bins over [0, 180) and 8 saturation bins
    static std::vector<double> hist(const float* t) {
        std::vector<double> h(16 * 8);
        for (int i = 0; i < N; ++i) {
            const int b = u8(t[i]), g = u8(t[N + i]), r = u8(t[2 * N + i]);
            const int v = std::max({b, g, r}), diff = v - std::min({b, g, r});
            const int s = v ? (int)std::lround(255.0 * diff / v) : 0;
            int hue = 0;
            if (diff) {
                const int x = v == r ? g - b : v == g ? b - r + 2 * diff : r - g + 4 * diff;
                hue = (int)std::floor(x * 30.0 / diff + 0.5);
                if (hue < 0) hue += 180;
            }
            ++h[std::min(hue * 16 / 180, 15) * 8 + s / 32];
        }
        return h;
    }

    static double correlation(const std::vector<double>& a, const std::vector<double>& b) {  // cv2.HISTCMP_CORREL
        double ma = 0, mb = 0;
        for (size_t i = 0; i < a.size(); ++i) ma += a[i], mb += b[i];
        ma /= a.size(), mb /= b.size();
        double ab = 0, aa = 0, bb = 0;
        for (size_t i = 0; i < a.size(); ++i) {
            ab += (a[i] - ma) * (b[i] - mb);
            aa += (a[i] - ma) * (a[i] - ma);
            bb += (b[i] - mb) * (b[i] - mb);
        }
        const double denom = std::sqrt(aa * bb);
        return denom > 1e-12 ? ab / denom : 1;
    }
};

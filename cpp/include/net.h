// Author: @nnn112358
// Chibi-TTS_ncnn の chibi.h・text.cpp・vocoder.cpp（のコピー）をそのまま使うための、ncnn の <net.h> の代わり。
// Net は LibTorch の TorchScript モジュール、Mat は行列の参照（データは持たない）。
#pragma once
#include <torch/script.h>

namespace ncnn {
struct Net { mutable torch::jit::Module module; };
struct Mat {
    Mat() = default;
    Mat(int w, int h, const float *data) : w(w), h(h), data(data) {}
    const float *row(int y) const { return data + (size_t)y * w; }
    int w = 0, h = 0;
    const float *data = nullptr;
};
}  // namespace ncnn

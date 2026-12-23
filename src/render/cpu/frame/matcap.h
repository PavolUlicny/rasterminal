#pragma once

#include "src/render/cpu/kernels.h"

#include <vector>

namespace render::cpu
{
    // The Solid style's matcap (ShadeFrame::matcap) as `kernels` computes it, each value rounded to
    // the nearest half float, ties to even, as the GPU stores it.
    [[nodiscard]] std::vector<float> matcap_image(const Kernels &kernels);
} // namespace render::cpu

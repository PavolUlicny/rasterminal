#pragma once

// Builds the CPU backdrop's mips, for tests that call the kernel by hand.

#include "src/render/backdrop.h"
#include "src/render/cpu/data/frame.h"
#include "src/render/cpu/data/scratch.h"
#include "src/render/cpu/kernels.h"

#include <algorithm>
#include <cstdint>
#include <limits>
#include <vector>

namespace render::cpu::checks
{
    // Fills level `level` of `layout` in `texels` from the level below through `kernels`, `rows`
    // rows a call, each with a scratch that holds nothing of the calls before.
    inline void
    build_mip(const Kernels &kernels, uint32_t *texels, const BackdropLayout &layout, uint32_t level, uint32_t rows)
    {
        const Backdrop backdrop{ .texels = texels, .levels = layout.levels };
        const BackdropLevel &target = layout.levels.at(level);
        for (uint32_t y = 0; y < target.height; y += rows)
        {
            std::vector<float> scratch(MipScratch::floats_for(target.width), std::numeric_limits<float>::quiet_NaN());
            kernels.backdrop_mip_rows(
                backdrop, level, y, std::min(y + rows, target.height), { .floats = scratch.data() }
            );
        }
    }
} // namespace render::cpu::checks

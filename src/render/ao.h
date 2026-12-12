#pragma once

// The ambient occlusion pass's per-pixel noise and slice directions (PLAN 5.7), computed once on
// the host so the CPU and GPU backends walk the same slices. The noise is a fixed 4x4 pattern, which
// the denoiser's 5x5 kernel (weights 0.5, 1, 1, 1, 0.5 per axis) averages out exactly; the formulas
// both backends evaluate per pixel are in src/render/shaders/shared/ao.slang.

#include <array>
#include <cstdint>
#include <vector>

namespace render
{
    // The main pass's slices per pixel and steps per side of a slice, the same in both backends.
    inline constexpr uint32_t AO_SLICES = 2;
    inline constexpr uint32_t AO_STEPS = 4;

    inline constexpr uint32_t AO_NOISE_SIZE = 4;
    inline constexpr uint32_t AO_NOISE_COUNT = AO_NOISE_SIZE * AO_NOISE_SIZE;

    // A pixel's place in the pattern, 0 to AO_NOISE_COUNT - 1: XeGTAO's Hilbert curve index over
    // the 4x4 tile, so neighboring pixels sit far apart along the sequence.
    [[nodiscard]] uint32_t ao_noise_index(uint32_t x, uint32_t y);

    // XeGTAO's R2 sequence at a noise index: the slice noise, which turns the pixel's slices, and the
    // sample noise, which jitters its steps (ao_step_share). Both in [0, 1).
    [[nodiscard]] std::array<float, 2> ao_noise(uint32_t index);

    // Screen-space slice directions (cos phi, sin phi) with phi = (slice + slice noise) / slices * pi,
    // for every noise index and slice: entry index * slices + slice. Screen y points down, so a
    // backend steps by (cos phi, -sin phi) in pixels, as XeGTAO does.
    [[nodiscard]] std::vector<std::array<float, 2>> ao_directions(uint32_t slices);
} // namespace render

#pragma once

// What the ambient occlusion kernels read and write.

#include "src/render/cpu/data/tile.h"

#include <cstddef>
#include <cstdint>

namespace render::cpu
{
    // The AO planes hold full rows of tiles, with AO_MARGIN columns on both sides that never hold a
    // surface, so the denoiser reads its 5 x 5 neighbors without a column check.
    inline constexpr uint32_t AO_MARGIN = MAX_LANES;
    // The most slices the AO kernels walk.
    inline constexpr uint32_t AO_MAX_SLICES = 4;

    // What the AO kernels read and write in one frame.
    struct AoFrame
    {
        // Full-frame planes, render pixel (x, y) at y * stride + AO_MARGIN + x: the reverse-Z
        // depth of the visibility raster (0 where nothing is drawn), the view-space normal as
        // ao_oct_encode's two int16 (x in the low half), and the main pass's 8-bit visibility.
        float *depth = nullptr;
        uint32_t *normal = nullptr;
        uint8_t *raw = nullptr;
        size_t stride = 0;
        uint32_t width = 0; // render pixels
        uint32_t height = 0;
        float ndc_x = 0.0f; // as FrameInputs
        float ndc_y = 0.0f;
        float view_rows[3][3] = {};          // camera-relative world to view space, row-major
        float inverse_projection[4][4] = {}; // row-major
        float projection_x = 1.0f;           // the projection's x scale, P[0][0]
        float radius = 0.0f;                 // frame::FrameDesc::ao_radius
        bool orthographic = false;
        uint32_t slices = 0; // at most AO_MAX_SLICES
        uint32_t steps = 0;
        // Per row of the noise pattern (y % AO_NOISE_SIZE) and lane of a run that starts at a
        // multiple of MAX_LANES pixels, whose x % AO_NOISE_SIZE is the lane's: the sample noise and each
        // slice's direction (ao_noise and ao_directions in src/render/ao.h).
        alignas(sizeof(float) * MAX_LANES) float sample_noise[4][MAX_LANES] = {};
        alignas(sizeof(float) * MAX_LANES) float slice_cos[4][AO_MAX_SLICES][MAX_LANES] = {};
        alignas(sizeof(float) * MAX_LANES) float slice_sin[4][AO_MAX_SLICES][MAX_LANES] = {};
    };
    // The denoise's scratch: the view-space position and raw code of each pixel of a tile and the
    // AO_HALO pixels around it, as four planes of AO_HALO_SIZE rows of AO_HALO_STRIDE floats. The
    // stride holds whole runs of any level's lanes.
    inline constexpr uint32_t AO_HALO = 2;
    inline constexpr uint32_t AO_HALO_SIZE = TILE_SIZE + (2 * AO_HALO);
    inline constexpr uint32_t AO_HALO_STRIDE = (AO_HALO_SIZE + MAX_LANES - 1) / MAX_LANES * MAX_LANES;
    inline constexpr size_t AO_HALO_FLOATS = size_t{ 4 } * AO_HALO_STRIDE * AO_HALO_SIZE;
    // A row of the halo reads at most this far past the tile's own columns.
    static_assert(AO_HALO_STRIDE - AO_HALO - TILE_SIZE <= AO_MARGIN);
} // namespace render::cpu

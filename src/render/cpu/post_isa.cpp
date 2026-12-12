// The output passes (PLAN 5.9 and 5.10; tasks/4.7-aa-common.md 3.2 to 3.5): each tile's block
// average after its composite, then after every tile the blocks across tile edges and FXAA with the
// dither and quantize. Compiled once per CPU level like shade_isa.cpp, and apart from it so these
// kernels do not shift GCC's inlining in shade_tile; kernels_isa.cpp's table exports them. Each
// pass runs 8 output pixels per vector, FXAA along a row.

#include "src/render/background.h"
#include "src/render/cpu/isa.h"
#include "src/render/cpu/raster.h"
#include "src/render/cpu/shading.h"

#include <array>
#include <bit> // IWYU pragma: keep (post_isa.h uses it inside the level namespace)
#include <cstddef>
#include <cstdint>
#include <cstring>

#include "src/render/cpu/isa_begin.h"

namespace render::cpu::RASTERMINAL_ISA
{
#include "src/render/cpu/simd/simd.h"

#include "src/render/cpu/shared_math.h"

#include "src/render/cpu/post_isa.h"

    namespace
    {
        using simd::f32x8;
        using simd::i32x8;
        using simd::m32x8;
        using wide::real3;

        alignas(32) constexpr int32_t lane_index[8] = { 0, 1, 2, 3, 4, 5, 6, 7 };

        // Encoded color from an encoded word (3.1).
        real3 decode(const i32x8 &word) noexcept
        {
            return { simd::to_f32(word & 0x7ff) / 2047.0f, simd::to_f32((word >> 11) & 0x7ff) / 2047.0f,
                     simd::to_f32((word >> 22) & 0x3ff) / 1023.0f };
        }

        f32x8 luma(const i32x8 &word) noexcept
        {
            const real3 c = decode(word);
            return wide::fxaa_luma(c.x, c.y, c.z);
        }

        i32x8 clamp(const i32x8 &v, int32_t last) noexcept
        {
            return simd::min(simd::max(v, i32x8(0)), i32x8(last));
        }

        // The words of row y at columns x, which clamp to the image as FXAA's sampler does; y is
        // inside it. A run inside the image loads them.
        i32x8 row_words(const Output &o, uint32_t y, int32_t x0, const i32x8 &x) noexcept
        {
            const int32_t *row = o.encoded + (size_t{ y } * o.width);
            if (x0 >= 0 && static_cast<uint32_t>(x0) + 8 <= o.width)
            {
                return simd::loadu(row + x0);
            }
            return simd::gather(row, clamp(x, static_cast<int32_t>(o.width) - 1));
        }

        // The luma FXAA fetches at (hx / 2, hy / 2) texels, a center or halfway between two along
        // either axis: the mean of 1, 2 or 4 texels in 3.3's order, written as four, which gives
        // the same bits since doubling and halving are exact.
        f32x8 fetch(const Output &o, const i32x8 &hx, const i32x8 &hy) noexcept
        {
            const int32_t *words = o.encoded;
            const auto last_x = static_cast<int32_t>(o.width) - 1;
            const auto last_y = static_cast<int32_t>(o.height) - 1;
            const i32x8 x0 = clamp(hx >> 1, last_x);
            const i32x8 x1 = clamp((hx + 1) >> 1, last_x);
            const i32x8 row0 = clamp(hy >> 1, last_y) * static_cast<int32_t>(o.width);
            const i32x8 row1 = clamp((hy + 1) >> 1, last_y) * static_cast<int32_t>(o.width);
            const f32x8 a = luma(simd::gather(words, row0 + x0));
            const f32x8 b = luma(simd::gather(words, row0 + x1));
            const f32x8 c = luma(simd::gather(words, row1 + x0));
            const f32x8 d = luma(simd::gather(words, row1 + x1));
            return ((a + b) + (c + d)) * 0.25f;
        }

        // The texel lumas of an output tile and the pixel around it, row r and column q holding
        // texel (x - 1 + q, y - 1 + r) of the tile at (x, y), clamped to the image.
        constexpr uint32_t LUMA_STRIDE = TILE_SIZE + 8;
        constexpr uint32_t LUMA_ROWS = TILE_SIZE + 2;
        static_assert(LUMA_STRIDE % 8 == 0 && LUMA_STRIDE >= TILE_SIZE + 2);

        // RGBA8 pixels from encoded color and alpha codes, dithered with the noise under the run
        // at (x0, y) when Output::noise is set; x0 is a multiple of 8.
        i32x8 quantize(const Output &o, uint32_t x0, uint32_t y, const real3 &e, const i32x8 &alpha) noexcept
        {
            if (o.noise == nullptr)
            {
                return post::pack(
                    simd::trunc_to_i32(wide::unorm8_code(e.x)), simd::trunc_to_i32(wide::unorm8_code(e.y)),
                    simd::trunc_to_i32(wide::unorm8_code(e.z)), alpha
                );
            }
            const i32x8 texels = simd::loadu(o.noise + (size_t{ y % NOISE_SIZE } * NOISE_SIZE) + (x0 % NOISE_SIZE));
            const auto channel = [&](const f32x8 &value, int shift)
            { return simd::trunc_to_i32(wide::dither_code(value, post::noise_channel(texels, shift))); };
            return post::pack(channel(e.x, 0), channel(e.y, 8), channel(e.z, 16), alpha);
        }

        // FXAA on the lanes of `edge`, pixels (x, y) whose range is not 0 (3.4), from their
        // neighbors' lumas; other lanes keep `center`.
        real3 fxaa_run(
            const Output &o,
            const i32x8 &x,
            uint32_t y,
            const m32x8 &edge,
            const real3 &center,
            const std::array<f32x8, 9> &l,
            const f32x8 &range
        ) noexcept
        {
            const f32x8 &nw = l[0];
            const f32x8 &n = l[1];
            const f32x8 &ne = l[2];
            const f32x8 &w = l[3];
            const f32x8 &m = l[4];
            const f32x8 &e = l[5];
            const f32x8 &sw = l[6];
            const f32x8 &s = l[7];
            const f32x8 &se = l[8];
            const m32x8 horizontal = wide::fxaa_orientation(m, n, s, e, w, nw, ne, sw, se) >= 0.0f;
            const f32x8 subpixel = wide::fxaa_subpixel(m, n, s, e, w, nw, ne, sw, se, range);
            const f32x8 pn = simd::select(horizontal, n, w);
            const f32x8 ps = simd::select(horizontal, s, e);
            const f32x8 gradient_n = pn - m;
            const f32x8 gradient_s = ps - m;
            const m32x8 pair_n = simd::abs(gradient_n) >= simd::abs(gradient_s);
            const f32x8 gradient = simd::max(simd::abs(gradient_n), simd::abs(gradient_s));
            const f32x8 pair = simd::select(pair_n, pn, ps);
            const i32x8 side = simd::select(pair_n, i32x8(-1), i32x8(1));
            const f32x8 half = (m + pair) * 0.5f;
            const f32x8 threshold = gradient * 0.25f;
            const f32x8 center_luma = m - half;

            // Positions in half texels: along the edge from the center at 2 u, across it at side.
            const i32x8 x2 = x + x;
            const i32x8 y2(static_cast<int32_t>(2 * y));
            const auto end_at = [&](const f32x8 &u)
            {
                const i32x8 along = simd::trunc_to_i32(u + u);
                const i32x8 hx = x2 + simd::select(horizontal, along, side);
                const i32x8 hy = y2 + simd::select(horizontal, side, along);
                return fetch(o, hx, hy) - half;
            };
            f32x8 u_n(-wide::FXAA_STEP_0);
            f32x8 u_p(wide::FXAA_STEP_0);
            f32x8 end_n = end_at(u_n);
            f32x8 end_p = end_at(u_p);
            // Lanes outside `edge` count as done from the start.
            m32x8 done_n = (simd::abs(end_n) >= threshold) | ~edge;
            m32x8 done_p = (simd::abs(end_p) >= threshold) | ~edge;
            const std::array<float, 4> steps = { wide::FXAA_STEP_1, wide::FXAA_STEP_2, wide::FXAA_STEP_3,
                                                 wide::FXAA_STEP_4 };
            for (size_t k = 0; k < steps.size(); ++k)
            {
                u_n = simd::select(done_n, u_n, u_n - steps.at(k));
                u_p = simd::select(done_p, u_p, u_p + steps.at(k));
                if (simd::all(done_n & done_p) || k + 1 == steps.size())
                {
                    break;
                }
                if (!simd::all(done_n))
                {
                    end_n = simd::select(done_n, end_n, end_at(u_n));
                    done_n = done_n | (simd::abs(end_n) >= threshold);
                }
                if (!simd::all(done_p))
                {
                    end_p = simd::select(done_p, end_p, end_at(u_p));
                    done_p = done_p | (simd::abs(end_p) >= threshold);
                }
            }
            const f32x8 offset = wide::fxaa_offset(-u_n, u_p, end_n, end_p, center_luma, subpixel);

            // The neighbor across the edge on `side`, clamped to the image.
            const i32x8 nx = clamp(x + simd::select(horizontal, i32x8(0), side), static_cast<int32_t>(o.width) - 1);
            const i32x8 ny = clamp(
                i32x8(static_cast<int32_t>(y)) + simd::select(horizontal, side, i32x8(0)),
                static_cast<int32_t>(o.height) - 1
            );
            const real3 across = decode(simd::gather(o.encoded, (ny * static_cast<int32_t>(o.width)) + nx));
            const real3 blended = center + ((across - center) * offset);
            return wide::select(edge, blended, center);
        }
    } // namespace

    namespace
    {
        // The planes average_tile reads: r, g and b, then alpha when transparent.
        struct SamplePlanes
        {
            std::array<const float *, 4> plane;
            uint32_t channels;
        };

        SamplePlanes sample_planes(const ShadeFrame &f, const TileRadiance &samples) noexcept
        {
            const bool transparent = f.background.mode == BackgroundMode::Transparent;
            return { { samples.r, samples.g, samples.b, samples.tr }, transparent ? 4U : 3U };
        }

        // The samples of the tile's part of the seam blocks in render columns [x_begin, x_end) and
        // rows [y_begin, y_end), into seam column (row false) or row `seam`. Factor SEAM_FACTOR
        // only.
        void copy_seam(
            const ShadeFrame &f,
            const TileJob &tile,
            const SamplePlanes &samples,
            uint32_t seam,
            bool row,
            uint32_t x_begin,
            uint32_t x_end,
            uint32_t y_begin,
            uint32_t y_end
        ) noexcept
        {
            const Output &o = f.output;
            float *base = row ? o.seam_rows : o.seam_columns;
            const size_t stride = row ? o.row_stride : o.column_stride;
            for (uint32_t c = 0; c < samples.channels; ++c)
            {
                float *planes = base + ((((size_t{ seam } * samples.channels) + c) * SEAM_SAMPLES) * stride);
                for (uint32_t y = y_begin; y < y_end; ++y)
                {
                    const float *in = samples.plane.at(c) + (size_t{ y - tile.y } * TILE_SIZE);
                    const uint32_t j = y % SEAM_FACTOR;
                    for (uint32_t x = x_begin; x < x_end; ++x)
                    {
                        const uint32_t k = (j * SEAM_FACTOR) + (x % SEAM_FACTOR);
                        const uint32_t block = row ? x / SEAM_FACTOR : y / SEAM_FACTOR;
                        planes[(k * stride) + block] = in[x - tile.x];
                    }
                }
            }
        }

        // The blocks of output rows [by0, by1) and columns [bx0, bx1), which lie inside the tile, 8
        // output pixels of a row at a time, each summed in the order of tasks/4.7-aa-common.md 3.2.
        template <uint32_t N>
        void average_blocks(
            const ShadeFrame &f,
            const TileJob &tile,
            const SamplePlanes &planes,
            uint32_t bx0,
            uint32_t bx1,
            uint32_t by0,
            uint32_t by1
        ) noexcept
        {
            const auto n = static_cast<int32_t>(N);
            const auto tile_x = static_cast<int32_t>(tile.x);
            const auto tile_y = static_cast<int32_t>(tile.y);
            for (uint32_t by = by0; by < by1; ++by)
            {
                const int32_t row = ((static_cast<int32_t>(by) * n) - tile_y) * static_cast<int32_t>(TILE_SIZE);
                for (uint32_t x0 = bx0; x0 < bx1; x0 += 8)
                {
                    const uint32_t count = bx1 - x0 < 8 ? bx1 - x0 : 8;
                    // Lanes past the last block repeat it, so every read stays in the tile.
                    const i32x8 x = simd::min(
                        simd::load(lane_index) + static_cast<int32_t>(x0), i32x8(static_cast<int32_t>(bx1 - 1))
                    );
                    const i32x8 first = (x * n) + (row - tile_x);
                    std::array<f32x8, 4> sums{};
                    sums.fill(f32x8(0.0f));
                    for (int32_t j = 0; j < n; ++j)
                    {
                        const i32x8 at = first + (j * static_cast<int32_t>(TILE_SIZE));
                        for (uint32_t c = 0; c < planes.channels; ++c)
                        {
                            const float *plane = planes.plane.at(c);
                            f32x8 &sum = sums.at(c);
                            if constexpr (N == 1)
                            {
                                sum = sum + simd::loadu(plane + (row - tile_x) + static_cast<int32_t>(x0));
                            }
                            else
                            {
                                for (int32_t i = 0; i + 1 < n; i += 2)
                                {
                                    const simd::Pair<f32x8> pair = simd::gather_pair(plane, at + i);
                                    sum = (sum + pair.first) + pair.second;
                                }
                                if constexpr (N % 2 != 0)
                                {
                                    sum = sum + simd::gather(plane, at + (n - 1));
                                }
                            }
                        }
                    }
                    const post::Finished done = post::finish_blocks(
                        f.output, real3(sums[0], sums[1], sums[2]), sums[3], x, i32x8(static_cast<int32_t>(by))
                    );
                    post::store_row(f.output, x0, by, count, done);
                }
            }
        }
    } // namespace

    // The blocks inside the tile, finished as average_seam finishes the rest, and the tile's part
    // of the blocks across its edges into the seam planes.
    void RASTERMINAL_KERNEL_CALL
    average_tile(const ShadeFrame &f, const TileJob &tile, const TileRadiance &samples) noexcept
    {
        const Output &o = f.output;
        const uint32_t n = o.supersample;
        const SamplePlanes planes = sample_planes(f, samples);
        const uint32_t end_x = tile.x + TILE_SIZE < f.width ? tile.x + TILE_SIZE : f.width;
        const uint32_t end_y = tile.y + TILE_SIZE < f.height ? tile.y + TILE_SIZE : f.height;
        // The render size is a multiple of n, so the last blocks end at end_x and end_y unless a
        // tile edge cuts them.
        const uint32_t bx0 = (tile.x + n - 1) / n;
        const uint32_t bx1 = end_x / n;
        const uint32_t by0 = (tile.y + n - 1) / n;
        const uint32_t by1 = end_y / n;
        switch (n)
        {
        case 1:
            average_blocks<1>(f, tile, planes, bx0, bx1, by0, by1);
            break;
        case 2:
            average_blocks<2>(f, tile, planes, bx0, bx1, by0, by1);
            break;
        case 3:
            average_blocks<3>(f, tile, planes, bx0, bx1, by0, by1);
            break;
        default:
            average_blocks<4>(f, tile, planes, bx0, bx1, by0, by1);
            break;
        }
        if (o.seam_columns == nullptr)
        {
            return;
        }
        // The tile's samples of the blocks across its edges, columns first, so a block on a seam
        // column and a seam row goes to the column (Output).
        const uint32_t edge_x = tile.x / TILE_SIZE;
        const uint32_t edge_y = tile.y / TILE_SIZE;
        if (tile.x % SEAM_FACTOR != 0)
        {
            copy_seam(f, tile, planes, seam_of_edge(edge_x), false, tile.x, bx0 * n, tile.y, end_y);
        }
        if (end_x % SEAM_FACTOR != 0)
        {
            copy_seam(f, tile, planes, seam_of_edge(edge_x + 1), false, bx1 * n, end_x, tile.y, end_y);
        }
        if (tile.y % SEAM_FACTOR != 0)
        {
            copy_seam(f, tile, planes, seam_of_edge(edge_y), true, bx0 * n, bx1 * n, tile.y, by0 * n);
        }
        if (end_y % SEAM_FACTOR != 0)
        {
            copy_seam(f, tile, planes, seam_of_edge(edge_y + 1), true, bx0 * n, bx1 * n, by1 * n, end_y);
        }
    }

    // Sums each block's samples from the seam planes in the order average_tile sums whole blocks,
    // 8 blocks along the seam at a time.
    void RASTERMINAL_KERNEL_CALL average_seam(const Output &o, uint32_t seam, bool row) noexcept
    {
        const uint32_t channels = o.transparent ? 4 : 3;
        const size_t stride = row ? o.row_stride : o.column_stride;
        const float *planes =
            (row ? o.seam_rows : o.seam_columns) + (size_t{ seam } * channels * SEAM_SAMPLES * stride);
        const uint32_t across = (edge_of_seam(seam) * TILE_SIZE) / SEAM_FACTOR;
        const uint32_t blocks = row ? o.width : o.height;
        for (uint32_t b0 = 0; b0 < blocks; b0 += 8)
        {
            const i32x8 b = simd::load(lane_index) + static_cast<int32_t>(b0);
            m32x8 lanes = b < i32x8(static_cast<int32_t>(blocks));
            if (row)
            {
                // The blocks on a seam column are the columns' (Output).
                const i32x8 first = b * static_cast<int32_t>(SEAM_FACTOR);
                const i32x8 tile_mask(static_cast<int32_t>(TILE_SIZE - 1));
                lanes = lanes & (((first + 1) & tile_mask) != i32x8(0)) & (((first + 2) & tile_mask) != i32x8(0));
            }
            const uint32_t active = simd::bitmask(lanes);
            if (active == 0)
            {
                continue;
            }
            std::array<f32x8, 4> sums{};
            sums.fill(f32x8(0.0f));
            for (uint32_t k = 0; k < SEAM_SAMPLES; ++k)
            {
                for (uint32_t c = 0; c < channels; ++c)
                {
                    sums.at(c) =
                        sums.at(c) + simd::loadu(planes + ((((size_t{ c } * SEAM_SAMPLES) + k) * stride) + b0));
                }
            }
            const i32x8 fixed(static_cast<int32_t>(across));
            const i32x8 x = row ? b : fixed;
            const i32x8 y = row ? fixed : b;
            const post::Finished done = post::finish_blocks(o, real3(sums[0], sums[1], sums[2]), sums[3], x, y);
            alignas(32) int32_t words[8];
            alignas(32) int32_t alpha[8];
            simd::store(words, done.word);
            simd::store(alpha, done.alpha);
            for (uint32_t l = 0; l < 8; ++l)
            {
                if ((active & (1U << l)) == 0)
                {
                    continue;
                }
                const uint32_t px = row ? b0 + l : across;
                const uint32_t py = row ? across : b0 + l;
                if (o.encoded == nullptr)
                {
                    std::memcpy(o.pixels + (size_t{ py } * o.stride) + (size_t{ px } * 4), &words[l], 4);
                    continue;
                }
                const size_t at = (size_t{ py } * o.width) + px;
                o.encoded[at] = words[l];
                if (o.alpha != nullptr)
                {
                    o.alpha[at] = static_cast<uint8_t>(alpha[l]);
                }
            }
        }
    }

    // FXAA over the output tile at (x, y) from Output::encoded, which every block's average has
    // filled, then the dither and quantize (3.5) into Output::pixels.
    void RASTERMINAL_KERNEL_CALL fxaa_tile(const Output &o, uint32_t tile_x, uint32_t tile_y) noexcept
    {
        alignas(32) float lumas[LUMA_ROWS][LUMA_STRIDE];
        const auto left = static_cast<int32_t>(tile_x) - 1;
        for (uint32_t r = 0; r < LUMA_ROWS; ++r)
        {
            const uint32_t y = tile_y + r == 0 ? 0 : (tile_y + r - 1 < o.height ? tile_y + r - 1 : o.height - 1);
            for (uint32_t q = 0; q < LUMA_STRIDE; q += 8)
            {
                const auto x0 = left + static_cast<int32_t>(q);
                simd::store(lumas[r] + q, luma(row_words(o, y, x0, simd::load(lane_index) + x0)));
            }
        }
        const uint32_t end_x = tile_x + TILE_SIZE < o.width ? tile_x + TILE_SIZE : o.width;
        const uint32_t end_y = tile_y + TILE_SIZE < o.height ? tile_y + TILE_SIZE : o.height;
        for (uint32_t y = tile_y; y < end_y; ++y)
        {
            const uint32_t r = y - tile_y;
            uint8_t *out_row = o.pixels + (size_t{ y } * o.stride);
            for (uint32_t x0 = tile_x; x0 < end_x; x0 += 8)
            {
                const uint32_t q = x0 - tile_x;
                const uint32_t count = end_x - x0 < 8 ? end_x - x0 : 8;
                const i32x8 x = simd::load(lane_index) + static_cast<int32_t>(x0);
                std::array<f32x8, 9> l{};
                for (uint32_t dy = 0; dy < 3; ++dy)
                {
                    for (uint32_t dx = 0; dx < 3; ++dx)
                    {
                        l.at((dy * 3) + dx) = simd::loadu(lumas[r + dy] + q + dx);
                    }
                }
                const f32x8 range = wide::fxaa_range(l[4], l[1], l[7], l[5], l[3]);
                const m32x8 inside = x < i32x8(static_cast<int32_t>(end_x));
                const m32x8 edge = (range != 0.0f) & inside;
                real3 color = decode(row_words(o, y, static_cast<int32_t>(x0), x));
                if (simd::any(edge))
                {
                    color = fxaa_run(o, x, y, edge, color, l, range);
                }
                i32x8 alpha(255);
                if (o.alpha != nullptr)
                {
                    alignas(32) int32_t codes[8] = {};
                    const uint8_t *in = o.alpha + (size_t{ y } * o.width) + x0;
                    for (uint32_t i = 0; i < count; ++i)
                    {
                        codes[i] = in[i];
                    }
                    alpha = simd::load(codes);
                }
                alignas(32) int32_t pixels[8];
                simd::store(pixels, quantize(o, x0, y, color, alpha));
                std::memcpy(out_row + (size_t{ x0 } * 4), pixels, size_t{ count } * 4);
            }
        }
    }
} // namespace render::cpu::RASTERMINAL_ISA

#include "src/render/cpu/isa_end.h"

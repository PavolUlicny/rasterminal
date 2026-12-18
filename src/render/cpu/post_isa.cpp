// The output passes: each tile's block average after its composite, then after every tile the
// blocks across tile edges and FXAA with the dither and quantize. Compiled once per CPU level like
// shade_isa.cpp, and apart from it so these kernels do not shift GCC's inlining in shade_tile;
// kernels_isa.cpp's table exports them. Each pass runs 8 output pixels per vector, FXAA along a
// row.

#include "src/render/background.h"
#include "src/render/cpu/isa.h"
#include "src/render/cpu/raster.h"
#include "src/render/cpu/shading.h"

#include <algorithm>
#include <array>
#include <bit> // IWYU pragma: keep (post_isa.h uses it inside the level namespace)
#include <cstddef>
#include <cstdint>
#include <cstring>

#if defined(_MSC_VER) && defined(_M_ARM64)
#include <intrin.h> // __prefetch
#endif

#include "src/render/cpu/isa_begin.h"

// Arrays here index with [] rather than at(): where the compiler cannot prove an index in range,
// libc++ keeps at()'s throw helper as a weak symbol outside the level's namespace, which
// tools/check_isa_objects.py rejects.

// For the helpers GCC keeps out of line although the call costs; each use says why.
#if defined(_MSC_VER) && !defined(__clang__)
#define RASTERMINAL_POST_INLINE __forceinline
#else
#define RASTERMINAL_POST_INLINE inline __attribute__((always_inline))
#endif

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

        // The noise texels under output pixels (x, y).
        simd::i32x8 noise_at(const int32_t *noise, const simd::i32x8 &x, const simd::i32x8 &y) noexcept
        {
            static_assert(NOISE_SIZE == 64);
            return simd::gather(noise, ((y & 63) << 6) | (x & 63));
        }

        // An averaged block's encoded output: FXAA off, its RGBA8 pixel; on, its encoded word, with
        // its alpha code beside it.
        struct Finished
        {
            simd::i32x8 word;
            simd::i32x8 alpha;
        };

        // Finishes the blocks of output pixels (x, y) from the sums of their samples, added row by
        // row and left to right within a row: display color, or premultiplied color and coverage
        // when transparent. Inlined by force: the call per run of 8 pixels, with its vector
        // arguments through memory, costs a third of the N = 1 average.
        RASTERMINAL_POST_INLINE Finished finish_blocks(
            const Output &o,
            const wide::real3 &sum,
            const simd::f32x8 &sum_alpha,
            const simd::i32x8 &x,
            const simd::i32x8 &y
        ) noexcept
        {
            const simd::f32x8 scale(1.0f / static_cast<float>(o.supersample * o.supersample));
            wide::real3 color = sum * scale;
            simd::i32x8 alpha(255);
            if (o.transparent)
            {
                const simd::f32x8 mean = sum_alpha * scale;
                const simd::m32x8 visible = mean >= (1.0f / 255.0f);
                const simd::f32x8 divisor = simd::select(visible, sum_alpha, simd::f32x8(1.0f));
                color = wide::select(visible, sum / divisor, wide::real3(0.0f));
                alpha = simd::trunc_to_i32(
                    simd::select(visible, wide::floor((wide::saturate(mean) * 255.0f) + 0.5f), simd::f32x8(0.0f))
                );
            }
            if (o.encoded != nullptr)
            {
                return { post::encoded_word(o, color), alpha };
            }
            if (o.noise == nullptr)
            {
                return { post::pack(
                             post::encode_unorm8(o.encode_table, color.x), post::encode_unorm8(o.encode_table, color.y),
                             post::encode_unorm8(o.encode_table, color.z), alpha
                         ),
                         alpha };
            }
            const simd::i32x8 texels = noise_at(o.noise, x, y);
            const auto channel = [&](const simd::f32x8 &value, int shift)
            { return simd::trunc_to_i32(wide::encode_unorm8_dithered(value, post::noise_channel(texels, shift))); };
            return { post::pack(channel(color.x, 0), channel(color.y, 8), channel(color.z, 16), alpha), alpha };
        }

        // The first `count` of 8 words to `out`. A constant size for full runs keeps the copy a vector
        // move.
        void copy_run(void *out, const int32_t *words, uint32_t count) noexcept
        {
            if (count == 8)
            {
                std::memcpy(out, words, 8 * sizeof(int32_t));
            }
            else
            {
                std::memcpy(out, words, size_t{ count } * sizeof(int32_t));
            }
        }

        // Stores the first `count` lanes of `finished` at output pixels x0 to x0 + count - 1 of row y:
        // pixels without FXAA, the encoded and alpha planes with it.
        void store_row(const Output &o, uint32_t x0, uint32_t y, uint32_t count, const Finished &finished) noexcept
        {
            alignas(32) int32_t words[8];
            simd::store(words, finished.word);
            if (o.encoded == nullptr)
            {
                copy_run(o.pixels + (size_t{ y } * o.stride) + (size_t{ x0 } * 4), words, count);
                return;
            }
            copy_run(o.encoded + (size_t{ y } * o.width) + x0, words, count);
            if (o.alpha != nullptr)
            {
                alignas(32) int32_t alpha[8];
                simd::store(alpha, finished.alpha);
                uint8_t *out = o.alpha + (size_t{ y } * o.width) + x0;
                for (uint32_t l = 0; l < count; ++l)
                {
                    out[l] = static_cast<uint8_t>(alpha[l]);
                }
            }
        }

        alignas(32) constexpr int32_t lane_index[8] = { 0, 1, 2, 3, 4, 5, 6, 7 };

        // A field's code over its top, x / 2047 or x / 1023, without a division: x / 2048 (x / 1024)
        // is exact, and the rounded remainder x (1 / 2047 - 1 / 2048) is small enough that the sum
        // rounds as the quotient does, for every code of the field.
        struct FieldScale
        {
            int32_t top;
            float high;
            float low;
        };
        constexpr FieldScale RG_SCALE = { .top = 2047, .high = 0x1p-11f, .low = 0x1.002004p-22f };
        constexpr FieldScale B_SCALE = { .top = 1023, .high = 0x1p-10f, .low = 0x1.00401p-20f };

        constexpr bool scales_exactly(const FieldScale &s) noexcept
        {
            for (int32_t code = 0; code <= s.top; ++code)
            {
                const auto x = static_cast<float>(code);
                if ((x * s.high) + (x * s.low) != x / static_cast<float>(s.top))
                {
                    return false;
                }
            }
            return true;
        }
        static_assert(scales_exactly(RG_SCALE) && scales_exactly(B_SCALE));

        f32x8 field_value(const i32x8 &code, const FieldScale &s) noexcept
        {
            const f32x8 x = simd::to_f32(code);
            return (x * s.high) + (x * s.low);
        }

        // Encoded color from an encoded word.
        real3 decode(const i32x8 &word) noexcept
        {
            return { field_value(word & 0x7ff, RG_SCALE), field_value((word >> 11) & 0x7ff, RG_SCALE),
                     field_value((word >> 22) & 0x3ff, B_SCALE) };
        }

        i32x8 clamp(const i32x8 &v, int32_t last) noexcept
        {
            return simd::min(simd::max(v, i32x8(0)), i32x8(last));
        }

        // The words of a row of the encoded plane at columns x0 to x0 + 7, which clamp to the image
        // as FXAA's sampler does. A run inside the image loads them.
        i32x8 row_words(const Output &o, const int32_t *row, int32_t x0) noexcept
        {
            if (x0 >= 0 && static_cast<uint32_t>(x0) + 8 <= o.width)
            {
                return simd::loadu(row + x0);
            }
            return simd::gather(row, clamp(simd::load(lane_index) + x0, static_cast<int32_t>(o.width) - 1));
        }

        // The texel lumas FXAA reads for an output tile: row r and column q hold texel
        // (x - LUMA_HALO + q, y - LUMA_HALO + r) of the tile at (x, y), clamped to the image. The
        // core, every texel within one of the tile, fills first; the end search reads up to
        // LUMA_HALO texels along the edge, and the arms beyond the core fill when it first does.
        constexpr uint32_t LUMA_HALO = 9;
        constexpr uint32_t LUMA_ROWS = TILE_SIZE + (2 * LUMA_HALO);
        constexpr uint32_t LUMA_STRIDE = 56;
        // Rows and columns [LUMA_CORE, LUMA_CORE_END) are the core, filled in runs of 8 columns.
        constexpr uint32_t LUMA_CORE = LUMA_HALO - 1;
        constexpr uint32_t LUMA_CORE_END = LUMA_HALO + TILE_SIZE + 1;
        constexpr uint32_t LUMA_CORE_RUNS = 5;
        static_assert(LUMA_CORE % 8 == 0 && LUMA_CORE + (8 * LUMA_CORE_RUNS) >= LUMA_CORE_END);
        // One run of 8 columns right of the core, reaching the farthest texel a run of 8 lanes
        // fetches.
        static_assert(
            LUMA_STRIDE == LUMA_CORE + (8 * LUMA_CORE_RUNS) + 8 && LUMA_STRIDE >= TILE_SIZE + (2 * LUMA_HALO)
        );
        // The core's last column and row relative to the tile; its first are -1.
        constexpr auto LUMA_CORE_LAST_X = static_cast<int32_t>(LUMA_CORE + (8 * LUMA_CORE_RUNS) - 1 - LUMA_HALO);
        constexpr auto LUMA_CORE_LAST_Y = static_cast<int32_t>(LUMA_CORE_END - 1 - LUMA_HALO);

        constexpr uint32_t ARM_LEFT = 1;   // columns [0, LUMA_CORE) of the core's rows
        constexpr uint32_t ARM_RIGHT = 2;  // columns [LUMA_CORE + 8 LUMA_CORE_RUNS, LUMA_STRIDE) of the core's rows
        constexpr uint32_t ARM_TOP = 4;    // rows [0, LUMA_CORE) of the core's columns
        constexpr uint32_t ARM_BOTTOM = 8; // rows [LUMA_CORE_END, LUMA_ROWS) of the core's columns

        // The core's decoded colors, row r and column q of the core at (r * LUMA_CORE_STRIDE + q).
        constexpr uint32_t LUMA_CORE_ROWS = LUMA_CORE_END - LUMA_CORE;
        constexpr uint32_t LUMA_CORE_STRIDE = 8 * LUMA_CORE_RUNS;

        // The planes stay uninitialized: fill_lumas writes every part FXAA reads before it reads it.
        // NOLINTBEGIN(cppcoreguidelines-pro-type-member-init,hicpp-member-init)
#ifdef _MSC_VER
#pragma warning(push)
// MSVC warns that the planes' alignment for vector loads pads the struct, which costs nothing here.
#pragma warning(disable : 4324)
#endif
        struct LumaTile
        {
            alignas(32) float luma[LUMA_ROWS * LUMA_STRIDE];
            alignas(32) float color[3][LUMA_CORE_ROWS * LUMA_CORE_STRIDE];
            int32_t left = 0; // the image texel of column 0 and row 0
            int32_t top = 0;
            uint32_t arms = 0; // the arms filled
        };
#ifdef _MSC_VER
#pragma warning(pop)
#endif
        // NOLINTEND(cppcoreguidelines-pro-type-member-init,hicpp-member-init)

        // The row of encoded words at y clamped to the image.
        const int32_t *clamped_row(const Output &o, int32_t y) noexcept
        {
            const auto last = static_cast<int32_t>(o.height) - 1;
            return o.encoded + (size_t{ static_cast<uint32_t>(y < 0 ? 0 : (y < last ? y : last)) } * o.width);
        }

        // Runs [run0, run1) of 8 columns of `tile`'s rows [row0, row1), and their decoded colors
        // with `core`. cppcheck misses the writes simd::store makes through the tile's arrays.
        void fill_lumas(
            const Output &o,
            // cppcheck-suppress constParameterReference
            LumaTile &tile,
            uint32_t row0,
            uint32_t row1,
            uint32_t run0,
            uint32_t run1,
            bool core
        ) noexcept
        {
            for (uint32_t r = row0; r < row1; ++r)
            {
                const int32_t *row = clamped_row(o, tile.top + static_cast<int32_t>(r));
                for (uint32_t run = run0; run < run1; ++run)
                {
                    const real3 c = decode(row_words(o, row, tile.left + static_cast<int32_t>(8 * run)));
                    simd::store(
                        tile.luma + (size_t{ r } * LUMA_STRIDE) + (size_t{ 8 } * run), wide::fxaa_luma(c.x, c.y, c.z)
                    );
                    if (core)
                    {
                        const size_t i = (size_t{ r - LUMA_CORE } * LUMA_CORE_STRIDE) + (size_t{ 8 } * run) - LUMA_CORE;
                        simd::store(tile.color[0] + i, c.x);
                        simd::store(tile.color[1] + i, c.y);
                        simd::store(tile.color[2] + i, c.z);
                    }
                }
            }
        }

        // A hint to start loading the cache line at `p`. A compiler without one skips it.
        void prefetch(const void *p) noexcept
        {
#if defined(__GNUC__) || defined(__clang__)
            __builtin_prefetch(p);
#elif defined(_M_X64) || defined(_M_IX86)
            _mm_prefetch(static_cast<const char *>(p), _MM_HINT_T0);
#elif defined(_M_ARM64)
            __prefetch(p);
#else
            static_cast<void>(p);
#endif
        }

        // Starts loading the encoded words of `tile`'s core, so that the misses on its rows, a plane
        // row apart, overlap rather than come about a row at a time as the fill reaches them.
        void prefetch_core(const Output &o, const LumaTile &tile) noexcept
        {
            const auto last = static_cast<int32_t>(o.width) - 1;
            const int32_t first = std::max(tile.left + static_cast<int32_t>(LUMA_CORE), 0);
            const int32_t end = std::min(tile.left + static_cast<int32_t>(LUMA_CORE + (8 * LUMA_CORE_RUNS)) - 1, last);
            for (uint32_t r = LUMA_CORE; r < LUMA_CORE_END; ++r)
            {
                const int32_t *row = clamped_row(o, tile.top + static_cast<int32_t>(r));
                for (int32_t x = first; x < end; x += 16)
                {
                    prefetch(row + x);
                }
                prefetch(row + end);
            }
        }

        // The decoded colors of the core at (dy, dx) from each lane's pixel at row r and column q
        // of the tile.
        real3 core_color(const LumaTile &tile, uint32_t q, uint32_t r, int32_t dy, int32_t dx) noexcept
        {
            const ptrdiff_t i = ((static_cast<ptrdiff_t>(r) + 1 + dy) * static_cast<ptrdiff_t>(LUMA_CORE_STRIDE)) +
                                static_cast<ptrdiff_t>(q) + 1 + dx;
            return { simd::loadu(tile.color[0] + i), simd::loadu(tile.color[1] + i), simd::loadu(tile.color[2] + i) };
        }

        // Fills the arms of `need` that `tile` lacks.
        void fill_arms(const Output &o, LumaTile &tile, uint32_t need) noexcept
        {
            const uint32_t missing = need & ~tile.arms;
            if (missing == 0)
            {
                return;
            }
            constexpr uint32_t core_run = LUMA_CORE / 8;
            if ((missing & ARM_LEFT) != 0)
            {
                fill_lumas(o, tile, LUMA_CORE, LUMA_CORE_END, 0, core_run, false);
            }
            if ((missing & ARM_RIGHT) != 0)
            {
                fill_lumas(o, tile, LUMA_CORE, LUMA_CORE_END, core_run + LUMA_CORE_RUNS, LUMA_STRIDE / 8, false);
            }
            if ((missing & ARM_TOP) != 0)
            {
                fill_lumas(o, tile, 0, LUMA_CORE, core_run, core_run + LUMA_CORE_RUNS, false);
            }
            if ((missing & ARM_BOTTOM) != 0)
            {
                fill_lumas(o, tile, LUMA_CORE_END, LUMA_ROWS, core_run, core_run + LUMA_CORE_RUNS, false);
            }
            tile.arms |= missing;
        }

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

        // quantize for colors decode gave, which lie in [0, 1]: there saturate and the clamp to 255
        // change nothing, and the floor of the non-negative sum is its truncation.
        i32x8 quantize_decoded(const Output &o, uint32_t x0, uint32_t y, const real3 &e, const i32x8 &alpha) noexcept
        {
            if (o.noise == nullptr)
            {
                const auto channel = [](const f32x8 &value) { return simd::trunc_to_i32((value * 255.0f) + 0.5f); };
                return post::pack(channel(e.x), channel(e.y), channel(e.z), alpha);
            }
            const i32x8 texels = simd::loadu(o.noise + (size_t{ y % NOISE_SIZE } * NOISE_SIZE) + (x0 % NOISE_SIZE));
            const auto channel = [&](const f32x8 &value, int shift)
            {
                const f32x8 n = (post::noise_channel(texels, shift) + 0.5f) * 0.00390625f;
                return simd::trunc_to_i32((value * 255.0f) + n);
            };
            return post::pack(channel(e.x, 0), channel(e.y, 8), channel(e.z, 16), alpha);
        }

        // FXAA on the lanes of `edge`, the run at column q of row r of `lumas`' tile whose range is
        // not 0, from their neighbors' lumas l; other lanes keep `center`.
        real3 fxaa_run(
            const Output &o,
            LumaTile &lumas,
            uint32_t q,
            uint32_t r,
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

            // The luma FXAA fetches for each lane at `reach` texels along the edge from the center,
            // toward positive x or y with `positive`, and half a texel across it toward `side`. A
            // lane still searching has made every step so far, so the lanes the result is kept for
            // share the reach, which is a whole number and a half: the fetch is the mean of four
            // texels, the row with the smaller y first and each row in increasing x, two columns of
            // the same rows for a lane on a horizontal edge and two rows of the same columns on a
            // vertical one, loaded for the whole run.
            const m32x8 north = side < i32x8(0);
            const auto end_at = [&](float reach, bool positive, const m32x8 &searching)
            {
                const auto twice = static_cast<int32_t>(reach + reach);
                const int32_t near = positive ? twice / 2 : -((twice + 1) / 2);
                const int32_t far = near + 1;
                const float *origin = lumas.luma + (size_t{ r + LUMA_HALO } * LUMA_STRIDE) + q + LUMA_HALO;
                const auto at = [&](int32_t dy, int32_t dx) {
                    return simd::loadu(
                        origin + (static_cast<ptrdiff_t>(dy) * static_cast<ptrdiff_t>(LUMA_STRIDE)) + dx
                    );
                };
                f32x8 h(0.0f);
                f32x8 v(0.0f);
                const uint32_t lanes = simd::bitmask(searching);
                if ((lanes & simd::bitmask(horizontal)) != 0)
                {
                    const auto first = static_cast<int32_t>(q) + near;
                    fill_arms(o, lumas, (first < -1 ? ARM_LEFT : 0U) | (first + 8 > LUMA_CORE_LAST_X ? ARM_RIGHT : 0U));
                    const f32x8 above_near = at(-1, near);
                    const f32x8 above_far = at(-1, far);
                    const f32x8 mid_near = at(0, near);
                    const f32x8 mid_far = at(0, far);
                    const f32x8 below_near = at(1, near);
                    const f32x8 below_far = at(1, far);
                    const f32x8 a = simd::select(north, above_near, mid_near);
                    const f32x8 b = simd::select(north, above_far, mid_far);
                    const f32x8 c = simd::select(north, mid_near, below_near);
                    const f32x8 d = simd::select(north, mid_far, below_far);
                    h = ((a + b) + (c + d)) * 0.25f;
                }
                if ((lanes & ~simd::bitmask(horizontal)) != 0)
                {
                    const auto first = static_cast<int32_t>(r) + near;
                    fill_arms(o, lumas, (first < -1 ? ARM_TOP : 0U) | (first + 1 > LUMA_CORE_LAST_Y ? ARM_BOTTOM : 0U));
                    const f32x8 near_west = at(near, -1);
                    const f32x8 near_mid = at(near, 0);
                    const f32x8 near_east = at(near, 1);
                    const f32x8 far_west = at(far, -1);
                    const f32x8 far_mid = at(far, 0);
                    const f32x8 far_east = at(far, 1);
                    const f32x8 a = simd::select(north, near_west, near_mid);
                    const f32x8 b = simd::select(north, near_mid, near_east);
                    const f32x8 c = simd::select(north, far_west, far_mid);
                    const f32x8 d = simd::select(north, far_mid, far_east);
                    v = ((a + b) + (c + d)) * 0.25f;
                }
                return simd::select(horizontal, h, v) - half;
            };
            // The first fetches, FXAA_STEP_0 = 1 texel along and half a texel across, are the
            // means of two of the 3 x 3 lumas, (a + b) * 0.5 as fetch gives them.
            f32x8 u_n(-wide::FXAA_STEP_0);
            f32x8 u_p(wide::FXAA_STEP_0);
            f32x8 end_n =
                (simd::select(horizontal, simd::select(pair_n, nw + w, w + sw), simd::select(pair_n, nw + n, n + ne)) *
                 0.5f) -
                half;
            f32x8 end_p =
                (simd::select(horizontal, simd::select(pair_n, ne + e, e + se), simd::select(pair_n, sw + s, s + se)) *
                 0.5f) -
                half;
            // Lanes outside `edge` count as done from the start.
            m32x8 done_n = (simd::abs(end_n) >= threshold) | ~edge;
            m32x8 done_p = (simd::abs(end_p) >= threshold) | ~edge;
            const std::array<float, 4> steps = { wide::FXAA_STEP_1, wide::FXAA_STEP_2, wide::FXAA_STEP_3,
                                                 wide::FXAA_STEP_4 };
            float reach = wide::FXAA_STEP_0;
            for (size_t k = 0; k < steps.size(); ++k)
            {
                u_n = simd::select(done_n, u_n, u_n - steps[k]);
                u_p = simd::select(done_p, u_p, u_p + steps[k]);
                reach += steps[k];
                if (simd::all(done_n & done_p) || k + 1 == steps.size())
                {
                    break;
                }
                if (!simd::all(done_n))
                {
                    end_n = simd::select(done_n, end_n, end_at(reach, false, ~done_n));
                    done_n = done_n | (simd::abs(end_n) >= threshold);
                }
                if (!simd::all(done_p))
                {
                    end_p = simd::select(done_p, end_p, end_at(reach, true, ~done_p));
                    done_p = done_p | (simd::abs(end_p) >= threshold);
                }
            }
            const f32x8 offset = wide::fxaa_offset(-u_n, u_p, end_n, end_p, center_luma, subpixel);

            // The neighbor across the edge on `side`, clamped to the image as the core is.
            const real3 across = wide::select(
                horizontal, wide::select(north, core_color(lumas, q, r, -1, 0), core_color(lumas, q, r, 1, 0)),
                wide::select(north, core_color(lumas, q, r, 0, -1), core_color(lumas, q, r, 0, 1))
            );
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

        // Where seam column (row false) or row `seam` starts in the seam planes, and how many of
        // its blocks' render columns (rows) lie before the tile edge (Output).
        struct SeamPart
        {
            float *planes;
            uint32_t near;
        };

        SeamPart seam_part(const Output &o, uint32_t seam, bool row) noexcept
        {
            const uint32_t channels = o.transparent ? 4 : 3;
            const size_t blocks = row ? o.width : o.height;
            return { (row ? o.seam_rows : o.seam_columns) + (size_t{ seam } * channels * SEAM_SAMPLES * blocks),
                     (edge_of_seam(seam) * TILE_SIZE) % SEAM_FACTOR };
        }

        // The tile's samples of seam column `seam` in render columns [x_begin, x_end), which lie on
        // one side of the edge, from every row of the tile.
        void copy_seam_column(
            const ShadeFrame &f,
            const TileJob &tile,
            const SamplePlanes &samples,
            uint32_t seam,
            uint32_t x_begin,
            uint32_t x_end,
            uint32_t end_y
        ) noexcept
        {
            const SeamPart part = seam_part(f.output, seam, false);
            const uint32_t width = x_end - x_begin;
            const size_t plane = size_t{ f.height } * width;
            float *out = part.planes + (x_begin == tile.x ? samples.channels * size_t{ f.height } * part.near : 0);
            for (uint32_t c = 0; c < samples.channels; ++c)
            {
                const float *in = samples.plane[c] + (x_begin - tile.x);
                float *to = out + (c * plane) + (size_t{ tile.y } * width);
                for (uint32_t y = tile.y; y < end_y; ++y)
                {
                    for (uint32_t i = 0; i < width; ++i)
                    {
                        to[i] = in[i];
                    }
                    in += TILE_SIZE;
                    to += width;
                }
            }
        }

        // The tile's samples of seam row `seam` in render rows [y_begin, y_end), which lie on one
        // side of the edge, and columns [x_begin, x_end).
        void copy_seam_row(
            const ShadeFrame &f,
            const TileJob &tile,
            const SamplePlanes &samples,
            uint32_t seam,
            uint32_t x_begin,
            uint32_t x_end,
            uint32_t y_begin,
            uint32_t y_end
        ) noexcept
        {
            const SeamPart part = seam_part(f.output, seam, true);
            const uint32_t height = y_end - y_begin;
            const size_t plane = size_t{ f.width } * height;
            float *out = part.planes + (y_begin == tile.y ? samples.channels * size_t{ f.width } * part.near : 0);
            for (uint32_t c = 0; c < samples.channels; ++c)
            {
                for (uint32_t j = 0; j < height; ++j)
                {
                    const float *in =
                        samples.plane[c] + (size_t{ y_begin + j - tile.y } * TILE_SIZE) + (x_begin - tile.x);
                    float *to = out + (c * plane) + (size_t{ j } * f.width) + x_begin;
                    std::memcpy(to, in, size_t{ x_end - x_begin } * sizeof(float));
                }
            }
        }

        // Lane l is p[S l], from one unaligned load per lane and selects, which cost less than a
        // gather. It reads no further than the last lane's float, where load_deinterleaved3 reads
        // two more.
        template <int32_t S> f32x8 strided(const float *p) noexcept
        {
            const i32x8 lane = simd::load(lane_index);
            f32x8 r = simd::loadu(p);
            for (int32_t l = 1; l < 8; ++l)
            {
                r = simd::select(lane == i32x8(l), simd::loadu(p + (static_cast<ptrdiff_t>(S - 1) * l)), r);
            }
            return r;
        }

        // The blocks of output rows [by0, by1) and columns [bx0, bx1), which lie inside the tile, 8
        // output pixels of a row at a time, each block's samples summed row by row and left to
        // right within a row. Inlined by force so average_tile holds the vector work on every
        // compiler: GCC on arm64 keeps every factor's copy out of line.
        template <uint32_t N>
        RASTERMINAL_POST_INLINE void average_blocks(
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
                    if constexpr (N == 3)
                    {
                        // Runs of 8 whole blocks, each row of their samples read deinterleaved. The
                        // last run moves back to end at bx1, finishing again blocks the run before
                        // finished, to the same pixels.
                        if (bx1 - bx0 >= 8)
                        {
                            const uint32_t start = x0 + 8 <= bx1 ? x0 : bx1 - 8;
                            std::array<f32x8, 4> sums{};
                            sums.fill(f32x8(0.0f));
                            for (uint32_t c = 0; c < planes.channels; ++c)
                            {
                                const float *p = planes.plane[c] + (row - tile_x) + static_cast<int32_t>(start * N);
                                f32x8 &sum = sums[c];
                                for (int32_t j = 0; j < n; ++j)
                                {
                                    const float *q =
                                        p + (static_cast<ptrdiff_t>(j) * static_cast<ptrdiff_t>(TILE_SIZE));
                                    const simd::Triple<f32x8> block = simd::load_deinterleaved3(q);
                                    sum = ((sum + block.first) + block.second) + block.third;
                                }
                            }
                            const i32x8 xs = simd::load(lane_index) + static_cast<int32_t>(start);
                            const Finished done = finish_blocks(
                                f.output, real3(sums[0], sums[1], sums[2]), sums[3], xs, i32x8(static_cast<int32_t>(by))
                            );
                            store_row(f.output, start, by, 8, done);
                            continue;
                        }
                    }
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
                            const float *plane = planes.plane[c];
                            f32x8 &sum = sums[c];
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
                    const Finished done = finish_blocks(
                        f.output, real3(sums[0], sums[1], sums[2]), sums[3], x, i32x8(static_cast<int32_t>(by))
                    );
                    store_row(f.output, x0, by, count, done);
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
            copy_seam_column(f, tile, planes, seam_of_edge(edge_x), tile.x, bx0 * n, end_y);
        }
        if (end_x % SEAM_FACTOR != 0)
        {
            copy_seam_column(f, tile, planes, seam_of_edge(edge_x + 1), bx1 * n, end_x, end_y);
        }
        if (tile.y % SEAM_FACTOR != 0)
        {
            copy_seam_row(f, tile, planes, seam_of_edge(edge_y), bx0 * n, bx1 * n, tile.y, by0 * n);
        }
        if (end_y % SEAM_FACTOR != 0)
        {
            copy_seam_row(f, tile, planes, seam_of_edge(edge_y + 1), bx0 * n, bx1 * n, by1 * n, end_y);
        }
    }

    // Sums each block's samples from the seam planes in the order average_tile sums whole blocks,
    // 8 blocks along the seam at a time.
    void RASTERMINAL_KERNEL_CALL average_seam(const Output &o, uint32_t seam, bool row) noexcept
    {
        const uint32_t channels = o.transparent ? 4 : 3;
        const SeamPart part = seam_part(o, seam, row);
        const uint32_t far = SEAM_FACTOR - part.near;
        const uint32_t blocks = row ? o.width : o.height;
        // Render pixels along the seam: a part's plane holds `near` or `far` of them per block.
        const size_t along = size_t{ blocks } * SEAM_FACTOR;
        const uint32_t across = (edge_of_seam(seam) * TILE_SIZE) / SEAM_FACTOR;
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
            // Lanes past the last block repeat it, so every read stays in the planes.
            const i32x8 first =
                simd::min(b, i32x8(static_cast<int32_t>(blocks - 1))) * static_cast<int32_t>(SEAM_FACTOR);
            // A whole group of 8 blocks reads deinterleaved or strided, inside its blocks; the last
            // group, when partial, gathers.
            const bool whole = b0 + 8 <= blocks;
            std::array<f32x8, 4> sums{};
            sums.fill(f32x8(0.0f));
            for (uint32_t c = 0; c < channels; ++c)
            {
                const float *near = part.planes + (c * along * part.near);
                const float *beyond = part.planes + (channels * along * part.near) + (c * along * far);
                f32x8 &sum = sums[c];
                for (uint32_t j = 0; j < SEAM_FACTOR; ++j)
                {
                    if (row)
                    {
                        const float *line = j < part.near ? near + (j * along) : beyond + ((j - part.near) * along);
                        if (whole)
                        {
                            const float *q = line + (size_t{ b0 } * SEAM_FACTOR);
                            const simd::Triple<f32x8> block = simd::load_deinterleaved3(q);
                            sum = ((sum + block.first) + block.second) + block.third;
                            continue;
                        }
                        for (int32_t i = 0; i < static_cast<int32_t>(SEAM_FACTOR); ++i)
                        {
                            sum = sum + simd::gather(line, first + i);
                        }
                    }
                    else if (whole)
                    {
                        const size_t y = (size_t{ b0 } * SEAM_FACTOR) + j;
                        const float *q = near + (y * part.near);
                        const float *r = beyond + (y * far);
                        if (part.near == 1)
                        {
                            sum = ((sum + strided<3>(q)) + strided<6>(r)) + strided<6>(r + 1);
                        }
                        else
                        {
                            sum = ((sum + strided<6>(q)) + strided<6>(q + 1)) + strided<3>(r);
                        }
                    }
                    else
                    {
                        const i32x8 y = first + static_cast<int32_t>(j);
                        for (int32_t i = 0; i < static_cast<int32_t>(part.near); ++i)
                        {
                            sum = sum + simd::gather(near, (y * static_cast<int32_t>(part.near)) + i);
                        }
                        for (int32_t i = 0; i < static_cast<int32_t>(far); ++i)
                        {
                            sum = sum + simd::gather(beyond, (y * static_cast<int32_t>(far)) + i);
                        }
                    }
                }
            }
            const i32x8 fixed(static_cast<int32_t>(across));
            const i32x8 x = row ? b : fixed;
            const i32x8 y = row ? fixed : b;
            const Finished done = finish_blocks(o, real3(sums[0], sums[1], sums[2]), sums[3], x, y);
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

    namespace
    {
        // A field of FXAA's encoded word from the formula, floor(srgb_encode(saturate(x)) * top +
        // 0.5).
        i32x8 field_code(const f32x8 &value, float top) noexcept
        {
            return simd::trunc_to_i32(wide::floor((wide::srgb_encode(wide::saturate(value)) * top) + 0.5f));
        }

        // Each bucket's code at its start and, where the code at its end differs, the first offset
        // with the higher code by bisection. A computed srgb_encode within a few ulps of a monotonic
        // one can still put a code out of order next to a boundary, so the floats within
        // BOUNDARY_WINDOW of each boundary are checked against their bucket's step, and a bucket
        // that gets one wrong takes WORD_EXACT. tests/render/test_cpu_aa.cpp checks every float of
        // each table's range. fill_encode_table builds the 8-bit table by bisection alone in
        // shade_isa.cpp: moved here, its absence changed GCC's inlining throughout that file,
        // shade_tile included.
        template <const CodeTable &Shape> void fill_table(int32_t *table, float top) noexcept
        {
            constexpr int32_t BOUNDARY_WINDOW = 64;
            constexpr auto floor_bits = std::bit_cast<int32_t>(Shape.floor);
            constexpr auto bucket = static_cast<int32_t>(1U << Shape.bucket_bits);
            constexpr auto boundary_mask = static_cast<uint32_t>(WORD_EXACT) - 1U;
            constexpr auto buckets = static_cast<int32_t>(Shape.buckets());
            constexpr int32_t last_bits = floor_bits + ((buckets - 1) * bucket);
            const auto code_of = [top](int32_t bits)
            {
                alignas(32) int32_t codes[8];
                simd::store(codes, field_code(f32x8(std::bit_cast<float>(bits)), top));
                return codes[0];
            };
            for (int32_t b = 0; b < buckets; ++b)
            {
                const int32_t first = floor_bits + (b * bucket);
                const int32_t code = code_of(first);
                int32_t next = bucket;
                if (b + 1 < buckets && code_of(first + bucket - 1) != code)
                {
                    int32_t below = first;
                    int32_t above = first + bucket - 1;
                    while (above - below > 1)
                    {
                        const int32_t middle = below + ((above - below) / 2);
                        (code_of(middle) != code ? above : below) = middle;
                    }
                    next = above - first;
                }
                table[b] =
                    static_cast<int32_t>((static_cast<uint32_t>(code) << CODE_SHIFT) | static_cast<uint32_t>(next));
            }
            // The bucket of float bits `bits` and the code its step gives them.
            const auto bucket_of = [](int32_t bits)
            { return static_cast<uint32_t>(bits - floor_bits) >> Shape.bucket_bits; };
            const auto step_code = [&](int32_t bits)
            {
                const auto entry = static_cast<uint32_t>(table[bucket_of(bits)]);
                const auto offset = static_cast<uint32_t>(bits - floor_bits) & static_cast<uint32_t>(bucket - 1);
                return static_cast<int32_t>(entry >> CODE_SHIFT) + ((offset >= (entry & boundary_mask)) ? 1 : 0);
            };
            for (int32_t b = 0; b < buckets; ++b)
            {
                const int32_t first = floor_bits + (b * bucket);
                const auto next = static_cast<int32_t>(static_cast<uint32_t>(table[b]) & boundary_mask);
                // A boundary inside the bucket, or at its start when the code there is above the
                // previous bucket's last.
                int32_t boundary = first + next;
                if (next == bucket)
                {
                    if (b == 0 || step_code(first - 1) == step_code(first))
                    {
                        continue;
                    }
                    boundary = first;
                }
                const int32_t low = boundary - BOUNDARY_WINDOW > floor_bits ? boundary - BOUNDARY_WINDOW : floor_bits;
                const int32_t high = boundary + BOUNDARY_WINDOW < last_bits ? boundary + BOUNDARY_WINDOW : last_bits;
                for (int32_t bits = low; bits <= high; bits += 8)
                {
                    alignas(32) int32_t codes[8];
                    simd::store(
                        codes, field_code(simd::as_f32(simd::min(simd::load(lane_index) + bits, i32x8(high))), top)
                    );
                    for (int32_t l = 0; l < 8 && bits + l <= high; ++l)
                    {
                        if (codes[l] != step_code(bits + l))
                        {
                            int32_t &entry = table[bucket_of(bits + l)];
                            entry =
                                static_cast<int32_t>(static_cast<uint32_t>(entry) | static_cast<uint32_t>(WORD_EXACT));
                        }
                    }
                }
            }
        }
    } // namespace

    simd::i32x8 post::exact_word(const wide::real3 &color) noexcept
    {
        return field_code(color.x, 2047.0f) | (field_code(color.y, 2047.0f) << 11) |
               (field_code(color.z, 1023.0f) << 22);
    }

    void RASTERMINAL_KERNEL_CALL fill_word_tables(int32_t *rg, int32_t *b) noexcept
    {
        fill_table<WORD_RG_TABLE>(rg, 2047.0f);
        fill_table<WORD_B_TABLE>(b, 1023.0f);
    }

    // FXAA over the output tile at (x, y) from Output::encoded, which every block's average has
    // filled, then the dither and quantize into Output::pixels.
    void RASTERMINAL_KERNEL_CALL fxaa_tile(const Output &o, uint32_t tile_x, uint32_t tile_y) noexcept
    {
        LumaTile lumas;
        lumas.left = static_cast<int32_t>(tile_x) - static_cast<int32_t>(LUMA_HALO);
        lumas.top = static_cast<int32_t>(tile_y) - static_cast<int32_t>(LUMA_HALO);
        prefetch_core(o, lumas);
        fill_lumas(o, lumas, LUMA_CORE, LUMA_CORE_END, LUMA_CORE / 8, (LUMA_CORE / 8) + LUMA_CORE_RUNS, true);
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
                const float *center = lumas.luma + (size_t{ r + LUMA_HALO } * LUMA_STRIDE) + q + LUMA_HALO;
                const f32x8 n = simd::loadu(center - LUMA_STRIDE);
                const f32x8 w = simd::loadu(center - 1);
                const f32x8 m = simd::loadu(center);
                const f32x8 e = simd::loadu(center + 1);
                const f32x8 s = simd::loadu(center + LUMA_STRIDE);
                const f32x8 range = wide::fxaa_range(m, n, s, e, w);
                m32x8 edge = range != 0.0f;
                if (count < 8)
                {
                    edge = edge & (simd::load(lane_index) < i32x8(static_cast<int32_t>(count)));
                }
                real3 color = core_color(lumas, q, r, 0, 0);
                const bool filtered = simd::any(edge);
                if (filtered)
                {
                    const std::array<f32x8, 9> l = {
                        simd::loadu(center - LUMA_STRIDE - 1), n, simd::loadu(center - LUMA_STRIDE + 1), w, m, e,
                        simd::loadu(center + LUMA_STRIDE - 1), s, simd::loadu(center + LUMA_STRIDE + 1)
                    };
                    color = fxaa_run(o, lumas, q, r, edge, color, l, range);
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
                simd::store(
                    pixels, filtered ? quantize(o, x0, y, color, alpha) : quantize_decoded(o, x0, y, color, alpha)
                );
                copy_run(out_row + (size_t{ x0 } * 4), pixels, count);
            }
        }
    }
} // namespace render::cpu::RASTERMINAL_ISA

#include "src/render/cpu/isa_end.h"

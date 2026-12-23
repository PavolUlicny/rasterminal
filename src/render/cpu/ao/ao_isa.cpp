// Ambient occlusion on the CPU: the normal prepass, the GTAO main pass and the denoise, compiled
// once per CPU level like raster_isa.cpp; kernels_isa.cpp's table exports them. Each pass runs LANES
// pixels of a row per vector. The formulas are the shared ones in
// src/render/shaders/shared/ao.slang. To save divisions, positions divide by w through its
// reciprocal and a sample's horizon cosine divides the dot product rather than the offset, so the
// last bits differ from the GPU backend's, which divides each component.

#include "src/math/linalg.h" // IWYU pragma: keep
#include "src/platform/compiler.h"
#include "src/prep/material.h"       // IWYU pragma: keep
#include "src/prep/prepared_scene.h" // IWYU pragma: keep
#include "src/render/cpu/data/ao.h"
#include "src/render/cpu/data/frame.h"
#include "src/render/cpu/data/materials.h" // IWYU pragma: keep
#include "src/render/cpu/data/scene.h"
#include "src/render/cpu/data/tile.h"
#include "src/render/cpu/data/triangles.h" // IWYU pragma: keep

#include <algorithm> // IWYU pragma: keep
#include <array>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <iterator> // IWYU pragma: keep
#include <utility>  // IWYU pragma: keep

#undef HWY_TARGET_INCLUDE
#define HWY_TARGET_INCLUDE "src/render/cpu/ao/ao_isa.cpp"
#include "hwy/foreach_target.h"
#include "src/render/cpu/simd/begin.h"

namespace render::cpu::HWY_NAMESPACE
{
#include "src/render/cpu/ao/ao_isa.h"
#include "src/render/cpu/geometry/reconstruct.h"
#include "src/render/cpu/math/shared_math.h"
#include "src/render/cpu/simd/simd.h"

    namespace
    {
        using simd::f32v;
        using simd::i32v;
        using simd::LANE_ALIGN;
        using simd::LANES;
        using simd::m32v;
        using wide::real2;
        using wide::real3;

        // The octahedral grid's scale: ao_oct_encode rounds to multiples of 1 / 32767.
        constexpr float OCT_SCALE = 32767.0f;
        // XeGTAO's move of the center toward the eye against self-occlusion from depth rounding.
        constexpr float CENTER_MOVE = 0.99999f;
        // The denoiser's kernel per axis, which cancels the 4 x 4 noise pattern (src/render/ao.h).
        constexpr std::array<float, 5> DENOISE_WEIGHTS = { 0.5f, 1.0f, 1.0f, 1.0f, 0.5f };

        // The triangle data the prepass reads, set up once for every pixel showing it.
        struct NormalTriangle
        {
            float edge[3][3];
            float normal[3][3];
            float geometric[3];
        };

        // A run's triangles, one per lane, indexed [component][vertex][lane] like shading's.
        struct NormalLanes
        {
            alignas(LANE_ALIGN) float edge[3][3][LANES];
            alignas(LANE_ALIGN) float normal[3][3][LANES];
            alignas(LANE_ALIGN) float geometric[3][LANES];
        };

        void put(NormalLanes &l, size_t lane, const NormalTriangle &t) noexcept
        {
            for (size_t k = 0; k < 3; ++k)
            {
                for (size_t c = 0; c < 3; ++c)
                {
                    l.edge[k][c][lane] = t.edge[k][c];
                    l.normal[c][k][lane] = t.normal[k][c];
                }
                l.geometric[k][lane] = t.geometric[k];
            }
        }

        // A point or segment pixel's impostor normal at every corner of lane `lane`, and as its
        // geometric normal, with constant edge functions that weigh corner 0 alone, so the
        // interpolated normal is that one exactly; `cached` keeps the element last rebuilt by key.
        // Out of line, so the triangle loop compiles as it does without elements.
        RASTERMINAL_NOINLINE void put_element(
            const FrameInputs &f,
            uint64_t key,
            float px,
            float py,
            NormalLanes &l,
            size_t lane,
            reconstruct::Element &cached,
            uint64_t &cached_key
        ) noexcept
        {
            if (cached_key != key)
            {
                const ShadeInstance &in = f.scene.instances[key >> 32U];
                uint32_t v[2];
                reconstruct::element_vertices(
                    in.element, in.indices, static_cast<uint32_t>(key) & ~ELEMENT_PRIMITIVE, v
                );
                reconstruct::element_of(
                    f, in.clip_rows, in.element, in.half, in.positions[v[0]], in.positions[v[1]], cached
                );
                cached_key = key;
            }
            float n[3];
            reconstruct::element_normal(f, cached, px, py, n);
            for (size_t k = 0; k < 3; ++k)
            {
                l.edge[k][0][lane] = 0.0f;
                l.edge[k][1][lane] = 0.0f;
                l.edge[k][2][lane] = k == 0 ? 1.0f : 0.0f;
                for (size_t c = 0; c < 3; ++c)
                {
                    l.normal[c][k][lane] = n[c];
                }
                l.geometric[k][lane] = n[k];
            }
        }

        f32v interpolate(const reconstruct::Barycentrics &bc, const float (&v)[3][LANES]) noexcept
        {
            const f32v vertices[3] = { simd::load(v[0]), simd::load(v[1]), simd::load(v[2]) };
            return bc.at(vertices);
        }

        real3 rotate(const float rows[3][3], const real3 &d) noexcept
        {
            return { (d.x * rows[0][0]) + (d.y * rows[0][1]) + (d.z * rows[0][2]),
                     (d.x * rows[1][0]) + (d.y * rows[1][1]) + (d.z * rows[1][2]),
                     (d.x * rows[2][0]) + (d.y * rows[2][1]) + (d.z * rows[2][2]) };
        }

        // NDC y of the centers of rows `y`, as reconstruct::center_y computes it for one row.
        f32v center_y(const i32v &y, float ndc_y) noexcept
        {
            return 1.0f - ((simd::to_f32(y) + 0.5f) * ndc_y);
        }

        // The view-space position at NDC (x, y) and reverse-Z depth z, through the reciprocal of w.
        real3 position(const AoFrame &ao, const f32v &x, const f32v &y, const f32v &z) noexcept
        {
            const auto &m = ao.inverse_projection;
            f32v h[4];
            for (size_t r = 0; r < 4; ++r)
            {
                h[r] = (((x * m[r][0]) + (y * m[r][1])) + (z * m[r][2])) + m[r][3];
            }
            const f32v inverse_w = 1.0f / h[3];
            return { h[0] * inverse_w, h[1] * inverse_w, h[2] * inverse_w };
        }

        // Whether row r of the inverse projection reads only coordinate r and the constant, as
        // perspective_reverse_z's and orthographic_reverse_z's inverses do (z for w).
        bool sparse_inverse(const AoFrame &ao) noexcept
        {
            const auto &m = ao.inverse_projection;
            return m[0][1] == 0.0f && m[0][2] == 0.0f && m[1][0] == 0.0f && m[1][2] == 0.0f && m[2][0] == 0.0f &&
                   m[2][1] == 0.0f && m[3][0] == 0.0f && m[3][1] == 0.0f;
        }

        // position(), with the products of a sparse inverse's zero entries left out. They add a
        // signed zero to each row, which changes at most the sign of a zero result, and no zero
        // coordinate's sign reaches a code.
        real3 sample_position(const AoFrame &ao, bool sparse, const f32v &x, const f32v &y, const f32v &z) noexcept
        {
            if (!sparse)
            {
                return position(ao, x, y, z);
            }
            const auto &m = ao.inverse_projection;
            const f32v inverse_w = 1.0f / ((z * m[3][2]) + m[3][3]);
            return { ((x * m[0][0]) + m[0][3]) * inverse_w, ((y * m[1][1]) + m[1][3]) * inverse_w,
                     ((z * m[2][2]) + m[2][3]) * inverse_w };
        }

        real3 decode_normal(const uint32_t *word) noexcept
        {
            const i32v packed = simd::as_i32(simd::loadu(word));
            const f32v x = simd::to_f32((packed << 16) >> 16) / OCT_SCALE;
            const f32v y = simd::to_f32(packed >> 16) / OCT_SCALE;
            return wide::ao_oct_decode(real2(x, y));
        }

        i32v load_codes(const uint8_t *codes) noexcept
        {
            alignas(LANE_ALIGN) std::array<int32_t, LANES> wide{};
            for (size_t l = 0; l < wide.size(); ++l)
            {
                wide[l] = codes[l];
            }
            return simd::load(wide.data());
        }

        // floor(v * 255 + 0.5) of v in [0, 1] into LANES bytes.
        void store_codes(uint8_t *codes, const f32v &v) noexcept
        {
            alignas(LANE_ALIGN) std::array<int32_t, LANES> wide{};
            simd::store(wide.data(), simd::trunc_to_i32(simd::floor((v * 255.0f) + 0.5f)));
            for (size_t l = 0; l < wide.size(); ++l)
            {
                codes[l] = static_cast<uint8_t>(wide[l]);
            }
        }

        // The depths with each lane that has none replaced by a lane's that has one, so the masked
        // lanes' arithmetic stays finite and their samples land near the run's.
        f32v filled_depth(const f32v &depth, const m32v &has) noexcept
        {
            alignas(LANE_ALIGN) std::array<float, LANES> lanes{};
            simd::store(lanes.data(), depth);
            const auto first = static_cast<size_t>(std::countr_zero(simd::bitmask(has)));
            return simd::select(has, depth, f32v(lanes[first]));
        }

        uint32_t rows_of(const AoFrame &ao, const TileJob &job) noexcept
        {
            return job.y + TILE_SIZE < ao.height ? TILE_SIZE : ao.height - job.y;
        }
    } // namespace

    void ao_prepass_tile(const FrameInputs &frame, const AoFrame &ao, const TileJob &job) noexcept
    {
        NormalLanes lanes{};
        std::array<uint64_t, LANES> lane_keys{};
        lane_keys.fill(~uint64_t{ 0 });
        NormalTriangle cached{};
        uint64_t cached_key = ~uint64_t{ 0 };
        reconstruct::Element element;
        uint64_t element_key = ~uint64_t{ 0 };
        const uint32_t rows = rows_of(ao, job);
        for (uint32_t row = 0; row < rows; ++row)
        {
            const uint32_t y = job.y + row;
            const size_t plane = (size_t{ y } * ao.stride) + AO_MARGIN + job.x;
            std::memcpy(ao.depth + plane, job.depth + (size_t{ row } * TILE_SIZE), TILE_SIZE * sizeof(float));
            for (uint32_t column = 0; column < TILE_SIZE; column += LANES)
            {
                const size_t offset = (size_t{ row } * TILE_SIZE) + column;
                const uint32_t covered = simd::bitmask(simd::loadu(job.instance + offset) != simd::u32v(NO_GEOMETRY));
                if (covered == 0)
                {
                    continue;
                }
                // Lanes without geometry repeat the first covered lane's triangle.
                for (size_t i = 0; i < LANES; ++i)
                {
                    const size_t from = (covered & (1u << i)) != 0 ? i : static_cast<size_t>(std::countr_zero(covered));
                    const uint32_t instance = job.instance[offset + from];
                    const uint32_t primitive = job.primitive[offset + from];
                    const uint64_t key = (uint64_t{ instance } << 32U) | primitive;
                    if (lane_keys[i] == key)
                    {
                        continue;
                    }
                    if ((primitive & ELEMENT_PRIMITIVE) != 0)
                    {
                        // Keyed without the bit, so the next run's pixel sets the lane up again.
                        put_element(
                            frame, key, static_cast<float>(job.x + column + i) + 0.5f, static_cast<float>(y) + 0.5f,
                            lanes, i, element, element_key
                        );
                        lane_keys[i] = key & ~uint64_t{ ELEMENT_PRIMITIVE };
                        continue;
                    }
                    if (key != cached_key)
                    {
                        // The ground catcher's normal is its geometric one, the up axis.
                        const ShadeInstance &in =
                            instance == GROUND_INSTANCE ? *frame.lights.ground : frame.scene.instances[instance];
                        float position[3][3];
                        reconstruct::facing_normals(
                            in, in.indices + (size_t{ primitive } * 3), cached.edge, position, cached.normal,
                            cached.geometric
                        );
                        cached_key = key;
                    }
                    put(lanes, i, cached);
                    lane_keys[i] = key;
                }
                f32v cx[3];
                f32v cy[3];
                f32v c[3];
                for (size_t k = 0; k < 3; ++k)
                {
                    cx[k] = simd::load(lanes.edge[k][0]);
                    cy[k] = simd::load(lanes.edge[k][1]);
                    c[k] = simd::load(lanes.edge[k][2]);
                }
                const reconstruct::Barycentrics bc = reconstruct::barycentrics(
                    cx, cy, c,
                    reconstruct::center_x(simd::lane_indices() + static_cast<int32_t>(job.x + column), ao.ndc_x),
                    f32v(reconstruct::center_y(y, ao.ndc_y)), ao.ndc_x, ao.ndc_y
                );
                const real3 interpolated = rotate(
                    ao.view_rows, real3(
                                      interpolate(bc, lanes.normal[0]), interpolate(bc, lanes.normal[1]),
                                      interpolate(bc, lanes.normal[2])
                                  )
                );
                const real3 geometric = rotate(
                    ao.view_rows,
                    real3(
                        simd::load(lanes.geometric[0]), simd::load(lanes.geometric[1]), simd::load(lanes.geometric[2])
                    )
                );
                // Flat shading, or an interpolated normal that cancels to 0, takes the geometric one, as
                // in shading.
                const m32v smooth = wide::dot(interpolated, interpolated) > f32v(frame.style.smooth_above);
                const real3 n = wide::normalize(wide::select(smooth, interpolated, geometric));
                const real2 grid = wide::ao_oct_encode(n);
                // A normal too long or too short to normalize encodes as NaN, which the clamp removes.
                const auto code = [](const f32v &v) SIMD_LAMBDA
                { return simd::trunc_to_i32(simd::floor((wide::clamp(v, -1.0f, 1.0f) * OCT_SCALE) + 0.5f)); };
                const i32v x = code(grid.x);
                const i32v yy = code(grid.y);
                simd::storeu(ao.normal + plane + column, simd::as_u32((x & 0xFFFF) | (yy << 16)));
            }
        }
    }

    void ao_tile(const AoFrame &ao, const TileJob &job) noexcept
    {
        const float effect = ao.radius * wide::AO_RADIUS_MULTIPLIER;
        const float pixels_across = ao.projection_x * static_cast<float>(ao.width);
        const auto last_x = static_cast<int32_t>(ao.width - 1);
        const auto last_y = static_cast<int32_t>(ao.height - 1);
        const auto stride = static_cast<int32_t>(ao.stride);
        const auto steps = static_cast<float>(ao.steps);
        const bool sparse = sparse_inverse(ao);
        const uint32_t rows = rows_of(ao, job);
        for (uint32_t row = 0; row < rows; ++row)
        {
            const uint32_t y = job.y + row;
            const uint32_t pattern = y % 4;
            const i32v py(static_cast<int32_t>(y));
            const f32v ndc_y(reconstruct::center_y(y, ao.ndc_y));
            for (uint32_t column = 0; column < TILE_SIZE; column += LANES)
            {
                const size_t plane = (size_t{ y } * ao.stride) + AO_MARGIN + job.x + column;
                const f32v stored = simd::loadu(ao.depth + plane);
                const m32v has = stored != 0.0f;
                if (!simd::any(has))
                {
                    continue;
                }
                const i32v px = simd::lane_indices() + static_cast<int32_t>(job.x + column);
                const real3 p = position(ao, reconstruct::center_x(px, ao.ndc_x), ndc_y, filled_depth(stored, has));
                const real3 n = decode_normal(ao.normal + plane);
                const real3 v = ao.orthographic ? real3(0.0f, 0.0f, 1.0f) : wide::normalize(-p);
                const f32v d = ao.orthographic ? f32v(1.0f) : -p.z;
                const f32v r = simd::min(effect / ((2.0f * d) / pixels_across), f32v(wide::AO_MAX_RADIUS_PIXELS));
                const real3 center = ao.orthographic ? real3(p.x, p.y, p.z * CENTER_MOVE) : p * CENTER_MOVE;
                const f32v min_share = wide::AO_MIN_STEP_PIXELS / r;
                const f32v noise = simd::load(ao.sample_noise[pattern]);
                f32v sum(0.0f);
                for (uint32_t slice = 0; slice < ao.slices; ++slice)
                {
                    const f32v cos_phi = simd::load(ao.slice_cos[pattern][slice]);
                    const f32v sin_phi = simd::load(ao.slice_sin[pattern][slice]);
                    const real3 direction(cos_phi, sin_phi, f32v(0.0f));
                    const real3 across = direction - (v * wide::dot(direction, v));
                    const real3 axis = wide::normalize(wide::cross(across, v));
                    const real3 projected = n - (axis * wide::dot(n, axis));
                    const f32v projected_length = wide::length(projected);
                    const m32v flat = projected_length == 0.0f;
                    const f32v cos_n = simd::select(
                        flat, f32v(1.0f),
                        wide::saturate(wide::dot(projected, v) / simd::select(flat, f32v(1.0f), projected_length))
                    );
                    const f32v sin_n = simd::select(
                        flat, f32v(0.0f),
                        wide::sign(wide::dot(across, projected)) *
                            simd::sqrt(simd::max(1.0f - (cos_n * cos_n), f32v(0.0f)))
                    );
                    // cos(n + pi/2) and cos(n - pi/2): a side's horizon without occluders.
                    const std::array<f32v, 2> low = { -sin_n, sin_n };
                    std::array<f32v, 2> horizon = low;
                    const auto slice_index = static_cast<float>(slice);
                    for (uint32_t step = 0; step < ao.steps; ++step)
                    {
                        const f32v share = wide::ao_step_share(
                            f32v(static_cast<float>(step)), f32v(steps), f32v(slice_index), noise, min_share
                        );
                        const f32v reach = share * r;
                        // Screen y points down, so the slice steps by (cos phi, -sin phi).
                        const i32v ox = simd::trunc_to_i32(simd::floor((reach * cos_phi) + 0.5f));
                        const i32v oy = simd::trunc_to_i32(simd::floor((reach * -sin_phi) + 0.5f));
                        for (size_t side = 0; side < 2; ++side)
                        {
                            const i32v qx = side == 0 ? px + ox : px - ox;
                            const i32v qy = side == 0 ? py + oy : py - oy;
                            // Samples outside the image are skipped, negative coordinates included
                            // by the unsigned compare; the clamp only keeps their gather inside
                            // the planes.
                            const m32v inside = (simd::as_u32(qx) <= simd::u32v(ao.width - 1)) &
                                                (simd::as_u32(qy) <= simd::u32v(ao.height - 1));
                            const i32v sx = simd::max(simd::min(qx, i32v(last_x)), i32v(0));
                            const i32v sy = simd::max(simd::min(qy, i32v(last_y)), i32v(0));
                            const f32v depth =
                                simd::gather(ao.depth, (sy * stride) + (sx + static_cast<int32_t>(AO_MARGIN)));
                            const m32v sampled = inside & (depth != 0.0f);
                            if (!simd::any(sampled & has))
                            {
                                continue;
                            }
                            const real3 delta =
                                sample_position(
                                    ao, sparse, reconstruct::center_x(sx, ao.ndc_x), center_y(sy, ao.ndc_y), depth
                                ) -
                                center;
                            const f32v distance = wide::length(delta);
                            const f32v weight = wide::ao_falloff(distance, f32v(effect));
                            const f32v sample_cos = wide::dot(delta, v) / distance;
                            horizon.at(side) = simd::select(
                                sampled, wide::ao_horizon(horizon.at(side), low.at(side), sample_cos, weight),
                                horizon.at(side)
                            );
                        }
                    }
                    sum = sum + wide::ao_slice(cos_n, sin_n, projected_length, horizon[0], horizon[1]);
                }
                const f32v raw = wide::ao_visibility(sum, f32v(static_cast<float>(ao.slices)), r);
                store_codes(ao.raw + plane, wide::saturate(raw / wide::AO_TERM_SCALE));
            }
        }
    }

    void ao_denoise_tile(const AoFrame &ao, const TileJob &job, float *halo, uint8_t *codes) noexcept
    {
        constexpr size_t plane_floats = size_t{ AO_HALO_STRIDE } * AO_HALO_SIZE;
        float *halo_x = halo;
        float *halo_y = halo_x + plane_floats;
        float *halo_z = halo_y + plane_floats;
        float *halo_raw = halo_z + plane_floats;
        const uint32_t rows = rows_of(ao, job);
        bool covered = false;
        for (uint32_t row = 0; row < rows && !covered; ++row)
        {
            const float *depth = ao.depth + (size_t{ job.y + row } * ao.stride) + AO_MARGIN + job.x;
            for (uint32_t column = 0; column < TILE_SIZE; column += LANES)
            {
                covered = covered || simd::any(simd::loadu(depth + column) != 0.0f);
            }
        }
        if (!covered)
        {
            return;
        }
        // Each tap reads its neighbor's position and code from the scratch, filled once for the
        // tile and its halo. A pixel without a position holds code -1 and a finite position, so
        // masked lanes stay finite. Columns left of the image or past its tiles are the planes'
        // margins, and those between the image and its tiles' edge were cleared by the raster:
        // none holds a surface.
        for (uint32_t row = 0; row < rows + (2 * AO_HALO); ++row)
        {
            const int64_t y = int64_t{ job.y } + row - AO_HALO;
            const size_t at = size_t{ row } * AO_HALO_STRIDE;
            const bool inside = y >= 0 && y < int64_t{ ao.height };
            const f32v ndc_y(inside ? reconstruct::center_y(static_cast<uint32_t>(y), ao.ndc_y) : 0.0f);
            const size_t plane = inside ? (static_cast<size_t>(y) * ao.stride) + AO_MARGIN + job.x - AO_HALO : 0;
            for (uint32_t column = 0; column < AO_HALO_SIZE; column += LANES)
            {
                const f32v depth = inside ? simd::loadu(ao.depth + plane + column) : f32v(0.0f);
                const m32v has = depth != 0.0f;
                const i32v px = simd::lane_indices() + (static_cast<int32_t>(job.x + column) - int32_t{ AO_HALO });
                const real3 p = position(ao, reconstruct::center_x(px, ao.ndc_x), ndc_y, depth);
                simd::storeu(halo_x + at + column, simd::select(has, p.x, f32v(0.0f)));
                simd::storeu(halo_y + at + column, simd::select(has, p.y, f32v(0.0f)));
                simd::storeu(halo_z + at + column, simd::select(has, p.z, f32v(-1.0f)));
                const f32v raw = inside ? simd::to_f32(load_codes(ao.raw + plane + column)) : f32v(0.0f);
                simd::storeu(halo_raw + at + column, simd::select(has, raw, f32v(-1.0f)));
            }
        }
        for (uint32_t row = 0; row < rows; ++row)
        {
            for (uint32_t column = 0; column < TILE_SIZE; column += LANES)
            {
                const size_t at = (size_t{ row + AO_HALO } * AO_HALO_STRIDE) + column + AO_HALO;
                const m32v has = simd::loadu(halo_raw + at) >= 0.0f;
                if (!simd::any(has))
                {
                    continue;
                }
                const real3 center(simd::loadu(halo_x + at), simd::loadu(halo_y + at), simd::loadu(halo_z + at));
                const size_t plane = (size_t{ job.y + row } * ao.stride) + AO_MARGIN + job.x + column;
                const real3 n = decode_normal(ao.normal + plane);
                const f32v center_depth = -center.z;
                const size_t first = at - (size_t{ AO_HALO } * AO_HALO_STRIDE) - AO_HALO;
                f32v total(0.0f);
                f32v weight_sum(0.0f);
                for (size_t j = 0; j < DENOISE_WEIGHTS.size(); ++j)
                {
                    const float ky = DENOISE_WEIGHTS.at(j);
                    const size_t neighbors = first + (j * AO_HALO_STRIDE);
                    for (size_t i = 0; i < DENOISE_WEIGHTS.size(); ++i)
                    {
                        const size_t q = neighbors + i;
                        const f32v raw = simd::loadu(halo_raw + q);
                        const m32v sampled = raw >= 0.0f;
                        const real3 offset =
                            real3(simd::loadu(halo_x + q), simd::loadu(halo_y + q), simd::loadu(halo_z + q)) - center;
                        const f32v w =
                            (DENOISE_WEIGHTS.at(i) * ky) * wide::ao_edge_weight(wide::dot(n, offset), center_depth);
                        total = total + simd::select(sampled, w * raw, f32v(0.0f));
                        weight_sum = weight_sum + simd::select(sampled, w, f32v(0.0f));
                    }
                }
                // The raw codes are shares of AO_TERM_SCALE in 255ths; the scale applies once to
                // the weighted sum instead of to every tap.
                const f32v term = (total * wide::AO_TERM_SCALE) / 255.0f;
                store_codes(codes + (size_t{ row } * TILE_SIZE) + column, wide::saturate(term / weight_sum));
            }
        }
    }
} // namespace render::cpu::HWY_NAMESPACE

#include "src/render/cpu/simd/end.h"

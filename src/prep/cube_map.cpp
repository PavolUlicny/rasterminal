#include "src/prep/cube_map.h"

#include "src/math/linalg.h"
#include "src/platform/compiler.h"
#include "src/platform/thread_pool.h"
#include "src/prep/texture_mips.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <numbers>
#include <utility>
#include <vector>

namespace prep
{
    namespace
    {
        constexpr float PI = std::numbers::pi_v<float>;

        // Texels per pool range when rows of cube faces run in parallel.
        constexpr size_t ROW_GRAIN_TEXELS = 16384;

        size_t texel_index(uint32_t size, uint32_t face, uint32_t x, uint32_t y)
        {
            return (((size_t{ face } * size) + y) * size) + x;
        }

        vec3 fetch(const std::vector<vec3> &texels, uint32_t size, uint32_t face, int64_t x, int64_t y)
        {
            const FaceTexel t = edge_texel(size, face, x, y);
            return texels[texel_index(size, t.face, t.x, t.y)];
        }

        // std::floor for |x| < 2^31, in a form that vectorizes without SSE4.1.
        float floor_small(float x)
        {
            const auto t = static_cast<float>(static_cast<int32_t>(x));
            return t > x ? t - 1.0f : t;
        }

        struct CubeCoordLanes
        {
            std::array<int32_t, LANES> face{};
            Lanes s{}, t{};
        };

        // cube_coord per lane, its branches as selects of the same values. Every comparison runs
        // unconditionally, so none is speculated and the loop vectorizes under trapping math.
        CubeCoordLanes cube_coords(const Vec3Lanes &d)
        {
            CubeCoordLanes c;
            for (size_t k = 0; k < LANES; ++k)
            {
                const float x = d.x[k];
                const float y = d.y[k];
                const float z = d.z[k];
                const float ax = std::fabs(x);
                const float ay = std::fabs(y);
                const float az = std::fabs(z);
                const bool px = x >= 0.0f;
                const bool py = y >= 0.0f;
                const bool pz = z >= 0.0f;
                const bool x_major = (ax >= ay) & (ax >= az);
                const bool y_major = (!x_major) & (ay >= az);
                const int32_t x_face = px ? 0 : 1;
                const int32_t y_face = py ? 2 : 3;
                const int32_t z_face = pz ? 4 : 5;
                const float x_sc = px ? -z : z;
                const float z_sc = pz ? x : -x;
                const float y_tc = py ? z : -z;
                c.face[k] = x_major ? x_face : (y_major ? y_face : z_face);
                const float sc = x_major ? x_sc : (y_major ? x : z_sc);
                const float tc = y_major ? y_tc : -y;
                const float ma = x_major ? ax : (y_major ? ay : az);
                const bool positive = ma > 0.0f;
                const float half_reciprocal = 0.5f / (positive ? ma : 1.0f);
                const float scale = positive ? half_reciprocal : 0.0f;
                c.s[k] = (sc * scale) + 0.5f;
                c.t[k] = (tc * scale) + 0.5f;
            }
            return c;
        }

        // Where each lane's bilinear read falls in a level `size` texels square: the texel at or
        // left of and above the sample position, which may be -1, and the fractions past it.
        struct Footprint
        {
            std::array<int32_t, LANES> x{}, y{};
            Lanes fx{}, fy{};
        };

        Footprint footprint(uint32_t size, const CubeCoordLanes &c)
        {
            Footprint f;
            for (size_t k = 0; k < LANES; ++k)
            {
                const float x = (c.s[k] * static_cast<float>(size)) - 0.5f;
                const float y = (c.t[k] * static_cast<float>(size)) - 0.5f;
                const float x_floor = floor_small(x);
                const float y_floor = floor_small(y);
                f.fx[k] = x - x_floor;
                f.fy[k] = y - y_floor;
                f.x[k] = static_cast<int32_t>(x_floor);
                f.y[k] = static_cast<int32_t>(y_floor);
            }
            return f;
        }

        // The four taps of each lane, top left, top right, bottom left, bottom right, read lane by
        // lane into one array per tap and channel, so the arithmetic on them vectorizes.
        using Taps4 = std::array<Vec3Lanes, 4>;

        void set_tap(Taps4 &taps, size_t tap, size_t k, const vec3 &v)
        {
            taps[tap].x[k] = v.x;
            taps[tap].y[k] = v.y;
            taps[tap].z[k] = v.z;
        }

        Vec3Lanes blend(const Taps4 &taps, const Footprint &f)
        {
            Vec3Lanes out;
            const auto channel = [&](Lanes Vec3Lanes::*c)
            {
                const Lanes &a = taps[0].*c;
                const Lanes &b = taps[1].*c;
                const Lanes &d = taps[2].*c;
                const Lanes &e = taps[3].*c;
                Lanes &result = out.*c;
                for (size_t k = 0; k < LANES; ++k)
                {
                    const float top = a[k] + ((b[k] - a[k]) * f.fx[k]);
                    const float bottom = d[k] + ((e[k] - d[k]) * f.fx[k]);
                    result[k] = top + ((bottom - top) * f.fy[k]);
                }
            };
            channel(&Vec3Lanes::x);
            channel(&Vec3Lanes::y);
            channel(&Vec3Lanes::z);
            return out;
        }

        // sample_cube's bilinear read of one bordered level per lane.
        Vec3Lanes bilinear_bordered(const std::vector<vec3> &texels, uint32_t size, const CubeCoordLanes &c)
        {
            const uint32_t stride = size + 2;
            const auto last = static_cast<int32_t>(size - 1);
            const Footprint f = footprint(size, c);
            std::array<uint32_t, LANES> at{};
            for (size_t k = 0; k < LANES; ++k)
            {
                // s and t in [0, 1] keep the floors in [-1, size - 1]; the clamp keeps reads in the face.
                const auto x0 = static_cast<uint32_t>(std::clamp(f.x[k], -1, last) + 1);
                const auto y0 = static_cast<uint32_t>(std::clamp(f.y[k], -1, last) + 1);
                at[k] = (((static_cast<uint32_t>(c.face[k]) * stride) + y0) * stride) + x0;
            }
            Taps4 taps;
            for (size_t k = 0; k < LANES; ++k)
            {
                const vec3 *texel = texels.data() + at[k];
                set_tap(taps, 0, k, texel[0]);
                set_tap(taps, 1, k, texel[1]);
                set_tap(taps, 2, k, texel[stride]);
                set_tap(taps, 3, k, texel[stride + 1]);
            }
            return blend(taps, f);
        }

        struct Taps
        {
            std::vector<uint32_t> first;
            std::vector<uint32_t> count;
            std::vector<float> weights; // `stride` per destination texel
            uint32_t stride = 0;
        };

        // Overlaps are counted in units of 1 / (src * dst), so they are exact integers: source
        // texel i spans [i * dst, (i + 1) * dst) and destination texel x spans [x * src, (x + 1) * src).
        Taps box_taps(uint32_t src, uint32_t dst)
        {
            Taps taps;
            taps.stride = (src / dst) + 2;
            taps.first.resize(dst);
            taps.count.resize(dst);
            taps.weights.assign(size_t{ dst } * taps.stride, 0.0f);
            for (uint32_t x = 0; x < dst; ++x)
            {
                const uint64_t lo = uint64_t{ x } * src;
                const uint64_t hi = lo + src;
                const auto first = static_cast<uint32_t>(lo / dst);
                const auto last = static_cast<uint32_t>((hi - 1) / dst);
                taps.first[x] = first;
                taps.count[x] = last - first + 1;
                for (uint32_t i = first; i <= last; ++i)
                {
                    const uint64_t overlap = std::min(hi, uint64_t{ i + 1 } * dst) - std::max(lo, uint64_t{ i } * dst);
                    taps.weights[(size_t{ x } * taps.stride) + (i - first)] =
                        static_cast<float>(static_cast<double>(overlap) / static_cast<double>(src));
                }
            }
            return taps;
        }

        // Destination texel (x, y) of box_resample, each source row of its footprint resampled
        // across and then the rows down, as box_resample adds them.
        vec3 box_texel(const vec3 *src, uint32_t src_width, const Taps &across, const Taps &down, size_t x, size_t y)
        {
            const float *across_weights = &across.weights[x * across.stride];
            const float *down_weights = &down.weights[y * down.stride];
            vec3 sum;
            for (uint32_t j = 0; j < down.count[y]; ++j)
            {
                const vec3 *in = src + ((size_t{ down.first[y] } + j) * src_width);
                vec3 row;
                for (uint32_t i = 0; i < across.count[x]; ++i)
                {
                    row += in[across.first[x] + i] * across_weights[i];
                }
                sum += row * down_weights[j];
            }
            return sum;
        }
    } // namespace

    vec2 equirect_uv(const vec3 &d)
    {
        return { 0.5f + (std::atan2(d.z, d.x) * (0.5f / PI)), std::acos(std::clamp(d.y, -1.0f, 1.0f)) / PI };
    }

    CubeCoord cube_coord(const vec3 &d)
    {
        const float ax = std::fabs(d.x);
        const float ay = std::fabs(d.y);
        const float az = std::fabs(d.z);
        CubeCoord c;
        float sc = 0.0f;
        float tc = 0.0f;
        float ma = 0.0f;
        if (ax >= ay && ax >= az)
        {
            c.face = d.x >= 0.0f ? 0 : 1;
            sc = d.x >= 0.0f ? -d.z : d.z;
            tc = -d.y;
            ma = ax;
        }
        else if (ay >= az)
        {
            c.face = d.y >= 0.0f ? 2 : 3;
            sc = d.x;
            tc = d.y >= 0.0f ? d.z : -d.z;
            ma = ay;
        }
        else
        {
            c.face = d.z >= 0.0f ? 4 : 5;
            sc = d.z >= 0.0f ? d.x : -d.x;
            tc = -d.y;
            ma = az;
        }
        const float half_reciprocal = ma > 0.0f ? 0.5f / ma : 0.0f;
        c.s = (sc * half_reciprocal) + 0.5f;
        c.t = (tc * half_reciprocal) + 0.5f;
        return c;
    }

    vec3 cube_direction(uint32_t face, float sc, float tc)
    {
        switch (face)
        {
        case 0:
            return { 1.0f, -tc, -sc };
        case 1:
            return { -1.0f, -tc, sc };
        case 2:
            return { sc, 1.0f, tc };
        case 3:
            return { sc, -1.0f, -tc };
        case 4:
            return { sc, -tc, 1.0f };
        default:
            return { -sc, -tc, -1.0f };
        }
    }

    vec3 cube_texel_direction(uint32_t size, uint32_t face, uint32_t x, uint32_t y)
    {
        const float scale = 2.0f / static_cast<float>(size);
        return normalize(cube_direction(
            face, ((static_cast<float>(x) + 0.5f) * scale) - 1.0f, ((static_cast<float>(y) + 0.5f) * scale) - 1.0f
        ));
    }

    vec3 sample_equirect(const Equirect &image, vec2 uv)
    {
        const auto width = static_cast<int64_t>(image.width);
        const auto height = static_cast<int64_t>(image.height);
        const float x = (uv.x * static_cast<float>(image.width)) - 0.5f;
        const float y = (uv.y * static_cast<float>(image.height)) - 0.5f;
        const float x_floor = std::floor(x);
        const float y_floor = std::floor(y);
        const float fx = x - x_floor;
        const float fy = y - y_floor;
        const auto xi = static_cast<int64_t>(x_floor);
        const auto yi = static_cast<int64_t>(y_floor);
        const auto x0 = static_cast<size_t>(((xi % width) + width) % width);
        const auto x1 = static_cast<size_t>((((xi + 1) % width) + width) % width);
        const auto y0 = static_cast<size_t>(std::clamp<int64_t>(yi, 0, height - 1));
        const auto y1 = static_cast<size_t>(std::clamp<int64_t>(yi + 1, 0, height - 1));
        const size_t w = image.width;
        const vec3 top = lerp(image.texels[(y0 * w) + x0], image.texels[(y0 * w) + x1], fx);
        const vec3 bottom = lerp(image.texels[(y1 * w) + x0], image.texels[(y1 * w) + x1], fx);
        return lerp(top, bottom, fy);
    }

    FaceTexel edge_texel(uint32_t size, uint32_t face, int64_t x, int64_t y)
    {
        if (x >= 0 && y >= 0 && x < size && y < size)
        {
            return { face, static_cast<uint32_t>(x), static_cast<uint32_t>(y) };
        }
        const float scale = 2.0f / static_cast<float>(size);
        const float sc = ((static_cast<float>(x) + 0.5f) * scale) - 1.0f;
        const float tc = ((static_cast<float>(y) + 0.5f) * scale) - 1.0f;
        const CubeCoord c = cube_coord(cube_direction(face, sc, tc));
        const auto last = static_cast<float>(size - 1);
        return { c.face, static_cast<uint32_t>(std::clamp(std::floor(c.s * static_cast<float>(size)), 0.0f, last)),
                 static_cast<uint32_t>(std::clamp(std::floor(c.t * static_cast<float>(size)), 0.0f, last)) };
    }

    vec3 sample_cube(const FloatCube &cube, size_t level, const vec3 &d)
    {
        Vec3Lanes lanes;
        lanes.x.fill(d.x);
        lanes.y.fill(d.y);
        lanes.z.fill(d.z);
        const Vec3Lanes value = sample_cube(cube, level, lanes);
        return { value.x[0], value.y[0], value.z[0] };
    }

    Vec3Lanes sample_cube(const FloatCube &cube, size_t level, const Vec3Lanes &d)
    {
        const uint32_t size = cube.level_size(level);
        const std::vector<vec3> &texels = cube.levels[level];
        const CubeCoordLanes c = cube_coords(d);
        const Footprint f = footprint(size, c);
        Taps4 taps;
        for (size_t k = 0; k < LANES; ++k)
        {
            const auto face = static_cast<uint32_t>(c.face[k]);
            const int64_t x0 = f.x[k];
            const int64_t y0 = f.y[k];
            if (x0 >= 0 && y0 >= 0 && x0 + 1 < size && y0 + 1 < size)
            {
                const size_t at = texel_index(size, face, static_cast<uint32_t>(x0), static_cast<uint32_t>(y0));
                set_tap(taps, 0, k, texels[at]);
                set_tap(taps, 1, k, texels[at + 1]);
                set_tap(taps, 2, k, texels[at + size]);
                set_tap(taps, 3, k, texels[at + size + 1]);
                continue;
            }
            set_tap(taps, 0, k, fetch(texels, size, face, x0, y0));
            set_tap(taps, 1, k, fetch(texels, size, face, x0 + 1, y0));
            set_tap(taps, 2, k, fetch(texels, size, face, x0, y0 + 1));
            set_tap(taps, 3, k, fetch(texels, size, face, x0 + 1, y0 + 1));
        }
        return blend(taps, f);
    }

    BorderedCube add_borders(const FloatCube &cube, size_t first, platform::ThreadPool *pool)
    {
        BorderedCube out;
        out.size = cube.size;
        out.levels.resize(cube.levels.size());
        for (size_t level = first; level < cube.levels.size(); ++level)
        {
            const uint32_t size = cube.level_size(level);
            const uint32_t stride = size + 2;
            const std::vector<vec3> &source = cube.levels[level];
            std::vector<vec3> &texels = out.levels[level];
            texels.resize(size_t{ stride } * stride * 6);
            const auto rows = [&](size_t begin, size_t end, size_t /*slot*/)
            {
                for (size_t row = begin; row < end; ++row)
                {
                    const auto face = static_cast<uint32_t>(row / stride);
                    const int64_t y = static_cast<int64_t>(row % stride) - 1;
                    for (uint32_t x = 0; x < stride; ++x)
                    {
                        texels[(row * stride) + x] = fetch(source, size, face, int64_t{ x } - 1, y);
                    }
                }
            };
            const size_t count = size_t{ stride } * 6;
            if (pool == nullptr)
            {
                rows(0, count, 0);
            }
            else
            {
                pool->parallel_for(count, std::max<size_t>(1, ROW_GRAIN_TEXELS / stride), rows);
            }
        }
        return out;
    }

    Vec3Lanes sample_bordered(const BorderedCube &cube, size_t level, float fraction, const Vec3Lanes &d)
    {
        const CubeCoordLanes c = cube_coords(d);
        Vec3Lanes out = bilinear_bordered(cube.levels[level], cube.level_size(level), c);
        if (fraction <= 0.0f)
        {
            return out;
        }
        const Vec3Lanes coarse = bilinear_bordered(cube.levels[level + 1], cube.level_size(level + 1), c);
        for (size_t k = 0; k < LANES; ++k)
        {
            out.x[k] += (coarse.x[k] - out.x[k]) * fraction;
            out.y[k] += (coarse.y[k] - out.y[k]) * fraction;
            out.z[k] += (coarse.z[k] - out.z[k]) * fraction;
        }
        return out;
    }

    RASTERMINAL_NOINLINE void add_bordered(
        const BorderedCube &cube,
        size_t level,
        float fraction,
        const FrameLanes &frame,
        const vec3 &d,
        float weight,
        Vec3Lanes &sum
    )
    {
        const Vec3Lanes &t = frame.tangent;
        const Vec3Lanes &b = frame.bitangent;
        const Vec3Lanes &n = frame.normal;
        Vec3Lanes l;
        for (size_t k = 0; k < LANES; ++k)
        {
            l.x[k] = (t.x[k] * d.x) + (b.x[k] * d.y) + (n.x[k] * d.z);
            l.y[k] = (t.y[k] * d.x) + (b.y[k] * d.y) + (n.y[k] * d.z);
            l.z[k] = (t.z[k] * d.x) + (b.z[k] * d.y) + (n.z[k] * d.z);
        }
        const Vec3Lanes value = sample_bordered(cube, level, fraction, l);
        for (size_t k = 0; k < LANES; ++k)
        {
            sum.x[k] += value.x[k] * weight;
            sum.y[k] += value.y[k] * weight;
            sum.z[k] += value.z[k] * weight;
        }
    }

    void box_resample(
        const vec3 *src, uint32_t src_width, uint32_t src_height, vec3 *dst, uint32_t dst_width, uint32_t dst_height
    )
    {
        const Taps across = box_taps(src_width, dst_width);
        const Taps down = box_taps(src_height, dst_height);
        std::vector<vec3> rows(size_t{ src_height } * dst_width);
        for (size_t y = 0; y < src_height; ++y)
        {
            const vec3 *in = src + (y * src_width);
            for (size_t x = 0; x < dst_width; ++x)
            {
                vec3 sum;
                const float *weights = &across.weights[x * across.stride];
                for (uint32_t i = 0; i < across.count[x]; ++i)
                {
                    sum += in[across.first[x] + i] * weights[i];
                }
                rows[(y * dst_width) + x] = sum;
            }
        }
        for (size_t y = 0; y < dst_height; ++y)
        {
            const float *weights = &down.weights[y * down.stride];
            for (size_t x = 0; x < dst_width; ++x)
            {
                vec3 sum;
                for (uint32_t j = 0; j < down.count[y]; ++j)
                {
                    sum += rows[((size_t{ down.first[y] } + j) * dst_width) + x] * weights[j];
                }
                dst[(y * dst_width) + x] = sum;
            }
        }
    }

    Equirect halve(const Equirect &image, platform::ThreadPool *pool)
    {
        Equirect out;
        out.width = std::max(1U, image.width / 2);
        out.height = std::max(1U, image.height / 2);
        out.texels.resize(size_t{ out.width } * out.height);
        const Taps across = box_taps(image.width, out.width);
        const Taps down = box_taps(image.height, out.height);
        for_rows(
            pool, out.height, image.width * 2,
            [&](size_t begin, size_t end)
            {
                for (size_t y = begin; y < end; ++y)
                {
                    for (size_t x = 0; x < out.width; ++x)
                    {
                        out.texels[(y * out.width) + x] =
                            box_texel(image.texels.data(), image.width, across, down, x, y);
                    }
                }
            }
        );
        return out;
    }

    FloatCube equirect_to_cube(const Equirect &image, uint32_t size, platform::ThreadPool *pool)
    {
        FloatCube cube;
        cube.size = size;
        cube.levels.emplace_back(size_t{ size } * size * 6);
        std::vector<vec3> &texels = cube.levels[0];
        const auto rows = [&](size_t begin, size_t end, size_t /*slot*/)
        {
            for (size_t row = begin; row < end; ++row)
            {
                const auto face = static_cast<uint32_t>(row / size);
                const auto y = static_cast<uint32_t>(row % size);
                for (uint32_t x = 0; x < size; ++x)
                {
                    texels[texel_index(size, face, x, y)] =
                        sample_equirect(image, equirect_uv(cube_texel_direction(size, face, x, y)));
                }
            }
        };
        const size_t count = size_t{ size } * 6;
        if (pool == nullptr)
        {
            rows(0, count, 0);
        }
        else
        {
            pool->parallel_for(count, std::max<size_t>(1, ROW_GRAIN_TEXELS / size), rows);
        }
        return cube;
    }

    void build_cube_mips(FloatCube &cube, platform::ThreadPool *pool)
    {
        cube.levels.resize(1);
        for (size_t level = 1; cube.level_size(level - 1) > 1; ++level)
        {
            const uint32_t from = cube.level_size(level - 1);
            const uint32_t to = cube.level_size(level);
            const Taps taps = box_taps(from, to);
            std::vector<vec3> texels(size_t{ to } * to * 6);
            const std::vector<vec3> &previous = cube.levels[level - 1];
            const auto rows = [&](size_t begin, size_t end, size_t /*slot*/)
            {
                for (size_t row = begin; row < end; ++row)
                {
                    const auto face = static_cast<uint32_t>(row / to);
                    const size_t y = row % to;
                    const vec3 *src = previous.data() + texel_index(from, face, 0, 0);
                    vec3 *dst = texels.data() + (row * to);
                    for (size_t x = 0; x < to; ++x)
                    {
                        dst[x] = box_texel(src, from, taps, taps, x, y);
                    }
                }
            };
            const size_t count = size_t{ to } * 6;
            if (pool == nullptr)
            {
                rows(0, count, 0);
            }
            else
            {
                pool->parallel_for(count, std::max<size_t>(1, ROW_GRAIN_TEXELS / (size_t{ from } * 2)), rows);
            }
            cube.levels.push_back(std::move(texels));
        }
    }
} // namespace prep

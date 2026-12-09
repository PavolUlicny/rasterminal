#include "src/prep/cube_map.h"

#include "src/math/linalg.h"
#include "src/platform/thread_pool.h"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <numbers>
#include <utility>
#include <vector>

// Results must not depend on the pool size; see the CMake note on these files.
#if defined(_MSC_VER) && !defined(__clang__)
#pragma float_control(precise, on)
#pragma fp_contract(off)
#endif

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

        // sample_cube's bilinear read of one bordered level.
        vec3 bilinear_bordered(const std::vector<vec3> &texels, uint32_t size, const CubeCoord &c)
        {
            const size_t stride = size_t{ size } + 2;
            const float x = (c.s * static_cast<float>(size)) - 0.5f;
            const float y = (c.t * static_cast<float>(size)) - 0.5f;
            const float x_floor = std::floor(x);
            const float y_floor = std::floor(y);
            const float fx = x - x_floor;
            const float fy = y - y_floor;
            // s and t in [0, 1] keep the floors in [-1, size - 1]; the clamp keeps reads in the face.
            const int64_t last = int64_t{ size } - 1;
            const auto x0 = static_cast<size_t>(std::clamp<int64_t>(static_cast<int64_t>(x_floor), -1, last) + 1);
            const auto y0 = static_cast<size_t>(std::clamp<int64_t>(static_cast<int64_t>(y_floor), -1, last) + 1);
            const size_t at = (((size_t{ c.face } * stride) + y0) * stride) + x0;
            const vec3 top = lerp(texels[at], texels[at + 1], fx);
            const vec3 bottom = lerp(texels[at + stride], texels[at + stride + 1], fx);
            return lerp(top, bottom, fy);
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
        const uint32_t size = cube.level_size(level);
        const std::vector<vec3> &texels = cube.levels[level];
        const CubeCoord c = cube_coord(d);
        const float x = (c.s * static_cast<float>(size)) - 0.5f;
        const float y = (c.t * static_cast<float>(size)) - 0.5f;
        const float x_floor = std::floor(x);
        const float y_floor = std::floor(y);
        const float fx = x - x_floor;
        const float fy = y - y_floor;
        const auto x0 = static_cast<int64_t>(x_floor);
        const auto y0 = static_cast<int64_t>(y_floor);
        if (x0 >= 0 && y0 >= 0 && x0 + 1 < size && y0 + 1 < size)
        {
            const size_t at = texel_index(size, c.face, static_cast<uint32_t>(x0), static_cast<uint32_t>(y0));
            const vec3 top = lerp(texels[at], texels[at + 1], fx);
            const vec3 bottom = lerp(texels[at + size], texels[at + size + 1], fx);
            return lerp(top, bottom, fy);
        }
        const vec3 top = lerp(fetch(texels, size, c.face, x0, y0), fetch(texels, size, c.face, x0 + 1, y0), fx);
        const vec3 bottom =
            lerp(fetch(texels, size, c.face, x0, y0 + 1), fetch(texels, size, c.face, x0 + 1, y0 + 1), fx);
        return lerp(top, bottom, fy);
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

    vec3 sample_bordered(const BorderedCube &cube, size_t level, float fraction, const vec3 &d)
    {
        const CubeCoord c = cube_coord(d);
        const vec3 fine = bilinear_bordered(cube.levels[level], cube.level_size(level), c);
        if (fraction <= 0.0f)
        {
            return fine;
        }
        return lerp(fine, bilinear_bordered(cube.levels[level + 1], cube.level_size(level + 1), c), fraction);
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
            std::vector<vec3> texels(size_t{ to } * to * 6);
            const std::vector<vec3> &previous = cube.levels[level - 1];
            const auto faces = [&](size_t begin, size_t end, size_t /*slot*/)
            {
                for (size_t face = begin; face < end; ++face)
                {
                    box_resample(
                        previous.data() + texel_index(from, static_cast<uint32_t>(face), 0, 0), from, from,
                        texels.data() + texel_index(to, static_cast<uint32_t>(face), 0, 0), to, to
                    );
                }
            };
            if (pool == nullptr)
            {
                faces(0, 6, 0);
            }
            else
            {
                pool->parallel_for(6, std::max<size_t>(1, ROW_GRAIN_TEXELS / (size_t{ from } * from)), faces);
            }
            cube.levels.push_back(std::move(texels));
        }
    }
} // namespace prep

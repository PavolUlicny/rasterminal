#include "src/prep/texture_mips.h"

#include "src/platform/thread_pool.h"
#include "src/prep/prepared_scene.h"

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <memory>
#include <numeric>
#include <span>
#include <utility>
#include <vector>

namespace prep
{
    namespace
    {
        constexpr float UNORM16_MAX = 65535.0f;

        const std::array<float, 256> &srgb_table()
        {
            static const std::array<float, 256> table = []
            {
                std::array<float, 256> out{};
                for (size_t i = 0; i < out.size(); ++i)
                {
                    out[i] = srgb_to_linear(static_cast<float>(i) / 255.0f);
                }
                return out;
            }();
            return table;
        }

        // Code k + 1 starts at the linear value of the encoded midpoint (k + 0.5) / 255, so the
        // number of steps at or below a value is its nearest 8-bit sRGB code.
        const std::array<float, 255> &srgb_steps()
        {
            static const std::array<float, 255> steps = []
            {
                std::array<float, 255> out{};
                for (size_t k = 0; k < out.size(); ++k)
                {
                    out[k] = srgb_to_linear((static_cast<float>(k) + 0.5f) / 255.0f);
                }
                return out;
            }();
            return steps;
        }

        // Positive floats below 2 in buckets of their top 16 bits (the exponent and 7 mantissa
        // bits), each holding the code of its smallest value. A bucket spans 2^-7 of its values,
        // closer than any two steps lie, so it holds at most one step.
        constexpr size_t SRGB8_BUCKETS = 0x4000;

        const std::array<uint8_t, SRGB8_BUCKETS> &srgb8_buckets()
        {
            static const std::array<uint8_t, SRGB8_BUCKETS> buckets = []
            {
                const std::array<float, 255> &steps = srgb_steps();
                std::array<uint8_t, SRGB8_BUCKETS> out{};
                for (size_t b = 0; b < out.size(); ++b)
                {
                    const auto smallest = std::bit_cast<float>(static_cast<uint32_t>(b << 16U));
                    out.at(b) = static_cast<uint8_t>(std::ranges::upper_bound(steps, smallest) - steps.begin());
                }
                return out;
            }();
            return buckets;
        }

        // Rounds to nearest, halves up. Clamping first keeps the sum non-negative and in range, so
        // truncation after adding 0.5 cannot hit the cases std::lround exists for.
        uint32_t quantize(float value, float max)
        {
            if (!std::isfinite(value))
            {
                return 0;
            }
            // NOLINTNEXTLINE(bugprone-incorrect-roundings): non-negative and bounded, see above.
            return static_cast<uint32_t>((std::clamp(value, 0.0f, 1.0f) * max) + 0.5f);
        }

        uint16_t unorm16(float value)
        {
            return static_cast<uint16_t>(quantize(value, UNORM16_MAX));
        }

        uint16_t load16(const uint8_t *bytes)
        {
            uint16_t value = 0;
            std::memcpy(&value, bytes, sizeof(value));
            return value;
        }

        void store16(uint8_t *bytes, uint16_t value)
        {
            std::memcpy(bytes, &value, sizeof(value));
        }

        // A row of stored texels as linear RGBA floats.
        void decode_row(const uint8_t *src, uint32_t width, TexelFormat format, bool srgb, float *out)
        {
            const size_t components = size_t{ width } * 4;
            switch (format)
            {
            case TexelFormat::RGBA8:
            {
                const std::array<float, 256> &table = srgb_table();
                for (size_t i = 0; i < components; ++i)
                {
                    const bool color = srgb && (i % 4) != 3;
                    out[i] = color ? table[src[i]] : static_cast<float>(src[i]) / 255.0f;
                }
                return;
            }
            case TexelFormat::RGBA16:
                for (size_t i = 0; i < components; ++i)
                {
                    out[i] = static_cast<float>(load16(src + (i * 2))) / UNORM16_MAX;
                }
                return;
            case TexelFormat::RGBA16F:
                for (size_t i = 0; i < components; ++i)
                {
                    out[i] = half_to_float(load16(src + (i * 2)));
                }
                return;
            case TexelFormat::RGBA32F:
                std::memcpy(out, src, components * sizeof(float));
                return;
            }
        }

        // Scales alpha for coverage. A scale above 1 stops at 1, or at the texel's own alpha when a
        // float image stores more.
        float scaled_alpha(float alpha, float scale)
        {
            return scale == 1.0f ? alpha : std::min(alpha * scale, std::max(alpha, 1.0f));
        }

        void encode_row(const float *in, uint32_t width, TexelFormat format, bool srgb, float alpha_scale, uint8_t *dst)
        {
            const size_t components = size_t{ width } * 4;
            for (size_t i = 0; i < components; ++i)
            {
                const bool alpha = (i % 4) == 3;
                const float value = alpha ? scaled_alpha(in[i], alpha_scale) : in[i];
                switch (format)
                {
                case TexelFormat::RGBA8:
                    dst[i] = (srgb && !alpha) ? srgb8(value) : unorm8(value);
                    break;
                case TexelFormat::RGBA16:
                    store16(dst + (i * 2), unorm16(value));
                    break;
                case TexelFormat::RGBA16F:
                    store16(dst + (i * 2), float_to_half(value));
                    break;
                case TexelFormat::RGBA32F:
                    std::memcpy(dst + (i * 4), &value, sizeof(value));
                    break;
                }
            }
        }

        // Alpha as the level stores it, so coverage is measured on what the sampler will read.
        float stored_alpha(float alpha, TexelFormat format)
        {
            switch (format)
            {
            case TexelFormat::RGBA8:
                return static_cast<float>(unorm8(alpha)) / 255.0f;
            case TexelFormat::RGBA16:
                return static_cast<float>(unorm16(alpha)) / UNORM16_MAX;
            case TexelFormat::RGBA16F:
                return half_to_float(float_to_half(alpha));
            case TexelFormat::RGBA32F:
                return alpha;
            }
            return alpha;
        }

        // An alpha test passes at or above the cutoff, as glTF's mask mode does.
        bool passes(float alpha, float cutoff)
        {
            // Checked first: MSVC's /fp:fast lets NaN pass the comparison.
            return std::isfinite(alpha) && alpha >= cutoff;
        }

        // A destination texel covers source texels [x * src / dst, (x + 1) * src / dst) and
        // weighs each by its overlap. Overlaps are counted in units of 1 / dst, so they are exact.
        // With dst = max(1, floor(src / 2)) a footprint spans at most 3 source texels: it is 2
        // wide for even sizes and 2 + 1 / dst wide for odd ones, ending on a texel border when it
        // would reach a fourth.
        struct Taps
        {
            uint32_t first = 0;
            uint32_t count = 0;
            std::array<float, 3> weights = {};
        };

        std::vector<Taps> box_taps(uint32_t src, uint32_t dst)
        {
            std::vector<Taps> out(dst);
            for (uint32_t x = 0; x < dst; ++x)
            {
                const uint64_t lo = uint64_t{ x } * src;
                const uint64_t hi = lo + src;
                Taps &t = out[x];
                t.first = static_cast<uint32_t>(lo / dst);
                for (uint64_t i = t.first; i * dst < hi && t.count < t.weights.size(); ++i)
                {
                    const uint64_t overlap = std::min(hi, (i + 1) * dst) - std::max(lo, i * dst);
                    t.weights[t.count] = static_cast<float>(overlap) / static_cast<float>(src);
                    ++t.count;
                }
            }
            return out;
        }

        void renormalize(std::array<float, 4> &texel)
        {
            std::array<float, 3> n = { (texel[0] * 2.0f) - 1.0f, (texel[1] * 2.0f) - 1.0f, (texel[2] * 2.0f) - 1.0f };
            const float squared = (n[0] * n[0]) + (n[1] * n[1]) + (n[2] * n[2]);
            if (std::isfinite(squared) && squared > 0.0f)
            {
                const float inverse_length = 1.0f / std::sqrt(squared);
                std::ranges::transform(n, n.begin(), [inverse_length](float c) { return c * inverse_length; });
            }
            else
            {
                n = { 0.0f, 0.0f, 1.0f };
            }
            for (size_t c = 0; c < 3; ++c)
            {
                texel[c] = (n[c] * 0.5f) + 0.5f;
            }
        }

        struct Level
        {
            const MipLevel *shape = nullptr;
            // Linear RGBA floats; null for level 0, which is read from the stored texels.
            const float *plane = nullptr;
        };

        // Filters `src` into `dst_plane`, the linear RGBA floats of `dst`, before any coverage scale.
        void filter(
            const PreparedImage &image,
            const Level &src,
            const MipLevel &dst,
            bool srgb,
            bool normal,
            std::span<float> dst_plane,
            platform::ThreadPool *pool
        )
        {
            const MipLevel &shape = *src.shape;
            const std::vector<Taps> across = box_taps(shape.width, dst.width);
            const std::vector<Taps> down = box_taps(shape.height, dst.height);
            const size_t src_components = size_t{ shape.width } * 4;
            const size_t src_row_bytes = size_t{ shape.width } * texel_size(image.format);
            for_rows(
                pool, dst.height, dst.width,
                [&](size_t first, size_t end)
                {
                    std::vector<float> decoded(src.plane == nullptr ? src_components : 0);
                    std::vector<float> column(src_components);
                    for (size_t y = first; y < end; ++y)
                    {
                        const Taps &v = down[y];
                        for (uint32_t k = 0; k < v.count; ++k)
                        {
                            const size_t row = size_t{ v.first } + k;
                            const float *in = nullptr;
                            if (src.plane == nullptr)
                            {
                                const uint8_t *bytes = image.texels.data() + shape.offset + (row * src_row_bytes);
                                decode_row(bytes, shape.width, image.format, srgb, decoded.data());
                                in = decoded.data();
                            }
                            else
                            {
                                in = src.plane + (row * src_components);
                            }
                            const float w = v.weights[k];
                            if (k == 0)
                            {
                                std::transform(in, in + src_components, column.begin(), [w](float c) { return w * c; });
                            }
                            else
                            {
                                for (size_t i = 0; i < src_components; ++i)
                                {
                                    column[i] += w * in[i];
                                }
                            }
                        }
                        float *out = dst_plane.data() + (y * dst.width * 4);
                        for (uint32_t x = 0; x < dst.width; ++x)
                        {
                            const Taps &h = across[x];
                            std::array<float, 4> sum = {};
                            for (uint32_t k = 0; k < h.count; ++k)
                            {
                                const float *in = column.data() + ((size_t{ h.first } + k) * 4);
                                for (size_t c = 0; c < 4; ++c)
                                {
                                    sum[c] += h.weights[k] * in[c];
                                }
                            }
                            if (normal)
                            {
                                renormalize(sum);
                            }
                            std::ranges::copy(sum, out + (size_t{ x } * 4));
                        }
                    }
                }
            );
        }

        // Level 0 texels whose alpha passes the test.
        uint64_t count_top(const PreparedImage &image, float cutoff, platform::ThreadPool *pool)
        {
            const MipLevel &top = image.levels.front();
            const size_t row_bytes = size_t{ top.width } * texel_size(image.format);
            std::vector<uint64_t> rows(top.height);
            for_rows(
                pool, top.height, top.width,
                [&](size_t first, size_t end)
                {
                    std::vector<float> decoded(size_t{ top.width } * 4);
                    for (size_t y = first; y < end; ++y)
                    {
                        decode_row(
                            image.texels.data() + top.offset + (y * row_bytes), top.width, image.format, false,
                            decoded.data()
                        );
                        uint64_t passing = 0;
                        for (size_t x = 0; x < top.width; ++x)
                        {
                            passing += passes(decoded[(x * 4) + 3], cutoff) ? 1u : 0u;
                        }
                        rows[y] = passing;
                    }
                }
            );
            return std::accumulate(rows.begin(), rows.end(), uint64_t{ 0 });
        }

        // Texels of a filtered level whose alpha, scaled and stored, passes the test.
        uint64_t count_scaled(
            std::span<const float> plane,
            const MipLevel &level,
            TexelFormat format,
            float cutoff,
            float scale,
            platform::ThreadPool *pool
        )
        {
            std::vector<uint64_t> rows(level.height);
            for_rows(
                pool, level.height, level.width,
                [&](size_t first, size_t end)
                {
                    for (size_t y = first; y < end; ++y)
                    {
                        const float *row = plane.data() + (y * level.width * 4);
                        uint64_t passing = 0;
                        for (size_t x = 0; x < level.width; ++x)
                        {
                            const float alpha = stored_alpha(scaled_alpha(row[(x * 4) + 3], scale), format);
                            passing += passes(alpha, cutoff) ? 1u : 0u;
                        }
                        rows[y] = passing;
                    }
                }
            );
            return std::accumulate(rows.begin(), rows.end(), uint64_t{ 0 });
        }

        float smallest_positive_alpha(std::span<const float> plane)
        {
            float smallest = std::numeric_limits<float>::infinity();
            for (size_t i = 3; i < plane.size(); i += 4)
            {
                const float alpha = plane[i];
                if (std::isfinite(alpha) && alpha > 0.0f)
                {
                    smallest = std::min(smallest, alpha);
                }
            }
            return smallest;
        }

        // Bisection steps on the alpha scale; Castano uses 10 on [0, 4], the range here reaches
        // the scale that lifts the faintest texel over the cutoff.
        constexpr int SCALE_STEPS = 16;
        // Keeps the range finite when a level holds a tiny positive alpha; beyond it a scale only
        // lifts texels too faint to matter.
        constexpr float MAX_SCALE = 65536.0f;

        // The alpha scale that brings a level's coverage closest to `wanted` (Castano, "Computing
        // Alpha Mipmaps", 2010). Coverage grows with the scale, so bisection finds the step.
        float coverage_scale(
            std::span<const float> plane,
            const MipLevel &level,
            TexelFormat format,
            float cutoff,
            double wanted,
            platform::ThreadPool *pool
        )
        {
            const double texels = static_cast<double>(level.width) * static_cast<double>(level.height);
            const auto fraction = [&](float scale)
            { return static_cast<double>(count_scaled(plane, level, format, cutoff, scale, pool)) / texels; };
            const double at_one = fraction(1.0f);
            const float faintest = smallest_positive_alpha(plane);
            if (at_one == wanted || !std::isfinite(faintest))
            {
                return 1.0f;
            }
            float low = 0.0f;
            float high = std::clamp(2.0f * cutoff / faintest, 1.0f, MAX_SCALE);
            double low_fraction = fraction(low);
            double high_fraction = fraction(high);
            for (int step = 0; step < SCALE_STEPS; ++step)
            {
                const float middle = 0.5f * (low + high);
                const double middle_fraction = fraction(middle);
                if (middle_fraction < wanted)
                {
                    low = middle;
                    low_fraction = middle_fraction;
                }
                else
                {
                    high = middle;
                    high_fraction = middle_fraction;
                }
            }
            // Ties keep the unscaled level, then prefer the larger scale.
            float best = 1.0f;
            double best_error = std::abs(at_one - wanted);
            for (const auto &[scale, reached] : { std::pair{ high, high_fraction }, std::pair{ low, low_fraction } })
            {
                if (std::abs(reached - wanted) < best_error)
                {
                    best = scale;
                    best_error = std::abs(reached - wanted);
                }
            }
            return best;
        }
    } // namespace

    size_t texel_size(TexelFormat format)
    {
        switch (format)
        {
        case TexelFormat::RGBA8:
            return 4;
        case TexelFormat::RGBA16:
        case TexelFormat::RGBA16F:
            return 8;
        case TexelFormat::RGBA32F:
            return 16;
        }
        return 4;
    }

    uint8_t srgb8(float linear)
    {
        const auto bits = std::bit_cast<uint32_t>(linear);
        if (!std::isfinite(linear) || (bits >> 31U) != 0)
        {
            return 0;
        }
        const size_t bucket = bits >> 16U;
        if (bucket >= SRGB8_BUCKETS)
        {
            return UINT8_MAX;
        }
        const uint8_t code = srgb8_buckets()[bucket];
        return code < UINT8_MAX && srgb_steps()[code] <= linear ? code + 1 : code;
    }

    float srgb_to_linear(float encoded)
    {
        return encoded <= 0.04045f ? encoded / 12.92f : std::pow((encoded + 0.055f) / 1.055f, 2.4f);
    }

    uint16_t float_to_half(float value)
    {
        const auto bits = std::bit_cast<uint32_t>(value);
        const auto sign = static_cast<uint16_t>((bits >> 16u) & 0x8000u);
        const uint32_t exponent = (bits >> 23u) & 0xffu;
        uint32_t mantissa = bits & 0x7fffffu;
        if (exponent == 0xffu)
        {
            return static_cast<uint16_t>(sign | 0x7c00u | (mantissa != 0 ? 0x200u : 0u));
        }
        const int biased = static_cast<int>(exponent) - 127 + 15;
        if (biased >= 31)
        {
            return static_cast<uint16_t>(sign | 0x7c00u);
        }
        if (biased <= 0)
        {
            // Subnormal half: the value is mantissa * 2^-24 with the implicit bit restored.
            if (biased < -10)
            {
                return sign;
            }
            mantissa |= 0x800000u;
            const auto shift = static_cast<uint32_t>(14 - biased);
            uint32_t half = mantissa >> shift;
            const uint32_t rest = mantissa & ((1u << shift) - 1u);
            const uint32_t halfway = 1u << (shift - 1u);
            if (rest > halfway || (rest == halfway && (half & 1u) != 0))
            {
                ++half;
            }
            return static_cast<uint16_t>(sign | half);
        }
        // A carry out of the mantissa rounds into the exponent, up to infinity.
        uint32_t half = (static_cast<uint32_t>(biased) << 10u) | (mantissa >> 13u);
        const uint32_t rest = mantissa & 0x1fffu;
        if (rest > 0x1000u || (rest == 0x1000u && (half & 1u) != 0))
        {
            ++half;
        }
        return static_cast<uint16_t>(sign | half);
    }

    float half_to_float(uint16_t half)
    {
        const uint32_t sign = (uint32_t{ half } & 0x8000u) << 16u;
        const uint32_t exponent = (uint32_t{ half } >> 10u) & 0x1fu;
        const uint32_t mantissa = uint32_t{ half } & 0x3ffu;
        if (exponent == 0)
        {
            const float magnitude = std::ldexp(static_cast<float>(mantissa), -24);
            return sign != 0 ? -magnitude : magnitude;
        }
        if (exponent == 0x1fu)
        {
            return std::bit_cast<float>(sign | 0x7f800000u | (mantissa << 13u));
        }
        return std::bit_cast<float>(sign | ((exponent + 112u) << 23u) | (mantissa << 13u));
    }

    uint8_t unorm8(float value)
    {
        return static_cast<uint8_t>(quantize(value, 255.0f));
    }

    void lay_out_levels(PreparedImage &image, uint32_t width, uint32_t height, std::vector<uint8_t> top)
    {
        image.layers = 1;
        image.levels.clear();
        const size_t bytes = texel_size(image.format);
        size_t offset = 0;
        while (true)
        {
            image.levels.push_back(MipLevel{ width, height, offset });
            offset += size_t{ width } * height * bytes;
            if (width == 1 && height == 1)
            {
                break;
            }
            width = std::max(1u, width / 2);
            height = std::max(1u, height / 2);
        }
        const size_t total = offset + (image.format == TexelFormat::RGBA8 ? RGBA8_TAIL_BYTES : 0);
        if (top.empty())
        {
            image.texels.assign(total, 0);
            return;
        }
        image.texels = std::move(top);
        image.texels.resize(total);
    }

    void generate_mips(PreparedImage &image, const MipOptions &options, platform::ThreadPool *pool)
    {
        if (image.levels.size() < 2)
        {
            return;
        }
        const bool srgb = options.srgb && image.format == TexelFormat::RGBA8;
        const bool normal = options.normal && image.format == TexelFormat::RGBA8;
        // Checked first: MSVC's /fp:fast lets NaN pass the comparison.
        const bool coverage = std::isfinite(options.coverage_cutoff) && options.coverage_cutoff > 0.0f;
        double wanted = 0.0;
        if (coverage)
        {
            const MipLevel &top = image.levels.front();
            wanted = static_cast<double>(count_top(image, options.coverage_cutoff, pool)) /
                     (static_cast<double>(top.width) * static_cast<double>(top.height));
        }
        const size_t bytes = texel_size(image.format);
        // Level i is filtered from level i - 1 before its coverage scale, so scales do not
        // compound. Odd levels use the first `large` floats and even levels the rest; each fits
        // since levels only shrink. Left uninitialized, since the filter writes every float, so
        // the pages are first touched by the pool rather than by one thread.
        const auto floats = [&](size_t i) { return size_t{ image.levels[i].width } * image.levels[i].height * 4; };
        const size_t large = floats(1);
        const size_t small = image.levels.size() > 2 ? floats(2) : 0;
        // NOLINTNEXTLINE(modernize-make-unique,cppcoreguidelines-owning-memory)
        const std::unique_ptr<float[]> storage(new float[large + small]);
        const std::span<float> planes(storage.get(), large + small);
        const float *previous = nullptr;
        for (size_t i = 1; i < image.levels.size(); ++i)
        {
            const MipLevel &dst = image.levels[i];
            const std::span<float> current = planes.subspan(i % 2 == 1 ? 0 : large, floats(i));
            filter(image, Level{ &image.levels[i - 1], previous }, dst, srgb, normal, current, pool);
            const float scale =
                coverage ? coverage_scale(current, dst, image.format, options.coverage_cutoff, wanted, pool) : 1.0f;
            for_rows(
                pool, dst.height, dst.width,
                [&](size_t first, size_t end)
                {
                    for (size_t y = first; y < end; ++y)
                    {
                        encode_row(
                            current.data() + (y * dst.width * 4), dst.width, image.format, srgb, scale,
                            image.texels.data() + dst.offset + (y * dst.width * bytes)
                        );
                    }
                }
            );
            previous = current.data();
        }
    }
} // namespace prep

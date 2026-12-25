#include "tests/random.h"
#include "tests/render/cpu/probes.h"
#include "tests/render/cpu/shared_math_cases.h"
#include "tests/test.h"

#include "src/prep/material.h"
#include "src/prep/prepared_scene.h"
#include "src/render/cpu/data/materials.h"
#include "src/render/cpu/kernels.h"
#include "src/render/cpu/levels.h"

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <random>
#include <string>
#include <vector>

// The texture filters against the Vulkan specification's formulas in double, on images of every shape and
// sampler, one coordinate per lane.
namespace
{
    namespace ref = shared_math_cases::reference;
    using prep::TexelFormat;
    using Texel = std::array<double, 4>;

    // What an image holds.
    struct Content
    {
        TexelFormat format = TexelFormat::RGBA8;
        // One dark color, where an error that every texel adds the same way shows most.
        bool flat = false;
    };

    // The value of a half's bits.
    double half_value(uint32_t bits)
    {
        const auto exponent = static_cast<int32_t>((bits >> 10) & 31U);
        const auto mantissa = static_cast<double>(bits & 1023U);
        const double size = exponent == 0 ? std::ldexp(mantissa, -24) : std::ldexp(1024.0 + mantissa, exponent - 25);
        return (bits & 0x8000U) != 0 ? -size : size;
    }

    // The next channel of an image: its bits in the image's format and its value.
    struct Code
    {
        uint32_t bits = 0;
        double value = 0.0;
    };

    Code random_code(std::mt19937 &random, const Content &content)
    {
        // Codes at their ends take the weights to theirs.
        const uint32_t kind = content.flat ? 2 : random_below(random, 4);
        switch (content.format)
        {
        case TexelFormat::RGBA8:
        {
            const uint32_t code = kind == 0 ? 0 : (kind == 1 ? 255 : random_below(random, content.flat ? 60 : 256));
            return { .bits = code, .value = code / 255.0 };
        }
        case TexelFormat::RGBA16:
        {
            const uint32_t code = kind == 0 ? 0 : (kind == 1 ? 65535 : random_below(random, 65536));
            return { .bits = code, .value = code / 65535.0 };
        }
        case TexelFormat::RGBA16F:
        {
            // Finite, of either sign.
            const uint32_t code = random_below(random, 0x7C00) | (random_below(random, 2) << 15U);
            return { .bits = code, .value = half_value(code) };
        }
        case TexelFormat::RGBA32F:
            break;
        }
        const float value = static_cast<float>(random_below(random, 1U << 20U)) - 1000.0f;
        return { .bits = std::bit_cast<uint32_t>(value), .value = static_cast<double>(value) };
    }

    size_t channel_bytes(TexelFormat format)
    {
        return format == TexelFormat::RGBA8 ? 1 : (format == TexelFormat::RGBA32F ? 4 : 2);
    }

    // Appends the low `size` bytes of `bits` as the machine orders them.
    void append(std::vector<uint8_t> &out, uint32_t bits, size_t size)
    {
        const auto put = [&out](const auto &bytes) { out.insert(out.end(), bytes.begin(), bytes.end()); };
        switch (size)
        {
        case 1:
            out.push_back(static_cast<uint8_t>(bits));
            break;
        case 2:
            put(std::bit_cast<std::array<uint8_t, 2>>(static_cast<uint16_t>(bits)));
            break;
        default:
            put(std::bit_cast<std::array<uint8_t, 4>>(bits));
        }
    }

    // A random image with `levels` levels.
    struct Image
    {
        std::vector<int32_t> words;
        std::vector<Texel> values; // of every level, as stored
        render::cpu::ShadeTexture texture;

        Image(std::mt19937 &random, const Content &content, int32_t width, int32_t height, int32_t levels)
        {
            texture.format = content.format;
            texture.level_count = levels;
            int32_t texels = 0;
            for (int32_t k = 0; k < levels; ++k)
            {
                texture.width[k] = std::max(width >> k, 1);
                texture.height[k] = std::max(height >> k, 1);
                texture.first_texel[k] = texels;
                texels += texture.width[k] * texture.height[k];
            }
            values.resize(static_cast<size_t>(texels));
            const size_t bytes = channel_bytes(content.format);
            std::vector<uint8_t> packed;
            std::array<Code, 4> texel{};
            for (Texel &value : values)
            {
                for (size_t c = 0; c < 4; ++c)
                {
                    texel.at(c) = content.flat && &value != values.data() ? texel.at(c) : random_code(random, content);
                    value.at(c) = texel.at(c).value;
                    append(packed, texel.at(c).bits, bytes);
                }
            }
            // RGBA8 has a word after its last texel.
            words.resize((packed.size() / 4) + (content.format == TexelFormat::RGBA8 ? 1 : 0));
            std::memcpy(words.data(), packed.data(), packed.size());
            texture.words = words.data();
        }

        [[nodiscard]] Texel at(int32_t level, int64_t x, int64_t y, bool srgb) const
        {
            const auto wrapped = [](int64_t i, int64_t size, prep::Wrap wrap)
            {
                const int64_t period = wrap == prep::Wrap::MirroredRepeat ? 2 * size : size;
                const int64_t in = ((i % period) + period) % period;
                switch (wrap)
                {
                case prep::Wrap::ClampToEdge:
                    return std::clamp<int64_t>(i, 0, size - 1);
                case prep::Wrap::MirroredRepeat:
                    return in < size ? in : period - 1 - in;
                case prep::Wrap::Repeat:
                    break;
                }
                return in;
            };
            const int64_t width = texture.width[level];
            const int64_t index = (wrapped(y, texture.height[level], texture.sampler.wrap_v) * width) +
                                  wrapped(x, width, texture.sampler.wrap_u) + texture.first_texel[level];
            Texel out = values.at(static_cast<size_t>(index));
            for (size_t c = 0; srgb && c < 3; ++c)
            {
                out.at(c) = ref::srgb_decode(out.at(c));
            }
            return out;
        }
    };

    Texel filled(double value)
    {
        Texel out{};
        out.fill(value);
        return out;
    }

    struct Coordinates
    {
        double s = 0.0;
        double t = 0.0;
        std::array<double, 2> dx{}; // of s and t
        std::array<double, 2> dy{};
    };

    // A filtered texel and how far the filter may be from it.
    struct Filtered
    {
        Texel value{};
        Texel bound{}; // without the roundings of the weights, which rounded_weights gives
        // simd::LinearSum splits a row in 255ths and rounds it, which adds this much.
        Texel row_bound{};
        // The texels' smallest and largest values, and how many bilinear samples read them.
        Texel low = filled(std::numeric_limits<double>::infinity());
        Texel high = filled(-std::numeric_limits<double>::infinity());
        int samples = 0;
        // Nearest filters and probe counts jump there, and rounding may take either side.
        bool on_an_edge = false;

        // A bilinear sample's weights are up to 3 roundings of a 32767th off. They still add up to one,
        // so where the texels are alike that changes nothing.
        [[nodiscard]] double rounded_weights(size_t c) const
        {
            return samples * (3.0 / 32767.0) * (high.at(c) - low.at(c));
        }
        // The floats that sum an image in any format but RGBA8.
        [[nodiscard]] double rounded_sums(size_t c) const
        {
            return 2e-6 * std::max(std::abs(high.at(c)), std::abs(low.at(c)));
        }
    };

    // One bilinear or nearest sample of a level, times `weight`.
    void add_sample(
        const Image &image, int32_t level, bool linear, bool srgb, double s, double t, double weight, Filtered &out
    )
    {
        const double u = (s * image.texture.width[level]) - (linear ? 0.5 : 0.0);
        const double v = (t * image.texture.height[level]) - (linear ? 0.5 : 0.0);
        const double a = u - std::floor(u);
        const double b = v - std::floor(v);
        const auto x = static_cast<int64_t>(std::floor(u));
        const auto y = static_cast<int64_t>(std::floor(v));
        // Up to 1/512 texel by rounding, and the floats' own error far from 0.
        constexpr double step = (1.0 / 512.0) + 2e-4;
        const std::array<std::array<double, 2>, 2> of = { { { (1.0 - a) * (1.0 - b), a * (1.0 - b) },
                                                            { (1.0 - a) * b, a * b } } };
        if (!linear)
        {
            const auto near = [](double f) { return f < step || f > 1.0 - step; };
            out.on_an_edge = out.on_an_edge || near(a) || near(b);
        }
        std::array<std::array<Texel, 2>, 2> texels{};
        for (int64_t j = 0; j < 2; ++j)
        {
            for (int64_t i = 0; i < 2; ++i)
            {
                texels.at(static_cast<size_t>(j)).at(static_cast<size_t>(i)) = image.at(level, x + i, y + j, srgb);
            }
        }
        for (size_t c = 0; c < 4; ++c)
        {
            const double t00 = texels[0][0].at(c);
            const double t10 = texels[0][1].at(c);
            const double t01 = texels[1][0].at(c);
            const double t11 = texels[1][1].at(c);
            const double bilinear = (t00 * of[0][0]) + (t10 * of[0][1]) + (t01 * of[1][0]) + (t11 * of[1][1]);
            out.value.at(c) += weight * (linear ? bilinear : t00);
            const double across = std::max(std::abs(t10 - t00), std::abs(t11 - t01));
            const double down = std::max(std::abs(t01 - t00), std::abs(t11 - t10));
            // Half a unit of simd::LinearSum's for each of the two rows.
            out.row_bound.at(c) += linear ? weight * across / 514.0 : 0.0;
            out.row_bound.at(c) += 1.0 / 65025.0;
            out.bound.at(c) += linear ? weight * step * (across + down) : 0.0;
            out.bound.at(c) += srgb ? weight * 0.015 / 255.0 : 0.0; // the polynomial
            const auto [low, high] = std::minmax({ t00, t10, t01, t11 });
            out.low.at(c) = std::min(out.low.at(c), low);
            out.high.at(c) = std::max(out.high.at(c), high);
        }
        ++out.samples;
    }

    Filtered reference(const Image &image, bool srgb, const Coordinates &c)
    {
        const render::cpu::ShadeTexture &texture = image.texture;
        const auto rho = [&](const std::array<double, 2> &d)
        { return std::hypot(d[0] * texture.width[0], d[1] * texture.height[0]); };
        const double rho_x = rho(c.dx);
        const double rho_y = rho(c.dy);
        const double most = std::max(rho_x, rho_y);
        const double least = std::min(rho_x, rho_y);
        const auto limit = static_cast<double>(texture.sampler.anisotropy);
        const double eta = least > 0.0 ? std::min(most / least, limit) : (most > 0.0 ? limit : 1.0);
        const double count = std::ceil(eta);
        const double lambda = most > 0.0 ? std::log2(most / eta) : -100.0;
        const bool minified = lambda > 0.0;
        const bool linear = (minified ? texture.sampler.min : texture.sampler.mag) == prep::Filter::Linear;
        const double d = std::clamp(lambda, 0.0, static_cast<double>(texture.level_count - 1));
        Filtered out;
        constexpr double slack = 1e-3;
        const auto edge = [&out](double x, double jump)
        { out.on_an_edge = out.on_an_edge || std::abs(x - jump) < slack; };
        edge(lambda, 0.0);
        if (eta < limit && eta > 1.0)
        {
            edge(eta, std::round(eta));
        }
        edge(rho_x, rho_y);
        const std::array<double, 2> &step = rho_x > rho_y ? c.dx : c.dy;
        for (int i = 1; i <= static_cast<int>(count); ++i)
        {
            const double offset = (i / (count + 1.0)) - 0.5;
            const double s = c.s + (step[0] * offset);
            const double t = c.t + (step[1] * offset);
            if (texture.sampler.mip == prep::Filter::Nearest)
            {
                edge(d - std::floor(d), 0.5);
                add_sample(image, static_cast<int32_t>(std::ceil(d + 0.5) - 1.0), linear, srgb, s, t, 1.0 / count, out);
                continue;
            }
            const auto fine = static_cast<int32_t>(std::floor(d));
            const double delta = d - std::floor(d);
            add_sample(image, fine, linear, srgb, s, t, (1.0 - delta) / count, out);
            if (delta > 0.0)
            {
                add_sample(image, fine + 1, linear, srgb, s, t, delta / count, out);
            }
        }
        // The float level of detail is within 1e-5 of the exact one, and the results round to a float.
        for (size_t k = 0; k < 4; ++k)
        {
            out.bound.at(k) += (2e-5 * (out.high.at(k) - out.low.at(k))) + 2e-7;
        }
        return out;
    }

    std::vector<Coordinates> random_coordinates(std::mt19937 &random, const Image &image, size_t count)
    {
        const auto unit = [&random] { return static_cast<double>(random_below(random, 65536)) / 65536.0; };
        std::vector<Coordinates> all(count);
        for (Coordinates &c : all)
        {
            c.s = (unit() * 5.0) - 2.0;
            c.t = (unit() * 5.0) - 2.0;
            // From strong magnification to past the last level, in any direction and stretched.
            const double size = std::exp2((unit() * 9.0) - 3.0);
            const double angle = unit() * 6.28;
            const double stretch = random_below(random, 3) == 0 ? 1.0 : 1.0 + (unit() * 12.0);
            const double width = image.texture.width[0];
            const double height = image.texture.height[0];
            c.dx = { size * std::cos(angle) / width, size * std::sin(angle) / height };
            c.dy = { -size * std::sin(angle) / (stretch * width), size * std::cos(angle) / (stretch * height) };
            if (random_below(random, 2) == 0)
            {
                std::swap(c.dx, c.dy);
            }
            if (random_below(random, 16) == 0)
            {
                c.dx = c.dy = { 0.0, 0.0 };
            }
        }
        return all;
    }

    constexpr size_t COUNT = 200;
    // R, G and B of the linear and of the decoded texels, then the four channels alone.
    using Outputs = std::array<std::vector<float>, 10>;

    // What every CPU level gives at the coordinates, which must be the same bits.
    Outputs filtered(const render::cpu::ShadeTexture &texture, const std::array<std::vector<float>, 6> &in)
    {
        const auto kernels = render::cpu::available_kernels();
        const size_t count = in[0].size();
        Outputs first;
        for (const render::cpu::Kernels *level : kernels)
        {
            Outputs out;
            std::ranges::fill(out, std::vector<float>(count));
            render::cpu::checks::SharedArrays arrays;
            arrays.count = count;
            for (size_t k = 0; k < in.size(); ++k)
            {
                arrays.in.at(k) = in.at(k).data();
            }
            const auto &probes = render::cpu::checks::probes_at(*level);
            for (const bool srgb : { false, true })
            {
                const size_t base = srgb ? 3 : 0;
                arrays.out = { out.at(base).data(), out.at(base + 1).data(), out.at(base + 2).data() };
                probes.texture(texture, srgb, arrays);
            }
            for (size_t c = 0; texture.format == TexelFormat::RGBA8 && c < 4; ++c)
            {
                arrays.out = { out.at(6 + c).data(), nullptr, nullptr };
                probes.texture_channel(texture, static_cast<prep::Channel>(c), arrays);
            }
            if (level == kernels.front())
            {
                first = out;
            }
            for (size_t k = 0; k < out.size(); ++k)
            {
                if (std::memcmp(out.at(k).data(), first.at(k).data(), count * sizeof(float)) != 0)
                {
                    ASSERT_FAIL(
                        std::string(render::cpu::level_name(*level)) + " differs in output " + std::to_string(k)
                    );
                }
            }
        }
        return first;
    }

    prep::Sampler sampler_of(uint32_t kind, float anisotropy)
    {
        constexpr std::array<prep::Wrap, 3> wraps = { prep::Wrap::Repeat, prep::Wrap::MirroredRepeat,
                                                      prep::Wrap::ClampToEdge };
        const auto filter = [](bool nearest) { return nearest ? prep::Filter::Nearest : prep::Filter::Linear; };
        return { .mag = filter((kind & 1U) != 0),
                 .min = filter((kind & 2U) != 0),
                 .mip = filter((kind & 4U) != 0),
                 .wrap_u = wraps.at(kind / 8 % 3),
                 .wrap_v = wraps.at(kind / 24),
                 .anisotropy = anisotropy };
    }
    constexpr uint32_t SAMPLERS = 72;

    // Compares what the filters give with the reference, and returns how many texels it compared.
    size_t compare(const Image &image, const std::vector<Coordinates> &at, const std::string &where)
    {
        std::array<std::vector<float>, 6> in;
        for (const Coordinates &c : at)
        {
            const std::array<double, 6> values = { c.s, c.t, c.dx[0], c.dx[1], c.dy[0], c.dy[1] };
            for (size_t k = 0; k < values.size(); ++k)
            {
                in.at(k).push_back(static_cast<float>(values.at(k)));
            }
        }
        const Outputs got = filtered(image.texture, in);
        const bool bytes = image.texture.format == TexelFormat::RGBA8;
        size_t compared = 0;
        for (size_t n = 0; n < at.size(); ++n)
        {
            Filtered want = reference(image, false, at.at(n));
            for (const bool srgb : { false, true })
            {
                // Only RGBA8 images decode when they are read.
                if (srgb && bytes)
                {
                    want = reference(image, true, at.at(n));
                }
                if (want.on_an_edge)
                {
                    continue;
                }
                ++compared;
                const auto check = [&](size_t of, size_t c, double more)
                {
                    const double bound = want.bound.at(c) + want.rounded_weights(c) + more;
                    const auto value = static_cast<double>(got.at(of).at(n));
                    if (!(std::abs(value - want.value.at(c)) <= bound))
                    {
                        ASSERT_FAIL(
                            where + ", sample " + std::to_string(n) + ", output " + std::to_string(of) + ": " +
                            std::to_string(value) + " for " + std::to_string(want.value.at(c)) + " within " +
                            std::to_string(bound)
                        );
                    }
                };
                for (size_t c = 0; c < 3; ++c)
                {
                    const double more = bytes ? (srgb ? 0.0 : want.row_bound.at(c)) : want.rounded_sums(c);
                    check((srgb ? 3 : 0) + c, c, more);
                }
                for (size_t c = 0; bytes && !srgb && c < 4; ++c)
                {
                    check(6 + c, c, 0.0);
                }
            }
        }
        return compared;
    }
} // namespace

TEST(cpu_texture, filter_bound)
{
    // NOLINTNEXTLINE(bugprone-random-generator-seed,cert-msc32-c,cert-msc51-cpp): the same images every run
    std::mt19937 random(23);
    constexpr std::array<std::array<int32_t, 3>, 7> shapes = {
        { { 1, 1, 1 }, { 2, 1, 2 }, { 16, 16, 5 }, { 37, 11, 6 }, { 1, 64, 7 }, { 100, 3, 1 }, { 1024, 8, 11 } }
    };
    constexpr std::array<Content, 5> contents = { { { .format = TexelFormat::RGBA8 },
                                                    { .format = TexelFormat::RGBA8, .flat = true },
                                                    { .format = TexelFormat::RGBA16 },
                                                    { .format = TexelFormat::RGBA16F },
                                                    { .format = TexelFormat::RGBA32F } } };
    size_t compared = 0;
    for (const auto &[width, height, levels] : shapes)
    {
        for (const Content &content : contents)
        {
            for (uint32_t kind = 0; kind < SAMPLERS; ++kind)
            {
                Image image(random, content, width, height, levels);
                // The most probes add the most roundings.
                const bool isotropic = !content.flat && random_below(random, 2) == 0;
                image.texture.sampler = sampler_of(kind, isotropic ? 1.0f : 8.0f);
                compared += compare(
                    image, random_coordinates(random, image, COUNT),
                    std::to_string(width) + " x " + std::to_string(height) + ", format " +
                        std::to_string(static_cast<int>(content.format)) + ", sampler " + std::to_string(kind)
                );
            }
        }
    }
    ASSERT_TRUE(compared > shapes.size() * contents.size() * SAMPLERS * COUNT);
}

// Degenerate triangles and broken files give coordinates that are not finite, or far outside of what an
// integer holds. Any texel will do for them, but of the image: the sanitizers see reads outside.
TEST(cpu_texture, coordinates_that_are_not_finite)
{
    // NOLINTNEXTLINE(bugprone-random-generator-seed,cert-msc32-c,cert-msc51-cpp): the same images every run
    std::mt19937 random(29);
    constexpr float nan = std::numeric_limits<float>::quiet_NaN();
    constexpr float infinity = std::numeric_limits<float>::infinity();
    constexpr std::array<float, 10> odd = {
        nan, -nan, infinity, -infinity, 3e38f, -3e38f, 1e10f, -1e10f, 1e-40f, 0.25f
    };
    for (const TexelFormat format : { TexelFormat::RGBA8, TexelFormat::RGBA16 })
    {
        for (uint32_t kind = 0; kind < SAMPLERS; ++kind)
        {
            for (const float anisotropy : { 1.0f, 8.0f })
            {
                Image image(random, { .format = format }, 7, 5, 3);
                image.texture.sampler = sampler_of(kind, anisotropy);
                std::array<std::vector<float>, 6> in;
                for (std::vector<float> &values : in)
                {
                    values.resize(COUNT);
                    std::ranges::generate(
                        values,
                        [&] { return random_below(random, 2) == 0 ? 0.25f : odd.at(random_below(random, odd.size())); }
                    );
                }
                for (const std::vector<float> &values : filtered(image.texture, in))
                {
                    ASSERT_TRUE(std::ranges::all_of(values, [](float v) { return v >= 0.0f && v <= 1.0f; }));
                }
            }
        }
    }
}

// A texel without weight stays out, also where its value is infinite or NaN.
TEST(cpu_texture, texels_without_weight_do_not_matter)
{
    constexpr float infinity = std::numeric_limits<float>::infinity();
    constexpr float nan = std::numeric_limits<float>::quiet_NaN();
    const std::array<float, 8> texels = { 0.5f, 1.5f, -2.0f, 1.0f, infinity, nan, -infinity, nan };
    const auto words = std::bit_cast<std::array<int32_t, 8>>(texels);
    render::cpu::ShadeTexture texture;
    texture.words = words.data();
    texture.format = TexelFormat::RGBA32F;
    texture.level_count = 1;
    texture.width[0] = 2;
    texture.height[0] = 1;
    // The centers of the two texels.
    std::array<std::vector<float>, 6> in;
    std::ranges::fill(in, std::vector<float>(2, 0.0f));
    in[0] = { 0.25f, 0.75f };
    in[1] = { 0.5f, 0.5f };
    const Outputs got = filtered(texture, in);
    for (size_t c = 0; c < 3; ++c)
    {
        ASSERT_EQ(got.at(c).at(0), texels.at(c));
        ASSERT_TRUE(!std::isfinite(got.at(c).at(1)));
    }
}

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
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <random>
#include <string>
#include <vector>

// The RGBA8 filter against the Vulkan specification's formulas in double, on images of every shape and
// sampler, one coordinate per lane.
namespace
{
    namespace ref = shared_math_cases::reference;
    using Texel = std::array<double, 4>;

    // An RGBA8 image of random texels with `levels` levels.
    struct Image
    {
        std::vector<int32_t> words;
        render::cpu::ShadeTexture texture;

        Image(std::mt19937 &random, int32_t width, int32_t height, int32_t levels)
        {
            texture.level_count = levels;
            int32_t texels = 0;
            for (int32_t k = 0; k < levels; ++k)
            {
                texture.width[k] = std::max(width >> k, 1);
                texture.height[k] = std::max(height >> k, 1);
                texture.first_texel[k] = texels;
                texels += texture.width[k] * texture.height[k];
            }
            std::vector<uint8_t> bytes((static_cast<size_t>(texels) + 1) * 4);
            // Black and white texels take the weights to their ends.
            std::ranges::generate(
                bytes,
                [&random]
                {
                    const uint32_t kind = random_below(random, 4);
                    return static_cast<uint8_t>(kind == 0 ? 0 : (kind == 1 ? 255 : random_below(random, 256)));
                }
            );
            words.resize(static_cast<size_t>(texels) + 1);
            std::memcpy(words.data(), bytes.data(), bytes.size());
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
            std::array<uint8_t, 4> bytes{};
            std::memcpy(bytes.data(), &words.at(static_cast<size_t>(index)), 4);
            Texel out{};
            for (size_t c = 0; c < 4; ++c)
            {
                out.at(c) = bytes.at(c) / 255.0;
                out.at(c) = srgb && c < 3 ? ref::srgb_decode(out.at(c)) : out.at(c);
            }
            return out;
        }
    };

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
        Texel bound{};
        // simd::LinearSum splits a row in 255ths, which adds this much.
        Texel row_bound{};
        // Nearest filters and probe counts jump there, and rounding may take either side.
        bool on_an_edge = false;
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
            // Three roundings of a 32767th, and the error of the sRGB polynomial.
            out.row_bound.at(c) += linear ? weight * across / 514.0 : 0.0;
            out.bound.at(c) += (linear ? weight * step * (across + down) : 0.0) + (3.0 / 32767.0) +
                               (srgb ? weight * 0.015 / 255.0 : 0.0);
        }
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
        // The float level of detail is within 1e-5 of the exact one.
        for (double &bound : out.bound)
        {
            bound += 2e-5;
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
} // namespace

TEST(cpu_texture, filter_bound)
{
    // NOLINTNEXTLINE(bugprone-random-generator-seed,cert-msc32-c,cert-msc51-cpp): the same images every run
    std::mt19937 random(23);
    constexpr std::array<std::array<int32_t, 3>, 7> shapes = {
        { { 1, 1, 1 }, { 2, 1, 2 }, { 16, 16, 5 }, { 37, 11, 6 }, { 1, 64, 7 }, { 100, 3, 1 }, { 1024, 8, 11 } }
    };
    constexpr std::array<prep::Wrap, 3> wraps = { prep::Wrap::Repeat, prep::Wrap::MirroredRepeat,
                                                  prep::Wrap::ClampToEdge };
    constexpr size_t count = 400;
    const auto kernels = render::cpu::available_kernels();
    size_t compared = 0;
    for (const auto &[width, height, levels] : shapes)
    {
        for (uint32_t kind = 0; kind < 72; ++kind)
        {
            Image image(random, width, height, levels);
            const auto filter = [](bool nearest) { return nearest ? prep::Filter::Nearest : prep::Filter::Linear; };
            image.texture.sampler = { .mag = filter((kind & 1U) != 0),
                                      .min = filter((kind & 2U) != 0),
                                      .mip = filter((kind & 4U) != 0),
                                      .wrap_u = wraps.at(kind / 8 % 3),
                                      .wrap_v = wraps.at(kind / 24),
                                      .anisotropy = random_below(random, 2) == 0 ? 1.0f : 8.0f };
            const std::vector<Coordinates> at = random_coordinates(random, image, count);
            std::array<std::vector<float>, 6> in;
            for (const Coordinates &c : at)
            {
                const std::array<double, 6> values = { c.s, c.t, c.dx[0], c.dx[1], c.dy[0], c.dy[1] };
                for (size_t k = 0; k < values.size(); ++k)
                {
                    in.at(k).push_back(static_cast<float>(values.at(k)));
                }
            }
            // R, G and B of the linear and of the decoded texels, then the four channels alone.
            std::array<std::vector<float>, 10> first;
            for (const render::cpu::Kernels *level : kernels)
            {
                std::array<std::vector<float>, 10> out;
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
                    probes.texture(image.texture, srgb, arrays);
                }
                for (size_t c = 0; c < 4; ++c)
                {
                    arrays.out = { out.at(6 + c).data(), nullptr, nullptr };
                    probes.texture_channel(image.texture, static_cast<prep::Channel>(c), arrays);
                }
                if (level == kernels.front())
                {
                    first = out;
                }
                if (out != first)
                {
                    ASSERT_FAIL(std::string(render::cpu::level_name(*level)) + " differs");
                }
            }
            for (size_t n = 0; n < count; ++n)
            {
                for (const bool srgb : { false, true })
                {
                    const Filtered want = reference(image, srgb, at.at(n));
                    if (want.on_an_edge)
                    {
                        continue;
                    }
                    ++compared;
                    const auto check = [&](size_t of, size_t c, double bound)
                    {
                        const auto got = static_cast<double>(first.at(of).at(n));
                        if (std::abs(got - want.value.at(c)) > bound)
                        {
                            ASSERT_FAIL(
                                std::to_string(width) + " x " + std::to_string(height) + ", kind " +
                                std::to_string(kind) + ", sample " + std::to_string(n) + ", output " +
                                std::to_string(of) + ": " + std::to_string(got) + " for " +
                                std::to_string(want.value.at(c)) + " within " + std::to_string(bound)
                            );
                        }
                    };
                    for (size_t c = 0; c < 3; ++c)
                    {
                        check((srgb ? 3 : 0) + c, c, want.bound.at(c) + (srgb ? 0.0 : want.row_bound.at(c)));
                    }
                    for (size_t c = 0; !srgb && c < 4; ++c)
                    {
                        check(6 + c, c, want.bound.at(c));
                    }
                }
            }
        }
    }
    ASSERT_TRUE(compared > shapes.size() * 72 * count);
}

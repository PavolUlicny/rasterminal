#include "src/output/kitty/png_kernels.h"
#include "src/simd/levels.h"
#include "tests/png_test_util.h"
#include "tests/test.h"

#include "miniz.h"

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <functional>
#include <initializer_list>
#include <random>
#include <string>
#include <vector>

// The kernels against what the PNG specification and the rounding rule say, written out one byte at a
// time. Buffers have the exact size, so that the address sanitizer sees a byte too many.

namespace
{
    using kitty::PngFilter;
    using Bytes = std::vector<uint8_t>;

    constexpr size_t LONGEST = 100;
    constexpr uint8_t UNTOUCHED = 0xA5;

    // Bytes that begin at an address of any alignment.
    struct Row
    {
        Bytes bytes;
        size_t offset;

        explicit Row(size_t size, size_t shift = 0) : bytes(size + shift, UNTOUCHED), offset(shift) {}
        [[nodiscard]] uint8_t *data() { return bytes.data() + offset; }
        [[nodiscard]] const uint8_t *data() const { return bytes.data() + offset; }
        [[nodiscard]] Bytes first(size_t size) const { return { data(), data() + size }; }
    };

    // Values of all kinds of neighbors: equal, close and far.
    void fill(Row &row, size_t size, std::mt19937 &random)
    {
        const uint32_t range = std::array<uint32_t, 4>{ 1, 5, 40, 256 }[random() % 4];
        const uint32_t base = static_cast<uint32_t>(random()) % (257 - range);
        for (size_t i = 0; i < size; i++)
        {
            row.data()[i] = static_cast<uint8_t>(base + (random() % range));
        }
    }

    void at_every_level(const std::function<void(const std::string &, const kitty::PngFilterKernels &)> &check)
    {
        for (const int64_t level : simd::levels())
        {
            check(std::string(simd::name(level)), simd::at(level, kitty::dispatched_png_filters));
        }
    }

    void at_every_level(const std::function<void(const std::string &, const kitty::PngRoundingKernels &)> &check)
    {
        for (const int64_t level : simd::levels())
        {
            check(std::string(simd::name(level)), simd::at(level, kitty::dispatched_png_rounding));
        }
    }

    int prediction(PngFilter filter, const uint8_t *row, const uint8_t *above, size_t i, size_t pixel_bytes)
    {
        const bool first = i < pixel_bytes;
        return png_prediction(
            static_cast<int>(filter), first ? 0 : row[i - pixel_bytes], above[i], first ? 0 : above[i - pixel_bytes]
        );
    }

    struct Rounded
    {
        Bytes shown;
        Bytes residuals;
    };

    // Busy colors move to the nearest value whose residual is a multiple of 3, unless that is out of
    // range.
    Rounded
    round(PngFilter filter, const Row &rgba, const Row &busy, const Bytes &above, size_t width, size_t pixel_bytes)
    {
        Rounded out;
        for (size_t i = 0; i < width * pixel_bytes; i++)
        {
            const size_t x = i / pixel_bytes;
            const size_t c = i % pixel_bytes;
            const int predicted = prediction(filter, out.shown.data(), above.data(), i, pixel_bytes);
            const int value = rgba.data()[(4 * x) + c];
            int shown = value;
            for (const int near : { value - 1, value + 1 })
            {
                const bool fits = near >= 0 && near <= 255 && (near - predicted) % 3 == 0;
                shown = busy.data()[x] != 0 && c < 3 && (value - predicted) % 3 != 0 && fits ? near : shown;
            }
            out.shown.push_back(static_cast<uint8_t>(shown));
            out.residuals.push_back(static_cast<uint8_t>(shown - predicted));
        }
        return out;
    }

    void expect(bool right, const std::string &level, const char *what, size_t size)
    {
        if (!right)
        {
            ASSERT_FAIL(level + ": " + what + " is wrong for " + std::to_string(size));
        }
    }
} // namespace

TEST(png_kernels, pack_rgb)
{
    at_every_level(
        [](const std::string &level, const kitty::PngFilterKernels &kernels)
        {
            // NOLINTNEXTLINE(bugprone-random-generator-seed,cert-msc32-c,cert-msc51-cpp): the same bytes every run
            std::mt19937 random(1);
            for (size_t width = 0; width <= LONGEST; width++)
            {
                Row rgba(4 * width, width % 4);
                fill(rgba, 4 * width, random);
                Row rgb(3 * width, 1);
                kernels.pack_rgb(rgba.data(), width, rgb.data());
                bool right = true;
                for (size_t i = 0; i < 3 * width; i++)
                {
                    right = right && rgb.data()[i] == rgba.data()[(i / 3 * 4) + (i % 3)];
                }
                expect(right, level, "pack_rgb", width);
            }
        }
    );
}

TEST(png_kernels, filters_and_their_costs)
{
    at_every_level(
        [](const std::string &level, const kitty::PngFilterKernels &kernels)
        {
            // NOLINTNEXTLINE(bugprone-random-generator-seed,cert-msc32-c,cert-msc51-cpp): the same bytes every run
            std::mt19937 random(2);
            for (size_t run = 0; run < 12 * LONGEST; run++)
            {
                const size_t size = run % (LONGEST + 1);
                const size_t pixel_bytes = std::array<size_t, 3>{ 3, 4, 1 }[run % 3];
                Row row(size, run % 2);
                Row above(size, (run / 2) % 3);
                fill(row, size, random);
                fill(above, size, random);
                kitty::FilterCosts costs{};
                for (const PngFilter filter :
                     { PngFilter::None, PngFilter::Sub, PngFilter::Up, PngFilter::Average, PngFilter::Paeth })
                {
                    Bytes want;
                    for (size_t i = 0; i < size; i++)
                    {
                        const int predicted = prediction(filter, row.data(), above.data(), i, pixel_bytes);
                        want.push_back(static_cast<uint8_t>(row.data()[i] - predicted));
                        const int distance = std::abs(static_cast<int8_t>(want.back()));
                        costs[static_cast<size_t>(filter)] += static_cast<uint64_t>(distance);
                    }
                    Row got(size, run % 5);
                    kernels.filter(filter, row.data(), above.data(), size, pixel_bytes, got.data());
                    expect(got.first(size) == want, level, "filter", size);
                }
                costs[0] = 0;
                expect(
                    kernels.filter_costs(row.data(), above.data(), size, pixel_bytes) == costs, level, "filter_costs",
                    size
                );
            }
        }
    );
}

// Every way the three pixels a prediction looks at can lie to each other.
TEST(png_kernels, paeth_of_all_kinds_of_neighbors)
{
    constexpr std::array<int, 11> VALUES = { 0, 1, 2, 63, 64, 127, 128, 129, 200, 254, 255 };
    Bytes row;
    Bytes above;
    for (const int left : VALUES)
    {
        for (const int up : VALUES)
        {
            for (const int corner : VALUES)
            {
                row.insert(row.end(), { static_cast<uint8_t>(left), 77 });
                above.insert(above.end(), { static_cast<uint8_t>(corner), static_cast<uint8_t>(up) });
            }
        }
    }
    at_every_level(
        [&](const std::string &level, const kitty::PngFilterKernels &kernels)
        {
            Bytes got(row.size());
            kernels.filter(PngFilter::Paeth, row.data(), above.data(), row.size(), 1, got.data());
            for (size_t i = 0; i < row.size(); i++)
            {
                const int predicted = prediction(PngFilter::Paeth, row.data(), above.data(), i, 1);
                expect(got[i] == static_cast<uint8_t>(row[i] - predicted), level, "paeth", i);
            }
        }
    );
}

TEST(png_kernels, find_zeros)
{
    at_every_level(
        [](const std::string &level, const kitty::PngFilterKernels &kernels)
        {
            // NOLINTNEXTLINE(bugprone-random-generator-seed,cert-msc32-c,cert-msc51-cpp): the same bytes every run
            std::mt19937 random(3);
            for (size_t size = 0; size <= 3 * LONGEST; size++)
            {
                Row bytes(size, size % 3);
                for (size_t i = 0; i < size; i++)
                {
                    bytes.data()[i] = static_cast<uint8_t>(random() % 3 == 0 ? random() : 0u);
                }
                std::vector<uint64_t> want((size + 63) / 64);
                for (size_t i = 0; i < size; i++)
                {
                    want[i / 64] |= uint64_t{ bytes.data()[i] == 0 } << (i % 64);
                }
                std::vector<uint64_t> got(want.size(), ~uint64_t{ 0 });
                kernels.find_zeros(bytes.data(), size, got.data());
                expect(got == want, level, "find_zeros", size);
            }
        }
    );
}

TEST(png_kernels, adler32)
{
    at_every_level(
        [](const std::string &level, const kitty::PngFilterKernels &kernels)
        {
            // NOLINTNEXTLINE(bugprone-random-generator-seed,cert-msc32-c,cert-msc51-cpp): the same bytes every run
            std::mt19937 random(4);
            const auto check = [&](const Row &bytes, size_t size)
            {
                const auto want = static_cast<uint32_t>(mz_adler32(MZ_ADLER32_INIT, bytes.data(), size));
                expect(kernels.adler32(bytes.data(), size) == want, level, "adler32", size);
            };
            for (size_t size = 0; size <= LONGEST; size++)
            {
                Row bytes(size, size % 3);
                fill(bytes, size, random);
                check(bytes, size);
            }
            // The largest bytes, where the sums come closest to 2^32.
            for (const size_t size : std::initializer_list<size_t>{ 5551, 5552, 5553, 11104, 200003 })
            {
                Row bytes(size);
                std::ranges::fill(bytes.bytes, uint8_t{ 0xFF });
                check(bytes, size);
            }
        }
    );
}

TEST(png_kernels, find_busy)
{
    at_every_level(
        [](const std::string &level, const kitty::PngRoundingKernels &kernels)
        {
            // NOLINTNEXTLINE(bugprone-random-generator-seed,cert-msc32-c,cert-msc51-cpp): the same bytes every run
            std::mt19937 random(5);
            for (size_t run = 0; run < 10 * LONGEST; run++)
            {
                const size_t width = run % (LONGEST + 1);
                std::vector<Row> rows(3, Row(4 * width, run % 3));
                // Mostly calm, so that one difference at the threshold decides.
                for (Row &row : rows)
                {
                    std::ranges::fill(row.bytes, uint8_t{ 100 });
                    for (size_t i = 0; i < 1 + (width / 8) && width > 0; i++)
                    {
                        row.data()[random() % (4 * width)] = static_cast<uint8_t>(97 + (random() % 7));
                    }
                }
                Bytes want(width);
                for (size_t x = 0; x < width; x++)
                {
                    for (size_t c = 0; c < 3; c++)
                    {
                        const size_t i = (4 * x) + c;
                        const int value = rows[1].data()[i];
                        const int left = x > 0 ? rows[1].data()[i - 4] : value;
                        const int right = x + 1 < width ? rows[1].data()[i + 4] : value;
                        for (const int other : { left, right, int{ rows[0].data()[i] }, int{ rows[2].data()[i] } })
                        {
                            want[x] = std::abs(value - other) >= 3 ? 1 : want[x];
                        }
                    }
                }
                Row got(width);
                const size_t count =
                    kernels.find_busy(rows[1].data(), rows[0].data(), rows[2].data(), width, got.data());
                expect(got.first(width) == want, level, "find_busy", width);
                expect(count == static_cast<size_t>(std::ranges::count(want, 1)), level, "the busy count", width);
            }
        }
    );
}

TEST(png_kernels, rounded_rows)
{
    at_every_level(
        [](const std::string &level, const kitty::PngRoundingKernels &kernels)
        {
            // NOLINTNEXTLINE(bugprone-random-generator-seed,cert-msc32-c,cert-msc51-cpp): the same bytes every run
            std::mt19937 random(6);
            for (size_t run = 0; run < 16 * LONGEST; run++)
            {
                const size_t width = run % (LONGEST + 1);
                const size_t pixel_bytes = run % 2 == 0 ? 3 : 4;
                const size_t count = 1 + ((run / 2) % kitty::PAETH_ROWS);
                const size_t size = width * pixel_bytes;
                const size_t past = pixel_bytes == 3 ? 1 : 0; // the byte RGB rows may touch

                Row top(size + past, 1);
                fill(top, size + past, random);
                std::vector<Row> rgba(count, Row(4 * width, run % 3));
                std::vector<Row> busy(count, Row(width));
                std::vector<Row> shown(count, Row(size + past, run % 2));
                std::vector<Row> residuals(count, Row(size + past));
                std::vector<kitty::RoundedRow> rows;
                for (size_t i = 0; i < count; i++)
                {
                    fill(rgba[i], 4 * width, random);
                    std::ranges::generate(busy[i].bytes, [&] { return static_cast<uint8_t>(random() % 4 != 0); });
                    rows.push_back({ .rgba = rgba[i].data(),
                                     .busy = busy[i].data(),
                                     .above = i == 0 ? top.data() : shown[i - 1].data(),
                                     .shown = shown[i].data(),
                                     .residuals = residuals[i].data() });
                }

                const Bytes above = top.first(size);
                const Rounded up = round(PngFilter::Up, rgba[0], busy[0], above, width, pixel_bytes);
                kernels.round_up(rows[0], width, pixel_bytes);
                expect(shown[0].first(size) == up.shown, level, "what round_up shows", width);
                expect(residuals[0].first(size) == up.residuals, level, "round_up", width);

                kernels.round_paeth(rows.data(), count, width, pixel_bytes);
                Bytes last = above;
                for (size_t i = 0; i < count; i++)
                {
                    const Rounded paeth = round(PngFilter::Paeth, rgba[i], busy[i], last, width, pixel_bytes);
                    expect(shown[i].first(size) == paeth.shown, level, "what round_paeth shows", width);
                    expect(residuals[i].first(size) == paeth.residuals, level, "round_paeth", width);
                    last = paeth.shown;
                }
            }
        }
    );
}

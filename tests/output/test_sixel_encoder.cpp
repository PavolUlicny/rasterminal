// The parts of the sixel encoder that need no presenter: registers, bands, flat areas, changed boxes.

#include "src/output/palette/palette.h"
#include "src/output/sixel/bands.h"
#include "src/output/sixel/changed_box.h"
#include "src/output/sixel/flat_areas.h"
#include "src/output/sixel/sixel.h"
#include "src/platform/thread_pool.h"
#include "src/terminal/cielab.h"
#include "src/terminal/color.h"
#include "tests/output_test_util.h"
#include "tests/sixel_test_util.h"
#include "tests/test.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <random>
#include <string>
#include <vector>

namespace
{
    // Register numbers, a row of `columns` for each row of pixels, or for two when `pixel` is 2.
    struct Plane
    {
        uint32_t columns;
        uint32_t rows;
        std::vector<uint8_t> numbers;

        Plane(uint32_t w, uint32_t h, uint8_t number = 0) : columns(w), rows(h), numbers(size_t{ w } * h, number) {}
        [[nodiscard]] uint8_t &at(uint32_t x, uint32_t y) { return numbers[(size_t{ y } * columns) + x]; }
    };

    // The characters of the plane, with each number `pixel` wide and high.
    std::string bands_of(sixel::BandWriter &writer, Plane &plane, uint32_t pixel, uint32_t width)
    {
        std::string out;
        const uint32_t height = plane.rows * pixel;
        for (uint32_t top = 0; top < height; top += sixel::BAND_ROWS)
        {
            sixel::BandRows rows;
            for (uint32_t r = 0; r < std::min(sixel::BAND_ROWS, height - top); r++)
            {
                const uint8_t *row = &plane.at(0, (top + r) / pixel);
                if (rows.count == 0 || rows.row[rows.count - 1] != row)
                {
                    rows.row[rows.count++] = row;
                }
                rows.bits[rows.count - 1] |= static_cast<uint8_t>(1u << r);
            }
            out += top == 0 ? "" : "-";
            writer.append(out, rows, { .columns = plane.columns, .pixel = pixel, .pixels = width });
        }
        return out;
    }

    void expect_round_trip(sixel::BandWriter &writer, Plane &plane, uint32_t pixel, uint32_t width)
    {
        std::string out;
        sixel::append_header(out, width, plane.rows * pixel);
        out += bands_of(writer, plane, pixel, width);
        out += sixel::FOOTER;
        const SixelFrame frame = sixel_decode(out);
        for (uint32_t y = 0; y < plane.rows * pixel; y++)
        {
            for (uint32_t x = 0; x < width; x++)
            {
                ASSERT_EQ(frame.plane[(size_t{ y } * width) + x], int{ plane.at(x / pixel, y / pixel) });
            }
        }
    }

    std::mt19937_64 repeatable()
    {
        return std::mt19937_64(5); // NOLINT(bugprone-random-generator-seed,cert-msc32-c,cert-msc51-cpp)
    }
} // namespace

TEST(sixel, an_image_is_opaque_and_says_its_size)
{
    std::string out;
    sixel::append_header(out, 640, 366);
    ASSERT_EQ(out, "\033P0;0;0q\"1;1;640;366");
    out.clear();
    sixel::append_register(out, 254, { 255, 128, 0 });
    ASSERT_EQ(out, "#254;2;100;50;0");
}

TEST(sixel, percent_conversion_round_trips)
{
    for (uint32_t p = 0; p <= 100; p++)
    {
        ASSERT_EQ(sixel::channel_pct(sixel::channel_from_pct(p)), p);
    }
    for (uint32_t v = 0; v <= 255; v++)
    {
        const uint32_t once = sixel::channel_from_pct(sixel::channel_pct(static_cast<uint8_t>(v)));
        ASSERT_TRUE((once > v ? once - v : v - once) <= 1u);
    }
    ASSERT_EQ(sixel::channel_pct(128), 50u);
    ASSERT_EQ(sixel::channel_from_pct(50), 128u);
}

TEST(sixel, a_register_gets_the_nearest_color_it_can_have)
{
    std::mt19937_64 random = repeatable();
    for (int i = 0; i < 300; i++)
    {
        // Dark ones too, where a percent is a large step.
        const auto code = [&] { return static_cast<uint8_t>(random() % (i % 2 == 0 ? 256 : 40)); };
        const Color color{ code(), code(), code() };
        const Lab lab = cielab_from_srgb8(color);
        const Color got = sixel::register_color(lab);
        for (const uint8_t channel : { got.r, got.g, got.b })
        {
            ASSERT_EQ(sixel::channel_from_pct(sixel::channel_pct(channel)), channel);
        }
        const float distance = palette::squared_distance(cielab_from_srgb8(got), lab);
        for (int r = -2; r <= 2; r++)
        {
            for (int g = -2; g <= 2; g++)
            {
                for (int b = -2; b <= 2; b++)
                {
                    const auto near = [](uint8_t channel, int step)
                    {
                        const int pct = static_cast<int>(sixel::channel_pct(channel)) + step;
                        return sixel::channel_from_pct(static_cast<uint32_t>(std::clamp(pct, 0, 100)));
                    };
                    const Color other{ near(color.r, r), near(color.g, g), near(color.b, b) };
                    // Two percent away can win by a hair, since the search ends at one.
                    ASSERT_TRUE(distance <= (palette::squared_distance(cielab_from_srgb8(other), lab) * 1.1f) + 1e-4f);
                }
            }
        }
    }
}

TEST(sixel_bands, one_color_is_one_run)
{
    sixel::BandWriter writer;
    Plane plane(8, 6, 40);
    ASSERT_EQ(bands_of(writer, plane, 1, 8), "#40!8~");
    ASSERT_TRUE(writer.used().test(40));
    ASSERT_EQ(writer.used().count(), 1u);
    // Pixels of three columns, the last one cut.
    ASSERT_EQ(bands_of(writer, plane, 3, 23), "#40!23~-#40!23~-#40!23~");
    Plane three(3, 6, 7);
    ASSERT_EQ(bands_of(writer, three, 1, 3), "#7~~~");
}

// The later color covers it, so the band's first color does not have to stop at the shape.
TEST(sixel_bands, an_earlier_color_runs_below_a_later_one)
{
    sixel::BandWriter writer;
    Plane plane(12, 6, 1);
    for (uint32_t y = 2; y < 4; y++)
    {
        for (uint32_t x = 5; x < 7; x++)
        {
            plane.at(x, y) = 2;
        }
    }
    ASSERT_EQ(bands_of(writer, plane, 1, 12), "#1!12~$#2!5?KK");
    expect_round_trip(writer, plane, 1, 12);
}

TEST(sixel_bands, every_plane_comes_back)
{
    // One writer for all of them, so that something left from a larger band would show.
    sixel::BandWriter writer;
    std::mt19937_64 random = repeatable();
    for (const uint32_t pixel : { 1u, 2u, 3u, 6u, 12u })
    {
        for (uint32_t round = 0; round < 60; round++)
        {
            const uint32_t width = 1 + static_cast<uint32_t>(random() % 160);
            Plane plane((width + pixel - 1) / pixel, 1 + static_cast<uint32_t>(random() % 13));
            const uint32_t colors = round % 3 == 0 ? 255 : 2 + (round % 9);
            const uint32_t longest = 1 + (round % 40);
            size_t i = 0;
            while (i < plane.numbers.size())
            {
                const auto number = static_cast<uint8_t>(random() % colors);
                for (uint32_t left = 1 + (static_cast<uint32_t>(random()) % longest); left > 0; left--)
                {
                    if (i < plane.numbers.size())
                    {
                        plane.numbers[i++] = number;
                    }
                }
            }
            expect_round_trip(writer, plane, pixel, width);
        }
    }
}

TEST(sixel_bands, a_band_can_have_every_register)
{
    sixel::BandWriter writer;
    Plane plane(510, 6);
    for (size_t i = 0; i < plane.numbers.size(); i++)
    {
        plane.numbers[i] = static_cast<uint8_t>(i % sixel::MAX_REGISTERS);
    }
    expect_round_trip(writer, plane, 1, 510);
    ASSERT_EQ(writer.used().count(), size_t{ sixel::MAX_REGISTERS });
    Plane one(510, 6, 3);
    (void)bands_of(writer, one, 1, 510);
    ASSERT_EQ(writer.used().count(), 1u);
}

namespace
{
    double mean_lightness_change(const TestImage &x, const TestImage &y, uint32_t left, uint32_t top, uint32_t side)
    {
        const auto light = [](const uint8_t *p) { return (0.3 * p[0]) + (0.6 * p[1]) + (0.1 * p[2]); };
        double sum = 0;
        for (uint32_t j = top; j < top + side; j++)
        {
            for (uint32_t i = left; i < left + side; i++)
            {
                const double change = light(x.at(i, j)) - light(y.at(i, j));
                sum += change * change;
            }
        }
        return std::sqrt(sum / (side * side));
    }

    void flatten_all(TestImage &image, const sixel::Flattening &how)
    {
        const uint32_t side = sixel::flat_square(how);
        sixel::flatten({ image.bytes.data(), image.width, image.height }, how, 0, (image.height + side - 1) / side);
    }
} // namespace

TEST(sixel_flat_areas, squares_get_the_largest_pixels_within_the_limit)
{
    // From left to right: one color, a slow ramp, a fast one and noise.
    TestImage image(24, 6);
    std::mt19937_64 random = repeatable();
    for (uint32_t y = 0; y < 6; y++)
    {
        for (uint32_t x = 0; x < 24; x++)
        {
            const uint32_t code = x < 6    ? 80
                                  : x < 12 ? 80 + (2 * x)
                                  : x < 18 ? 20 * (x - 10)
                                           : static_cast<uint32_t>(random() % 256);
            image.set(x, y, static_cast<uint8_t>(code), static_cast<uint8_t>(code), static_cast<uint8_t>(code));
        }
    }
    TestImage flat = image;
    const sixel::Flattening how{ .limit = 12, .pixel = 2 };
    ASSERT_EQ(sixel::flat_square(how), 6u);
    flatten_all(flat, how);
    const auto same = [](const uint8_t *x, const uint8_t *y) { return std::equal(x, x + 3, y); };
    for (uint32_t y = 0; y < 6; y++)
    {
        for (uint32_t x = 0; x < 24; x++)
        {
            if (x < 6 || x >= 18)
            {
                ASSERT_TRUE(same(flat.at(x, y), image.at(x, y)));
            }
            else if (x < 12)
            {
                // 6 units are 3 pixels of the image.
                ASSERT_TRUE(same(flat.at(x, y), flat.at(x / 3 * 3, y / 3 * 3)));
            }
            else
            {
                ASSERT_TRUE(same(flat.at(x, y), flat.at(x / 2 * 2, y / 2 * 2)));
            }
        }
    }
    for (uint32_t left = 0; left < 24; left += 6)
    {
        ASSERT_TRUE(mean_lightness_change(image, flat, left, 0, 6) <= 12.5);
    }
    ASSERT_FALSE(same(flat.at(12, 0), flat.at(14, 0)));
}

TEST(sixel_flat_areas, parts_of_a_picture_give_the_same_as_the_whole)
{
    // 2 and 1 rows and columns more than the squares take.
    TestImage image(50, 37);
    std::mt19937_64 random = repeatable();
    for (uint32_t y = 0; y < image.height; y++)
    {
        for (uint32_t x = 0; x < image.width; x++)
        {
            const auto noise = static_cast<uint32_t>(random() % (x + 1));
            image.set(x, y, static_cast<uint8_t>(100 + noise), static_cast<uint8_t>(3 * y), static_cast<uint8_t>(x));
        }
    }
    for (const sixel::Flattening how :
         { sixel::Flattening{ .limit = 20, .pixel = 2 }, sixel::Flattening{ .limit = 20, .pixel = 4, .unit = 2 } })
    {
        TestImage whole = image;
        flatten_all(whole, how);
        ASSERT_FALSE(whole.bytes == image.bytes);
        TestImage parts = image;
        const uint32_t rows = (image.height + sixel::flat_square(how) - 1) / sixel::flat_square(how);
        for (uint32_t row = rows; row-- > 0;)
        {
            sixel::flatten({ parts.bytes.data(), parts.width, parts.height }, how, row, row + 1);
        }
        ASSERT_TRUE(parts.bytes == whole.bytes);
    }
}

namespace
{
    constexpr uint32_t BLACK = 0;

    TestImage with_square(uint32_t width, uint32_t height, uint32_t x, uint32_t y, uint32_t side)
    {
        TestImage image(width, height);
        for (uint32_t j = y; j < y + side; j++)
        {
            for (uint32_t i = x; i < x + side; i++)
            {
                image.set(i, j, 200, 100, 50);
            }
        }
        return image;
    }

    void expect_box(const sixel::Box &got, const sixel::Box &want)
    {
        ASSERT_EQ(got.left, want.left);
        ASSERT_EQ(got.top, want.top);
        ASSERT_EQ(got.right, want.right);
        ASSERT_EQ(got.bottom, want.bottom);
    }
} // namespace

TEST(sixel_changed_box, covers_what_was_and_what_is)
{
    const sixel::ChangedBox::Layout layout{ .full = { 400, 300 }, .pixel = 1, .cell = { 10, 20 } };
    const sixel::Box whole{ .left = 0, .top = 0, .right = 400, .bottom = 300 };
    sixel::ChangedBox changed;
    expect_box(changed.next(with_square(400, 300, 105, 45, 30).view(), BLACK, layout, nullptr), whole);
    // 105 to 195 and 45 to 115, moved out to cells; 60 rows are the least that end a band and a cell.
    expect_box(
        changed.next(with_square(400, 300, 165, 85, 30).view(), BLACK, layout, nullptr),
        { .left = 100, .top = 40, .right = 200, .bottom = 160 }
    );
    // The first square is gone, so only the second and the third matter.
    expect_box(
        changed.next(with_square(400, 300, 171, 101, 9).view(), BLACK, layout, nullptr),
        { .left = 160, .top = 80, .right = 200, .bottom = 140 }
    );
    // At the bottom the picture ends the box.
    expect_box(
        changed.next(with_square(400, 300, 171, 285, 9).view(), BLACK, layout, nullptr),
        { .left = 170, .top = 60, .right = 180, .bottom = 300 }
    );
    expect_box(
        changed.next(with_square(400, 300, 171, 285, 9).view(), BLACK, layout, nullptr),
        { .left = 170, .top = 240, .right = 180, .bottom = 300 }
    );
    // Another background, none, and a screen that shows something else.
    expect_box(changed.next(with_square(400, 300, 5, 5, 9).view(), 0x00FF00u, layout, nullptr), whole);
    expect_box(changed.next(with_square(400, 300, 5, 5, 9).view(), std::nullopt, layout, nullptr), whole);
    expect_box(changed.next(with_square(400, 300, 5, 5, 9).view(), BLACK, layout, nullptr), whole);
    changed.forget();
    expect_box(changed.next(with_square(400, 300, 5, 5, 9).view(), BLACK, layout, nullptr), whole);
}

TEST(sixel_changed_box, a_frame_without_a_change_still_has_an_image)
{
    const sixel::ChangedBox::Layout layout{ .full = { 400, 300 }, .pixel = 1, .cell = { 10, 20 } };
    sixel::ChangedBox changed;
    const TestImage empty(400, 300);
    (void)changed.next(empty.view(), BLACK, layout, nullptr);
    expect_box(changed.next(empty.view(), BLACK, layout, nullptr), { .left = 0, .top = 0, .right = 10, .bottom = 60 });
}

TEST(sixel_changed_box, starts_at_a_pixel_of_the_image)
{
    // 12 pixels of the screen for one of the image, and cells of 9x16: both meet every 36 and 48.
    const sixel::ChangedBox::Layout layout{ .full = { 402, 300 }, .pixel = 12, .cell = { 9, 16 } };
    platform::ThreadPool pool(4);
    for (platform::ThreadPool *threads : { static_cast<platform::ThreadPool *>(nullptr), &pool })
    {
        sixel::ChangedBox changed;
        (void)changed.next(with_square(34, 25, 10, 9, 2).view(), BLACK, layout, threads);
        expect_box(
            changed.next(with_square(34, 25, 10, 9, 2).view(), BLACK, layout, threads),
            { .left = 108, .top = 96, .right = 144, .bottom = 144 }
        );
        // The last column of the image reaches past the picture.
        (void)changed.next(with_square(34, 25, 32, 9, 2).view(), BLACK, layout, threads);
        expect_box(
            changed.next(with_square(34, 25, 32, 9, 2).view(), BLACK, layout, threads),
            { .left = 360, .top = 96, .right = 402, .bottom = 144 }
        );
    }
}

#include "src/output/kitty/png_encoder.h"

#include "src/import/decode/image_decode.h"
#include "src/platform/thread_pool.h"
#include "src/scene/image.h"
#include "src/terminal/color.h"
#include "tests/inflate_test_util.h"
#include "tests/output_test_util.h"
#include "tests/png_test_util.h"
#include "tests/test.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <functional>
#include <random>
#include <span>
#include <string>
#include <vector>

namespace
{
    using kitty::PngPixels;
    using Bytes = std::vector<unsigned char>;

    constexpr size_t BAND_BYTES = size_t{ 128 } << 10u;
    constexpr std::array<PngPixels, 2> BOTH = { PngPixels::Exact, PngPixels::Rounded };

    Bytes encode(kitty::PngEncoder &encoder, const TestImage &image, PngPixels pixels)
    {
        const std::span<const uint8_t> file = encoder.encode(image.view(), pixels);
        return { file.begin(), file.end() };
    }

    Bytes encode(const TestImage &image, PngPixels pixels)
    {
        kitty::PngEncoder encoder(nullptr);
        return encode(encoder, image, pixels);
    }

    // Whether rounding may touch a pixel.
    bool busy(const TestImage &image, uint32_t x, uint32_t y)
    {
        const auto differs = [&](uint32_t other_x, uint32_t other_y)
        {
            const uint8_t *a = image.at(x, y);
            const uint8_t *b = image.at(other_x, other_y);
            return std::abs(a[0] - b[0]) >= 3 || std::abs(a[1] - b[1]) >= 3 || std::abs(a[2] - b[2]) >= 3;
        };
        return (x > 0 && differs(x - 1, y)) || (x + 1 < image.width && differs(x + 1, y)) ||
               (y > 0 && differs(x, y - 1)) || (y + 1 < image.height && differs(x, y + 1));
    }

    // What a file is made of, once everything about it has been checked.
    struct Checked
    {
        PngFile png;
        size_t rounded = 0;     // channels that differ from the image
        size_t stored = 0;      // bands
        size_t pixel_bands = 0; // matched against whole pixels
        size_t zero_bands = 0;  // matched against zeros alone
    };

    Checked check(const TestImage &image, const Bytes &file, PngPixels pixels)
    {
        Checked result{ .png = read_png(file) };
        const PngFile &png = result.png;
        ASSERT_TRUE(png.valid && png.srgb);
        ASSERT_EQ(png.width, image.width);
        ASSERT_EQ(png.height, image.height);
        ASSERT_EQ(png.channels, image.alpha ? 4u : 3u);

        // Each chunk holds blocks of its own, which refer to nothing in other chunks.
        for (size_t i = 0; i < png.streams.size(); i++)
        {
            const bool last = i + 1 == png.streams.size();
            std::span<const uint8_t> stream = png.streams[i];
            stream = stream.subspan(i == 0 ? 2 : 0);
            stream = stream.first(stream.size() - (last ? 4 : 0));
            const Inflated band = Inflater(stream).run();
            ASSERT_TRUE(band.valid);
            ASSERT_EQ(band.last, last);
            ASSERT_TRUE(band.longest_code <= 12);
            result.stored += band.stored > 0 ? 1u : 0u;
            const bool repeats_pixels =
                std::ranges::any_of(band.distances, [](size_t distance) { return distance > 1; });
            result.pixel_bands += repeats_pixels ? 1u : 0u;
            result.zero_bands += !repeats_pixels && !band.distances.empty() ? 1u : 0u;
        }

        // A second decoder, which many programs use.
        scene::Image decoded;
        std::string error;
        ASSERT_TRUE(importer::decode_image(file.data(), file.size(), decoded, error));
        ASSERT_EQ(decoded.levels.size(), size_t{ 1 });
        const uint8_t *shown = decoded.levels[0].pixels.data();
        for (uint32_t y = 0; y < image.height; y++)
        {
            for (uint32_t x = 0; x < image.width; x++, shown += 4)
            {
                const uint8_t *want = image.at(x, y);
                const unsigned char *got = png.pixels.data() + (((size_t{ y } * image.width) + x) * png.channels);
                for (size_t c = 0; c < png.channels; c++)
                {
                    ASSERT_EQ(shown[c], got[c]);
                    if (got[c] != want[c])
                    {
                        result.rounded++;
                        ASSERT_TRUE(pixels == PngPixels::Rounded && c < 3);
                        ASSERT_TRUE(std::abs(got[c] - want[c]) == 1);
                        ASSERT_TRUE(busy(image, x, y));
                    }
                }
            }
        }
        return result;
    }

    Checked check(const TestImage &image, PngPixels pixels)
    {
        return check(image, encode(image, pixels), pixels);
    }

    using Rgba = std::array<uint8_t, 4>;

    TestImage draw(uint32_t width, uint32_t height, const std::function<Rgba(uint32_t, uint32_t)> &color)
    {
        TestImage image(width, height, 12);
        for (uint32_t y = 0; y < height; y++)
        {
            for (uint32_t x = 0; x < width; x++)
            {
                const Rgba c = color(x, y);
                image.set(x, y, c[0], c[1], c[2], c[3]);
            }
        }
        return image;
    }

    TestImage noise(uint32_t width, uint32_t height, uint32_t seed = 1)
    {
        // NOLINTNEXTLINE(bugprone-random-generator-seed,cert-msc32-c,cert-msc51-cpp): the same bytes every run
        std::mt19937 random(seed);
        return draw(
            width, height,
            [&random](uint32_t, uint32_t)
            {
                const auto bits = random();
                return Rgba{ static_cast<uint8_t>(bits), static_cast<uint8_t>(bits >> 8u),
                             static_cast<uint8_t>(bits >> 16u), 255 };
            }
        );
    }

    // A textured ball with a hard edge and a highlight over a slow gradient, as a frame of the viewer has.
    TestImage scene_like(uint32_t width, uint32_t height, bool alpha = false)
    {
        // NOLINTNEXTLINE(bugprone-random-generator-seed,cert-msc32-c,cert-msc51-cpp): the same bytes every run
        std::mt19937 random(7);
        TestImage image = draw(
            width, height,
            [&](uint32_t x, uint32_t y)
            {
                const double across = (2.0 * x / width) - 1.0;
                const double down = (2.0 * y / height) - 1.0;
                const double inside = 0.7 - (across * across) - (down * down);
                if (inside < 0)
                {
                    const auto shade = static_cast<uint8_t>(40.0 + (30.0 * y / height));
                    return Rgba{ shade, shade, static_cast<uint8_t>(shade + 6), static_cast<uint8_t>(alpha ? 0 : 255) };
                }
                const double light =
                    60.0 + (150.0 * std::sqrt(inside)) + (12.0 * std::sin(across * 40.0) * std::cos(down * 25.0));
                const auto grain = static_cast<double>(random() % 5);
                return Rgba{ static_cast<uint8_t>(light + grain), static_cast<uint8_t>((light * 0.8) + grain),
                             static_cast<uint8_t>((light * 0.5) + grain),
                             static_cast<uint8_t>(alpha ? 100.0 + (light / 2.0) : 255.0) };
            }
        );
        image.alpha = alpha;
        return image;
    }

    // Few colors in an order without a pattern.
    TestImage few_colors(uint32_t width, uint32_t height)
    {
        // NOLINTNEXTLINE(bugprone-random-generator-seed,cert-msc32-c,cert-msc51-cpp): the same bytes every run
        std::mt19937 random(8);
        std::array<Rgba, 4> colors{};
        for (Rgba &color : colors)
        {
            color = { static_cast<uint8_t>(random()), static_cast<uint8_t>(random()), static_cast<uint8_t>(random()),
                      255 };
        }
        return draw(width, height, [&](uint32_t, uint32_t) { return colors[random() % colors.size()]; });
    }

    TestImage tiles(uint32_t width, uint32_t height)
    {
        const TestImage tile = noise(16, 16);
        return draw(
            width, height,
            [&tile](uint32_t x, uint32_t y)
            {
                const uint8_t *from = tile.at(x % 16, y % 16);
                return Rgba{ from[0], from[1], from[2], 255 };
            }
        );
    }

    // Every byte is what `filter` predicts, or off by a little.
    TestImage made_for(int filter, uint32_t width, uint32_t height)
    {
        // NOLINTNEXTLINE(bugprone-random-generator-seed,cert-msc32-c,cert-msc51-cpp): the same bytes every run
        std::mt19937 random(9);
        TestImage image(width, height);
        for (uint32_t y = 0; y < height; y++)
        {
            for (uint32_t x = 0; x < width; x++)
            {
                Rgba color = { 0, 0, 0, 255 };
                for (size_t c = 0; c < 3; c++)
                {
                    const int left = x > 0 ? image.at(x - 1, y)[c] : static_cast<int>(random() % 256);
                    const int above = y > 0 ? image.at(x, y - 1)[c] : static_cast<int>(random() % 256);
                    const int corner = x > 0 && y > 0 ? image.at(x - 1, y - 1)[c] : 0;
                    const int off = static_cast<int>(random() % 13) - 6;
                    color[c] = static_cast<uint8_t>(png_prediction(filter, left, above, corner) + off);
                }
                image.set(x, y, color[0], color[1], color[2]);
            }
        }
        return image;
    }

    // Numbers of `colors` colors, one row after the other.
    struct Indexed
    {
        uint32_t width = 0;
        uint32_t height = 0;
        std::vector<uint8_t> indices;
        std::vector<Color> colors;

        [[nodiscard]] kitty::IndexedImage view() const
        {
            return { .width = width, .height = height, .indices = indices.data(), .colors = colors };
        }
    };

    Indexed indexed(uint32_t width, uint32_t height, size_t colors, const std::function<size_t(uint32_t, uint32_t)> &of)
    {
        Indexed image{ .width = width, .height = height, .indices = {}, .colors = {} };
        for (uint32_t y = 0; y < height; y++)
        {
            for (uint32_t x = 0; x < width; x++)
            {
                image.indices.push_back(static_cast<uint8_t>(of(x, y) % colors));
            }
        }
        for (size_t i = 0; i < colors; i++)
        {
            image.colors.emplace_back(
                static_cast<uint8_t>(i), static_cast<uint8_t>(255 - i), static_cast<uint8_t>(i * 7)
            );
        }
        return image;
    }

    size_t checked_size(kitty::PngEncoder &encoder, const Indexed &image)
    {
        const std::span<const uint8_t> written = encoder.encode(image.view());
        const Bytes file(written.begin(), written.end());
        const PngFile png = read_png(file);
        ASSERT_TRUE(png.valid);
        ASSERT_EQ(png.width, image.width);
        ASSERT_EQ(png.height, image.height);
        ASSERT_EQ(png.channels, size_t{ 1 });
        ASSERT_TRUE(std::ranges::equal(png.pixels, image.indices));
        ASSERT_EQ(png.palette.size(), image.colors.size() * 3);

        scene::Image decoded;
        std::string error;
        ASSERT_TRUE(importer::decode_image(file.data(), file.size(), decoded, error));
        const uint8_t *shown = decoded.levels.at(0).pixels.data();
        for (const uint8_t index : image.indices)
        {
            const Color &want = image.colors[index];
            ASSERT_TRUE(shown[0] == want.r && shown[1] == want.g && shown[2] == want.b && shown[3] == 255);
            shown += 4;
        }
        return file.size();
    }
} // namespace

TEST(png_encoder, pictures_of_every_kind)
{
    const TestImage flat = draw(300, 200, [](uint32_t, uint32_t) { return Rgba{ 30, 60, 90, 255 }; });
    const TestImage gradient = draw(
        300, 200,
        [](uint32_t x, uint32_t y) { return Rgba{ static_cast<uint8_t>(x / 3), static_cast<uint8_t>(y), 9, 255 }; }
    );
    for (const PngPixels pixels : BOTH)
    {
        // Nothing in them is busy.
        ASSERT_EQ(check(flat, pixels).rounded, 0u);
        ASSERT_EQ(check(gradient, pixels).rounded, 0u);
        check(noise(300, 200), pixels);
        check(few_colors(300, 200), pixels);
        check(tiles(300, 200), pixels);
        check(scene_like(300, 200), pixels);
    }
    ASSERT_TRUE(check(scene_like(300, 200), PngPixels::Rounded).rounded > 1000);
}

TEST(png_encoder, rounding_makes_a_textured_picture_smaller)
{
    const TestImage image = scene_like(640, 480);
    ASSERT_TRUE(encode(image, PngPixels::Rounded).size() * 10 < encode(image, PngPixels::Exact).size() * 9);
}

TEST(png_encoder, a_picture_with_alpha_keeps_it)
{
    const TestImage image = scene_like(640, 480, true);
    for (const PngPixels pixels : BOTH)
    {
        ASSERT_TRUE((check(image, pixels).rounded > 0) == (pixels == PngPixels::Rounded));
    }
}

TEST(png_encoder, widths_and_heights_down_to_one)
{
    for (const PngPixels pixels : BOTH)
    {
        for (uint32_t width = 1; width <= 70; width++)
        {
            for (const uint32_t height : { 1u, 2u, 7u })
            {
                TestImage image = noise(width, height, width);
                check(image, pixels);
                image.alpha = true;
                check(image, pixels);
                check(scene_like(width, height), pixels);
            }
        }
        check(noise(1, 300), pixels);
        check(noise(60000, 1), pixels);
    }
}

// At the heights where a picture is cut into one band more, and where the last band has one row.
TEST(png_encoder, heights_around_the_bands)
{
    constexpr uint32_t WIDTH = 1000;
    constexpr size_t ROW = (3 * WIDTH) + 1;
    for (size_t bands = 1; bands <= 4; bands++)
    {
        const auto edge = static_cast<uint32_t>(((bands * BAND_BYTES) + ROW - 1) / ROW);
        for (const uint32_t height : { edge - 1, edge, edge + 1 })
        {
            const TestImage image = scene_like(WIDTH, height);
            for (const PngPixels pixels : BOTH)
            {
                const auto chunks = static_cast<size_t>(check(image, pixels).png.data_chunks);
                ASSERT_EQ(chunks, std::max<size_t>(1, height < edge ? bands - 1 : bands));
            }
        }
    }
    // Rows so long that a band has the fewest it may.
    for (const uint32_t height : { 8u, 9u, 16u, 17u })
    {
        const TestImage image = scene_like(20000, height);
        for (const PngPixels pixels : BOTH)
        {
            ASSERT_EQ(static_cast<uint32_t>(check(image, pixels).png.data_chunks), (height + 7) / 8);
        }
    }
}

TEST(png_encoder, each_filter_is_chosen_where_it_predicts_best)
{
    for (int filter = 1; filter <= 4; filter++)
    {
        const TestImage image = made_for(filter, 400, 300);
        const Checked exact = check(image, PngPixels::Exact);
        const auto rows =
            static_cast<size_t>(std::ranges::count(exact.png.filters, static_cast<unsigned char>(filter)));
        if (rows * 2 < image.height)
        {
            ASSERT_FAIL("filter " + std::to_string(filter) + " in " + std::to_string(rows) + " rows");
        }
        check(image, PngPixels::Rounded);
    }
}

// Exact rows do not depend on the band they are in.
TEST(png_encoder, the_first_row_of_a_band_is_predicted_from_the_one_above)
{
    const TestImage line = noise(400, 1);
    const TestImage image = draw(
        400, 900,
        [&](uint32_t x, uint32_t)
        {
            const uint8_t *from = line.at(x, 0);
            return Rgba{ from[0], from[1], from[2], 255 };
        }
    );
    const Checked result = check(image, PngPixels::Exact);
    ASSERT_TRUE(result.png.data_chunks > 1);
    ASSERT_EQ(std::ranges::count(result.png.filters, static_cast<unsigned char>(2)), 899);
}

// Half of each second row repeats the row above, which begins farther back than a match can reach.
TEST(png_encoder, rows_longer_than_the_window)
{
    const TestImage colors = few_colors(11500, 16);
    const TestImage image = draw(
        11500, 16,
        [&](uint32_t x, uint32_t y)
        {
            const bool repeat = y % 2 == 1 && x / 40 % 2 == 0;
            const uint8_t *from = colors.at(x, repeat ? y - 1 : y);
            return Rgba{ from[0], from[1], from[2], 255 };
        }
    );
    for (const PngPixels pixels : BOTH)
    {
        ASSERT_TRUE(check(image, pixels).pixel_bands > 0);
    }
}

TEST(png_encoder, filtered_and_unfiltered_rows_each_win_somewhere)
{
    for (const PngPixels pixels : BOTH)
    {
        const Checked tiled = check(tiles(500, 400), pixels);
        ASSERT_EQ(tiled.pixel_bands, static_cast<size_t>(tiled.png.data_chunks));
        // Its rows are the image's own, so nothing is rounded.
        ASSERT_EQ(tiled.rounded, 0u);
        ASSERT_EQ(std::ranges::count(tiled.png.filters, 0), 400);
        const Checked smooth = check(scene_like(500, 400), pixels);
        ASSERT_EQ(smooth.pixel_bands, 0u);
        ASSERT_TRUE(smooth.zero_bands > 0);
    }
}

TEST(png_encoder, noise_is_stored_and_hardly_grows)
{
    for (const bool alpha : { false, true })
    {
        TestImage image = noise(900, 700);
        for (uint32_t y = 0; y < image.height; y++)
        {
            for (uint32_t x = 0; x < image.width; x++)
            {
                const uint8_t *pixel = image.at(x, y);
                image.set(x, y, pixel[0], pixel[1], pixel[2], static_cast<uint8_t>(pixel[0] ^ (pixel[1] * 7)));
            }
        }
        image.alpha = alpha;
        for (const PngPixels pixels : BOTH)
        {
            const Bytes file = encode(image, pixels);
            const Checked result = check(image, file, pixels);
            const auto bands = static_cast<size_t>(result.png.data_chunks);
            // Rounding leaves fewer kinds of residuals, so even noise shrinks a little.
            ASSERT_EQ(result.stored, pixels == PngPixels::Exact ? bands : 0);
            const size_t raw = ((image.width * result.png.channels) + 1) * image.height;
            // Signature, three small chunks and the zlib frame; a chunk and three stored blocks a band.
            ASSERT_TRUE(file.size() <= raw + 8 + 25 + 13 + 12 + 6 + (bands * (12 + 15)));
        }
    }
}

// One band is noise and its neighbors are not.
TEST(png_encoder, a_stored_band_between_others)
{
    const TestImage smooth = scene_like(1000, 400);
    const TestImage rough = noise(1000, 400);
    const TestImage image = draw(
        1000, 400,
        [&](uint32_t x, uint32_t y)
        {
            const uint8_t *from = (y >= 80 && y < 220 ? rough : smooth).at(x, y);
            return Rgba{ from[0], from[1], from[2], 255 };
        }
    );
    const Checked result = check(image, PngPixels::Exact);
    ASSERT_TRUE(result.stored > 0 && result.stored < static_cast<size_t>(result.png.data_chunks));
    check(image, PngPixels::Rounded);
}

TEST(png_encoder, bytes_do_not_depend_on_the_threads)
{
    platform::ThreadPool one(1);
    platform::ThreadPool four(4);
    platform::ThreadPool sixteen(16);
    const std::vector<TestImage> images = { scene_like(1300, 700), scene_like(900, 500, true), tiles(700, 600),
                                            noise(400, 500), scene_like(40, 30) };
    for (const TestImage &image : images)
    {
        for (const PngPixels pixels : BOTH)
        {
            const Bytes want = encode(image, pixels);
            for (platform::ThreadPool *pool : { &one, &four, &sixteen })
            {
                kitty::PngEncoder encoder(pool);
                ASSERT_TRUE(encode(encoder, image, pixels) == want);
                // A picture that stands still does not flicker.
                ASSERT_TRUE(encode(encoder, image, pixels) == want);
            }
        }
    }
}

TEST(png_encoder, one_encoder_for_images_of_any_size)
{
    platform::ThreadPool pool(4);
    kitty::PngEncoder encoder(&pool);
    for (const uint32_t width : { 800u, 30u, 1200u, 1u, 500u })
    {
        for (const PngPixels pixels : BOTH)
        {
            for (const bool alpha : { true, false })
            {
                const TestImage image = scene_like(width, (width / 2) + 1, alpha);
                const Bytes file = encode(encoder, image, pixels);
                check(image, file, pixels);
                ASSERT_TRUE(file == encode(image, pixels));
            }
        }
    }
}

TEST(png_encoder, numbers_of_colors_come_back)
{
    kitty::PngEncoder encoder(nullptr);
    // NOLINTNEXTLINE(bugprone-random-generator-seed,cert-msc32-c,cert-msc51-cpp): the same bytes every run
    std::mt19937 random(5);
    for (const size_t colors : { size_t{ 1 }, size_t{ 2 }, size_t{ 17 }, size_t{ 255 }, size_t{ 256 } })
    {
        for (const auto &[width, height] : { std::array{ 1u, 1u }, std::array{ 3u, 5u }, std::array{ 257u, 3u },
                                             std::array{ 1u, 700u }, std::array{ 700u, 420u } })
        {
            checked_size(encoder, indexed(width, height, colors, [&](uint32_t, uint32_t) { return random(); }));
            checked_size(
                encoder, indexed(width, height, colors, [](uint32_t x, uint32_t y) { return (x / 9) + (y / 5); })
            );
            checked_size(encoder, indexed(width, height, colors, [](uint32_t, uint32_t) { return 0; }));
        }
    }
}

// The rows of a pattern that comes back farther away than the last places with the same start.
TEST(png_encoder, numbers_of_colors_that_repeat_take_few_bytes)
{
    kitty::PngEncoder encoder(nullptr);
    // NOLINTNEXTLINE(bugprone-random-generator-seed,cert-msc32-c,cert-msc51-cpp): the same bytes every run
    std::mt19937 random(6);
    std::vector<size_t> pattern(1500);
    std::ranges::generate(pattern, [&] { return random(); });
    const auto repeated = [&](uint32_t x, uint32_t y) { return pattern[((y % 3) * 500) + x]; };
    const size_t once = checked_size(encoder, indexed(500, 3, 200, repeated));
    ASSERT_TRUE(checked_size(encoder, indexed(500, 200, 200, repeated)) < once * 2);
}

// A match may reach back 32768 bytes. Repeats a little closer and a little farther, in the same column and not.
TEST(png_encoder, numbers_of_colors_at_the_edge_of_the_window)
{
    kitty::PngEncoder encoder(nullptr);
    // NOLINTNEXTLINE(bugprone-random-generator-seed,cert-msc32-c,cert-msc51-cpp): the same bytes every run
    std::mt19937 random(7);
    std::vector<size_t> pattern(45000);
    std::ranges::generate(pattern, [&] { return random(); });
    for (const uint32_t apart : { 32750u, 32766u, 32767u, 32768u, 32769u, 32770u, 32790u, 40000u })
    {
        for (const uint32_t width : { apart - 1, apart, 1000u })
        {
            const uint32_t height = width == 1000 ? 80 : 3;
            const auto repeated = [&](uint32_t x, uint32_t y) { return pattern[((y * (width + 1)) + x) % apart]; };
            checked_size(encoder, indexed(width, height, 200, repeated));
        }
    }
}

TEST(png_encoder, numbers_of_colors_do_not_depend_on_the_pool)
{
    platform::ThreadPool pool(3);
    kitty::PngEncoder alone(nullptr);
    kitty::PngEncoder shared(&pool);
    const Indexed image = indexed(900, 800, 90, [](uint32_t x, uint32_t y) { return (x * y / 700) + ((x ^ y) & 3u); });
    const std::span<const uint8_t> a = alone.encode(image.view());
    ASSERT_TRUE(std::ranges::equal(a, shared.encode(image.view())));
    // A second picture leaves nothing of the first behind.
    checked_size(shared, indexed(40, 30, 5, [](uint32_t x, uint32_t y) { return x + y; }));
    ASSERT_TRUE(std::ranges::equal(a, shared.encode(image.view())));
}

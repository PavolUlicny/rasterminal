#include "src/output/sixel/sixel_presenter.h"

#include "src/output/presenter.h"
#include "src/output/sixel/sixel.h"
#include "src/output/sixel/sixel_palette.h"
#include "src/platform/thread_pool.h"
#include "src/terminal/cells.h"
#include "src/terminal/cielab.h"
#include "src/terminal/color.h"
#include "src/terminal/capabilities.h"
#include "tests/output_test_util.h"
#include "tests/sixel_test_util.h"
#include "tests/test.h"

#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

namespace
{
    using output::Presenter;
    using terminal::CellMetrics;
    using terminal::CellRect;

    std::unique_ptr<Presenter> sixel_presenter(
        platform::ThreadPool *pool = nullptr, uint32_t registers = 0, uint32_t max_w = 0, uint32_t max_h = 0
    )
    {
        terminal::Capabilities caps;
        caps.sixel = true;
        caps.sixel_registers = registers;
        caps.sixel_max_width = max_w;
        caps.sixel_max_height = max_h;
        return output::make_sixel_presenter(caps, pool);
    }

    std::string encode(Presenter &p, const TestImage &img, CellRect area = { 0, 0, 10, 4 }, CellMetrics cell = {})
    {
        std::string out;
        p.encode(img.view(), area, cell, out);
        return out;
    }

    // The sixel image in an encode's output, decoded with the independent decoder.
    SixelFrame decode(const std::string &out)
    {
        const size_t dcs = out.find("\033P");
        ASSERT_TRUE(dcs != std::string::npos);
        const size_t st = out.find("\033\\", dcs);
        ASSERT_TRUE(st != std::string::npos);
        return sixel_decode(out.substr(dcs, (st + 2) - dcs));
    }

    // The colour a register shows, back in 8-bit channels.
    Color shown(const SixelFrame &f, int reg)
    {
        ASSERT_TRUE(reg >= 0 && f.defined[static_cast<size_t>(reg)]);
        const SixelRgb c = f.palette[static_cast<size_t>(reg)];
        return { sixel::channel_from_pct(static_cast<unsigned>(c.r)),
                 sixel::channel_from_pct(static_cast<unsigned>(c.g)),
                 sixel::channel_from_pct(static_cast<unsigned>(c.b)) };
    }

    int defined_count(const SixelFrame &f)
    {
        int n = 0;
        for (const bool d : f.defined)
        {
            n += d ? 1 : 0;
        }
        return n;
    }

    Color pixel(const TestImage &img, uint32_t x, uint32_t y)
    {
        const uint8_t *p = img.at(x, y);
        return { p[0], p[1], p[2] };
    }

    float delta_e(Color x, Color y)
    {
        const Lab a = cielab_from_srgb8(x);
        const Lab b = cielab_from_srgb8(y);
        return std::sqrt(((a.L - b.L) * (a.L - b.L)) + ((a.a - b.a) * (a.a - b.a)) + ((a.b - b.b) * (a.b - b.b)));
    }

    // Smooth hue and brightness ramps with more distinct colours than the largest palette.
    TestImage gradient(uint32_t w, uint32_t h, size_t row_padding = 0)
    {
        TestImage img(w, h, row_padding);
        for (uint32_t y = 0; y < h; y++)
        {
            for (uint32_t x = 0; x < w; x++)
            {
                img.set(
                    x, y, static_cast<uint8_t>(x * 255u / w), static_cast<uint8_t>(y * 255u / h),
                    static_cast<uint8_t>(((x + y) * 7u) & 255u)
                );
            }
        }
        return img;
    }
} // namespace

TEST(sixel_presenter, render_size_follows_the_sixel_geometry)
{
    const auto p = sixel_presenter();
    const output::PixelSize zero = p->render_size({ 0, 0, 80, 24 }, {});
    ASSERT_EQ(zero.width, 0u);
    ASSERT_EQ(zero.height, 0u);
    const output::PixelSize half = p->render_size({ 0, 0, 80, 24 }, { 8, 0 });
    ASSERT_EQ(half.width, 0u);

    // 23 rows of 16 px is 368, cut to whole six-pixel bands.
    const output::PixelSize full = p->render_size({ 0, 0, 80, 23 }, { 8, 16 });
    ASSERT_EQ(full.width, 640u);
    ASSERT_EQ(full.height, 366u);

    // xterm discards an image past its reported limits.
    const auto limited = sixel_presenter(nullptr, 0, 300, 200);
    const output::PixelSize capped = limited->render_size({ 0, 0, 80, 23 }, { 8, 16 });
    ASSERT_EQ(capped.width, 300u);
    ASSERT_EQ(capped.height, 198u);

    // The longest side stays within 8192 pixels, keeping the aspect ratio.
    const output::PixelSize huge = p->render_size({ 0, 0, 2000, 10 }, { 10, 20 });
    ASSERT_EQ(huge.width, 8192u);
    ASSERT_EQ(huge.height, 78u);
    // A short side that scales below one pixel keeps one; 8192 rows end in a partial band.
    const output::PixelSize thin = p->render_size({ 0, 0, 1, 2000 }, { 1, 10 });
    ASSERT_EQ(thin.width, 1u);
    ASSERT_EQ(thin.height, 8190u);
}

// WezTerm reports the window's size as the limit, so it changes when the window does. The same
// answer again must not cost a relayout.
TEST(sixel_presenter, a_new_pixel_limit_refits_the_image)
{
    const auto p = sixel_presenter(nullptr, 0, 300, 200);
    ASSERT_FALSE(p->set_pixel_limit({ 300, 200 }));
    ASSERT_TRUE(p->set_pixel_limit({ 600, 400 }));
    const output::PixelSize grown = p->render_size({ 0, 0, 80, 23 }, { 8, 16 });
    ASSERT_EQ(grown.width, 600u);
    ASSERT_EQ(grown.height, 366u);
    ASSERT_FALSE(p->set_pixel_limit({ 600, 400 }));
}

// A 120x60 image covers 12 of the area's 20 columns and 3 of its 10 rows, so 4 columns and 3
// rows stay free before it.
TEST(sixel_presenter, image_is_centered_in_the_area)
{
    const CellRect area{ 5, 2, 20, 10 };
    const CellMetrics cell{ 10, 20 };
    const auto p = sixel_presenter(nullptr, 0, 120, 60);
    const output::PixelSize size = p->render_size(area, cell);
    ASSERT_EQ(size.width, 120u);
    ASSERT_EQ(size.height, 60u);
    const std::string out = encode(*p, TestImage(size.width, size.height), area, cell);
    ASSERT_TRUE(out.rfind("\033[6;10H\033P", 0) == 0);

    // An image filling the area starts at its origin.
    const output::PixelSize whole = p->render_size(area, { 6, 6 });
    ASSERT_EQ(whole.width, 120u);
    ASSERT_EQ(whole.height, 60u);
    ASSERT_TRUE(encode(*p, TestImage(whole.width, whole.height), area, { 6, 6 }).rfind("\033[3;6H\033P", 0) == 0);
}

TEST(sixel_presenter, unknown_cell_size_places_the_image_at_the_area_origin)
{
    const auto p = sixel_presenter();
    ASSERT_TRUE(encode(*p, TestImage(8, 12), { 3, 1, 40, 20 }).rfind("\033[2;4H\033P", 0) == 0);
}

TEST(sixel_presenter, pixels_round_trip)
{
    // The colours are far apart in CIELAB, so no cell lists another as an alternate and each
    // pixel shows its own colour.
    TestImage img(8, 12);
    img.fill(10, 20, 30);
    img.set(3, 2, 200, 100, 50);
    for (uint32_t x = 0; x < 8; x++)
    {
        img.set(x, 9, 40, 200, 60);
    }
    const auto p = sixel_presenter();
    const SixelFrame f = decode(encode(*p, img));
    ASSERT_EQ(f.p2, 1);
    ASSERT_EQ(f.w, 8);
    ASSERT_EQ(f.h, 12);
    for (uint32_t y = 0; y < 12; y++)
    {
        for (uint32_t x = 0; x < 8; x++)
        {
            ASSERT_TRUE(
                shown(f, f.plane[(static_cast<size_t>(y) * 8u) + x]) ==
                sixel::detail::percent_round_trip(pixel(img, x, y))
            );
        }
    }
}

TEST(sixel_presenter, bands_decode_to_the_fitted_palette)
{
    // A partial last band, so the encoder's tail handling is in the check.
    const TestImage img = gradient(160, 125);
    const auto p = sixel_presenter();
    const SixelFrame f = decode(encode(*p, img));

    // The frame is exactly the palette's mapping of the image, defined register for register.
    sixel::FittedPalette reference(sixel::ColorRange{});
    (void)reference.update(img.view());
    std::vector<unsigned char> plane(size_t{ 160 } * 125u);
    reference.map_rows(img.view(), 0, 125, plane.data());
    ASSERT_EQ(defined_count(f), reference.entry_count());
    double total = 0.0;
    for (uint32_t y = 0; y < 125; y++)
    {
        for (uint32_t x = 0; x < 160; x++)
        {
            const size_t i = (static_cast<size_t>(y) * 160u) + x;
            ASSERT_EQ(f.plane[i], static_cast<int>(plane[i]));
            total += static_cast<double>(delta_e(shown(f, f.plane[i]), pixel(img, x, y)));
        }
    }
    // fit_error is the mean over the fit's sample. The whole frame also counts unsampled pixels,
    // the registers' percent rounding and the run bias's alternates; 1 dE of slack covers them.
    ASSERT_TRUE(total / (160.0 * 125.0) < reference.fit_error() + 1.0);
}

TEST(sixel_presenter, palette_stays_within_24_to_64_colours)
{
    const auto p = sixel_presenter();
    for (const uint32_t size : { 64u, 160u, 400u })
    {
        const int n = defined_count(decode(encode(*p, gradient(size, size))));
        ASSERT_TRUE(n == 24 || n == 32 || n == 48 || n == 64);
    }
    // A terminal reporting 16 registers caps the range.
    const auto capped = sixel_presenter(nullptr, 16);
    ASSERT_EQ(defined_count(decode(encode(*capped, gradient(160, 120)))), 16);
}

TEST(sixel_presenter, bytes_do_not_depend_on_the_pool)
{
    // The band split and the row split both change with the pool, so the sizes straddle a
    // single band, the serial-band threshold and the parallel-mapping threshold. One presenter
    // per pool encodes every size in turn, so a stale band part from a larger frame would show.
    const std::array<std::array<uint32_t, 2>, 9> sizes = {
        { { 1, 1 }, { 4, 5 }, { 64, 6 }, { 64, 7 }, { 900, 600 }, { 511, 511 }, { 512, 512 }, { 592, 592 }, { 64, 97 } }
    };
    platform::ThreadPool one(1);
    platform::ThreadPool eight(8);
    std::vector<std::string> reference;
    for (platform::ThreadPool *pool : { static_cast<platform::ThreadPool *>(nullptr), &one, &eight })
    {
        const auto p = sixel_presenter(pool);
        std::vector<std::string> outputs;
        outputs.reserve(sizes.size());
        for (const auto &size : sizes)
        {
            outputs.push_back(encode(*p, gradient(size[0], size[1])));
        }
        if (reference.empty())
        {
            reference = outputs;
        }
        ASSERT_TRUE(outputs == reference);
    }
}

TEST(sixel_presenter, stride_padding_is_not_read)
{
    const auto tight = sixel_presenter();
    const auto padded = sixel_presenter();
    ASSERT_TRUE(encode(*tight, gradient(97, 40)) == encode(*padded, gradient(97, 40, 7)));
}

TEST(sixel_presenter, alpha_is_ignored)
{
    TestImage opaque = gradient(40, 30);
    TestImage clear = gradient(40, 30);
    for (uint32_t y = 0; y < 30; y++)
    {
        for (uint32_t x = 0; x < 40; x++)
        {
            const Color c = pixel(opaque, x, y);
            clear.set(x, y, c.r, c.g, c.b, static_cast<uint8_t>(x * 6u));
        }
    }
    clear.alpha = true;
    const auto a = sixel_presenter();
    const auto b = sixel_presenter();
    ASSERT_TRUE(encode(*a, opaque) == encode(*b, clear));
}

// xterm keeps up to 16 images and replaces one only when a new image has the same cell position
// and size; any other image takes a new slot, and overlap never frees the old one. A frame that
// changed in one band therefore still goes out whole, at the same place and size.
TEST(sixel_presenter, every_frame_is_one_whole_image_at_a_fixed_place)
{
    const CellRect area{ 0, 0, 20, 8 };
    const auto p = sixel_presenter();
    const CellMetrics cell{ 8, 16 };
    const output::PixelSize size = p->render_size(area, cell);
    TestImage img = gradient(size.width, size.height);
    const std::string first = encode(*p, img, area, cell);
    img.set(5, 40, 255, 0, 255);
    const std::string second = encode(*p, img, area, cell);
    p->forget(false);
    const std::string third = encode(*p, img, area, cell);
    for (const std::string *out : { &first, &second, &third })
    {
        ASSERT_TRUE(out->rfind("\033[1;1H\033P", 0) == 0);
        ASSERT_EQ(out->find("\033P", 1), out->rfind("\033P"));
        const SixelFrame f = decode(*out);
        ASSERT_EQ(f.w, static_cast<int>(size.width));
        ASSERT_EQ(f.h, static_cast<int>(size.height));
        for (const int reg : f.plane)
        {
            ASSERT_TRUE(reg >= 0);
        }
    }
    ASSERT_TRUE(second == third);
}

namespace
{
    struct Piece
    {
        std::string position; // the escape in front of the image
        size_t bytes = 0;
        SixelFrame image;
    };

    std::vector<Piece> split_pieces(const std::string &out)
    {
        std::vector<Piece> pieces;
        size_t at = 0;
        while (at < out.size())
        {
            const size_t dcs = out.find("\033P", at);
            const size_t st = out.find("\033\\", dcs);
            ASSERT_TRUE(dcs != std::string::npos && st != std::string::npos);
            const std::string image = out.substr(dcs, st + 2 - dcs);
            pieces.push_back({ out.substr(at, dcs - at), image.size(), sixel_decode(image) });
            at = st + 2;
        }
        return pieces;
    }

    std::vector<int> joined(const std::vector<Piece> &pieces)
    {
        std::vector<int> plane;
        for (const Piece &piece : pieces)
        {
            plane.insert(plane.end(), piece.image.plane.begin(), piece.image.plane.end());
        }
        return plane;
    }
} // namespace

TEST(sixel_presenter, a_byte_limit_splits_the_frame_below_itself)
{
    const CellRect area{ 3, 2, 40, 40 };
    const CellMetrics cell{ 8, 16 };
    terminal::Capabilities caps;
    const auto whole = output::make_sixel_presenter(caps, nullptr);
    const output::PixelSize size = whole->render_size(area, cell);
    const TestImage img = gradient(size.width, size.height);
    const std::string one = encode(*whole, img, area, cell);
    ASSERT_EQ(split_pieces(one).size(), 1u);

    // Room for a third of the frame, with the palette each piece repeats.
    caps.quirks.sixel_max_bytes = static_cast<uint32_t>(one.size() / 3u) + 1000u;
    const auto split = output::make_sixel_presenter(caps, nullptr);
    // What the caller wrote before the image stays when the first try is dropped.
    std::string out = "HEAD";
    split->encode(img.view(), area, cell, out);
    ASSERT_TRUE(out.starts_with("HEAD"));
    const std::vector<Piece> pieces = split_pieces(out.substr(4));
    ASSERT_TRUE(pieces.size() >= 3 && pieces.size() <= 5);
    int y = 0;
    for (const Piece &piece : pieces)
    {
        ASSERT_TRUE(piece.bytes <= caps.quirks.sixel_max_bytes);
        ASSERT_EQ(piece.image.w, static_cast<int>(size.width));
        // The next piece starts where this one ends: on a cell row and a whole band.
        ASSERT_EQ(y % 48, 0);
        ASSERT_EQ(piece.position, "\033[" + std::to_string(3 + (y / 16)) + ";4H");
        y += piece.image.h;
    }
    ASSERT_EQ(y, static_cast<int>(size.height));
    ASSERT_TRUE(joined(pieces) == decode(one).plane);
}

// xterm frees an image only for one of the same place and size, so the cuts have to stay put.
TEST(sixel_presenter, the_piece_count_only_grows_until_the_screen_is_cleared)
{
    const CellRect area{ 0, 0, 40, 20 };
    const CellMetrics cell{ 8, 16 };
    terminal::Capabilities caps;
    const auto count = [&](Presenter &p, const TestImage &img)
    { return split_pieces(encode(p, img, area, cell)).size(); };
    const output::PixelSize size = output::make_sixel_presenter(caps, nullptr)->render_size(area, cell);
    TestImage flat(size.width, size.height);
    flat.fill(10, 20, 30);
    const TestImage busy = gradient(size.width, size.height);

    caps.quirks.sixel_max_bytes = 20000;
    const auto p = output::make_sixel_presenter(caps, nullptr);
    ASSERT_EQ(count(*p, flat), 1u);
    const size_t grown = count(*p, busy);
    ASSERT_TRUE(grown > 1);
    ASSERT_EQ(count(*p, flat), grown);
    p->forget(false);
    ASSERT_EQ(count(*p, flat), 1u);

    // A limit no split can meet stops at the most pieces that fit: 7 of 48 rows, and 12 at all.
    caps.quirks.sixel_max_bytes = 100;
    ASSERT_EQ(count(*output::make_sixel_presenter(caps, nullptr), busy), 7u);
    const TestImage tall = gradient(40, 960);
    const auto q = output::make_sixel_presenter(caps, nullptr);
    ASSERT_EQ(split_pieces(encode(*q, tall, { 0, 0, 5, 60 }, cell)).size(), 12u);
    // Nothing says where a second piece would go without the cell size.
    ASSERT_EQ(split_pieces(encode(*q, tall, { 0, 0, 5, 60 }, {})).size(), 1u);
}

// 37-pixel cells share no smaller multiple with a band than 222 rows, so the picture ends in the
// middle of a piece.
TEST(sixel_presenter, no_piece_is_taller_than_one_step_at_the_most_pieces)
{
    const CellRect area{ 0, 0, 10, 17 };
    const CellMetrics cell{ 18, 37 };
    terminal::Capabilities caps;
    caps.quirks.sixel_max_bytes = 100;
    const auto p = output::make_sixel_presenter(caps, nullptr);
    const output::PixelSize size = p->render_size(area, cell);
    const std::vector<Piece> pieces = split_pieces(encode(*p, gradient(size.width, size.height), area, cell));
    ASSERT_EQ(pieces.size(), 3u);
    ASSERT_EQ(pieces[0].image.h, 222);
    ASSERT_EQ(pieces[1].image.h, 222);
    ASSERT_EQ(pieces[2].image.h, static_cast<int>(size.height) - 444);
}

TEST(sixel_presenter, a_frame_too_large_for_every_split_loses_colors)
{
    const CellRect area{ 0, 0, 40, 6 };
    const CellMetrics cell{ 8, 16 };
    terminal::Capabilities caps;
    const auto whole = output::make_sixel_presenter(caps, nullptr);
    const output::PixelSize size = whole->render_size(area, cell);
    const TestImage img = gradient(size.width, size.height);
    const std::vector<Piece> free = split_pieces(encode(*whole, img, area, cell));

    // Two pieces fit into the height, and half the frame does not fit into this.
    caps.quirks.sixel_max_bytes = static_cast<uint32_t>(free[0].bytes / 3u);
    const auto p = output::make_sixel_presenter(caps, nullptr);
    const std::vector<Piece> pieces = split_pieces(encode(*p, img, area, cell));
    ASSERT_EQ(pieces.size(), 2u);
    for (const Piece &piece : pieces)
    {
        ASSERT_TRUE(piece.bytes <= caps.quirks.sixel_max_bytes);
        ASSERT_TRUE(defined_count(piece.image) < defined_count(free[0].image));
    }
    // A cleared screen starts over with all colors.
    p->forget(false);
    TestImage flat(size.width, size.height);
    for (uint32_t x = 0; x < size.width; x++)
    {
        for (uint32_t y = 0; y < size.height; y++)
        {
            const auto level = static_cast<uint8_t>(x / 16u * 12u);
            flat.set(x, y, level, level, level);
        }
    }
    const SixelFrame again = decode(encode(*p, flat, area, cell));
    ASSERT_EQ(defined_count(again), defined_count(decode(encode(*whole, flat, area, cell))));
    ASSERT_TRUE(defined_count(again) > 16);
}

TEST(sixel_presenter, clears_the_screen_after_as_many_frames_as_the_terminal_can_keep)
{
    terminal::Capabilities caps;
    caps.quirks.sixel_clear_every = 3;
    const auto p = output::make_sixel_presenter(caps, nullptr);
    const TestImage img = gradient(40, 24);
    const auto clears = [&] { return encode(*p, img).starts_with("\033[2J\033["); };
    std::string seen;
    for (int i = 0; i < 8; i++)
    {
        seen += clears() ? 'C' : '-';
    }
    ASSERT_EQ(seen, "---C--C-");
    p->forget(false);
    seen.clear();
    for (int i = 0; i < 4; i++)
    {
        seen += clears() ? 'C' : '-';
    }
    ASSERT_EQ(seen, "---C");
}

TEST(sixel_presenter, background_toggle_refits_on_its_frame)
{
    TestImage img(64, 48);
    img.fill(0, 0, 0);
    img.set(5, 5, 200, 100, 50);
    const auto p = sixel_presenter();
    (void)encode(*p, img);
    img.fill(240, 240, 240);
    img.set(5, 5, 200, 100, 50);
    const SixelFrame f = decode(encode(*p, img));
    ASSERT_TRUE(shown(f, f.plane[0]) == sixel::detail::percent_round_trip({ 240, 240, 240 }));
}

TEST(sixel_presenter, empty_area_or_image_emits_nothing)
{
    const auto p = sixel_presenter();
    ASSERT_TRUE(encode(*p, TestImage(8, 12), { 0, 0, 10, 0 }).empty());
    ASSERT_TRUE(encode(*p, TestImage(8, 12), { 0, 0, 0, 4 }).empty());
    ASSERT_TRUE(encode(*p, TestImage(8, 0)).empty());
    ASSERT_EQ(p->stats().bytes, 0u);
    const std::string out = encode(*p, TestImage(8, 12));
    ASSERT_EQ(p->stats().bytes, out.size());
}

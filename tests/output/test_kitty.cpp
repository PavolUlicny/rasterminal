#include "src/output/kitty/kitty_presenter.h"

#include "src/output/kitty/kitty.h"
#include "src/output/kitty/kitty_png_presenter.h"
#include "src/output/presenter.h"
#include "src/output/rung.h"
#include "src/platform/shared_memory.h"
#include "src/platform/thread_pool.h"
#include "src/terminal/cells.h"
#include "tests/b64_test_util.h"
#include "tests/output_test_util.h"
#include "tests/png_test_util.h"
#include "tests/test.h"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <span>
#include <string>
#include <string_view>
#include <vector>

#ifndef _WIN32
#include <fcntl.h>
#include <sys/file.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>
#endif

namespace
{
    using output::Presenter;
    using terminal::CellRect;

    std::unique_ptr<Presenter> direct(platform::ThreadPool *pool = nullptr)
    {
        return output::make_kitty_png_presenter(pool);
    }

    std::string deletion(int id)
    {
        std::string out;
        kitty::append_delete(out, id);
        return out;
    }

    const std::string DELETED = deletion(kitty::IMAGE_ID);
    const std::string ALL_DELETED = DELETED + deletion(kitty::RESTING_IDS[0]) + deletion(kitty::RESTING_IDS[1]);

    std::string encode(Presenter &p, const TestImage &img, CellRect area = { 0, 0, 10, 4 })
    {
        std::string out;
        p.encode(img.view(), area, {}, out);
        return out;
    }

    // The control keys of the first graphics command.
    std::string first_keys(const std::string &out)
    {
        const size_t apc = out.find("\033_G");
        ASSERT_TRUE(apc != std::string::npos);
        const size_t end = out.find_first_of(";\033", apc + 3);
        return "," + out.substr(apc + 3, end - apc - 3) + ",";
    }

    // Reassembles the transmitted payload from however many commands it took.
    std::vector<unsigned char> payload(const std::string &out)
    {
        std::string b64;
        size_t i = out.find("\033_G");
        while (i != std::string::npos)
        {
            const size_t semi = out.find(';', i);
            const size_t st = out.find("\033\\", i);
            ASSERT_TRUE(st != std::string::npos);
            if (semi != std::string::npos && semi < st)
            {
                b64 += out.substr(semi + 1, st - semi - 1);
            }
            i = out.find("\033_G", st + 2);
        }
        return b64_decode(b64);
    }

    // The transmitted file, with the dimensions the keys announce.
    PngFile sent(const std::string &out)
    {
        const PngFile png = read_png(payload(out));
        ASSERT_TRUE(png.valid);
        const std::string keys = first_keys(out);
        ASSERT_TRUE(keys.find(",f=100,") != std::string::npos);
        ASSERT_TRUE(keys.find(",o=") == std::string::npos);
        ASSERT_TRUE(keys.find(",s=" + std::to_string(png.width) + ",") != std::string::npos);
        ASSERT_TRUE(keys.find(",v=" + std::to_string(png.height) + ",") != std::string::npos);
        return png;
    }

    std::vector<unsigned char> image_bytes(const TestImage &img, size_t channels)
    {
        std::vector<unsigned char> out;
        for (uint32_t y = 0; y < img.height; y++)
        {
            for (uint32_t x = 0; x < img.width; x++)
            {
                out.insert(out.end(), img.at(x, y), img.at(x, y) + channels);
            }
        }
        return out;
    }

    // Whether the pixels are the image's, off by no more than rounding makes them.
    bool nearly(const std::vector<unsigned char> &pixels, const std::vector<unsigned char> &image)
    {
        return std::ranges::equal(
            pixels, image, [](unsigned char a, unsigned char b) { return a - b <= 1 && b - a <= 1; }
        );
    }

    // Smooth gradients with a hash of noise: compressible like a render, but not trivially.
    TestImage frame(uint32_t w, uint32_t h, uint32_t seed, size_t padding = 0)
    {
        TestImage img(w, h, padding);
        uint32_t rng = seed;
        for (uint32_t y = 0; y < h; y++)
        {
            for (uint32_t x = 0; x < w; x++)
            {
                rng = (rng * 1664525u) + 1013904223u;
                img.set(
                    x, y, static_cast<uint8_t>(x + seed), static_cast<uint8_t>(y),
                    static_cast<uint8_t>((rng >> 28u) * 16u), static_cast<uint8_t>(255u - (x & 7u))
                );
            }
        }
        return img;
    }

#ifndef _WIN32
    // Skips where the system refuses shared memory, so that a frame the presenter failed to put
    // there fails the test instead.
    void require_shared_memory()
    {
        const std::string name = "/rasterminal-test-" + std::to_string(getpid());
        const int fd = shm_open(name.c_str(), O_CREAT | O_RDWR, 0600);
        if (fd < 0)
        {
            SKIP("no POSIX shared memory");
        }
        close(fd);
        shm_unlink(name.c_str());
    }

    // The shared-memory object a frame was written to, read back while the presenter that owns
    // it is alive. Empty when the object does not exist. Through a mapping, since macOS gives
    // these objects no read(), and up to `expect` bytes, since it rounds their size up to a page.
    std::vector<unsigned char> read_shm(const std::string &name, size_t expect)
    {
        const int fd = shm_open(name.c_str(), O_RDONLY, 0600);
        if (fd < 0)
        {
            return {};
        }
        struct stat info = {};
        const size_t size = fstat(fd, &info) == 0 ? std::min(static_cast<size_t>(info.st_size), expect) : 0;
        void *mapped = size > 0 ? mmap(nullptr, size, PROT_READ, MAP_SHARED, fd, 0) : MAP_FAILED;
        close(fd);
        if (mapped == MAP_FAILED)
        {
            return {};
        }
        const auto *bytes = static_cast<const unsigned char *>(mapped);
        std::vector<unsigned char> got(bytes, bytes + size);
        munmap(mapped, size);
        return got;
    }

    // The object's name in a frame.
    std::string shm_name(const std::string &frame)
    {
        const std::vector<unsigned char> name = payload(frame);
        return { name.begin(), name.end() };
    }
#endif
} // namespace

TEST(kitty_presenter, render_size_is_the_area_in_pixels)
{
    const auto p = direct();
    const output::PixelSize size = p->render_size({ 2, 1, 80, 23 }, { 9, 18 });
    ASSERT_EQ(size.width, 720u);
    ASSERT_EQ(size.height, 414u);
    // Without cell metrics the image size is unknown; the app falls back to blocks.
    for (const terminal::CellMetrics cell :
         { terminal::CellMetrics{}, terminal::CellMetrics{ 9, 0 }, terminal::CellMetrics{ 0, 18 } })
    {
        const output::PixelSize zero = p->render_size({ 0, 0, 80, 23 }, cell);
        ASSERT_EQ(zero.width, 0u);
        ASSERT_EQ(zero.height, 0u);
    }
}

TEST(kitty_presenter, direct_rgb_frame_is_placed_at_the_area)
{
    // Rows padded past width * 4: the padding byte must not reach the payload.
    TestImage img = frame(20, 8, 1, 12);
    img.set(3, 2, 200, 100, 50);
    const auto p = direct();
    const std::string out = encode(*p, img, { 5, 2, 10, 4 });
    ASSERT_TRUE(out.rfind("\033[3;6H\033_G", 0) == 0);
    const std::string keys = first_keys(out);
    for (const char *key : { ",a=T,", ",t=d,", ",s=20,", ",v=8,", ",c=10,", ",r=4,", ",C=1,", ",q=2," })
    {
        ASSERT_TRUE(keys.find(key) != std::string::npos);
    }
    ASSERT_TRUE(nearly(sent(out).pixels, image_bytes(img, 3)));
    ASSERT_EQ(p->stats().bytes, out.size());
}

TEST(kitty_presenter, direct_rgba_frame_keeps_alpha)
{
    for (const size_t padding : { size_t{ 0 }, size_t{ 8 } })
    {
        TestImage img = frame(20, 8, 2, padding);
        img.alpha = true;
        const auto p = direct();
        const PngFile png = sent(encode(*p, img));
        ASSERT_EQ(png.channels, 4u);
        ASSERT_TRUE(nearly(png.pixels, image_bytes(img, 4)));
    }
}

TEST(kitty_presenter, moving_frames_are_rounded_and_resting_ones_exact)
{
    const TestImage img = frame(200, 100, 8);
    const auto p = direct();
    const int best = static_cast<int>(p->rungs({}).size()) - 1;
    p->set_rung(best, false);
    const PngFile moving = sent(encode(*p, img));
    ASSERT_FALSE(moving.pixels == image_bytes(img, 3));
    ASSERT_TRUE(nearly(moving.pixels, image_bytes(img, 3)));
    p->set_rung(best, true);
    ASSERT_TRUE(sent(encode(*p, img)).pixels == image_bytes(img, 3));
    ASSERT_FALSE(p->traits().moving_is_exact);
}

TEST(kitty_presenter, all_but_the_best_moving_frames_have_few_colors)
{
    const TestImage img = frame(200, 100, 8);
    platform::ThreadPool pool(3);
    const auto p = direct(&pool);
    const auto alone = direct();
    const int best = static_cast<int>(p->rungs({}).size()) - 1;
    for (int rung = 0; rung < best; rung += 9)
    {
        p->set_rung(rung, false);
        alone->set_rung(rung, false);
        const std::string out = encode(*p, img);
        ASSERT_EQ(sent(out).channels, size_t{ 1 });
        ASSERT_TRUE(encode(*alone, img) == out);
    }
    ASSERT_TRUE(p->traits().keeps_memory);
    p->release_memory();
    ASSERT_FALSE(p->traits().keeps_memory);
    p->set_rung(0, false);
    ASSERT_EQ(sent(encode(*p, img)).channels, size_t{ 1 });
}

TEST(kitty_presenter, few_colors_come_from_the_frame_before)
{
    const auto palette_of = [](Presenter &p, uint32_t seed) { return sent(encode(p, frame(200, 100, seed))).palette; };
    const auto shown = [](Presenter &p) { p.set_rung(0, false); };
    const auto p = direct();
    const auto q = direct();
    shown(*p);
    shown(*q);
    const std::vector<unsigned char> first = palette_of(*p, 8);
    ASSERT_TRUE(palette_of(*q, 8) == first);
    ASSERT_TRUE(palette_of(*p, 14) == first);
    ASSERT_TRUE(palette_of(*q, 14) == first);
    const std::vector<unsigned char> third = palette_of(*p, 20);
    ASSERT_FALSE(third == first);
    ASSERT_TRUE(palette_of(*q, 26) == third);
}

TEST(kitty_presenter, a_resting_picture_has_few_colors_when_asked)
{
    const TestImage img = frame(200, 100, 8);
    const auto p = direct();
    const int best = static_cast<int>(p->rungs({}).size()) - 1;
    p->set_rung(best, true);
    p->set_colors(output::Colors::Few);
    const PngFile few = sent(encode(*p, img));
    ASSERT_EQ(few.channels, size_t{ 1 });
    ASSERT_EQ(few.width, 200u);
    const auto moving = direct();
    moving->set_rung(0, false);
    ASSERT_FALSE(sent(encode(*moving, img)).palette == few.palette);
    p->set_rung(best, true);
    ASSERT_EQ(sent(encode(*p, img)).channels, size_t{ 3 });
}

TEST(kitty_presenter, only_the_last_picture_at_rest_is_exact_and_only_when_it_may)
{
    const TestImage img = frame(200, 100, 8);
    const std::vector<unsigned char> original = image_bytes(img, 3);
    const auto p = direct();
    const int best = static_cast<int>(p->rungs({}).size()) - 1;
    p->set_rung(best, true);
    ASSERT_TRUE(sent(encode(*p, img)).pixels == original);
    p->set_rung(best, true);
    p->set_colors(output::Colors::Close);
    const std::vector<unsigned char> rounded = sent(encode(*p, img)).pixels;
    ASSERT_FALSE(rounded == original);
    ASSERT_TRUE(nearly(rounded, original));
    // A rougher step has as few colors as its rung's cost says.
    p->set_rung(best - 1, true);
    ASSERT_EQ(sent(encode(*p, img)).channels, size_t{ 1 });
}

// A palette has no alpha, so once a picture has some every one keeps its own colors.
TEST(kitty_presenter, a_picture_with_alpha_never_has_few_colors)
{
    TestImage img = frame(200, 100, 8);
    img.alpha = true;
    const auto p = direct();
    p->set_rung(0, false);
    ASSERT_EQ(sent(encode(*p, img)).channels, size_t{ 4 });
    ASSERT_TRUE(p->traits().few_colors == 0.0);
    const auto rungs = p->rungs({});
    ASSERT_TRUE(rungs.back().look == 1.0);
    ASSERT_TRUE(std::ranges::adjacent_find(rungs, {}, &output::Rung::pixels) == rungs.end());
}

TEST(kitty_presenter, a_large_frame_is_one_file_from_many_bands)
{
    // 700x500 RGB is 8 times 128 KB.
    const TestImage img = frame(700, 500, 3, 4);
    platform::ThreadPool pool(4);
    const PngFile png = sent(encode(*direct(&pool), img));
    ASSERT_TRUE(nearly(png.pixels, image_bytes(img, 3)));
    ASSERT_EQ(png.data_chunks, 8);
    // One long row cannot be split.
    const TestImage row = frame(400000, 1, 4);
    ASSERT_TRUE(nearly(sent(encode(*direct(&pool), row)).pixels, image_bytes(row, 3)));
}

TEST(kitty_presenter, pixels_that_do_not_compress_still_fit)
{
    TestImage img(700, 500, 0);
    uint32_t rng = 1;
    for (uint32_t y = 0; y < img.height; y++)
    {
        for (uint32_t x = 0; x < img.width; x++)
        {
            rng ^= rng << 13u;
            rng ^= rng >> 17u;
            rng ^= rng << 5u;
            img.set(x, y, static_cast<uint8_t>(rng), static_cast<uint8_t>(rng >> 8u), static_cast<uint8_t>(rng >> 16u));
        }
    }
    ASSERT_TRUE(nearly(sent(encode(*direct(), img)).pixels, image_bytes(img, 3)));
}

TEST(kitty_presenter, bytes_do_not_depend_on_the_pool)
{
    // Sizes on both sides of the chunking threshold, RGB and RGBA.
    for (const bool alpha : { false, true })
    {
        for (const uint32_t side : { 1u, 64u, 511u, 592u, 900u })
        {
            TestImage img = frame(side, (side * 2u / 3u) + 1u, side);
            img.alpha = alpha;
            const std::string serial = encode(*direct(), img);
            platform::ThreadPool one(1);
            platform::ThreadPool eight(8);
            ASSERT_TRUE(encode(*direct(&one), img) == serial);
            ASSERT_TRUE(encode(*direct(&eight), img) == serial);
            ASSERT_TRUE(nearly(sent(serial).pixels, image_bytes(img, alpha ? 4u : 3u)));
        }
    }
}

TEST(kitty_presenter, a_second_frame_replaces_the_staging_entirely)
{
    // One presenter, two frames: staging left from the first must not leak into the second.
    platform::ThreadPool pool(4);
    const auto p = direct(&pool);
    (void)encode(*p, frame(640, 480, 5, 4));
    const TestImage second = frame(640, 480, 6, 4);
    ASSERT_TRUE(nearly(sent(encode(*p, second)).pixels, image_bytes(second, 3)));
}

TEST(kitty_presenter, forget_ends_a_cut_transmission_and_deletes_the_image)
{
    const TestImage img = frame(16, 8, 7);
    const auto p = direct();
    // Before anything was shown there is nothing to end or delete.
    p->forget(false);
    const std::string first = encode(*p, img);
    ASSERT_TRUE(first.find(DELETED) == std::string::npos);
    p->forget(true);
    const std::string cleanup = std::string(kitty::FINISH_TRANSMISSION) + ALL_DELETED;
    ASSERT_TRUE(encode(*p, img) == cleanup + first);
    // Only the first encode after forget() cleans up.
    ASSERT_TRUE(encode(*p, img) == first);
    p->forget(false);
    ASSERT_TRUE(encode(*p, img) == DELETED + first);
}

TEST(kitty_presenter, withdraw_ends_a_transmission_only_after_a_cut)
{
    const TestImage img = frame(16, 8, 7);
    const auto p = direct();
    std::string out;
    p->withdraw(out);
    ASSERT_TRUE(out.empty());
    (void)encode(*p, img);
    p->withdraw(out);
    ASSERT_TRUE(out == DELETED);
    out.clear();
    p->withdraw(out);
    ASSERT_TRUE(out.empty());
    p->forget(true);
    p->withdraw(out);
    ASSERT_TRUE(out == std::string(kitty::FINISH_TRANSMISSION) + ALL_DELETED);
    // The withdraw did the cleanup, but the next frame is still a full image.
    ASSERT_TRUE(encode(*p, img).find(DELETED) == std::string::npos);
}

TEST(kitty_presenter, an_empty_area_deletes_the_shown_image_once)
{
    const TestImage img = frame(16, 8, 8);
    const auto p = direct();
    ASSERT_TRUE(encode(*p, img).find("a=T") != std::string::npos);
    const std::string emptied = encode(*p, img, { 0, 0, 10, 0 });
    ASSERT_TRUE(emptied == DELETED);
    ASSERT_TRUE(encode(*p, img, { 0, 0, 10, 0 }).empty());
    // Nothing was shown yet, so there is nothing to delete.
    ASSERT_TRUE(encode(*direct(), img, { 0, 0, 0, 4 }).empty());
}

namespace
{
    // The parts of a resting picture, each at least `size` bytes but the last, with `between` written
    // in between.
    std::string encode_resting(Presenter &p, const TestImage &img, size_t size, const std::string &between = "")
    {
        p.set_rung(static_cast<int>(p.rungs({}).size()) - 1, true);
        std::string picture = encode(p, img, { 5, 2, 10, 4 });
        std::string out;
        size_t at = 0;
        while (at < picture.size())
        {
            const size_t end = p.cut(picture, std::min(picture.size(), at + size));
            ASSERT_TRUE(end > at);
            const bool last = end == picture.size();
            p.append_part(out, std::string_view(picture).substr(at, end - at), last);
            out += last ? "" : between;
            at = end;
        }
        return out;
    }

    size_t count(const std::string &text, std::string_view what)
    {
        size_t found = 0;
        for (size_t at = text.find(what); at != std::string::npos; at = text.find(what, at + 1))
        {
            found++;
        }
        return found;
    }
} // namespace

TEST(kitty_presenter, a_moving_frame_is_smaller_on_the_same_cells)
{
    const auto p = direct();
    const terminal::CellMetrics cell{ 9, 18 };
    const CellRect area{ 0, 0, 80, 23 };
    const auto rungs = p->rungs({});
    uint32_t before = 0;
    for (size_t rung = 0; rung < rungs.size(); rung++)
    {
        const output::PixelSize size = p->motion_size(static_cast<int>(rung), area, cell);
        // The two best ones differ in their colors.
        ASSERT_TRUE(rung + 1 == rungs.size() ? size.width == before : size.width > before);
        before = size.width;
        const double side = std::sqrt(rungs[rung].pixels);
        ASSERT_TRUE(std::abs(size.width - (720.0 * side)) <= 0.5);
        ASSERT_TRUE(std::abs(size.height - (414.0 * side)) <= 0.5);
    }
    ASSERT_EQ(before, 720u);
    // Never empty, however small the area is.
    ASSERT_EQ(p->motion_size(0, { 0, 0, 1, 1 }, cell).width, 1u);
    ASSERT_EQ(p->motion_size(0, { 0, 0, 0, 1 }, cell).width, 0u);

    p->set_rung(0, false);
    const std::string keys = first_keys(encode(*p, frame(22, 12, 1), { 0, 0, 80, 23 }));
    ASSERT_TRUE(keys.find(",s=22,v=12,c=80,r=23,") != std::string::npos);
}

TEST(kitty_presenter, a_resting_picture_survives_text_between_its_parts)
{
    TestImage img = frame(120, 90, 3);
    for (const size_t size : { size_t{ 1 }, size_t{ 700 }, size_t{ 1500 }, size_t{ 5000 }, size_t{ 1 } << 30u })
    {
        const auto p = direct();
        const std::string text = "\033[24;1Hbar";
        const std::string out = encode_resting(*p, img, size, text);
        ASSERT_TRUE(sent(out).pixels == image_bytes(img, 3));
        // The picture lands at the cursor, which the text moved.
        ASSERT_EQ(count(out, "\033[3;6H\033_G"), count(out, "bar") + 1);
        for (size_t at = out.find("\033_G"); at != std::string::npos; at = out.find("\033_G", at + 1))
        {
            const size_t end = out.find("\033\\", at);
            const size_t data = out.find(';', at);
            const std::string keys = "," + out.substr(at + 3, data - at - 3) + ",";
            const size_t length = end - data - 1;
            ASSERT_TRUE(length <= 4096);
            ASSERT_TRUE(length % 4 == 0 || keys.find(",m=1,") == std::string::npos);
        }
    }
}

TEST(kitty_presenter, a_resting_picture_replaces_the_moving_one_once_it_is_whole)
{
    const auto p = direct();
    const TestImage img = frame(60, 40, 4);
    (void)encode(*p, img);
    const std::string first = encode_resting(*p, img, 1000);
    ASSERT_TRUE(first_keys(first).find(",i=2,") != std::string::npos);
    ASSERT_TRUE(first.ends_with(deletion(1)));
    // The next one gets the other id, and the shown one stays until then.
    const std::string second = encode_resting(*p, img, 1000);
    ASSERT_TRUE(first_keys(second).find(",i=3,") != std::string::npos);
    ASSERT_TRUE(second.ends_with(deletion(2)));
    ASSERT_EQ(count(second, "a=d"), 1u);
    // The moving one lies below, so its write takes the resting one away.
    p->set_rung(0, false);
    const std::string moving = encode(*p, img);
    ASSERT_TRUE(first_keys(moving).find(",i=1,") != std::string::npos);
    ASSERT_TRUE(moving.ends_with(deletion(3)));
    ASSERT_EQ(count(moving, "a=d"), 1u);
}

TEST(kitty_presenter, an_abandoned_resting_picture_leaves_the_shown_one)
{
    const auto p = direct();
    const TestImage img = frame(60, 40, 4);
    std::string out;
    p->abandon(out);
    ASSERT_TRUE(out.empty());
    (void)encode_resting(*p, img, 1000); // 2 is on screen
    p->set_rung(0, true);
    (void)encode(*p, img);
    p->abandon(out);
    ASSERT_TRUE(out == kitty::FINISH_TRANSMISSION + deletion(3));
    out.clear();
    p->abandon(out);
    ASSERT_TRUE(out.empty());
    ASSERT_TRUE(encode_resting(*p, img, 1000).ends_with(deletion(2)));

    // Leaving in the middle of one ends it and takes the shown one away too.
    p->set_rung(0, true);
    (void)encode(*p, img);
    p->withdraw(out);
    ASSERT_TRUE(out == kitty::FINISH_TRANSMISSION + deletion(2) + deletion(3));
}

#ifndef _WIN32
TEST(kitty_presenter, shared_memory_holds_the_image_rows)
{
    require_shared_memory();
    for (const size_t padding : { size_t{ 0 }, size_t{ 20 } })
    {
        TestImage img = frame(64, 30, 9, padding);
        img.set(63, 29, 250, 251, 252, 253);
        const auto p = output::make_kitty_presenter(nullptr);
        const std::string out = encode(*p, img, { 1, 1, 8, 2 });
        const std::vector<unsigned char> got = read_shm(shm_name(out), size_t{ 64 } * 30u * 4u);
        ASSERT_TRUE(out.rfind("\033[2;2H\033_G", 0) == 0);
        const std::string keys = first_keys(out);
        ASSERT_TRUE(keys.find(",t=s,") != std::string::npos);
        ASSERT_TRUE(keys.find(",f=32,") != std::string::npos);
        ASSERT_TRUE(keys.find(",s=64,v=30,c=8,r=2,") != std::string::npos);
        ASSERT_TRUE(got == image_bytes(img, 4));
    }
}

// A frame that is not read yet keeps its object, whatever its size, and each later frame is read whole.
TEST(kitty_presenter, frames_in_shared_memory_do_not_overwrite_each_other)
{
    require_shared_memory();
    platform::ThreadPool pool(2);
    const auto p = output::make_kitty_presenter(&pool);
    std::string waiting;
    TestImage waits = frame(8, 4, 1);
    for (int i = 0; i < 12; i++)
    {
        // Large enough for two threads.
        const uint32_t side = i % 3 == 0 ? 800 : 600;
        const TestImage img = frame(side, side, static_cast<uint8_t>(i));
        const std::string name = shm_name(encode(*p, img));
        ASSERT_TRUE(name.starts_with("/rasterminal-" + std::to_string(getpid()) + "-"));
        ASSERT_TRUE(read_shm(name, size_t{ side } * side * 4u) == image_bytes(img, 4));
        if (!waiting.empty())
        {
            ASSERT_TRUE(read_shm(waiting, image_bytes(waits, 4).size()) == image_bytes(waits, 4));
            shm_unlink(waiting.c_str());
        }
        waiting = name;
        waits = img;
    }
}

// SIGTERM and SIGHUP end the process from a handler, past the presenter's destructor, and a
// terminal that has not read a frame yet leaves its object for the handler to unlink.
TEST(kitty_presenter, a_termination_handler_can_unlink_every_frame)
{
    require_shared_memory();
    const TestImage img = frame(8, 4, 10);
    const auto p = output::make_kitty_presenter(nullptr);
    std::vector<std::string> names;
    for (int i = 0; i < 4; i++)
    {
        names.push_back(shm_name(encode(*p, img)));
        ASSERT_FALSE(read_shm(names.back(), 4).empty());
    }
    platform::unlink_remembered_shm();
    for (const std::string &name : names)
    {
        ASSERT_TRUE(read_shm(name, 4).empty());
    }
}

// The frame after memory was given back is sent as before.
TEST(kitty_presenter, memory_given_back_is_made_again)
{
    require_shared_memory();
    const TestImage img = frame(40, 20, 3);
    const auto p = output::make_kitty_presenter(nullptr);
    const std::string before = shm_name(encode(*p, img));
    p->release_memory();
    ASSERT_TRUE(read_shm(before, size_t{ 40 } * 20u * 4u) == image_bytes(img, 4));
    ASSERT_TRUE(read_shm(shm_name(encode(*p, img)), size_t{ 40 } * 20u * 4u) == image_bytes(img, 4));
}

#ifdef __linux__
// A frame on its own has a digit where one in kept memory has a letter.
TEST(kitty_presenter, kept_memory_is_tried_again_after_a_rest)
{
    require_shared_memory();
    const TestImage img = frame(40, 20, 3);
    const auto p = output::make_kitty_presenter(nullptr);
    const auto kept = [&] { return shm_name(encode(*p, img)).find("-f") != std::string::npos; };
    // As by a viewer in another container with the same process id, whose object stays.
    const std::string taken = "/rasterminal-" + std::to_string(getpid()) + "-k0";
    const int fd = shm_open(taken.c_str(), O_CREAT | O_EXCL | O_RDWR, 0600);
    ASSERT_TRUE(fd >= 0);
    // Without the lock another viewer that starts would remove it.
    ASSERT_EQ(flock(fd, LOCK_EX | LOCK_NB), 0);
    const bool while_taken = kept();
    const bool stayed = shm_unlink(taken.c_str()) == 0;
    close(fd);
    ASSERT_FALSE(while_taken);
    ASSERT_TRUE(stayed);
    ASSERT_FALSE(kept());
    p->release_memory();
    ASSERT_TRUE(kept());
}
#endif

TEST(kitty_presenter, moving_frames_in_shared_memory_have_fewer_pixels)
{
    const auto p = output::make_kitty_presenter(nullptr);
    const std::span<const output::Rung> rungs = p->rungs({});
    const terminal::CellRect area{ 0, 0, 100, 50 };
    const terminal::CellMetrics cell{ 10, 20 };
    const output::PixelSize full = p->render_size(area, cell);
    const auto best = static_cast<int>(rungs.size()) - 1;
    ASSERT_EQ(p->motion_size(best, area, cell).width, full.width);
    ASSERT_EQ(p->motion_size(best, area, cell).height, full.height);
    for (int i = 0; i < best; i++)
    {
        const output::PixelSize size = p->motion_size(i, area, cell);
        ASSERT_TRUE(size.width < p->motion_size(i + 1, area, cell).width);
        const double pixels =
            static_cast<double>(size.width) * size.height / (static_cast<double>(full.width) * full.height);
        ASSERT_NEAR(pixels, rungs[static_cast<size_t>(i)].pixels, 0.01);
    }
    ASSERT_TRUE(rungs[0].look < 0.035);
}
#endif

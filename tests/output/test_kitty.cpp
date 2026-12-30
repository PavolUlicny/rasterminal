#include "src/output/kitty/kitty_presenter.h"

#include "src/output/kitty/kitty.h"
#include "src/output/presenter.h"
#include "src/platform/shared_memory.h"
#include "src/platform/thread_pool.h"
#include "src/terminal/cells.h"
#include "src/terminal/capabilities.h"
#include "tests/b64_test_util.h"
#include "tests/output_test_util.h"
#include "tests/test.h"

#include "miniz.h" // independent inflate for the transmitted frames

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

#ifndef _WIN32
#include <cstdio>
#include <fcntl.h>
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
        return output::make_kitty_presenter(terminal::Capabilities{}, pool);
    }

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

    // The frame's pixels as sent, inflated when compressed.
    std::vector<unsigned char> sent_pixels(const std::string &out, size_t expect)
    {
        std::vector<unsigned char> data = payload(out);
        if (first_keys(out).find(",o=z,") == std::string::npos)
        {
            return data;
        }
        std::vector<unsigned char> raw(expect);
        const auto raw_len = static_cast<unsigned int>(raw.size());
        mz_ulong len = raw_len;
        ASSERT_EQ(mz_uncompress(raw.data(), &len, data.data(), static_cast<unsigned int>(data.size())), MZ_OK);
        ASSERT_EQ(len, raw_len);
        return raw;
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
    std::vector<unsigned char> read_shm_slot(unsigned slot, size_t expect)
    {
        char name[64];
        std::snprintf(name, sizeof name, "/rasterminal-%lu-%u", static_cast<unsigned long>(getpid()), slot);
        const int fd = shm_open(name, O_RDONLY, 0600);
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

    terminal::Capabilities shm_caps()
    {
        terminal::Capabilities caps;
        caps.kitty_graphics = true;
        caps.kitty_shared_memory = true;
        return caps;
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
    for (const char *key : { ",a=T,", ",t=d,", ",f=24,", ",s=20,", ",v=8,", ",c=10,", ",r=4,", ",C=1,", ",q=2," })
    {
        ASSERT_TRUE(keys.find(key) != std::string::npos);
    }
    ASSERT_TRUE(sent_pixels(out, size_t{ 20 } * 8u * 3u) == image_bytes(img, 3));
    ASSERT_EQ(p->stats().bytes, out.size());
}

TEST(kitty_presenter, direct_rgba_frame_keeps_alpha)
{
    for (const size_t padding : { size_t{ 0 }, size_t{ 8 } })
    {
        TestImage img = frame(20, 8, 2, padding);
        img.alpha = true;
        const auto p = direct();
        const std::string out = encode(*p, img);
        ASSERT_TRUE(first_keys(out).find(",f=32,") != std::string::npos);
        ASSERT_TRUE(sent_pixels(out, size_t{ 20 } * 8u * 4u) == image_bytes(img, 4));
    }
}

TEST(kitty_presenter, chunked_deflate_inflates_to_the_frame)
{
    // 700x500 RGB is past the 1 MB threshold, so the stream is joined from chunks; an ordinary
    // inflate must read it as one stream.
    const TestImage img = frame(700, 500, 3, 4);
    platform::ThreadPool pool(4);
    const auto p = direct(&pool);
    const std::string out = encode(*p, img);
    ASSERT_TRUE(first_keys(out).find(",o=z,") != std::string::npos);
    ASSERT_TRUE(sent_pixels(out, size_t{ 700 } * 500u * 3u) == image_bytes(img, 3));
    // Each chunk but the last ends in a sync flush. One stream over the whole frame has none.
    const std::vector<unsigned char> stream = payload(out);
    constexpr std::array<unsigned char, 4> SYNC_FLUSH = { 0x00, 0x00, 0xFF, 0xFF };
    int flushes = 0;
    for (auto at = stream.begin();; ++at)
    {
        at = std::search(at, stream.end(), SYNC_FLUSH.begin(), SYNC_FLUSH.end());
        if (at == stream.end())
        {
            break;
        }
        ++flushes;
    }
    ASSERT_TRUE(flushes >= 16);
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
            ASSERT_TRUE(
                sent_pixels(serial, static_cast<size_t>(img.width) * img.height * (alpha ? 4u : 3u)) ==
                image_bytes(img, alpha ? 4u : 3u)
            );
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
    ASSERT_TRUE(sent_pixels(encode(*p, second), size_t{ 640 } * 480u * 3u) == image_bytes(second, 3));
}

TEST(kitty_presenter, forget_ends_a_cut_transmission_and_deletes_the_image)
{
    const TestImage img = frame(16, 8, 7);
    const auto p = direct();
    // Before anything was shown there is nothing to end or delete.
    p->forget(false);
    const std::string first = encode(*p, img);
    ASSERT_TRUE(first.find(kitty::DELETE_IMAGE) == std::string::npos);
    p->forget(true);
    const std::string cleanup = std::string(kitty::FINISH_TRANSMISSION) + kitty::DELETE_IMAGE;
    ASSERT_TRUE(encode(*p, img) == cleanup + first);
    // Only the first encode after forget() cleans up.
    ASSERT_TRUE(encode(*p, img) == first);
    p->forget(false);
    ASSERT_TRUE(encode(*p, img) == kitty::DELETE_IMAGE + first);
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
    ASSERT_TRUE(out == kitty::DELETE_IMAGE);
    out.clear();
    p->withdraw(out);
    ASSERT_TRUE(out.empty());
    p->forget(true);
    p->withdraw(out);
    ASSERT_TRUE(out == std::string(kitty::FINISH_TRANSMISSION) + kitty::DELETE_IMAGE);
    // The withdraw did the cleanup, but the next frame is still a full image.
    ASSERT_TRUE(encode(*p, img).find(kitty::DELETE_IMAGE) == std::string::npos);
}

TEST(kitty_presenter, an_empty_area_deletes_the_shown_image_once)
{
    const TestImage img = frame(16, 8, 8);
    const auto p = direct();
    ASSERT_TRUE(encode(*p, img).find("a=T") != std::string::npos);
    const std::string emptied = encode(*p, img, { 0, 0, 10, 0 });
    ASSERT_TRUE(emptied == kitty::DELETE_IMAGE);
    ASSERT_TRUE(encode(*p, img, { 0, 0, 10, 0 }).empty());
    // Nothing was shown yet, so there is nothing to delete.
    ASSERT_TRUE(encode(*direct(), img, { 0, 0, 0, 4 }).empty());
}

#ifndef _WIN32
TEST(kitty_presenter, shared_memory_holds_the_image_rows)
{
    require_shared_memory();
    for (const size_t padding : { size_t{ 0 }, size_t{ 20 } })
    {
        TestImage img = frame(64, 30, 9, padding);
        img.set(63, 29, 250, 251, 252, 253);
        const auto p = output::make_kitty_presenter(shm_caps(), nullptr);
        const std::string out = encode(*p, img, { 1, 1, 8, 2 });
        const std::vector<unsigned char> got = read_shm_slot(0, size_t{ 64 } * 30u * 4u);
        ASSERT_TRUE(out.rfind("\033[2;2H\033_G", 0) == 0);
        const std::string keys = first_keys(out);
        ASSERT_TRUE(keys.find(",t=s,") != std::string::npos);
        ASSERT_TRUE(keys.find(",f=32,") != std::string::npos);
        ASSERT_TRUE(got == image_bytes(img, 4));
    }
}

TEST(kitty_presenter, shared_memory_names_rotate)
{
    require_shared_memory();
    const TestImage img = frame(8, 4, 10);
    const auto p = output::make_kitty_presenter(shm_caps(), nullptr);
    std::vector<std::string> names;
    for (int i = 0; i < 5; i++)
    {
        const std::vector<unsigned char> name = payload(encode(*p, img));
        names.emplace_back(name.begin(), name.end());
    }
    ASSERT_FALSE(read_shm_slot(0, 4).empty());
    const std::string prefix = "/rasterminal-" + std::to_string(static_cast<unsigned long>(getpid())) + "-";
    for (size_t i = 0; i < names.size(); i++)
    {
        ASSERT_TRUE(names[i] == prefix + std::to_string(i % 4));
    }
}

// SIGTERM and SIGHUP end the process from a handler, past the presenter's destructor, and a
// terminal that has not read a frame yet leaves its object for the handler to unlink.
TEST(kitty_presenter, a_termination_handler_can_unlink_every_frame)
{
    require_shared_memory();
    const TestImage img = frame(8, 4, 10);
    const auto p = output::make_kitty_presenter(shm_caps(), nullptr);
    for (int i = 0; i < 4; i++)
    {
        (void)encode(*p, img);
    }
    for (unsigned slot = 0; slot < 4; slot++)
    {
        ASSERT_FALSE(read_shm_slot(slot, 4).empty());
    }
    platform::unlink_remembered_shm();
    for (unsigned slot = 0; slot < 4; slot++)
    {
        ASSERT_TRUE(read_shm_slot(slot, 4).empty());
    }
}
#endif

#include "src/output/png/png.h"

#include "src/import/decode/image_decode.h"
#include "src/platform/path.h"
#include "src/render/image.h"
#include "src/scene/image.h"
#include "tests/output_test_util.h"
#include "tests/test.h"

#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <string>
#include <system_error>
#include <vector>

#if !defined(_WIN32)
#include <fcntl.h>
#include <sys/stat.h>
#include <sys/types.h>
#include <unistd.h>
#endif

namespace
{
    // Per-pixel colors and alpha that differ in every channel, on rows with padding.
    TestImage pattern(bool alpha)
    {
        TestImage img(7, 5, 12);
        img.alpha = alpha;
        for (uint32_t y = 0; y < img.height; y++)
        {
            for (uint32_t x = 0; x < img.width; x++)
            {
                img.set(
                    x, y, static_cast<uint8_t>(x * 37), static_cast<uint8_t>(y * 51),
                    static_cast<uint8_t>((x + y) * 13), alpha ? static_cast<uint8_t>(255 - (x * y * 7)) : 255
                );
            }
        }
        return img;
    }

    scene::Image decode(const std::vector<uint8_t> &png)
    {
        scene::Image out;
        std::string error;
        ASSERT_TRUE(importer::decode_image(png.data(), png.size(), out, error));
        ASSERT_EQ(out.levels.size(), size_t{ 1 });
        return out;
    }

    void assert_pixels_match(const TestImage &img, const scene::Image &decoded)
    {
        const scene::ImageLevel &level = decoded.levels[0];
        ASSERT_EQ(level.width, img.width);
        ASSERT_EQ(level.height, img.height);
        for (uint32_t y = 0; y < img.height; y++)
        {
            for (uint32_t x = 0; x < img.width; x++)
            {
                const uint8_t *want = img.at(x, y);
                const uint8_t *got = level.pixels.data() + (((static_cast<size_t>(y) * img.width) + x) * 4u);
                for (size_t c = 0; c < 4; c++)
                {
                    ASSERT_EQ(got[c], want[c]);
                }
            }
        }
    }

    std::vector<uint8_t> read_file(const std::filesystem::path &path)
    {
        std::ifstream f(path, std::ios::binary);
        return { std::istreambuf_iterator<char>(f), std::istreambuf_iterator<char>() };
    }

    class TempDir
    {
      public:
        explicit TempDir(const std::string &test)
            : m_path(std::filesystem::temp_directory_path() / ("rasterminal_png_" + test))
        {
            std::error_code ec;
            std::filesystem::remove_all(m_path, ec);
            std::filesystem::create_directories(m_path);
        }
        ~TempDir()
        {
            std::error_code ec;
            std::filesystem::remove_all(m_path, ec);
        }
        TempDir(const TempDir &) = delete;
        TempDir &operator=(const TempDir &) = delete;
        TempDir(TempDir &&) = delete;
        TempDir &operator=(TempDir &&) = delete;

        [[nodiscard]] const std::filesystem::path &path() const { return m_path; }

      private:
        std::filesystem::path m_path;
    };
} // namespace

TEST(png, rgb_round_trip)
{
    const TestImage img = pattern(false);
    const scene::Image decoded = decode(output::encode_png(img.view()));
    ASSERT_TRUE(decoded.source_channels == scene::SourceChannels::RGB);
    assert_pixels_match(img, decoded);
}

TEST(png, rgba_round_trip)
{
    const TestImage img = pattern(true);
    const scene::Image decoded = decode(output::encode_png(img.view()));
    ASSERT_TRUE(decoded.source_channels == scene::SourceChannels::RGBA);
    assert_pixels_match(img, decoded);
}

TEST(png, tight_rgba_rows_round_trip)
{
    // Rows without padding go to the writer as they are; the padded cases above are repacked.
    TestImage img(9, 4);
    img.alpha = true;
    img.set(8, 3, 1, 2, 3, 4);
    assert_pixels_match(img, decode(output::encode_png(img.view())));
}

TEST(png, empty_image_is_an_error)
{
    const TestImage img(0, 0);
    ASSERT_TRUE(output::encode_png(img.view()).empty());
    std::string error;
    ASSERT_FALSE(output::write_png(img.view(), "-", error));
    ASSERT_FALSE(error.empty());
}

// miniz offsets rows in int, so 32768x16384 RGBA, just past INT_MAX bytes of rows, is refused
// before any pixel is read; the null pixels would crash otherwise.
TEST(png, rows_past_int_max_are_an_error)
{
    render::Image image;
    image.width = 32768;
    image.height = 16384;
    image.stride = size_t{ image.width } * 4;
    image.has_alpha = true;
    ASSERT_TRUE(output::encode_png(image).empty());
    std::string error;
    ASSERT_FALSE(output::write_png(image, "-", error));
    ASSERT_TRUE(error.find("more than 2 GiB") != std::string::npos);
}

TEST(png, write_replaces_the_target)
{
    const TempDir dir("replace");
    const std::filesystem::path target = dir.path() / "out.png";
    {
        std::ofstream old(target, std::ios::binary);
        old << "an older, longer file that the PNG must replace entirely";
    }
    const TestImage img = pattern(true);
    std::string error;
    ASSERT_TRUE(output::write_png(img.view(), platform::path_utf8(target), error));
    ASSERT_TRUE(read_file(target) == output::encode_png(img.view()));
    // The temporary file was renamed, not left beside the target.
    size_t entries = 0;
    for (const auto &entry : std::filesystem::directory_iterator(dir.path()))
    {
        (void)entry;
        entries++;
    }
    ASSERT_EQ(entries, size_t{ 1 });
}

#if !defined(_WIN32)
TEST(png, write_through_a_symlink_replaces_the_file_it_names)
{
    const TempDir dir("symlink");
    std::filesystem::create_directory(dir.path() / "real");
    const std::filesystem::path real = dir.path() / "real" / "out.png";
    // A relative link counts from its own directory, and the chain ends at a file that does not exist yet.
    std::filesystem::create_symlink("out.png", dir.path() / "real" / "second.png");
    const std::filesystem::path link = dir.path() / "first.png";
    std::filesystem::create_symlink("real/second.png", link);
    const TestImage img = pattern(true);
    for (int run = 0; run < 2; run++)
    {
        std::string error;
        ASSERT_TRUE(output::write_png(img.view(), platform::path_utf8(link), error));
        ASSERT_TRUE(std::filesystem::is_symlink(link));
        ASSERT_TRUE(std::filesystem::is_symlink(dir.path() / "real" / "second.png"));
        ASSERT_FALSE(std::filesystem::is_symlink(real));
        ASSERT_TRUE(read_file(real) == output::encode_png(img.view()));
    }
}

TEST(png, write_through_a_symlink_cycle_is_an_error)
{
    const TempDir dir("cycle");
    std::filesystem::create_symlink("b.png", dir.path() / "a.png");
    std::filesystem::create_symlink("a.png", dir.path() / "b.png");
    std::string error;
    ASSERT_FALSE(output::write_png(pattern(false).view(), platform::path_utf8(dir.path() / "a.png"), error));
    ASSERT_FALSE(error.empty());
    ASSERT_TRUE(std::filesystem::is_symlink(dir.path() / "a.png"));
    ASSERT_TRUE(std::filesystem::is_symlink(dir.path() / "b.png"));
}

TEST(png, write_into_a_fifo_keeps_the_fifo)
{
    const TempDir dir("fifo");
    const std::filesystem::path fifo = dir.path() / "out.png";
    ASSERT_EQ(::mkfifo(fifo.c_str(), 0600), 0);
    // Open for both directions, so neither side waits for the other; the PNG fits in the pipe's buffer.
    const int fd = ::open(fifo.c_str(), O_RDWR | O_NONBLOCK | O_CLOEXEC);
    ASSERT_TRUE(fd >= 0);
    const TestImage img = pattern(true);
    std::string error;
    const bool written = output::write_png(img.view(), platform::path_utf8(fifo), error);
    std::vector<uint8_t> got(65536);
    const ssize_t count = ::read(fd, got.data(), got.size());
    ::close(fd);
    ASSERT_TRUE(written);
    ASSERT_TRUE(count > 0);
    got.resize(static_cast<size_t>(count));
    ASSERT_TRUE(got == output::encode_png(img.view()));
    ASSERT_TRUE(std::filesystem::is_fifo(fifo));
}
#endif

TEST(png, failed_write_leaves_no_partial_file)
{
    // A directory in the target's place makes the final rename fail after the bytes were written.
    const TempDir dir("failure");
    const std::filesystem::path target = dir.path() / "out.png";
    std::filesystem::create_directory(target);
    std::string error;
    ASSERT_FALSE(output::write_png(pattern(false).view(), platform::path_utf8(target), error));
    ASSERT_FALSE(error.empty());
    for (const auto &entry : std::filesystem::directory_iterator(dir.path()))
    {
        ASSERT_TRUE(entry.path() == target);
    }

    // A missing directory fails before anything is written.
    error.clear();
    ASSERT_FALSE(output::write_png(pattern(false).view(), platform::path_utf8(dir.path() / "no" / "x.png"), error));
    ASSERT_FALSE(error.empty());
    ASSERT_FALSE(std::filesystem::exists(dir.path() / "no"));
}

TEST(png, dash_writes_to_standard_output)
{
    const TempDir dir("stdout");
    const std::filesystem::path captured = dir.path() / "stdout.bin";
    const TestImage img = pattern(false);
    std::FILE *capture = std::fopen(platform::path_utf8(captured).c_str(), "wb");
    ASSERT_TRUE(capture != nullptr);
    std::fflush(stdout);
    const int saved = test_dup(TEST_STDOUT);
    ASSERT_TRUE(saved >= 0);
    test_dup2(test_fileno(capture), TEST_STDOUT);
    std::string error;
    const bool written = output::write_png(img.view(), "-", error);
    std::fflush(stdout);
    test_dup2(saved, TEST_STDOUT);
    test_close(saved);
    std::fclose(capture);
    ASSERT_TRUE(written);
    ASSERT_TRUE(read_file(captured) == output::encode_png(img.view()));
}

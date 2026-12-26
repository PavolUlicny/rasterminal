#include "src/output/png/png.h"

#include "src/platform/file.h"
#include "src/platform/path.h"
#include "src/platform/shared_memory.h"
#include "src/render/image.h"

#include "miniz.h"

#include <climits>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <exception>
#include <filesystem>
#include <fstream>
#include <ios>
#include <memory>
#include <string>
#include <system_error>
#include <vector>

namespace output
{
    namespace
    {
        // miniz's writer sizes its buffer and offsets each row in int, so the rows with their
        // filter bytes must fit in INT_MAX bytes.
        bool fits_miniz(const render::Image &image)
        {
            const uint64_t row = (uint64_t{ image.width } * (image.has_alpha ? 4U : 3U)) + 1;
            return row * image.height <= INT_MAX;
        }
    } // namespace

    std::vector<uint8_t> encode_png(const render::Image &image)
    {
        if (image.width == 0 || image.height == 0 || !fits_miniz(image))
        {
            return {};
        }
        const size_t channels = image.has_alpha ? 4u : 3u;
        const size_t row_bytes = static_cast<size_t>(image.width) * channels;
        // miniz's writer reads tightly packed rows, so anything else is repacked first.
        const uint8_t *rows = image.pixels;
        std::vector<uint8_t> packed;
        if (!image.has_alpha || image.stride != row_bytes)
        {
            packed.resize(row_bytes * image.height);
            for (uint32_t y = 0; y < image.height; y++)
            {
                const uint8_t *src = image.row(y);
                uint8_t *dst = packed.data() + (static_cast<size_t>(y) * row_bytes);
                if (image.has_alpha)
                {
                    std::memcpy(dst, src, row_bytes);
                    continue;
                }
                for (uint32_t x = 0; x < image.width; x++)
                {
                    dst[0] = src[0];
                    dst[1] = src[1];
                    dst[2] = src[2];
                    dst += 3;
                    src += 4;
                }
            }
            rows = packed.data();
        }
        size_t size = 0;
        const std::unique_ptr<void, decltype(&mz_free)> png(
            tdefl_write_image_to_png_file_in_memory_ex(
                rows, static_cast<int>(image.width), static_cast<int>(image.height), static_cast<int>(channels), &size,
                static_cast<mz_uint>(MZ_DEFAULT_LEVEL), MZ_FALSE
            ),
            &mz_free
        );
        if (!png)
        {
            return {};
        }
        std::vector<uint8_t> out(size);
        std::memcpy(out.data(), png.get(), size);
        return out;
    }

    namespace
    {
        // As many as Linux follows; a longer chain is a cycle.
        constexpr int MAX_SYMLINKS = 40;

        bool write_file(const std::vector<uint8_t> &bytes, const std::filesystem::path &path, std::string &error)
        {
            std::ofstream file(path, std::ios::binary | std::ios::trunc);
            if (!file)
            {
                error = "cannot create " + platform::path_utf8(path);
                return false;
            }
            // NOLINTNEXTLINE(cppcoreguidelines-pro-type-reinterpret-cast): byte view for ostream::write
            file.write(reinterpret_cast<const char *>(bytes.data()), static_cast<std::streamsize>(bytes.size()));
            file.close();
            if (file.fail())
            {
                error = "cannot write " + platform::path_utf8(path);
                return false;
            }
            return true;
        }
    } // namespace

    bool write_png(const render::Image &image, const std::string &path, std::string &error)
    {
        try
        {
            const std::vector<uint8_t> png = encode_png(image);
            if (png.empty())
            {
                if (image.width == 0 || image.height == 0)
                {
                    error = "cannot write an empty image";
                }
                else if (!fits_miniz(image))
                {
                    error = "cannot encode a PNG of " + std::to_string(image.width) + "x" +
                            std::to_string(image.height) + ": its rows take more than 2 GiB";
                }
                else
                {
                    error = "cannot encode the PNG: out of memory";
                }
                return false;
            }
            if (path == "-")
            {
                // set_binary_mode cannot fail off Windows, which cppcheck's scan of every
                // configuration reads as a constant condition.
                // cppcheck-suppress knownConditionTrueFalse
                if (!platform::set_binary_mode(stdout) ||
                    std::fwrite(png.data(), 1, png.size(), stdout) != png.size() || std::fflush(stdout) != 0)
                {
                    error = "cannot write the PNG to standard output";
                    return false;
                }
                return true;
            }

            std::filesystem::path target = platform::utf8_path(path);
            std::error_code ignored;
            const std::filesystem::file_status status = std::filesystem::status(target, ignored);
            if (std::filesystem::exists(status) && !std::filesystem::is_regular_file(status) &&
                !std::filesystem::is_directory(status))
            {
                // A FIFO or a device, which the rename below would replace.
                return write_file(png, target, error);
            }
            // The rename would replace a symlink instead of the file it names.
            for (int links = 0; links < MAX_SYMLINKS && std::filesystem::is_symlink(target, ignored); ++links)
            {
                const std::filesystem::path next = std::filesystem::read_symlink(target, ignored);
                target = target.parent_path() / next; // an absolute `next` stands alone
            }
            if (std::filesystem::is_symlink(target, ignored))
            {
                error = "cannot write " + path + ": too many symbolic links";
                return false;
            }
            std::filesystem::path temp = target;
            temp += "." + std::to_string(platform::process_id()) + ".tmp";
            if (!write_file(png, temp, error))
            {
                std::filesystem::remove(temp, ignored);
                return false;
            }
            std::error_code ec;
            std::filesystem::rename(temp, target, ec);
            if (ec)
            {
                std::filesystem::remove(temp, ignored);
                error = "cannot write " + path + ": " + ec.message();
                return false;
            }
            return true;
        }
        catch (const std::exception &e)
        {
            error = std::string("cannot write ") + path + ": " + e.what();
            return false;
        }
    }
} // namespace output

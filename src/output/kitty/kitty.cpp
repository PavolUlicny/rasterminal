#include "src/output/kitty/kitty.h"

#include "src/output/escape.h"
#include "src/output/kitty/base64.h"
#include "src/simd/levels.h"
#include "src/terminal/kitty_query.h"

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <span>
#include <string>
#include <string_view>

namespace
{
    using output::detail::append_uint;

    // 3072 input bytes encode to kitty's 4096-character chunk limit without padding.
    constexpr size_t BYTES_PER_CHUNK = 3072;

    // Suppress frame replies and keep full-height placements from advancing the cursor.
    void append_transmit_keys(
        std::string &out, const char *medium_and_format, int id, int width, int height, int cols, int rows
    )
    {
        out += "q=2,i=";
        append_uint(out, static_cast<unsigned int>(id));
        out += ",p=";
        append_uint(out, kitty::PLACEMENT_ID);
        out += ",a=T,";
        out += medium_and_format;
        out += ",s=";
        append_uint(out, static_cast<unsigned int>(width));
        out += ",v=";
        append_uint(out, static_cast<unsigned int>(height));
        out += ",c=";
        append_uint(out, static_cast<unsigned int>(cols));
        out += ",r=";
        append_uint(out, static_cast<unsigned int>(rows));
        out += ",C=1";
    }

    void append_base64_str(std::string &out, const char *s)
    {
        // NOLINTNEXTLINE(cppcoreguidelines-pro-type-reinterpret-cast): char to byte view of the same array
        kitty::append_base64(out, reinterpret_cast<const unsigned char *>(s), std::strlen(s));
    }

} // namespace

namespace kitty
{

    void append_transmit_png(
        std::string &out, std::span<const uint8_t> file, int id, int width, int height, int cols, int rows
    )
    {
        static const Base64Encoder encode = simd::at(simd::level(), dispatched_base64);
        const size_t chunks = std::max<size_t>(1, (file.size() + BYTES_PER_CHUNK - 1) / BYTES_PER_CHUNK);
        out.reserve(out.size() + base64_length(file.size()) + (chunks * 32) + 128);
        // Kitty forbids interleaving graphics commands within a chunk run.
        for (size_t c = 0; c < chunks; c++)
        {
            const size_t off = c * BYTES_PER_CHUNK;
            const size_t take = std::min(BYTES_PER_CHUNK, file.size() - off);
            const bool last = c + 1 == chunks;
            out += "\033_G";
            if (c == 0)
            {
                append_transmit_keys(out, "t=d,f=100", id, width, height, cols, rows);
                if (chunks > 1)
                {
                    out += ",m=1";
                }
            }
            else
            {
                out += last ? "q=2,m=0" : "q=2,m=1";
            }
            out += ';';
            std::array<char, base64_length(BYTES_PER_CHUNK)> text;
            encode(file.data() + off, take, text.data());
            out.append(text.data(), base64_length(take));
            out += "\033\\";
        }
    }

    void append_transmit_shm(std::string &out, const char *shm_name, int width, int height, int cols, int rows)
    {
        out += "\033_G";
        append_transmit_keys(out, "t=s,f=32", IMAGE_ID, width, height, cols, rows);
        out += ';';
        append_base64_str(out, shm_name);
        out += "\033\\";
    }

    size_t cut_transmit(std::string &bytes, size_t from)
    {
        constexpr std::string_view END = "\033\\";
        constexpr std::string_view MORE = "m=1;";
        constexpr std::string_view NEXT = "\033\\\033_Gq=2,m=1;";
        // A cut that saves less is not worth its keys.
        constexpr size_t WORTH = 256;

        const size_t end = bytes.find(END, from);
        const size_t text = end == std::string::npos ? std::string::npos : bytes.rfind(';', end);
        if (text == std::string::npos || text + 1 < MORE.size() ||
            std::string_view(bytes).substr(text + 1 - MORE.size(), MORE.size()) != MORE)
        {
            return bytes.size();
        }
        // The base64 text of every chunk but the last has a multiple of four characters.
        const size_t first = text + 1;
        const size_t cut = from > first ? first + ((from - first + 3) / 4 * 4) : end;
        if (cut + WORTH >= end)
        {
            return end + END.size();
        }
        bytes.insert(cut, NEXT);
        return cut + END.size();
    }

    void append_delete(std::string &out, int id)
    {
        out += "\033_Gq=2,a=d,d=I,i=";
        append_uint(out, static_cast<unsigned int>(id));
        out += "\033\\";
    }

} // namespace kitty

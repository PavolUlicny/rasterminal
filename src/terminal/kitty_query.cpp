#include "src/terminal/kitty_query.h"

#include <cstddef>
#include <cstring>
#include <string>

namespace
{
    constexpr char B64_ALPHABET[] = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
} // namespace

namespace kitty
{
    void append_base64(std::string &out, const unsigned char *data, size_t n)
    {
        // Resize once and write the exact output length. This measured 3x faster than append().
        const size_t base = out.size();
        out.resize(base + (((n + 2) / 3) * 4));
        char *o = out.data() + base;
        size_t i = 0;
        for (; i + 3 <= n; i += 3)
        {
            const unsigned int v = (static_cast<unsigned int>(data[i]) << 16u) |
                                   (static_cast<unsigned int>(data[i + 1]) << 8u) |
                                   static_cast<unsigned int>(data[i + 2]);
            o[0] = B64_ALPHABET[(v >> 18u) & 63u];
            o[1] = B64_ALPHABET[(v >> 12u) & 63u];
            o[2] = B64_ALPHABET[(v >> 6u) & 63u];
            o[3] = B64_ALPHABET[v & 63u];
            o += 4;
        }
        const size_t rem = n - i;
        if (rem == 1)
        {
            const unsigned int v = static_cast<unsigned int>(data[i]) << 16u;
            o[0] = B64_ALPHABET[(v >> 18u) & 63u];
            o[1] = B64_ALPHABET[(v >> 12u) & 63u];
            o[2] = '=';
            o[3] = '=';
        }
        else if (rem == 2)
        {
            const unsigned int v =
                (static_cast<unsigned int>(data[i]) << 16u) | (static_cast<unsigned int>(data[i + 1]) << 8u);
            o[0] = B64_ALPHABET[(v >> 18u) & 63u];
            o[1] = B64_ALPHABET[(v >> 12u) & 63u];
            o[2] = B64_ALPHABET[(v >> 6u) & 63u];
            o[3] = '=';
        }
    }

    void append_query_shm(std::string &out, const char *shm_name)
    {
        out += "\033_Gi=";
        out += std::to_string(SHM_QUERY_ID);
        out += ",s=1,v=1,a=q,t=s,f=24;";
        // NOLINTNEXTLINE(cppcoreguidelines-pro-type-reinterpret-cast): char to byte view of the same array
        append_base64(out, reinterpret_cast<const unsigned char *>(shm_name), std::strlen(shm_name));
        out += "\033\\";
    }
} // namespace kitty

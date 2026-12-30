#pragma once

#include "miniz.h"

#include <cstddef>
#include <cstdint>
#include <cstring>
#include <string>
#include <vector>

// An 8-bit RGB or RGBA PNG whose rows have no filter, read as strictly as a terminal may: every
// length, checksum and the chunk order count, which the decoder of src/import does not check.
struct PngFile
{
    bool valid = false;
    uint32_t width = 0;
    uint32_t height = 0;
    size_t channels = 0;
    int data_chunks = 0; // IDAT
    std::vector<unsigned char> pixels;
};

inline uint32_t png_u32(const unsigned char *p)
{
    return (uint32_t{ p[0] } << 24u) | (uint32_t{ p[1] } << 16u) | (uint32_t{ p[2] } << 8u) | p[3];
}

inline uint32_t png_crc(const unsigned char *data, size_t size)
{
    uint32_t crc = 0xFFFFFFFFu;
    for (size_t i = 0; i < size; i++)
    {
        crc ^= data[i];
        for (int bit = 0; bit < 8; bit++)
        {
            crc = (crc >> 1u) ^ ((crc & 1u) != 0 ? 0xEDB88320u : 0u);
        }
    }
    return ~crc;
}

inline PngFile read_png(const std::vector<unsigned char> &file)
{
    PngFile png;
    constexpr unsigned char SIGNATURE[] = { 0x89, 'P', 'N', 'G', '\r', '\n', 0x1A, '\n' };
    if (file.size() < sizeof SIGNATURE || std::memcmp(file.data(), SIGNATURE, sizeof SIGNATURE) != 0)
    {
        return png;
    }
    std::vector<unsigned char> stream;
    std::string last;
    size_t at = sizeof SIGNATURE;
    while (at < file.size())
    {
        if (last == "IEND" || file.size() - at < 12)
        {
            return png;
        }
        const size_t length = png_u32(file.data() + at);
        if (length > file.size() - at - 12)
        {
            return png;
        }
        const unsigned char *type = file.data() + at + 4;
        const unsigned char *body = type + 4;
        if (png_crc(type, length + 4) != png_u32(body + length))
        {
            return png;
        }
        const std::string name(type, body);
        if (last.empty() != (name == "IHDR"))
        {
            return png;
        }
        if (name == "IHDR")
        {
            if (length != 13 || body[8] != 8 || (body[9] != 2 && body[9] != 6) || body[10] != 0 || body[11] != 0 ||
                body[12] != 0)
            {
                return png;
            }
            png.width = png_u32(body);
            png.height = png_u32(body + 4);
            png.channels = body[9] == 2 ? 3 : 4;
        }
        else if (name == "IDAT")
        {
            if (png.data_chunks > 0 && last != "IDAT")
            {
                return png;
            }
            png.data_chunks++;
            stream.insert(stream.end(), body, body + length);
        }
        last = name;
        at += length + 12;
    }
    const size_t row = (png.width * png.channels) + 1;
    std::vector<unsigned char> rows(row * png.height);
    const auto want = static_cast<unsigned int>(rows.size());
    mz_ulong got = want;
    if (last != "IEND" || rows.empty() ||
        mz_uncompress(rows.data(), &got, stream.data(), static_cast<unsigned int>(stream.size())) != MZ_OK ||
        got != want)
    {
        return png;
    }
    for (size_t y = 0; y < png.height; y++)
    {
        const auto from = rows.begin() + static_cast<std::ptrdiff_t>(y * row);
        if (*from != 0)
        {
            return png;
        }
        png.pixels.insert(png.pixels.end(), from + 1, from + static_cast<std::ptrdiff_t>(row));
    }
    png.valid = true;
    return png;
}

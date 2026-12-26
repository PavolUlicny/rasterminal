#pragma once

// Kitty protocol builders. They append to caller-owned buffers and perform no I/O.

#include <cstddef>
#include <cstdint>
#include <string>

namespace kitty
{
    // Reusing one image ID with a=T replaces frames atomically. Per-frame deletes strobe.
    constexpr int IMAGE_ID = 1;

    inline constexpr char FINISH_TRANSMISSION[] = "\033_Gq=2,m=0;\033\\";
    inline constexpr char DELETE_IMAGE[] = "\033_Gq=2,a=d,d=I,i=1\033\\";
    // FINISH_TRANSMISSION, then DELETE_IMAGE.
    inline constexpr char CUT_AND_DELETE_IMAGE[] = "\033_Gq=2,m=0;\033\\\033_Gq=2,a=d,d=I,i=1\033\\";
    static_assert(IMAGE_ID == 1, "DELETE_IMAGE must name IMAGE_ID");

    // A fixed placement ID prevents Ghostty from accumulating anonymous placements each frame.
    constexpr int PLACEMENT_ID = 1;

    // The payload's pixel layout: f=24 or f=32 (straight alpha).
    enum class PixelFormat : uint8_t
    {
        Rgb,
        Rgba,
    };

    // Append a chunked direct transmit. `deflated` selects RFC 1950 zlib payloads.
    // Pixel dimensions describe the source; rows and columns describe its placement.
    void append_transmit_direct(
        std::string &out,
        const unsigned char *data,
        size_t data_len,
        PixelFormat format,
        int width,
        int height,
        int cols,
        int rows,
        bool deflated
    );

    // Append a shared-memory transmit containing only the encoded object name.
    void append_transmit_shm(
        std::string &out, const char *shm_name, PixelFormat format, int width, int height, int cols, int rows
    );

    // Free the terminal-side image.
    void append_delete(std::string &out);
} // namespace kitty

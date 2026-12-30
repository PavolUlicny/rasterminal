#pragma once

// Kitty protocol builders. They append to caller-owned buffers and perform no I/O.

#include <cstddef>
#include <cstdint>
#include <span>
#include <string>

namespace kitty
{
    // Reusing one image ID with a=T replaces frames atomically. Per-frame deletes strobe.
    constexpr int IMAGE_ID = 1;
    // Resting pictures take turns, so that the one on screen stays until the next has arrived. Above
    // IMAGE_ID, since a lower id is drawn below.
    constexpr int RESTING_IDS[] = { 2, 3 };

    inline constexpr char FINISH_TRANSMISSION[] = "\033_Gq=2,m=0;\033\\";
    // FINISH_TRANSMISSION, then the deletion of every image above.
    inline constexpr char CUT_AND_DELETE_IMAGES[] = "\033_Gq=2,m=0;\033\\\033_Gq=2,a=d,d=I,i=1\033\\"
                                                    "\033_Gq=2,a=d,d=I,i=2\033\\\033_Gq=2,a=d,d=I,i=3\033\\";
    static_assert(IMAGE_ID == 1 && RESTING_IDS[0] == 2 && RESTING_IDS[1] == 3);

    // A fixed placement ID prevents Ghostty from accumulating anonymous placements each frame.
    constexpr int PLACEMENT_ID = 1;

    // Append a chunked direct transmit of a PNG file. Zlib-compressed pixels (o=z) crash Ghostty
    // 1.3.1. Pixel dimensions describe the source; rows and columns describe its placement.
    void append_transmit_png(
        std::string &out, std::span<const uint8_t> file, int id, int width, int height, int cols, int rows
    );
    // The first place at or after `from` between two chunks of such a transmit, which takes a chunk
    // apart when that is much sooner. The end of `bytes` once nothing but the last chunk is left.
    [[nodiscard]] size_t cut_transmit(std::string &bytes, size_t from);

    // Append a shared-memory transmit of RGBA pixels (straight alpha), holding only the encoded
    // object name.
    void append_transmit_shm(std::string &out, const char *shm_name, int width, int height, int cols, int rows);

    // Free the terminal-side image.
    void append_delete(std::string &out, int id);
} // namespace kitty

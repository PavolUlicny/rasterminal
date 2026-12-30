#pragma once

// The kitty graphics questions the session asks at startup. The image encoder lives in
// src/output/kitty; the reply parser (replies.cpp) matches these ids.

#include <cstddef>
#include <string>

namespace kitty
{
    // Echoed query ids tell the answers apart, and from unrelated APCs.
    constexpr int SHM_QUERY_ID = 32;
    constexpr int PNG_QUERY_ID = 33;
    constexpr int BROKEN_PNG_QUERY_ID = 34;

    // A white 1x1 PNG, and a PNG signature with text behind it. Contour 0.8 accepts both and draws
    // the file's bytes as pixels.
    inline constexpr char PNG_QUERIES[] =
        "\033_Gi=33,a=q,t=d,f=100;iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAIAAACQd1PeAAAADElEQVR42mP4//8/AAX+Av4zEpUUAAAAAElF"
        "TkSuQmCC\033\\"
        "\033_Gi=34,a=q,t=d,f=100;iVBORw0KGgpub3RoaW5n\033\\";
    static_assert(PNG_QUERY_ID == 33 && BROKEN_PNG_QUERY_ID == 34, "PNG_QUERIES must name the ids");

    // Standard base64 (padded) of data appended to out.
    void append_base64(std::string &out, const unsigned char *data, size_t n);

    // Probe a real shared-memory object before frame replies are suppressed with q=2.
    void append_query_shm(std::string &out, const char *shm_name);
} // namespace kitty

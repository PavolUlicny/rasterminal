#pragma once

// The kitty graphics capability query the session sends at startup. The image encoder lives in
// src/output/kitty; the reply parser (graphics.cpp) matches these IDs.

#include <cstddef>
#include <string>

namespace kitty
{
    // Echoed query IDs distinguish our capability replies from unrelated APCs.
    constexpr int QUERY_ID = 31;
    constexpr int SHM_QUERY_ID = 32;

    // A 1x1 query transmit. Unsupported terminals stay silent; the batch's DSR bounds the wait.
    inline constexpr char QUERY[] = "\033_Gi=31,s=1,v=1,a=q,t=d,f=24;AAAA\033\\";

    // Standard base64 (padded) of data appended to out.
    void append_base64(std::string &out, const unsigned char *data, size_t n);

    // Probe a real shared-memory object before frame replies are suppressed with q=2.
    void append_query_shm(std::string &out, const char *shm_name);
} // namespace kitty

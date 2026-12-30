#pragma once

// Pure parsing of the startup query's replies. src/terminal/query.h asks and reads.

#include <string>

namespace terminal
{
    // Zero sizes and counts mean unreported.
    struct QueryReplies
    {
        // The terminal read the probe's shared-memory object.
        bool kitty_shared_memory = false;
        // The answers to a 1x1 PNG and to a broken one: only a terminal that decodes PNG accepts the
        // first and refuses the second.
        bool kitty_png = false;
        bool kitty_refused_broken_png = false;
        bool sixel = false;
        int cell_w = 0;
        int cell_h = 0;
        // XTSMGRAPHICS size limit. xterm discards oversized images instead of clipping them.
        int sixel_max_w = 0;
        int sixel_max_h = 0;
        int sixel_registers = 0;
        bool synchronized_output = false;
        bool pixel_mouse = false;
        bool kitty_keyboard = false; // the flags reply arrived before DA1
        std::string version;         // the XTVERSION text
        int device_type = 0;         // the first two parameters of DA2
        int device_version = 0;
        // The two end markers, see query.cpp.
        bool status = false;
        bool attributes = false;  // DA1
        bool plain_vt220 = false; // DA1 lists no extension, as mosh's
        bool color = false;       // the answer to QUERY_COLOR

        [[nodiscard]] bool complete() const noexcept { return status && attributes; }
    };

    // Adds what `buf` holds to `out` and returns how many bytes it took: everything up to the
    // second end marker, or up to a sequence that has not arrived whole, which the caller passes
    // again with more behind it. Unknown sequences and typed keys are skipped.
    [[nodiscard]] int parse_replies(const char *buf, int len, QueryReplies &out);
} // namespace terminal

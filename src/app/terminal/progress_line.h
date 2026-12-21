#pragma once

#include "src/platform/progress.h"

#include <chrono>
#include <cstddef>
#include <cstdio>
#include <mutex>
#include <string>
#include <string_view>

namespace app
{
    // The startup progress on one stderr line, rewritten in place. Disabled when the stream
    // is not a terminal, so redirected output stays clean. Plain carriage returns and spaces
    // move and blank the line, which every console handles without escape sequences. Every
    // member may run on any thread.
    class ProgressLine
    {
      public:
        using Clock = std::chrono::steady_clock;

        ProgressLine(std::FILE *out, bool terminal) noexcept : m_out(out), m_enabled(terminal) {}
        ~ProgressLine() { clear(); }

        ProgressLine(const ProgressLine &) = delete;
        ProgressLine &operator=(const ProgressLine &) = delete;
        ProgressLine(ProgressLine &&) = delete;
        ProgressLine &operator=(ProgressLine &&) = delete;

        // Redraws "<stage> <done> of <total>" (no count when the stage has no size) unless the
        // last draw was under a tenth of a second before `now`.
        void update(const platform::Progress::Snapshot &snapshot, Clock::time_point now);

        // Blanks the line, so the next text starts at its first column. Call before printing
        // anything else to the stream, except through `print`.
        void clear();

        // Writes `text` and a newline where the line was; the next update draws the line again
        // below it.
        void print(std::string_view text);

      private:
        // What blanks the line, if it is drawn; the line counts as blank after the call.
        std::string take_line();

        std::mutex m_mutex;
        std::FILE *m_out;
        bool m_enabled;
        bool m_drawn = false;
        Clock::time_point m_last;
        size_t m_width = 0; // characters on the line now
    };
} // namespace app

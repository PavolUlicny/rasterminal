#pragma once

#include "src/viewer/hud_content.h"

#include <cstddef>
#include <cstdio>
#include <mutex>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

namespace app
{
    class ProgressLine;

    // The GPU backend's validation and driver messages, which arrive on any thread. Each prints
    // on the stream as it comes, above the progress line when one is attached, except while held.
    class GpuMessages
    {
      public:
        // Held messages past this many are counted but not kept.
        static constexpr size_t MAX_HELD = 64;

        // `terminal`: whether `err` is a terminal, the only stream holding keeps messages from.
        GpuMessages(std::FILE *err, bool terminal) noexcept : m_err(err), m_terminal(terminal) {}

        void add(std::string_view text);

        // Until detach_line, messages print through `line`, which must outlive that.
        void attach_line(ProgressLine &line);
        void detach_line();

        // While the viewer has the terminal, messages wait for release, which prints them and
        // stops holding. A process that ends without unwinding loses them, so a redirected
        // stream, which they cannot spoil, gets them at once.
        void hold();
        void release();

        // The messages added since the last take, held or not.
        struct News
        {
            size_t count = 0;
            std::string first;
        };
        [[nodiscard]] News take_news();
        [[nodiscard]] bool pending() const;

      private:
        void print(std::string_view text);

        mutable std::mutex m_mutex;
        std::FILE *m_err;
        bool m_terminal;
        ProgressLine *m_line = nullptr;
        bool m_holding = false;
        std::vector<std::string> m_held;
        size_t m_dropped = 0;
        News m_news;
    };

    // The process's messages, on stderr.
    [[nodiscard]] GpuMessages &gpu_messages();

    // The bar's warning for `news`: how many messages came, and the first.
    [[nodiscard]] std::optional<viewer::HudMessage> news_message(const GpuMessages::News &news);

    class AttachedLine
    {
      public:
        AttachedLine(GpuMessages &messages, ProgressLine &line) : m_messages(messages) { messages.attach_line(line); }
        ~AttachedLine() { m_messages.detach_line(); }
        AttachedLine(const AttachedLine &) = delete;
        AttachedLine &operator=(const AttachedLine &) = delete;
        AttachedLine(AttachedLine &&) = delete;
        AttachedLine &operator=(AttachedLine &&) = delete;

      private:
        GpuMessages &m_messages;
    };

    // Releases on destruction, so every way out of the viewer prints what it held.
    class HeldMessages
    {
      public:
        explicit HeldMessages(GpuMessages &messages) noexcept : m_messages(messages) {}
        ~HeldMessages() { m_messages.release(); }
        HeldMessages(const HeldMessages &) = delete;
        HeldMessages &operator=(const HeldMessages &) = delete;
        HeldMessages(HeldMessages &&) = delete;
        HeldMessages &operator=(HeldMessages &&) = delete;

        void hold() { m_messages.hold(); }
        void release() { m_messages.release(); }

      private:
        GpuMessages &m_messages;
    };
} // namespace app

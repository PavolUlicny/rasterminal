#pragma once

#include <cstddef>
#include <string>
#include <utility>
#include <vector>

namespace importer
{
    // Problems that did not stop a load: an undecodable texture, a feature the scene cannot
    // carry, a file found only through a path fallback. Not thread-safe. A parallel stage
    // collects into one Diagnostics per item and appends them in item order, so the report does
    // not depend on the thread count.
    class Diagnostics
    {
      public:
        // Messages past this many are counted but not kept, so a file with a million bad faces
        // still prints a readable report.
        static constexpr size_t MAX_MESSAGES = 64;

        void note(std::string message)
        {
            if (messages_.size() < MAX_MESSAGES)
            {
                messages_.push_back(std::move(message));
            }
            else
            {
                dropped_++;
            }
        }

        void append(const Diagnostics &other)
        {
            for (const std::string &message : other.messages_)
            {
                note(message);
            }
            dropped_ += other.dropped_;
        }

        [[nodiscard]] const std::vector<std::string> &messages() const noexcept { return messages_; }
        [[nodiscard]] size_t dropped() const noexcept { return dropped_; }
        [[nodiscard]] bool empty() const noexcept { return messages_.empty() && dropped_ == 0; }

      private:
        std::vector<std::string> messages_;
        size_t dropped_ = 0;
    };
} // namespace importer

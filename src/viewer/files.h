#pragma once

// The file list (PLAN 7.1): the paths given, each directory expanded to the files in it that a
// loader claims by extension. Watching a file for changes on disk.

#include "src/platform/expected.h"

#include <chrono>
#include <filesystem>
#include <optional>
#include <span>
#include <string>
#include <vector>

namespace viewer
{
    // Whether a loader claims `name` by its extension, ignoring ASCII case: a native format's or
    // one Assimp registers.
    [[nodiscard]] bool supported_file(const std::string &name);

    // Each path in order; a directory becomes its regular files that supported_file accepts,
    // sorted by name and not recursing. Other paths stay as given, so a missing or unsupported
    // file fails when it loads. Fails on a directory that cannot be read or holds no such file.
    [[nodiscard]] platform::Expected<std::vector<std::string>, std::string>
    expand_files(std::span<const std::string> paths);

    // Polls a file's modification time about once a second. A file that cannot be read keeps the
    // last time it had, so a file that is replaced or deleted and written again counts as changed
    // once it is back.
    class FileWatch
    {
      public:
        using Clock = std::chrono::steady_clock;
        static constexpr std::chrono::seconds INTERVAL{ 1 };

        FileWatch() = default;
        // Starts watching `path` from its time now.
        FileWatch(const std::string &path, Clock::time_point now);

        // True when a poll is due and the time differs from the one last seen.
        [[nodiscard]] bool changed(Clock::time_point now);
        // When the next poll is due; nothing when no file is watched.
        [[nodiscard]] std::optional<Clock::time_point> next_poll() const;

      private:
        std::filesystem::path m_path;
        std::optional<std::filesystem::file_time_type> m_time;
        std::optional<Clock::time_point> m_next;
    };
} // namespace viewer

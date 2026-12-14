#include "src/viewer/files.h"

#include "src/import/registry.h"
#include "src/platform/expected.h"
#include "src/platform/path.h"

#include <algorithm>
#include <cctype>
#include <chrono>
#include <filesystem>
#include <iterator>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <system_error>
#include <utility>
#include <vector>

namespace viewer
{
    bool supported_file(const std::string &name)
    {
        std::string_view matched;
        if (importer::find_handler(importer::builtin_handlers(), name, &matched) != nullptr && !matched.empty())
        {
            return true;
        }
        std::string lower = name;
        std::ranges::transform(
            lower, lower.begin(), [](char c) { return static_cast<char>(std::tolower(static_cast<unsigned char>(c))); }
        );
        // Assimp asks its importers for their extensions, which takes a while, so once.
        static const std::vector<std::string> assimp = importer::assimp_extensions();
        return std::ranges::any_of(assimp, [&lower](const std::string &ext) { return lower.ends_with(ext); });
    }

    platform::Expected<std::vector<std::string>, std::string> expand_files(std::span<const std::string> paths)
    {
        std::vector<std::string> out;
        for (const std::string &path : paths)
        {
            const std::filesystem::path directory = platform::utf8_path(path);
            std::error_code error;
            if (!std::filesystem::is_directory(directory, error))
            {
                out.push_back(path);
                continue;
            }
            std::vector<std::pair<std::string, std::string>> found; // name, path
            std::filesystem::directory_iterator it(directory, error);
            for (; !error && it != std::filesystem::directory_iterator(); it.increment(error))
            {
                std::error_code kind;
                if (!it->is_regular_file(kind))
                {
                    continue;
                }
                std::string name = platform::path_utf8(it->path().filename());
                if (supported_file(name))
                {
                    found.emplace_back(std::move(name), platform::path_utf8(it->path()));
                }
            }
            if (error)
            {
                return platform::Unexpected{ path + ": " + error.message() };
            }
            if (found.empty())
            {
                return platform::Unexpected{ path + ": no file in this directory has a supported format" };
            }
            std::ranges::sort(found);
            std::ranges::transform(found, std::back_inserter(out), [](auto &entry) { return std::move(entry.second); });
        }
        return out;
    }

    namespace
    {
        std::optional<std::filesystem::file_time_type> modified(const std::filesystem::path &path)
        {
            std::error_code error;
            const std::filesystem::file_time_type time = std::filesystem::last_write_time(path, error);
            return error ? std::nullopt : std::optional(time);
        }
    } // namespace

    FileWatch::FileWatch(const std::string &path, Clock::time_point now)
        : m_path(platform::utf8_path(path)), m_time(modified(m_path)), m_next(now + INTERVAL)
    {
    }

    bool FileWatch::changed(Clock::time_point now)
    {
        if (!m_next || now < *m_next)
        {
            return false;
        }
        m_next = now + INTERVAL;
        const std::optional<std::filesystem::file_time_type> time = modified(m_path);
        if (!time || time == m_time)
        {
            return false;
        }
        m_time = time;
        return true;
    }

    std::optional<FileWatch::Clock::time_point> FileWatch::next_poll() const
    {
        return m_next;
    }
} // namespace viewer

#include "src/import/resources.h"

#include "src/import/diagnostics.h"
#include "src/platform/file.h"
#include "src/platform/path.h"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <filesystem>
#include <map>
#include <memory>
#include <new>
#include <string>
#include <string_view>
#include <system_error>
#include <utility>
#include <vector>

namespace importer
{
    namespace
    {
        // The 6-bit value of a base64 character, or -1 for any other byte.
        constexpr int base64_value(char c) noexcept
        {
            if (c >= 'A' && c <= 'Z')
            {
                return c - 'A';
            }
            if (c >= 'a' && c <= 'z')
            {
                return c - 'a' + 26;
            }
            if (c >= '0' && c <= '9')
            {
                return c - '0' + 52;
            }
            if (c == '+')
            {
                return 62;
            }
            return c == '/' ? 63 : -1;
        }

        constexpr char ascii_lower(char c) noexcept
        {
            return c >= 'A' && c <= 'Z' ? static_cast<char>(c - 'A' + 'a') : c;
        }

        bool equals_ignore_case(std::string_view a, std::string_view b) noexcept
        {
            if (a.size() != b.size())
            {
                return false;
            }
            for (size_t i = 0; i < a.size(); ++i)
            {
                if (ascii_lower(a[i]) != ascii_lower(b[i]))
                {
                    return false;
                }
            }
            return true;
        }

        // Returns 0xFF for a character that is not a hex digit.
        constexpr unsigned hex_digit(char c) noexcept
        {
            if (c >= '0' && c <= '9')
            {
                return static_cast<unsigned>(c - '0');
            }
            if (c >= 'a' && c <= 'f')
            {
                return static_cast<unsigned>(c - 'a' + 10);
            }
            if (c >= 'A' && c <= 'F')
            {
                return static_cast<unsigned>(c - 'A' + 10);
            }
            return 0xFF;
        }

        bool decode_base64(std::string_view payload, std::vector<uint8_t> &bytes)
        {
            size_t length = payload.size();
            size_t padding = 0;
            while (length > 0 && payload[length - 1] == '=')
            {
                if (++padding > 2)
                {
                    return false;
                }
                --length;
            }
            if (length % 4 == 1)
            {
                return false;
            }
            if (padding > 0 && (length + padding) % 4 != 0)
            {
                return false;
            }

            // The output size comes from the character count so ILP32 cannot overflow.
            size_t output_size = (length / 4) * 3;
            if (length % 4 == 2)
            {
                output_size += 1;
            }
            else if (length % 4 == 3)
            {
                output_size += 2;
            }
            bytes.resize(output_size);

            uint32_t accumulator = 0;
            unsigned bits = 0;
            size_t out_index = 0;
            for (size_t i = 0; i < length; ++i)
            {
                const int value = base64_value(payload[i]);
                if (value < 0)
                {
                    return false;
                }
                accumulator = (accumulator << 6u) | static_cast<uint32_t>(value);
                bits += 6;
                if (bits >= 8)
                {
                    bits -= 8;
                    bytes[out_index++] = static_cast<uint8_t>((accumulator >> bits) & 0xFFu);
                }
            }
            return true;
        }

        bool is_regular_file(const std::string &path)
        {
            std::error_code ec;
            const bool found = std::filesystem::is_regular_file(platform::utf8_path(path), ec);
            return !ec && found;
        }

        bool is_directory(const std::string &path)
        {
            std::error_code ec;
            const bool found = std::filesystem::is_directory(platform::utf8_path(path), ec);
            return !ec && found;
        }

        std::string lower_ascii(std::string_view text)
        {
            std::string out(text);
            std::transform(out.begin(), out.end(), out.begin(), ascii_lower);
            return out;
        }

        std::string fallback_note(std::string_view authored, const std::string &found)
        {
            return "'" + std::string(authored) + "' not found as written; using '" + found + "'";
        }

        constexpr bool is_ascii_letter(char c) noexcept
        {
            return (c >= 'A' && c <= 'Z') || (c >= 'a' && c <= 'z');
        }
    } // namespace

    bool read_file(const std::string &path, std::vector<uint8_t> &out)
    {
        out.clear();
        const auto file = std::unique_ptr<std::FILE, int (*)(std::FILE *)>(std::fopen(path.c_str(), "rb"), std::fclose);
        if (!file)
        {
            return false;
        }
        const int64_t length = platform::file_size(file.get());
        if (length < 0 || std::fseek(file.get(), 0, SEEK_SET) != 0)
        {
            return false;
        }
        // Reject files larger than this vector can represent, especially on ILP32.
        if (static_cast<uint64_t>(length) > out.max_size())
        {
            return false;
        }
        // Image decode runs on worker threads with no exception boundary.
        try
        {
            out.resize(static_cast<size_t>(length));
        }
        catch (const std::bad_alloc &)
        {
            out.clear();
            return false;
        }
        if (length > 0 &&
            std::fread(out.data(), 1, static_cast<size_t>(length), file.get()) != static_cast<size_t>(length))
        {
            out.clear();
            return false;
        }
        return true;
    }

    std::string percent_decode(std::string_view text)
    {
        std::string out;
        out.reserve(text.size());
        for (size_t i = 0; i < text.size(); ++i)
        {
            if (text[i] == '%' && i + 2 < text.size())
            {
                const unsigned high = hex_digit(text[i + 1]);
                const unsigned low = hex_digit(text[i + 2]);
                if (high != 0xFF && low != 0xFF)
                {
                    out.push_back(static_cast<char>((high << 4u) | low));
                    i += 2;
                    continue;
                }
            }
            out.push_back(text[i]);
        }
        return out;
    }

    bool is_data_uri(std::string_view uri) noexcept
    {
        return uri.size() >= 5 && equals_ignore_case(uri.substr(0, 5), "data:");
    }

    bool decode_data_uri(std::string_view uri, DataUri &out)
    {
        out.mime_type.clear();
        out.bytes.clear();
        if (!is_data_uri(uri))
        {
            return false;
        }
        const size_t comma = uri.find(',', 5);
        if (comma == std::string_view::npos)
        {
            return false;
        }

        const std::string_view header = uri.substr(5, comma - 5);
        const std::string_view payload = uri.substr(comma + 1);

        std::vector<std::string_view> parts;
        size_t start = 0;
        while (start <= header.size())
        {
            const size_t separator = header.find(';', start);
            const size_t end = separator == std::string_view::npos ? header.size() : separator;
            parts.push_back(header.substr(start, end - start));
            if (separator == std::string_view::npos)
            {
                break;
            }
            start = separator + 1;
        }

        const bool base64 = parts.size() >= 2 && equals_ignore_case(parts.back(), "base64");
        std::vector<uint8_t> bytes;
        if (base64)
        {
            // A URL may percent-encode any byte, the base64 alphabet's '+', '/' and '=' included.
            if (!decode_base64(percent_decode(payload), bytes))
            {
                return false;
            }
        }
        else
        {
            const std::string decoded = percent_decode(payload);
            bytes.assign(decoded.begin(), decoded.end());
        }

        out.mime_type = std::string(parts.front());
        out.bytes = std::move(bytes);
        return true;
    }

    std::string directory_of(std::string_view path)
    {
        const size_t separator = path.find_last_of("/\\");
        if (separator == std::string_view::npos)
        {
            return {};
        }
        return std::string(path.substr(0, separator + 1));
    }

    bool is_absolute_path(std::string_view path) noexcept
    {
        if (path.empty())
        {
            return false;
        }
        if (path[0] == '/' || path[0] == '\\')
        {
            return true;
        }
        return path.size() >= 3 && is_ascii_letter(path[0]) && path[1] == ':' && (path[2] == '/' || path[2] == '\\');
    }

    Resources::Resources(std::string_view model_path) : directory_(directory_of(model_path)) {}

    std::string Resources::match(const std::string &directory, const std::string &name, bool want_directory)
    {
        auto cached = listings_.find(directory);
        if (cached == listings_.end())
        {
            std::map<std::string, std::vector<std::string>> entries;
            std::error_code ec;
            std::filesystem::directory_iterator it(platform::utf8_path(directory.empty() ? "." : directory), ec);
            const std::filesystem::directory_iterator end;
            while (!ec && it != end)
            {
                const std::string entry = platform::path_utf8(it->path().filename());
                entries[lower_ascii(entry)].push_back(entry);
                it.increment(ec);
            }
            for (auto &[key, spellings] : entries)
            {
                std::sort(spellings.begin(), spellings.end());
            }
            cached = listings_.emplace(directory, std::move(entries)).first;
        }
        const auto found = cached->second.find(lower_ascii(name));
        if (found == cached->second.end())
        {
            return {};
        }
        for (const std::string &spelling : found->second)
        {
            const std::string path = directory + spelling;
            if (want_directory ? is_directory(path + "/") : is_regular_file(path))
            {
                return path;
            }
        }
        return {};
    }

    std::string Resources::resolve(std::string_view authored, Diagnostics &diagnostics)
    {
        if (authored.empty())
        {
            return {};
        }

        std::string path(authored);
        std::replace(path.begin(), path.end(), '\\', '/');
        const bool absolute = is_absolute_path(path);

        std::string direct = absolute ? path : directory_ + path;
        if (is_regular_file(direct))
        {
            return direct;
        }

        if (!absolute)
        {
            std::vector<std::string> components;
            bool has_parent = false;
            size_t start = 0;
            while (start <= path.size())
            {
                const size_t separator = path.find('/', start);
                const size_t end = separator == std::string::npos ? path.size() : separator;
                const std::string_view component = std::string_view(path).substr(start, end - start);
                if (component == "..")
                {
                    has_parent = true;
                }
                else if (!component.empty() && component != ".")
                {
                    components.emplace_back(component);
                }
                if (separator == std::string::npos)
                {
                    break;
                }
                start = separator + 1;
            }

            // A case-insensitive walk through .. cannot pick the right component.
            if (!has_parent && !components.empty())
            {
                std::string current = directory_;
                std::string found;
                bool matched = true;
                for (size_t i = 0; i < components.size(); ++i)
                {
                    const bool last = i + 1 == components.size();
                    // The authored spelling wins where it exists, so a sibling that differs only
                    // in case cannot shadow it.
                    const std::string exact = current + components[i];
                    if (last ? is_regular_file(exact) : is_directory(exact + "/"))
                    {
                        found = exact;
                        current = exact + "/";
                        continue;
                    }
                    const std::string entry = match(current, components[i], !last);
                    if (entry.empty())
                    {
                        matched = false;
                        break;
                    }
                    found = entry;
                    current = entry + "/";
                }
                if (matched)
                {
                    diagnostics.note(fallback_note(authored, found));
                    return found;
                }
            }
        }

        const size_t separator = path.find_last_of('/');
        const std::string name = separator == std::string::npos ? path : path.substr(separator + 1);
        if (!name.empty())
        {
            std::string beside = directory_ + name;
            if (is_regular_file(beside))
            {
                diagnostics.note(fallback_note(authored, beside));
                return beside;
            }
            const std::string matched = match(directory_, name, false);
            if (!matched.empty())
            {
                diagnostics.note(fallback_note(authored, matched));
                return matched;
            }
        }
        return {};
    }
} // namespace importer

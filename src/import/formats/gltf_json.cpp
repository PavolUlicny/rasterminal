#include "src/import/formats/gltf_json.h"

#include <cerrno>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <limits>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "cgltf.h"

// The document parser owns the other copy of jsmn; both are static in their translation unit.
#define JSMN_STATIC
#define JSMN_STRICT
#include "jsmn.h"

namespace importer::gltf
{
    namespace
    {
        bool json_space(char c) noexcept
        {
            return c == ' ' || c == '\t' || c == '\r' || c == '\n';
        }
    } // namespace

    bool JsonValue::parse(std::string_view text, std::string &error)
    {
        text_.assign(text.begin(), text.end());
        tokens_.clear();
        error.clear();
        if (text_.size() > static_cast<size_t>(std::numeric_limits<int>::max()))
        {
            error = "JSON is too large";
            return false;
        }

        // A trailing space lets a root primitive end, which strict jsmn requires.
        std::string padded = text_;
        padded.push_back(' ');

        jsmn_parser parser;
        jsmn_init(&parser);
        const int count = jsmn_parse(&parser, padded.c_str(), padded.size(), nullptr, 0);
        if (count <= 0)
        {
            error = "malformed JSON";
            return false;
        }

        std::vector<jsmntok_t> raw_tokens(static_cast<size_t>(count));
        jsmn_init(&parser);
        const int parsed = jsmn_parse(
            &parser, padded.c_str(), padded.size(), raw_tokens.data(), static_cast<unsigned int>(raw_tokens.size())
        );
        if (parsed != count)
        {
            error = "malformed JSON";
            return false;
        }

        tokens_.resize(raw_tokens.size());
        for (size_t i = 0; i < raw_tokens.size(); ++i)
        {
            tokens_[i].type = raw_tokens[i].type;
            tokens_[i].start = raw_tokens[i].start;
            tokens_[i].end = raw_tokens[i].end;
        }

        const Token &root = tokens_[0];
        auto root_end = static_cast<size_t>(root.end);
        if (root.type == JSMN_STRING)
        {
            // A string token ends at its closing quote.
            ++root_end;
        }
        if (root.start < 0 || root_end > text_.size())
        {
            error = "malformed JSON";
            tokens_.clear();
            return false;
        }
        for (size_t i = root_end; i < text_.size(); ++i)
        {
            if (!json_space(text_[i]))
            {
                error = "trailing characters after the JSON value";
                tokens_.clear();
                return false;
            }
        }
        return true;
    }

    bool JsonValue::is(int token, int type) const noexcept
    {
        if (token < 0)
        {
            return false;
        }
        const auto index = static_cast<size_t>(token);
        return index < tokens_.size() && tokens_[index].type == type;
    }

    std::string_view JsonValue::raw(int token) const noexcept
    {
        if (token < 0)
        {
            return {};
        }
        const auto index = static_cast<size_t>(token);
        if (index >= tokens_.size())
        {
            return {};
        }
        const Token &entry = tokens_[index];
        if (entry.start < 0 || entry.end < entry.start || static_cast<size_t>(entry.end) > text_.size())
        {
            return {};
        }
        return std::string_view(text_).substr(
            static_cast<size_t>(entry.start), static_cast<size_t>(entry.end - entry.start)
        );
    }

    size_t JsonValue::after(int token) const noexcept
    {
        if (token < 0)
        {
            return tokens_.size();
        }
        const auto index = static_cast<size_t>(token);
        if (index >= tokens_.size())
        {
            return tokens_.size();
        }
        const int end = tokens_[index].end;
        size_t cursor = index + 1;
        while (cursor < tokens_.size() && tokens_[cursor].start < end)
        {
            ++cursor;
        }
        return cursor;
    }

    int JsonValue::member(int object, std::string_view key) const
    {
        if (!is(object, JSMN_OBJECT))
        {
            return -1;
        }
        const int end = tokens_[static_cast<size_t>(object)].end;
        size_t cursor = static_cast<size_t>(object) + 1;
        // A repeated key keeps its last value, which is what glTF recommends and cgltf does.
        int found = -1;
        while (cursor < tokens_.size() && tokens_[cursor].start < end)
        {
            const size_t value = cursor + 1;
            std::string name;
            if (value < tokens_.size() && string(static_cast<int>(cursor), name) && name == key)
            {
                found = static_cast<int>(value);
            }
            cursor = after(static_cast<int>(value));
        }
        return found;
    }

    size_t JsonValue::size(int token) const
    {
        if (token < 0 || static_cast<size_t>(token) >= tokens_.size())
        {
            return 0;
        }
        const auto index = static_cast<size_t>(token);
        const Token &container = tokens_[index];
        if (container.type != JSMN_ARRAY && container.type != JSMN_OBJECT)
        {
            return 0;
        }
        size_t count = 0;
        size_t cursor = index + 1;
        while (cursor < tokens_.size() && tokens_[cursor].start < container.end)
        {
            if (container.type == JSMN_OBJECT)
            {
                // The key's value follows it; both belong to this member.
                ++cursor;
                if (cursor >= tokens_.size())
                {
                    break;
                }
            }
            cursor = after(static_cast<int>(cursor));
            ++count;
        }
        return count;
    }

    // Only gltf_meshopt.cpp calls this, and cppcheck stops parsing that file at a construct in
    // the vendored meshoptimizer.h, so it never sees the call.
    // cppcheck-suppress unusedFunction
    std::vector<int> JsonValue::elements(int array) const
    {
        std::vector<int> out;
        if (!is(array, JSMN_ARRAY))
        {
            return out;
        }
        const int end = tokens_[static_cast<size_t>(array)].end;
        for (size_t cursor = static_cast<size_t>(array) + 1; cursor < tokens_.size() && tokens_[cursor].start < end;
             cursor = after(static_cast<int>(cursor)))
        {
            out.push_back(static_cast<int>(cursor));
        }
        return out;
    }

    int JsonValue::element(int array, size_t index) const
    {
        if (!is(array, JSMN_ARRAY))
        {
            return -1;
        }
        const int end = tokens_[static_cast<size_t>(array)].end;
        size_t cursor = static_cast<size_t>(array) + 1;
        for (size_t i = 0; i < index; ++i)
        {
            if (cursor >= tokens_.size() || tokens_[cursor].start >= end)
            {
                return -1;
            }
            cursor = after(static_cast<int>(cursor));
        }
        if (cursor >= tokens_.size() || tokens_[cursor].start >= end)
        {
            return -1;
        }
        return static_cast<int>(cursor);
    }

    bool JsonValue::number(int token, double &out) const
    {
        if (!is(token, JSMN_PRIMITIVE))
        {
            return false;
        }
        const std::string text(raw(token));
        if (text.empty() || text == "true" || text == "false" || text == "null")
        {
            return false;
        }
        char *end = nullptr;
        errno = 0;
        const double value = std::strtod(text.c_str(), &end);
        // The program never calls setlocale, so strtod reads '.' decimals on every host.
        if (end != text.c_str() + text.size() || errno == ERANGE || !std::isfinite(value))
        {
            return false;
        }
        out = value;
        return true;
    }

    bool JsonValue::integer(int token, int64_t &out) const
    {
        if (!is(token, JSMN_PRIMITIVE))
        {
            return false;
        }
        const std::string text(raw(token));
        // A plain integer keeps its exact value, which a double cannot for magnitudes above
        // 2^53 and would round across the int64 limits.
        bool plain = !text.empty();
        const size_t digits = text[0] == '-' ? 1 : 0;
        if (digits == text.size())
        {
            plain = false;
        }
        for (size_t i = digits; plain && i < text.size(); ++i)
        {
            plain = text[i] >= '0' && text[i] <= '9';
        }
        if (plain)
        {
            char *end = nullptr;
            errno = 0;
            const long long value = std::strtoll(text.c_str(), &end, 10);
            if (end != text.c_str() + text.size() || errno == ERANGE)
            {
                return false;
            }
            out = value;
            return true;
        }

        double fraction = 0.0;
        if (!number(token, fraction) || std::trunc(fraction) != fraction)
        {
            return false;
        }
        // -2^63 is exact as a double; 2^63 is the first double past int64.
        constexpr double minimum = -9223372036854775808.0;
        constexpr double limit = 9223372036854775808.0;
        if (fraction < minimum || fraction >= limit)
        {
            return false;
        }
        out = static_cast<int64_t>(fraction);
        return true;
    }

    bool JsonValue::boolean(int token, bool &out) const
    {
        if (!is(token, JSMN_PRIMITIVE))
        {
            return false;
        }
        const std::string_view text = raw(token);
        if (text == "true")
        {
            out = true;
            return true;
        }
        if (text == "false")
        {
            out = false;
            return true;
        }
        return false;
    }

    bool JsonValue::string(int token, std::string &out) const
    {
        if (!is(token, JSMN_STRING))
        {
            return false;
        }
        std::string decoded(raw(token));
        decoded.resize(cgltf_decode_string(decoded.data()));
        out = std::move(decoded);
        return true;
    }
} // namespace importer::gltf

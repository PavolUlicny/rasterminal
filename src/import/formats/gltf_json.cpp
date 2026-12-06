#include "src/import/formats/gltf_json.h"

#include "src/import/numbers.h"

#include <algorithm>
#include <cerrno>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <map>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

// The document parser owns the other copy of jsmn; both are static in their translation unit.
// Parent links keep closing a token constant in the number of its siblings.
#define JSMN_STATIC
#define JSMN_STRICT
#define JSMN_PARENT_LINKS
#include "jsmn.h"

namespace importer::gltf
{
    namespace
    {
        bool json_space(char c) noexcept
        {
            return c == ' ' || c == '\t' || c == '\r' || c == '\n';
        }

        // Four hex digits at `at`, or -1.
        long hex4(std::string_view text, size_t at) noexcept
        {
            if (at + 4 > text.size())
            {
                return -1;
            }
            long value = 0;
            for (size_t i = at; i < at + 4; ++i)
            {
                const char c = text[i];
                long digit = -1;
                if (c >= '0' && c <= '9')
                {
                    digit = c - '0';
                }
                else if (c >= 'a' && c <= 'f')
                {
                    digit = c - 'a' + 10;
                }
                else if (c >= 'A' && c <= 'F')
                {
                    digit = c - 'A' + 10;
                }
                if (digit < 0)
                {
                    return -1;
                }
                value = (value * 16) + digit;
            }
            return value;
        }

        void append_utf8(uint32_t code, std::string &out)
        {
            if (code < 0x80U)
            {
                out.push_back(static_cast<char>(code));
            }
            else if (code < 0x800U)
            {
                out.push_back(static_cast<char>(0xC0U | (code >> 6U)));
                out.push_back(static_cast<char>(0x80U | (code & 0x3FU)));
            }
            else if (code < 0x10000U)
            {
                out.push_back(static_cast<char>(0xE0U | (code >> 12U)));
                out.push_back(static_cast<char>(0x80U | ((code >> 6U) & 0x3FU)));
                out.push_back(static_cast<char>(0x80U | (code & 0x3FU)));
            }
            else
            {
                out.push_back(static_cast<char>(0xF0U | (code >> 18U)));
                out.push_back(static_cast<char>(0x80U | ((code >> 12U) & 0x3FU)));
                out.push_back(static_cast<char>(0x80U | ((code >> 6U) & 0x3FU)));
                out.push_back(static_cast<char>(0x80U | (code & 0x3FU)));
            }
        }
    } // namespace

    std::string decode_json_string(std::string_view raw)
    {
        constexpr uint32_t kReplacement = 0xFFFD;
        std::string out;
        out.reserve(raw.size());
        for (size_t i = 0; i < raw.size(); ++i)
        {
            if (raw[i] != '\\' || i + 1 == raw.size())
            {
                out.push_back(raw[i]);
                continue;
            }
            const char escape = raw[++i];
            switch (escape)
            {
            case 'b':
                out.push_back('\b');
                break;
            case 'f':
                out.push_back('\f');
                break;
            case 'n':
                out.push_back('\n');
                break;
            case 'r':
                out.push_back('\r');
                break;
            case 't':
                out.push_back('\t');
                break;
            case 'u':
            {
                const long unit = hex4(raw, i + 1);
                if (unit < 0)
                {
                    out.push_back('\\');
                    out.push_back('u');
                    break;
                }
                i += 4;
                auto code = static_cast<uint32_t>(unit);
                if (code >= 0xD800 && code <= 0xDBFF)
                {
                    // A high surrogate pairs with an escaped low one into one code point.
                    const long low =
                        i + 2 < raw.size() && raw[i + 1] == '\\' && raw[i + 2] == 'u' ? hex4(raw, i + 3) : -1;
                    if (low >= 0xDC00 && low <= 0xDFFF)
                    {
                        code = 0x10000U + ((code - 0xD800U) << 10U) + (static_cast<uint32_t>(low) - 0xDC00U);
                        i += 6;
                    }
                    else
                    {
                        code = kReplacement;
                    }
                }
                else if (code >= 0xDC00 && code <= 0xDFFF)
                {
                    code = kReplacement;
                }
                append_utf8(code, out);
                break;
            }
            default:
                // \" \\ \/ stand for themselves.
                out.push_back(escape);
                break;
            }
        }
        return out;
    }

    void unescape_json_strings(char *text, size_t size)
    {
        if (size == 0 || std::memchr(text, '\\', size) == nullptr ||
            size >= static_cast<size_t>(std::numeric_limits<int>::max()))
        {
            return;
        }
        // A trailing space lets a root primitive end, which strict jsmn requires.
        std::string padded(text, size);
        padded.push_back(' ');
        jsmn_parser parser;
        jsmn_init(&parser);
        const int count = jsmn_parse(&parser, padded.c_str(), padded.size(), nullptr, 0);
        if (count <= 0)
        {
            return;
        }
        std::vector<jsmntok_t> tokens(static_cast<size_t>(count));
        jsmn_init(&parser);
        if (jsmn_parse(&parser, padded.c_str(), padded.size(), tokens.data(), static_cast<unsigned int>(count)) !=
            count)
        {
            return;
        }
        for (const jsmntok_t &token : tokens)
        {
            if (token.type != JSMN_STRING)
            {
                continue;
            }
            // jsmn's string token spans the body; the closing quote sits at `end`.
            const auto start = static_cast<size_t>(token.start);
            const auto end = static_cast<size_t>(token.end);
            const std::string_view raw = std::string_view(padded).substr(start, end - start);
            if (raw.find('\\') == std::string_view::npos)
            {
                continue;
            }
            const std::string plain = decode_json_string(raw);
            // Decoding never lengthens a string; text that still needs escapes keeps them.
            if (std::any_of(
                    plain.begin(), plain.end(),
                    [](char c) { return c == '"' || c == '\\' || static_cast<unsigned char>(c) < 0x20; }
                ))
            {
                continue;
            }
            std::copy(plain.begin(), plain.end(), text + start);
            text[start + plain.size()] = '"';
            std::fill(text + start + plain.size() + 1, text + end + 1, ' ');
        }
    }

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

    std::vector<int> JsonValue::shadowed_objects() const
    {
        // One pass in document order: the open containers form a stack, so each token's parent
        // is the innermost one still open, and an object's children alternate key and value.
        // Keys live only while their object is open, so memory follows the nesting, not the
        // file.
        struct Open
        {
            bool object;
            int end;
            size_t children;
            std::map<std::string, size_t> values; // key to its latest value token
        };
        std::vector<Open> open;
        std::vector<int> out;
        std::string key;
        for (size_t i = 0; i < tokens_.size(); ++i)
        {
            const Token &token = tokens_[i];
            while (!open.empty() && open.back().end <= token.start)
            {
                open.pop_back();
            }
            if (!open.empty() && open.back().object)
            {
                Open &parent = open.back();
                if (parent.children++ % 2 == 0)
                {
                    if (!string(static_cast<int>(i), key))
                    {
                        key.clear();
                    }
                }
                else
                {
                    const auto [entry, added] = parent.values.try_emplace(key, i);
                    if (!added)
                    {
                        if (tokens_[entry->second].type == JSMN_OBJECT)
                        {
                            out.push_back(static_cast<int>(entry->second));
                        }
                        entry->second = i;
                    }
                }
            }
            if (token.type == JSMN_OBJECT || token.type == JSMN_ARRAY)
            {
                open.push_back({ token.type == JSMN_OBJECT, token.end, 0, {} });
            }
        }
        return out;
    }

    std::vector<int> JsonValue::member_values(int object) const
    {
        std::vector<int> out;
        if (!is(object, JSMN_OBJECT))
        {
            return out;
        }
        const int end = tokens_[static_cast<size_t>(object)].end;
        for (size_t cursor = static_cast<size_t>(object) + 1;
             cursor + 1 < tokens_.size() && tokens_[cursor].start < end; cursor = after(static_cast<int>(cursor + 1)))
        {
            out.push_back(static_cast<int>(cursor + 1));
        }
        return out;
    }

    std::pair<size_t, size_t> JsonValue::span(int token) const
    {
        if (token < 0 || static_cast<size_t>(token) >= tokens_.size())
        {
            return { 0, 0 };
        }
        const Token &t = tokens_[static_cast<size_t>(token)];
        return { static_cast<size_t>(t.start), static_cast<size_t>(t.end) };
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
        double value = 0.0;
        if (parse_double(text, value) != Parsed::Number || !std::isfinite(value))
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
        out = decode_json_string(raw(token));
        return true;
    }
} // namespace importer::gltf

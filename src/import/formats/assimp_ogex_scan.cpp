#include "src/import/formats/assimp_ogex_scan.h"

#include <algorithm>
#include <cerrno>
#include <cctype>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <ios>
#include <iosfwd>
#include <istream>
#include <limits>
#include <map>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

namespace importer::assimp
{
    namespace
    {
        bool next_ogex_token(std::istream &in, std::string &token)
        {
            token.clear();
            char c = 0;
            while (in.get(c))
            {
                if (std::isspace(static_cast<unsigned char>(c)) != 0)
                {
                    continue;
                }
                if (c == '/')
                {
                    const int next = in.peek();
                    if (next == '/')
                    {
                        in.get();
                        while (in.get(c) && c != '\n' && c != '\r')
                        {
                        }
                        continue;
                    }
                    if (next == '*')
                    {
                        in.get();
                        char previous = 0;
                        while (in.get(c) && (previous != '*' || c != '/'))
                        {
                            previous = c;
                        }
                        continue;
                    }
                }
                if (c == '"')
                {
                    token.push_back(c);
                    bool escaped = false;
                    while (in.get(c))
                    {
                        if (token.size() <= 64)
                        {
                            token.push_back(c);
                        }
                        if (!escaped && c == '"')
                        {
                            return true;
                        }
                        escaped = !escaped && c == '\\';
                        if (c != '\\')
                        {
                            escaped = false;
                        }
                    }
                    return false;
                }
                // A numeric literal is one token, sign, point and exponent included.
                const bool number =
                    std::isdigit(static_cast<unsigned char>(c)) != 0 || c == '+' || c == '-' || c == '.';
                if (number || std::isalnum(static_cast<unsigned char>(c)) != 0 || c == '_')
                {
                    token.push_back(c);
                    while (in.peek() != std::char_traits<char>::eof())
                    {
                        const auto next = static_cast<unsigned char>(in.peek());
                        const char last = token.back();
                        const bool hex = token.size() > 1 && (token[1] == 'x' || token[1] == 'X');
                        const bool continues =
                            std::isalnum(next) != 0 || next == '_' || (number && next == '.') ||
                            (number && !hex && (next == '+' || next == '-') && (last == 'e' || last == 'E'));
                        if (!continues)
                        {
                            break;
                        }
                        if (token.size() <= 64)
                        {
                            token.push_back(static_cast<char>(in.get()));
                        }
                        else
                        {
                            in.get();
                        }
                    }
                    return true;
                }
                token.push_back(c);
                return true;
            }
            return false;
        }
    } // namespace

    std::map<std::string, std::vector<std::string>> ogex_declared_metrics(const std::string &path)
    {
        std::map<std::string, std::vector<std::string>> metrics;
        std::ifstream in(std::filesystem::u8path(path), std::ios::binary);
        if (!in)
        {
            return metrics;
        }
        bool metric = false;
        std::vector<std::string> *values = nullptr;
        unsigned braces = 0;
        std::string token;
        const auto quoted = [&token] { return token.size() >= 2 && token.front() == '"' && token.back() == '"'; };
        while (next_ogex_token(in, token))
        {
            if (!metric)
            {
                metric = token == "Metric";
                continue;
            }
            if (token == "{")
            {
                braces++;
            }
            else if (token == "}" && braces > 0)
            {
                if (--braces == 0)
                {
                    metric = false;
                    values = nullptr;
                }
            }
            else if (braces == 0 && quoted())
            {
                // The key property; a later structure with the same key replaces an earlier
                // one, as in Assimp.
                values = &metrics[token.substr(1, token.size() - 2)];
                values->clear();
            }
            else if (values != nullptr && braces > 0)
            {
                const auto first = static_cast<unsigned char>(token.front());
                if (quoted() || std::isdigit(first) != 0 || first == '+' || first == '-' || first == '.')
                {
                    values->push_back(token);
                }
            }
        }
        return metrics;
    }

    std::optional<double> ogex_float(std::string_view literal)
    {
        std::string text(literal);
        text.erase(std::remove(text.begin(), text.end(), '_'), text.end());
        if (text.empty())
        {
            return std::nullopt;
        }
        // Hex, octal and binary literals give the float's bits.
        const int base_letter =
            text.size() > 2 && text[0] == '0' ? std::tolower(static_cast<unsigned char>(text[1])) : 0;
        const int base = base_letter == 'x' ? 16 : base_letter == 'o' ? 8 : base_letter == 'b' ? 2 : 0;
        if (base != 0)
        {
            uint64_t bits = 0;
            for (size_t i = 2; i < text.size(); i++)
            {
                const auto c = static_cast<unsigned char>(text[i]);
                const int digit = std::isdigit(c) != 0   ? c - '0'
                                  : std::isalpha(c) != 0 ? std::tolower(c) - 'a' + 10
                                                         : base;
                if (digit >= base)
                {
                    return std::nullopt;
                }
                bits = (bits * static_cast<uint64_t>(base)) + static_cast<uint64_t>(digit);
                if (bits > std::numeric_limits<uint32_t>::max())
                {
                    return std::nullopt;
                }
            }
            float value = 0.0F;
            const auto bits32 = static_cast<uint32_t>(bits);
            std::memcpy(&value, &bits32, sizeof value);
            return static_cast<double>(value);
        }
        // A decimal literal: digits with an optional point and exponent, no hex float or
        // infinity spelling.
        const size_t digits = text.find_first_not_of("+-");
        if (digits > 1 || text.find_first_not_of("0123456789.eE+-") != std::string::npos ||
            text.find_first_of("0123456789") == std::string::npos)
        {
            return std::nullopt;
        }
        char *end = nullptr;
        errno = 0;
        const double value = std::strtod(text.c_str(), &end);
        if (errno != 0 || end != text.c_str() + text.size())
        {
            return std::nullopt;
        }
        return value;
    }
} // namespace importer::assimp

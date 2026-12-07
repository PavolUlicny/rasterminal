#include "src/import/formats/assimp_ogex_scan.h"
#include "src/platform/path.h"

#include <algorithm>
#include <cerrno>
#include <cctype>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <initializer_list>
#include <ios>
#include <iosfwd>
#include <istream>
#include <limits>
#include <map>
#include <optional>
#include <string>
#include <string_view>
#include <utility>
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
        std::ifstream in(platform::utf8_path(path), std::ios::binary);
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

    std::map<std::string, OgexCamera> ogex_cameras(const std::string &path)
    {
        std::map<std::string, OgexCamera> out;
        std::ifstream in(platform::utf8_path(path), std::ios::binary);
        if (!in)
        {
            return out;
        }
        // One open structure: its identifier, its name ("$camera1"), its attrib property, and
        // for a CameraNode its entry in `nodes`.
        struct Frame
        {
            std::string type;
            std::string name;
            std::string attrib;
            size_t node = 0;
        };
        struct CameraNode
        {
            std::optional<std::string> name;
            std::string object;
        };
        std::vector<Frame> open;
        Frame pending;
        std::string property; // the property key whose value comes next, inside parentheses
        bool in_properties = false;
        char sigil = 0; // '$' or '%' when the previous token opened a name
        std::map<std::string, OgexCamera> objects;
        std::vector<CameraNode> nodes;
        const auto inside = [&open](std::initializer_list<std::string_view> types)
        {
            if (open.size() < types.size())
            {
                return false;
            }
            size_t at = open.size() - types.size();
            return std::all_of(
                types.begin(), types.end(), [&](std::string_view type) { return open[at++].type == type; }
            );
        };
        std::string token;
        while (next_ogex_token(in, token))
        {
            if (sigil != 0)
            {
                const std::string name = sigil + token;
                sigil = 0;
                if (inside({ "CameraNode", "ObjectRef", "ref" }))
                {
                    nodes[open[open.size() - 3].node].object = name;
                }
                else if (!in_properties)
                {
                    pending.name = name;
                }
                continue;
            }
            if (token == "$" || token == "%")
            {
                sigil = token.front();
                continue;
            }
            if (in_properties)
            {
                if (token == ")")
                {
                    in_properties = false;
                }
                else if (token == "=" || token == ",")
                {
                    continue;
                }
                else if (property.empty())
                {
                    property = token;
                }
                else
                {
                    if (property == "attrib" && token.size() >= 2 && token.front() == '"')
                    {
                        pending.attrib = token.substr(1, token.size() - 2);
                    }
                    property.clear();
                }
                continue;
            }
            if (token == "(")
            {
                in_properties = true;
                property.clear();
            }
            else if (token == "{")
            {
                if (pending.type == "CameraNode")
                {
                    pending.node = nodes.size();
                    nodes.emplace_back();
                }
                open.push_back(std::move(pending));
                pending = {};
            }
            else if (token == "}")
            {
                if (!open.empty())
                {
                    open.pop_back();
                }
                pending = {};
            }
            else if (token.front() == '"')
            {
                if (inside({ "CameraNode", "Name", "string" }))
                {
                    nodes[open[open.size() - 3].node].name = token.substr(1, token.size() - 2);
                }
            }
            else if (open.size() >= 3 && open[open.size() - 3].type == "CameraObject" && inside({ "Param", "float" }))
            {
                const std::optional<double> value = ogex_float(token);
                OgexCamera &camera = objects[open[open.size() - 3].name];
                const std::string &attrib = open[open.size() - 2].attrib;
                if (attrib == "fov" || attrib == "fovx")
                {
                    camera.fovx = value;
                }
                else if (attrib == "fovy")
                {
                    camera.fovy = value;
                }
                else if (attrib == "near")
                {
                    camera.znear = value;
                }
                else if (attrib == "far")
                {
                    camera.zfar = value;
                }
            }
            else if (std::isalpha(static_cast<unsigned char>(token.front())) != 0 || token.front() == '_')
            {
                pending.type = token;
            }
        }

        std::map<std::string, size_t> named;
        for (const CameraNode &node : nodes)
        {
            if (node.name)
            {
                named[*node.name]++;
            }
        }
        for (const CameraNode &node : nodes)
        {
            const auto object = objects.find(node.object);
            if (node.name && named[*node.name] == 1 && object != objects.end())
            {
                out[*node.name] = object->second;
            }
        }
        return out;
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

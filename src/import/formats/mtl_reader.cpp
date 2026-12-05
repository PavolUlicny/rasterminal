#include "src/import/formats/mtl_reader.h"

#include "src/import/formats/obj_text.h"
#include "src/import/numbers.h"

#include <algorithm>
#include <array>
#include <cctype>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <optional>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace importer::obj
{
    namespace
    {
        struct Token
        {
            std::string_view text;
            size_t offset = 0; // in the statement's arguments
        };

        std::vector<Token> tokens_of(std::string_view arguments)
        {
            std::vector<Token> tokens;
            std::string_view rest = arguments;
            while (true)
            {
                const std::string_view token = take_token(rest);
                if (token.empty())
                {
                    return tokens;
                }
                tokens.push_back(Token{ token, static_cast<size_t>(token.data() - arguments.data()) });
            }
        }

        // The texture options the specification and the exporters' extensions name.
        constexpr std::array<std::string_view, 14> kOptions = {
            "blendu", "blendv", "cc", "clamp", "bm",      "boost", "texres",
            "o",      "s",      "t",  "mm",    "imfchan", "type",  "colorspace",
        };

        // An option name: '-' and a letter, as ufbx and the specification's options spell them.
        bool is_option(std::string_view text)
        {
            return text.size() >= 2 && text[0] == '-' && std::isalpha(static_cast<unsigned char>(text[1])) != 0;
        }

        bool is_map_keyword(std::string_view keyword) noexcept
        {
            return keyword.substr(0, 4) == "map_" || keyword == "bump" || keyword == "disp" || keyword == "decal" ||
                   keyword == "refl" || keyword == "norm";
        }

        bool is_color_keyword(std::string_view keyword) noexcept
        {
            return keyword == "Ka" || keyword == "Kd" || keyword == "Ks" || keyword == "Ke" || keyword == "Tf" ||
                   keyword == "Kt";
        }

        // Material names and map file names run to the end of the line, '#' included. map_aat
        // is a switch and names no file.
        bool mtl_keeps_hash(std::string_view keyword) noexcept
        {
            return keyword == "newmtl" || (is_map_keyword(keyword) && keyword != "map_aat");
        }

        // CIE XYZ to linear sRGB primaries, D65 white (IEC 61966-2-1).
        Rgb xyz_to_rgb(const Rgb &xyz)
        {
            const auto row = [&](double x, double y, double z)
            {
                return static_cast<float>(
                    (x * static_cast<double>(xyz[0])) + (y * static_cast<double>(xyz[1])) +
                    (z * static_cast<double>(xyz[2]))
                );
            };
            return { row(3.2404542, -1.5371385, -0.4985314), row(-0.9692660, 1.8760108, 0.0415560),
                     row(0.0556434, -0.2040259, 1.0572252) };
        }

        class MtlParser
        {
          public:
            explicit MtlParser(MtlLibrary &out) : out_(out) {}

            bool statement(std::string_view text, uint64_t line)
            {
                std::string_view arguments = text;
                const std::string_view keyword = take_token(arguments);
                // A token starting with '#' starts a comment, as in OBJ, except where names and
                // file names keep it as text: a spectral color's curve file is one token.
                if (!mtl_keeps_hash(keyword))
                {
                    size_t from = 0;
                    if (is_color_keyword(keyword))
                    {
                        std::string_view rest = arguments;
                        if (take_token(rest) == "spectral")
                        {
                            static_cast<void>(take_token(rest));
                            from = arguments.size() - rest.size();
                        }
                    }
                    for (size_t i = from; i < arguments.size(); i++)
                    {
                        if (arguments[i] == '#' && (i == 0 || is_blank(arguments[i - 1])))
                        {
                            arguments = arguments.substr(0, i);
                            break;
                        }
                    }
                }
                arguments = trim(arguments);
                // Blender writes newmtl and usemtl without a name for an empty material slot, so
                // the empty name is a name like any other.
                if (keyword == "newmtl")
                {
                    MtlMaterial material;
                    material.name = std::string(arguments);
                    material.line = line;
                    out_.materials.push_back(std::move(material));
                    return true;
                }
                // Statements before the first newmtl belong to no material but must still be
                // well formed.
                if (out_.materials.empty())
                {
                    out_.orphans++;
                }
                MtlMaterial &material = out_.materials.empty() ? orphan_ : out_.materials.back();
                if (is_color_keyword(keyword))
                {
                    return color(material, keyword, arguments);
                }
                if (keyword == "d")
                {
                    std::string_view rest = arguments;
                    const std::string_view first = take_token(rest);
                    material.halo = first == "-halo";
                    return fraction(keyword, material.halo ? trim(rest) : arguments, material.d);
                }
                if (keyword == "Tr")
                {
                    return fraction(keyword, arguments, material.tr);
                }
                if (keyword == "illum")
                {
                    // Some exporters write the model as a float (1.0); fractions name none.
                    std::string_view rest = arguments;
                    const std::string_view token = take_token(rest);
                    double value = 0.0;
                    if (token.empty() || !trim(rest).empty() || parse_decimal(token, value) != Parsed::Number ||
                        value < 0.0 || value > 10.0 || value != std::floor(value))
                    {
                        return fail("illum '" + std::string(arguments) + "' is not an illumination model, 0 to 10");
                    }
                    material.illum = static_cast<int32_t>(value);
                    return true;
                }
                if (keyword == "map_aat")
                {
                    Switch ignored = Switch::Unstated;
                    if (!on_off(std::string(keyword), arguments, ignored))
                    {
                        return false;
                    }
                    material.other.emplace_back(std::string(keyword), std::string(arguments));
                    return true;
                }
                if (keyword == "anisor" || keyword == "sharpness")
                {
                    std::optional<float> ignored;
                    if (!scalar(keyword, arguments, ignored))
                    {
                        return false;
                    }
                    material.other.emplace_back(std::string(keyword), std::string(arguments));
                    return true;
                }
                std::optional<float> *field = scalar_field(material, keyword);
                if (field != nullptr)
                {
                    return scalar(keyword, arguments, *field);
                }
                if (is_map_keyword(keyword))
                {
                    return map(material, keyword, arguments);
                }
                material.other.emplace_back(std::string(keyword), std::string(arguments));
                return true;
            }

            std::string error;

          private:
            bool fail(std::string message)
            {
                error = std::move(message);
                return false;
            }

            static std::optional<float> *scalar_field(MtlMaterial &material, std::string_view keyword)
            {
                if (keyword == "Ns")
                {
                    return &material.ns;
                }
                if (keyword == "Ni")
                {
                    return &material.ni;
                }
                if (keyword == "Pr")
                {
                    return &material.pr;
                }
                if (keyword == "Pm")
                {
                    return &material.pm;
                }
                if (keyword == "Ps")
                {
                    return &material.ps;
                }
                if (keyword == "Pc")
                {
                    return &material.pc;
                }
                if (keyword == "Pcr")
                {
                    return &material.pcr;
                }
                if (keyword == "aniso")
                {
                    return &material.aniso;
                }
                return nullptr;
            }

            bool number(std::string_view keyword, std::string_view token, float &value)
            {
                const Parsed parsed = parse_decimal(token, value);
                if (parsed == Parsed::TooLarge)
                {
                    return fail(std::string(keyword) + " value '" + std::string(token) + "' is out of range");
                }
                if (parsed != Parsed::Number)
                {
                    return fail(std::string(keyword) + " value '" + std::string(token) + "' is not a number");
                }
                return true;
            }

            bool scalar(std::string_view keyword, std::string_view arguments, std::optional<float> &out)
            {
                std::string_view rest = arguments;
                const std::string_view token = take_token(rest);
                if (token.empty() || !trim(rest).empty())
                {
                    return fail(std::string(keyword) + " takes one number");
                }
                float value = 0.0f;
                if (!number(keyword, token, value))
                {
                    return false;
                }
                out = value;
                return true;
            }

            // d and Tr: a share of the light, from 0 to 1.
            bool fraction(std::string_view keyword, std::string_view arguments, std::optional<float> &out)
            {
                if (!scalar(keyword, arguments, out))
                {
                    return false;
                }
                const float value = out.value_or(0.0f); // set by a successful scalar
                if (value < 0.0f || value > 1.0f)
                {
                    return fail(std::string(keyword) + " '" + std::string(arguments) + "' is not between 0 and 1");
                }
                return true;
            }

            bool color(MtlMaterial &material, std::string_view keyword, std::string_view arguments)
            {
                std::optional<Rgb> &field = keyword == "Ka"   ? material.ka
                                            : keyword == "Kd" ? material.kd
                                            : keyword == "Ks" ? material.ks
                                            : keyword == "Ke" ? material.ke
                                                              : material.tf;
                std::string_view rest = arguments;
                const std::string_view first = take_token(rest);
                if (first == "spectral")
                {
                    // A curve file and an optional factor.
                    if (take_token(rest).empty())
                    {
                        return fail(std::string(keyword) + " spectral names no curve file");
                    }
                    const std::string_view factor = take_token(rest);
                    float ignored = 0.0f;
                    if (!factor.empty() && !number(keyword, factor, ignored))
                    {
                        return false;
                    }
                    if (!trim(rest).empty())
                    {
                        return fail(std::string(keyword) + " spectral takes a curve file and a factor");
                    }
                    material.spectral.emplace_back(std::string(keyword), std::string(arguments));
                    field.reset();
                    return true;
                }
                const bool xyz = first == "xyz";
                if (!xyz)
                {
                    rest = arguments;
                }
                std::array<float, 3> values{};
                size_t count = 0;
                for (std::string_view token = take_token(rest); !token.empty(); token = take_token(rest))
                {
                    if (count == 3)
                    {
                        return fail(std::string(keyword) + " takes 1 or 3 numbers");
                    }
                    if (!number(keyword, token, values.at(count)))
                    {
                        return false;
                    }
                    count++;
                }
                if (count != 1 && count != 3)
                {
                    return fail(std::string(keyword) + " takes 1 or 3 numbers, not " + std::to_string(count));
                }
                if (count == 1)
                {
                    values[1] = values[0];
                    values[2] = values[0];
                }
                if (xyz)
                {
                    values = xyz_to_rgb(values);
                    if (!std::isfinite(values[0]) || !std::isfinite(values[1]) || !std::isfinite(values[2]))
                    {
                        return fail(std::string(keyword) + " '" + std::string(arguments) + "' is out of range as RGB");
                    }
                }
                field = values;
                return true;
            }

            // `what` names the statement or option for the error.
            bool on_off(const std::string &what, std::string_view value, Switch &out)
            {
                if (value == "on")
                {
                    out = Switch::On;
                    return true;
                }
                if (value == "off")
                {
                    out = Switch::Off;
                    return true;
                }
                return fail(what + " takes on or off, not '" + std::string(value) + "'");
            }

            bool map(MtlMaterial &material, std::string_view keyword, std::string_view arguments)
            {
                MapStatement map;
                map.keyword = std::string(keyword);
                map.arguments = std::string(arguments);
                const std::vector<Token> tokens = tokens_of(arguments);
                const size_t last = tokens.empty() ? 0 : tokens.size() - 1;
                size_t i = 0;
                // Required arguments may be the statement's last token, which then leaves no file.
                const auto required = [&](std::string_view option, std::string_view &value)
                {
                    if (i >= tokens.size())
                    {
                        return fail(map.keyword + " -" + std::string(option) + " needs an argument");
                    }
                    value = tokens[i++].text;
                    return true;
                };
                const auto required_number = [&](std::string_view option, double &value)
                {
                    std::string_view token;
                    if (!required(option, token))
                    {
                        return false;
                    }
                    const Parsed parsed = parse_decimal(token, value);
                    if (parsed != Parsed::Number)
                    {
                        return fail(
                            map.keyword + " -" + std::string(option) + " value '" + std::string(token) +
                            (parsed == Parsed::TooLarge ? "' is out of range" : "' is not a number")
                        );
                    }
                    return true;
                };
                // Optional numbers end at the first token that is not one, and never take the
                // last token, which is the file. A number too large for a double is an error, not
                // the start of a file name.
                const auto optional_numbers = [&](std::string_view option, double *values, size_t limit, size_t &count)
                {
                    while (count < limit && i < last)
                    {
                        const Parsed parsed = parse_decimal(tokens[i].text, values[count]);
                        if (parsed == Parsed::TooLarge)
                        {
                            return fail(
                                map.keyword + " -" + std::string(option) + " value '" + std::string(tokens[i].text) +
                                "' is out of range"
                            );
                        }
                        if (parsed != Parsed::Number)
                        {
                            break;
                        }
                        count++;
                        i++;
                    }
                    return true;
                };
                while (i < last && is_option(tokens[i].text))
                {
                    const std::string_view option = tokens[i].text.substr(1);
                    i++;
                    std::string_view value;
                    if (option == "blendu" || option == "blendv" || option == "cc" || option == "clamp")
                    {
                        Switch &target = option == "blendu"   ? map.blendu
                                         : option == "blendv" ? map.blendv
                                         : option == "cc"     ? map.cc
                                                              : map.clamp;
                        if (!required(option, value) ||
                            !on_off(map.keyword + " -" + std::string(option), value, target))
                        {
                            return false;
                        }
                    }
                    else if (option == "bm" || option == "boost" || option == "texres")
                    {
                        double amount = 0.0;
                        if (!required_number(option, amount))
                        {
                            return false;
                        }
                        (option == "bm" ? map.bm : option == "boost" ? map.boost : map.texres) = amount;
                    }
                    else if (option == "o" || option == "s" || option == "t")
                    {
                        std::array<double, 3> &values = option == "o"   ? map.offset
                                                        : option == "s" ? map.scale
                                                                        : map.turbulence;
                        size_t &count = option == "o" ? map.offsets : option == "s" ? map.scales : map.turbulences;
                        // A repeated option replaces the earlier one whole.
                        const double unstated = option == "s" ? 1.0 : 0.0;
                        values = { unstated, unstated, unstated };
                        count = 0;
                        if (!required_number(option, values[0]))
                        {
                            return false;
                        }
                        count = 1;
                        if (!optional_numbers(option, values.data(), 3, count))
                        {
                            return false;
                        }
                    }
                    else if (option == "mm")
                    {
                        if (!required_number(option, map.mm[0]) || !required_number(option, map.mm[1]))
                        {
                            return false;
                        }
                        map.mms = 2;
                    }
                    else if (option == "imfchan")
                    {
                        if (!required(option, value))
                        {
                            return false;
                        }
                        const char channel = static_cast<char>(std::tolower(static_cast<unsigned char>(value.front())));
                        if (value.size() != 1 || std::string_view("rgbmlz").find(channel) == std::string_view::npos)
                        {
                            return fail(
                                map.keyword + " -imfchan takes r, g, b, m, l or z, not '" + std::string(value) + "'"
                            );
                        }
                        map.imfchan = channel;
                    }
                    else if (option == "type")
                    {
                        constexpr std::array<std::string_view, 7> kProjections = {
                            "sphere", "cube_top", "cube_bottom", "cube_front", "cube_back", "cube_left", "cube_right",
                        };
                        if (!required(option, value))
                        {
                            return false;
                        }
                        if (std::find(kProjections.begin(), kProjections.end(), value) == kProjections.end())
                        {
                            return fail(map.keyword + " -type '" + std::string(value) + "' is not a projection");
                        }
                        map.type = std::string(value);
                    }
                    else if (option == "colorspace")
                    {
                        if (!required(option, value))
                        {
                            return false;
                        }
                        if (is_option(value))
                        {
                            return fail(
                                map.keyword + " -colorspace names no color space before '" + std::string(value) + "'"
                            );
                        }
                        map.colorspace = std::string(value);
                    }
                    else
                    {
                        // An option the specification does not list takes the tokens up to the
                        // next option, as ufbx reads them.
                        map.unknown.emplace_back(option);
                        while (i < last && !is_option(tokens[i].text))
                        {
                            i++;
                        }
                    }
                }
                // The file may start with '-', but not as an option the specification names.
                if (i >= tokens.size() ||
                    (i == last && is_option(tokens[i].text) &&
                     std::find(kOptions.begin(), kOptions.end(), tokens[i].text.substr(1)) != kOptions.end()))
                {
                    return fail(map.keyword + " names no file");
                }
                std::string_view file = trim(arguments.substr(tokens[i].offset));
                if (file.size() >= 2 && file.front() == '"' && file.back() == '"')
                {
                    file = file.substr(1, file.size() - 2);
                }
                if (trim(file).empty())
                {
                    return fail(map.keyword + " names no file");
                }
                map.file = std::string(file);
                material.maps.push_back(std::move(map));
                return true;
            }

            // The caller's library for the length of parse_mtl; the parser is never copied or stored.
            // NOLINTNEXTLINE(cppcoreguidelines-avoid-const-or-ref-data-members)
            MtlLibrary &out_;
            MtlMaterial orphan_; // takes the statements before the first newmtl
        };
    } // namespace

    bool parse_mtl(std::string_view text, MtlLibrary &out, std::string &error)
    {
        out = MtlLibrary{};
        if (!strip_byte_order_mark(text, "MTL", error))
        {
            return false;
        }
        MtlParser parser(out);
        Statements statements(text, 1, mtl_keeps_hash);
        std::string_view statement;
        uint64_t line = 0;
        while (statements.next(statement, line))
        {
            if (!parser.statement(statement, line))
            {
                error = "line " + std::to_string(line) + ": " + parser.error;
                return false;
            }
        }
        return true;
    }
} // namespace importer::obj

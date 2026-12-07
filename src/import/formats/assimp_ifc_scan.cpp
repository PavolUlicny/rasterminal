#include "src/import/formats/assimp_ifc_scan.h"

#include "src/import/formats/assimp_scan.h"
#include "src/platform/path.h"

#include <algorithm>
#include <array>
#include <cerrno>
#include <cctype>
#include <cmath>
#include <cstddef>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <functional>
#include <ios>
#include <iosfwd>
#include <iterator>
#include <map>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace importer::assimp
{
    namespace
    {
        // A STEP instance "#id=TYPE(arguments)" with its top-level arguments as written, whitespace
        // outside strings removed.
        struct StepInstance
        {
            std::string type;
            std::vector<std::string> arguments;
        };

        // An entity name ("#00014") as the number it is ("#14"), as Assimp's STEP reader reads
        // it; any other text unchanged.
        std::string step_id(std::string text)
        {
            if (text.size() < 2 || text.front() != '#' ||
                !std::all_of(
                    text.begin() + 1, text.end(),
                    [](char c) { return std::isdigit(static_cast<unsigned char>(c)) != 0; }
                ))
            {
                return text;
            }
            const size_t first = std::min(text.find_first_not_of('0', 1), text.size() - 1);
            return "#" + text.substr(first);
        }

        // The arguments of a STEP list, references among them as step_id gives them.
        std::vector<std::string> step_arguments(std::string_view list)
        {
            std::vector<std::string> out(1);
            int depth = 0;
            bool quoted = false;
            for (const char c : list)
            {
                if (!quoted && c == ',' && depth == 0)
                {
                    out.emplace_back();
                    continue;
                }
                if (c == '\'')
                {
                    quoted = !quoted;
                }
                else if (!quoted && c == '(')
                {
                    depth++;
                }
                else if (!quoted && c == ')')
                {
                    depth--;
                }
                out.back().push_back(c);
            }
            std::transform(out.begin(), out.end(), out.begin(), step_id);
            return out;
        }

        // Collects the DATA instances whose type `wanted` accepts, reading the file in pieces:
        // instances of other types, which can be large, are skipped unread.
        class StepScanner
        {
          public:
            using Wanted = bool (*)(const std::string &type);

            explicit StepScanner(Wanted wanted) : wanted_(wanted) {}

            void feed(std::string_view text)
            {
                for (const char c : text)
                {
                    step(c);
                }
            }

            std::map<std::string, StepInstance> &instances() { return instances_; }

          private:
            void step(char c)
            {
                if (comment_)
                {
                    comment_ = !star_ || c != '/';
                    star_ = c == '*';
                    return;
                }
                if (quoted_)
                {
                    quoted_ = c != '\'';
                    keep(c);
                    return;
                }
                if (slash_)
                {
                    slash_ = false;
                    if (c == '*')
                    {
                        comment_ = true;
                        star_ = false;
                        return;
                    }
                    keep('/');
                }
                if (c == '/')
                {
                    slash_ = true;
                    return;
                }
                if (c == ';')
                {
                    finish();
                    return;
                }
                if (c == '\'')
                {
                    quoted_ = true;
                }
                if (std::isspace(static_cast<unsigned char>(c)) == 0)
                {
                    keep(c);
                }
            }

            void keep(char c)
            {
                if (skipping_)
                {
                    return;
                }
                statement_.push_back(c);
                if (c != '(' || typed_)
                {
                    return;
                }
                // The type ends at the first parenthesis: "#12=IFCSIUNIT(".
                typed_ = true;
                const size_t equals = statement_.find('=');
                skipping_ = statement_.size() < 4 || statement_[0] != '#' || equals == std::string::npos ||
                            !wanted_(upper(statement_.substr(equals + 1, statement_.size() - equals - 2)));
                if (skipping_)
                {
                    statement_.clear();
                }
            }

            void finish()
            {
                if (!skipping_ && typed_ && statement_.back() == ')')
                {
                    const size_t equals = statement_.find('=');
                    const size_t open = statement_.find('(');
                    StepInstance instance;
                    instance.type = upper(statement_.substr(equals + 1, open - equals - 1));
                    instance.arguments =
                        step_arguments(std::string_view(statement_).substr(open + 1, statement_.size() - open - 2));
                    instances_[step_id(statement_.substr(0, equals))] = std::move(instance);
                }
                statement_.clear();
                typed_ = false;
                skipping_ = false;
            }

            static std::string upper(std::string text)
            {
                std::transform(
                    text.begin(), text.end(), text.begin(),
                    [](unsigned char c) { return static_cast<char>(std::toupper(c)); }
                );
                return text;
            }

            Wanted wanted_;
            std::map<std::string, StepInstance> instances_;
            std::string statement_;
            bool typed_ = false;
            bool skipping_ = false;
            bool quoted_ = false;
            bool comment_ = false;
            bool slash_ = false;
            bool star_ = false;
        };

        // The factor of an IFC SI prefix, "$" for none; 0 for an unknown one.
        double si_prefix(const std::string &prefix)
        {
            static constexpr std::array<std::pair<std::string_view, double>, 17> kPrefixes = { {
                { "$", 1.0 },
                { ".EXA.", 1e18 },
                { ".PETA.", 1e15 },
                { ".TERA.", 1e12 },
                { ".GIGA.", 1e9 },
                { ".MEGA.", 1e6 },
                { ".KILO.", 1e3 },
                { ".HECTO.", 1e2 },
                { ".DECA.", 1e1 },
                { ".DECI.", 1e-1 },
                { ".CENTI.", 1e-2 },
                { ".MILLI.", 1e-3 },
                { ".MICRO.", 1e-6 },
                { ".NANO.", 1e-9 },
                { ".PICO.", 1e-12 },
                { ".FEMTO.", 1e-15 },
                { ".ATTO.", 1e-18 },
            } };
            // An index, since std::array's iterator is a pointer only in some standard libraries.
            const auto index = static_cast<size_t>(std::distance(
                kPrefixes.begin(),
                std::find_if(
                    kPrefixes.begin(), kPrefixes.end(), [&prefix](const auto &entry) { return entry.first == prefix; }
                )
            ));
            return index < kPrefixes.size() ? kPrefixes.at(index).second : 0.0;
        }

        // The meters in one IFC length unit: an SI unit with its prefix, or a conversion-based
        // unit through its measure. 0 when `id` names no length unit that resolves.
        double ifc_unit_meters(const std::map<std::string, StepInstance> &instances, std::string id)
        {
            // A conversion-based unit is defined through another length unit. The chain is
            // bounded, so a cycle ends.
            double factor = 1.0;
            for (int link = 0; link < 8; link++)
            {
                const auto found = instances.find(id);
                if (found == instances.end())
                {
                    return 0.0;
                }
                const StepInstance &unit = found->second;
                if (unit.arguments.size() < 4 || unit.arguments[1] != ".LENGTHUNIT.")
                {
                    return 0.0;
                }
                if (unit.type == "IFCSIUNIT")
                {
                    return unit.arguments[3] == ".METRE." ? factor * si_prefix(unit.arguments[2]) : 0.0;
                }
                if (unit.type != "IFCCONVERSIONBASEDUNIT" && unit.type != "IFCCONVERSIONBASEDUNITWITHOFFSET")
                {
                    return 0.0;
                }
                const auto measure = instances.find(unit.arguments[3]);
                if (measure == instances.end() || measure->second.type != "IFCMEASUREWITHUNIT" ||
                    measure->second.arguments.size() != 2)
                {
                    return 0.0;
                }
                // The value is typed, "IFCLENGTHMEASURE(0.3048)", or a bare number.
                std::string value = measure->second.arguments[0];
                if (const size_t open = value.find('('); open != std::string::npos && value.back() == ')')
                {
                    value = value.substr(open + 1, value.size() - open - 2);
                }
                char *end = nullptr;
                errno = 0;
                const double step = std::strtod(value.c_str(), &end);
                if (errno != 0 || value.empty() || end != value.c_str() + value.size() || !std::isfinite(step) ||
                    step <= 0.0)
                {
                    return 0.0;
                }
                factor *= step;
                id = measure->second.arguments[1];
            }
            return 0.0;
        }
    } // namespace

    double ifc_meters_per_unit(const std::string &path)
    {
        StepScanner scanner(
            [](const std::string &type)
            {
                return type == "IFCPROJECT" || type == "IFCUNITASSIGNMENT" || type == "IFCSIUNIT" ||
                       type == "IFCCONVERSIONBASEDUNIT" || type == "IFCCONVERSIONBASEDUNITWITHOFFSET" ||
                       type == "IFCMEASUREWITHUNIT";
            }
        );
        if (lower_extension(path) == ".ifczip")
        {
            scanner.feed(zip_entry_where(path, [](std::string_view) { return true; }));
        }
        else
        {
            std::ifstream in(platform::utf8_path(path), std::ios::binary);
            std::string chunk(size_t{ 1 } << 20U, '\0');
            while (in.read(chunk.data(), static_cast<std::streamsize>(chunk.size())) || in.gcount() > 0)
            {
                scanner.feed(std::string_view(chunk.data(), static_cast<size_t>(in.gcount())));
            }
        }
        const std::map<std::string, StepInstance> &instances = scanner.instances();

        // IfcProject's ninth attribute is UnitsInContext, the same in IFC2x3 and IFC4.
        const auto project = std::find_if(
            instances.begin(), instances.end(), [](const auto &entry) { return entry.second.type == "IFCPROJECT"; }
        );
        if (project == instances.end() || project->second.arguments.size() < 9)
        {
            return 0.0;
        }
        const auto assignment = instances.find(project->second.arguments[8]);
        if (assignment == instances.end() || assignment->second.type != "IFCUNITASSIGNMENT" ||
            assignment->second.arguments.size() != 1)
        {
            return 0.0;
        }
        const std::string &list = assignment->second.arguments[0];
        if (list.size() < 2 || list.front() != '(' || list.back() != ')')
        {
            return 0.0;
        }
        double meters = 0.0;
        size_t length_units = 0;
        for (const std::string &unit : step_arguments(std::string_view(list).substr(1, list.size() - 2)))
        {
            const auto found = instances.find(unit);
            if (found != instances.end() && found->second.arguments.size() > 1 &&
                found->second.arguments[1] == ".LENGTHUNIT.")
            {
                length_units++;
                meters = ifc_unit_meters(instances, unit);
            }
        }
        return length_units == 1 ? meters : 0.0;
    }
} // namespace importer::assimp

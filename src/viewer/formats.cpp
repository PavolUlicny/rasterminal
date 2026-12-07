#include "src/viewer/formats.h"

#include "src/import/registry.h"

#include <algorithm>
#include <cstddef>
#include <functional>
#include <numeric>
#include <set>
#include <span>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace viewer
{
    namespace
    {
        constexpr size_t WIDTH = 80;
        constexpr std::string_view INDENT = "  ";
        constexpr size_t GAP = 2;

        struct Row
        {
            std::string name;
            std::vector<std::string> extensions;
        };

        // The equirectangular images importer::decode_image reads, in name order. Left out: KTX2
        // and DDS, GPU containers that usually hold cube maps or block-compressed mip chains rather
        // than one equirectangular image; GIF, whose 256-color palette bands a sky; PSD, an
        // authoring format of which stb_image reads only the merged image; and Softimage PIC, a
        // legacy render format.
        std::vector<Row> environment_rows()
        {
            return {
                { "BMP", { ".bmp" } },     { "JPEG", { ".jpeg", ".jpg" } }, { "Netpbm", { ".pgm", ".pnm", ".ppm" } },
                { "OpenEXR", { ".exr" } }, { "PNG", { ".png" } },           { "Radiance HDR", { ".hdr" } },
                { "TGA", { ".tga" } },     { "WebP", { ".webp" } },
            };
        }

        char ascii_lower(char c)
        {
            return c >= 'A' && c <= 'Z' ? static_cast<char>(c - 'A' + 'a') : c;
        }

        bool name_less(const Row &a, const Row &b)
        {
            return std::ranges::lexicographical_compare(
                a.name, b.name, [](char x, char y) { return ascii_lower(x) < ascii_lower(y); }
            );
        }

        std::vector<Row> model_rows()
        {
            const importer::HandlerTable table = importer::builtin_handlers();
            std::vector<Row> rows;
            std::set<std::string, std::less<>> claimed;
            for (const importer::FormatHandler &handler : std::span(table.data, table.size))
            {
                Row row{ .name = handler.name, .extensions = {} };
                for (const char *extension : handler.extensions)
                {
                    row.extensions.emplace_back(extension);
                    claimed.emplace(extension);
                }
                std::ranges::sort(row.extensions);
                rows.push_back(std::move(row));
            }
            std::ranges::sort(rows, name_less);
            if (table.fallback != nullptr)
            {
                Row assimp{ .name = table.fallback->name, .extensions = {} };
                for (std::string &extension : importer::assimp_extensions())
                {
                    if (!claimed.contains(extension))
                    {
                        assimp.extensions.push_back(std::move(extension));
                    }
                }
                if (!assimp.extensions.empty())
                {
                    rows.push_back(std::move(assimp));
                }
            }
            return rows;
        }

        void append_section(std::string &out, std::string_view heading, const std::vector<Row> &rows, size_t column)
        {
            out += heading;
            out += ":\n";
            for (const Row &row : rows)
            {
                out += INDENT;
                out += row.name;
                out.append(column - INDENT.size() - row.name.size(), ' ');
                size_t at = column;
                bool first = true;
                for (const std::string &extension : row.extensions)
                {
                    if (!first && at + 1 + extension.size() > WIDTH)
                    {
                        out += '\n';
                        out.append(column, ' ');
                        at = column;
                        first = true;
                    }
                    if (!first)
                    {
                        out += ' ';
                        ++at;
                    }
                    out += extension;
                    at += extension.size();
                    first = false;
                }
                out += '\n';
            }
        }
    } // namespace

    std::string formats_text()
    {
        const std::vector<Row> models = model_rows();
        const std::vector<Row> environments = environment_rows();
        const auto widest = [](size_t width, const Row &row) { return std::max(width, row.name.size()); };
        const size_t name_width = std::accumulate(
            environments.begin(), environments.end(),
            std::accumulate(models.begin(), models.end(), size_t{ 0 }, widest), widest
        );
        const size_t column = INDENT.size() + name_width + GAP;
        std::string out;
        append_section(out, "Models", models, column);
        out += '\n';
        append_section(out, "Environment images", environments, column);
        return out;
    }
} // namespace viewer

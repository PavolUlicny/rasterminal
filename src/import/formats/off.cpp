#include "src/import/formats/formats.h"

#include "src/import/bounds.h"
#include "src/import/context.h"
#include "src/import/numbers.h"
#include "src/import/resources.h"
#include "src/import/triangulate.h"
#include "src/math/linalg.h"
#include "src/scene/attributes.h"
#include "src/scene/scene.h"
#include "src/scene/types.h"

#include <algorithm>
#include <array>
#include <charconv>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <span>
#include <string>
#include <string_view>
#include <system_error>
#include <utility>
#include <vector>

// Geomview's text OFF (http://www.geomview.org/docs/html/OFF.html) with the variations other
// programs write.
namespace importer
{
    namespace
    {
        constexpr std::string_view kUtf8Bom = "\xEF\xBB\xBF";
        constexpr const char *kBadNumbers = "too few numbers, or not numbers";
        constexpr const char *kBadColor = "a color is 3 or 4 integers 0..255 or 3 or 4 numbers 0..1";
        // What Geomview gives the uncolored faces of a model that colors others.
        constexpr vec4 kUncolored = { 0.666f, 0.666f, 0.666f, 1.0f };

        // The text as tokens. Colors run to the end of their line, so line ends show where asked.
        class Tokens
        {
          public:
            explicit Tokens(std::string_view text) : text_(text) {}

            // The next token on this line or a later one. Empty at the end of the file.
            std::string_view next()
            {
                while (at_ < text_.size() && (is_space(text_[at_]) || text_[at_] == '#'))
                {
                    at_ = text_[at_] == '#' ? line_end() : at_ + 1;
                }
                return take();
            }

            // The next token before the line or its comment ends, else empty.
            std::string_view next_on_line()
            {
                while (at_ < text_.size() && is_space(text_[at_]) && !is_line_end(text_[at_]))
                {
                    ++at_;
                }
                return take();
            }

            // Replaces `fields` with the tokens left on this line.
            void rest_of_line(std::vector<std::string_view> &fields)
            {
                fields.clear();
                for (std::string_view token = next_on_line(); !token.empty(); token = next_on_line())
                {
                    fields.push_back(token);
                }
            }

          private:
            static bool is_line_end(char c) { return c == '\n' || c == '\r'; }
            static bool is_space(char c) { return c == ' ' || (c >= '\t' && c <= '\r'); }

            [[nodiscard]] size_t line_end() const { return std::min(text_.find_first_of("\r\n", at_), text_.size()); }

            std::string_view take()
            {
                const size_t start = at_;
                while (at_ < text_.size() && !is_space(text_[at_]) && text_[at_] != '#')
                {
                    ++at_;
                }
                return text_.substr(start, at_ - start);
            }

            std::string_view text_;
            size_t at_ = 0;
        };

        bool is_integer(std::string_view token)
        {
            token.remove_prefix(token.starts_with('-') || token.starts_with('+') ? 1 : 0);
            return !token.empty() && token.find_first_not_of("0123456789") == std::string_view::npos;
        }

        bool parse_count(std::string_view token, uint64_t &out)
        {
            const auto [end, error] = std::from_chars(token.data(), token.data() + token.size(), out);
            return !token.empty() && error == std::errc{} && end == token.data() + token.size();
        }

        // Fills `out` from the first fields, one number each.
        bool parse_numbers(std::span<const std::string_view> fields, std::span<double> out)
        {
            for (size_t i = 0; i < out.size(); ++i)
            {
                if (parse_decimal(fields[i], out[i]) != Parsed::Number)
                {
                    return false;
                }
            }
            return true;
        }

        // What each vertex line holds after its coordinates.
        struct Layout
        {
            size_t coordinates = 3; // without the homogeneous one
            bool homogeneous = false;
            bool normals = false;
            bool colors = false;
            bool colors_first = false; // MeshLab's NCOFF writes colors before normals, Geomview's CNOFF after
            bool texcoords = false;
            bool dimensioned = false;
        };

        // Reads [ST][C][N][4][n]OFF, the first three in any order, and gives what follows it in the
        // token. False when the token is no keyword.
        bool read_keyword(std::string_view token, Layout &layout, std::string_view &rest)
        {
            Layout read;
            for (;;)
            {
                if (token.starts_with("ST"))
                {
                    read.texcoords = true;
                    token.remove_prefix(2);
                    continue;
                }
                if (token.starts_with('C'))
                {
                    read.colors = true;
                    read.colors_first = read.normals;
                }
                else if (token.starts_with('N'))
                {
                    read.normals = true;
                }
                else
                {
                    break;
                }
                token.remove_prefix(1);
            }
            if (token.starts_with('4'))
            {
                read.homogeneous = true;
                token.remove_prefix(1);
            }
            if (token.starts_with('n'))
            {
                read.dimensioned = true;
                token.remove_prefix(1);
            }
            if (!token.starts_with("OFF"))
            {
                return false;
            }
            layout = read;
            rest = token.substr(3);
            return true;
        }

        struct Color
        {
            enum class Form : uint8_t
            {
                None,
                Bytes,
                Unit,
                Either, // integers 0 and 1, which printf's %g also writes for 0.0 and 1.0
            };

            vec4 rgba{ 0.0f, 0.0f, 0.0f, 1.0f };
            Form form = Form::None;
            bool has_alpha = false;
        };

        // False when the fields are no color. An index into Geomview's own colormap gives none.
        bool read_color(std::span<const std::string_view> fields, Color &out)
        {
            const bool integers = std::ranges::all_of(fields, is_integer);
            if (fields.empty() || (fields.size() == 1 && integers))
            {
                return true;
            }
            std::array<double, 4> values = { 0.0, 0.0, 0.0, 1.0 };
            if ((fields.size() != 3 && fields.size() != 4) ||
                !parse_numbers(fields, std::span(values).first(fields.size())))
            {
                return false;
            }
            const auto [low, high] = std::ranges::minmax(values);
            if (low < 0.0 || high > (integers ? 255.0 : 1.0))
            {
                return false;
            }
            out.form = !integers ? Color::Form::Unit : (high > 1.0 ? Color::Form::Bytes : Color::Form::Either);
            out.has_alpha = fields.size() == 4;
            out.rgba = { static_cast<float>(values[0]), static_cast<float>(values[1]), static_cast<float>(values[2]),
                         static_cast<float>(values[3]) };
            return true;
        }

        vec4 unit_color(const Color &color, bool unit_file)
        {
            if (color.form == Color::Form::Unit || (color.form == Color::Form::Either && unit_file))
            {
                return color.rgba;
            }
            const vec4 &c = color.rgba;
            return { c.x / 255.0f, c.y / 255.0f, c.z / 255.0f, color.has_alpha ? c.w / 255.0f : 1.0f };
        }

        struct File
        {
            Layout layout;
            std::vector<scene::dvec3> positions;
            std::vector<vec3> normals;
            std::vector<vec2> uvs;
            std::vector<Color> vertex_colors;
            std::vector<uint32_t> corners; // of all faces, one after another
            std::vector<uint32_t> sizes;   // corners per face
            std::vector<Color> face_colors;
            bool indexed_faces = false;
        };

        // What is wrong with the vertex, or null.
        const char *read_vertex(std::span<const std::string_view> fields, File &file)
        {
            const Layout &layout = file.layout;
            const size_t position = layout.coordinates + (layout.homogeneous ? 1 : 0);
            const size_t normal = layout.normals ? 3 : 0;
            const size_t texcoord = layout.texcoords ? 2 : 0;
            if (fields.size() < position + normal + texcoord)
            {
                return kBadNumbers;
            }
            std::array<double, 4> p = { 0.0, 0.0, 0.0, 1.0 };
            if (!parse_numbers(fields, std::span(p).first(layout.coordinates)) ||
                (layout.homogeneous && !parse_numbers(fields.subspan(layout.coordinates), std::span(p).subspan(3, 1))))
            {
                return kBadNumbers;
            }
            file.positions.push_back({ p[0] / p[3], p[1] / p[3], p[2] / p[3] });

            // Without the C keyword the numbers past the others mean nothing.
            const size_t color = layout.colors ? fields.size() - position - normal - texcoord : 0;
            fields = fields.subspan(position);
            const std::span<const std::string_view> color_fields =
                fields.subspan(layout.colors_first ? 0 : normal, color);
            if (layout.normals)
            {
                std::array<double, 3> n{};
                if (!parse_numbers(fields.subspan(layout.colors_first ? color : 0), n))
                {
                    return kBadNumbers;
                }
                file.normals.emplace_back(static_cast<float>(n[0]), static_cast<float>(n[1]), static_cast<float>(n[2]));
            }
            if (layout.texcoords)
            {
                std::array<double, 2> uv{};
                if (!parse_numbers(fields.subspan(normal + color), uv))
                {
                    return kBadNumbers;
                }
                file.uvs.emplace_back(static_cast<float>(uv[0]), static_cast<float>(uv[1]));
            }
            if (layout.colors && !read_color(color_fields, file.vertex_colors.emplace_back()))
            {
                return kBadColor;
            }
            return nullptr;
        }

        bool read_header(Tokens &tokens, Layout &layout, uint64_t &vertices, uint64_t &faces, ImportContext &ctx)
        {
            std::string_view token = tokens.next();
            std::string_view rest;
            if (read_keyword(token, layout, rest))
            {
                token = rest.empty() ? tokens.next() : rest;
                if (token == "BINARY")
                {
                    ctx.fail("binary OFF files are not supported");
                    return false;
                }
            }
            if (layout.dimensioned)
            {
                uint64_t dimensions = 0;
                if (!parse_count(token, dimensions) || dimensions == 0 || dimensions > 3)
                {
                    ctx.fail("OFF vertices have '" + std::string(token) + "' coordinates, not 1 to 3");
                    return false;
                }
                layout.coordinates = static_cast<size_t>(dimensions);
                token = tokens.next();
            }
            if (!parse_count(token, vertices) || !parse_count(tokens.next(), faces))
            {
                ctx.fail("not an OFF file: no vertex and face counts at its start");
                return false;
            }
            // The edge count means nothing, and some writers leave it out. A vertex has all its
            // numbers on one line, so an integer alone on the next line is the edge count.
            if (tokens.next_on_line().empty() && layout.coordinates > 1)
            {
                Tokens ahead = tokens;
                uint64_t edges = 0;
                if (parse_count(ahead.next(), edges) && ahead.next_on_line().empty())
                {
                    tokens = ahead;
                }
            }
            return true;
        }

        bool read_text(std::string_view text, File &file, ImportContext &ctx)
        {
            text.remove_prefix(text.starts_with(kUtf8Bom) ? kUtf8Bom.size() : 0);
            Tokens tokens(text);
            uint64_t vertex_count = 0;
            uint64_t face_count = 0;
            if (!read_header(tokens, file.layout, vertex_count, face_count, ctx))
            {
                return false;
            }
            if (vertex_count == 0)
            {
                ctx.fail("OFF has no vertices");
                return false;
            }
            // A vertex or face is at least a digit and a line end, but for the last.
            const uint64_t most = (uint64_t{ text.size() } + 1) / 2;
            if (vertex_count > most || face_count > most - vertex_count ||
                vertex_count > std::numeric_limits<uint32_t>::max())
            {
                ctx.fail(
                    "OFF declares " + std::to_string(vertex_count) + " vertices and " + std::to_string(face_count) +
                    " faces, more than the file holds"
                );
                return false;
            }

            std::vector<std::string_view> fields;
            file.positions.reserve(static_cast<size_t>(vertex_count));
            for (uint64_t v = 0; v < vertex_count; ++v)
            {
                const std::string_view first = tokens.next();
                tokens.rest_of_line(fields);
                fields.insert(fields.begin(), first);
                if (const char *problem = read_vertex(fields, file); problem != nullptr)
                {
                    ctx.fail("OFF vertex " + std::to_string(v) + ": " + problem);
                    return false;
                }
            }
            file.sizes.reserve(static_cast<size_t>(face_count));
            for (uint64_t f = 0; f < face_count; ++f)
            {
                uint64_t size = 0;
                bool whole = parse_count(tokens.next(), size) && size <= text.size();
                for (uint64_t k = 0; k < size && whole; ++k)
                {
                    uint64_t corner = 0;
                    whole = parse_count(tokens.next(), corner);
                    if (whole && corner >= vertex_count)
                    {
                        ctx.fail(
                            "OFF face " + std::to_string(f) + ": vertex " + std::to_string(corner) +
                            " out of range, the file has " + std::to_string(vertex_count)
                        );
                        return false;
                    }
                    file.corners.push_back(static_cast<uint32_t>(corner));
                }
                if (!whole)
                {
                    ctx.fail("OFF face " + std::to_string(f) + " is not a corner count and that many vertices");
                    return false;
                }
                file.sizes.push_back(static_cast<uint32_t>(size));
                tokens.rest_of_line(fields);
                if (!read_color(fields, file.face_colors.emplace_back()))
                {
                    ctx.fail("OFF face " + std::to_string(f) + ": " + kBadColor);
                    return false;
                }
                file.indexed_faces =
                    file.indexed_faces || (!fields.empty() && file.face_colors.back().form == Color::Form::None);
            }
            return true;
        }

        // The file's vertices about `origin`, without the colors. A vertex no face uses gets a zero
        // position: the origin ignores it, so its offset may not fit a float.
        scene::VertexData vertices_of(File &file, const VertexUse &use, const scene::dvec3 &origin)
        {
            scene::VertexData out;
            out.positions.resize(file.positions.size());
            for (size_t v = 0; v < file.positions.size(); ++v)
            {
                if (use.used(v))
                {
                    const scene::dvec3 &p = file.positions[v];
                    out.positions[v] = { static_cast<float>(p.x - origin.x), static_cast<float>(p.y - origin.y),
                                         static_cast<float>(p.z - origin.z) };
                }
            }
            out.normals = std::move(file.normals);
            if (!file.uvs.empty())
            {
                out.uvs.push_back({ "", std::move(file.uvs) });
            }
            return out;
        }

        void read_colors(const File &file, scene::VertexData &vertices, std::vector<vec4> &faces, ImportContext &ctx)
        {
            const auto has_form = [](Color::Form form) { return [form](const Color &c) { return c.form == form; }; };
            const bool unit_file = std::ranges::any_of(file.vertex_colors, has_form(Color::Form::Unit)) ||
                                   std::ranges::any_of(file.face_colors, has_form(Color::Form::Unit));
            const auto unit = [unit_file](const Color &c)
            { return c.form == Color::Form::None ? kUncolored : unit_color(c, unit_file); };
            if (std::ranges::any_of(file.vertex_colors, has_form(Color::Form::None)))
            {
                ctx.diagnostics.note("OFF: colormap-indexed or missing vertex colors dropped");
            }
            else if (!file.vertex_colors.empty())
            {
                scene::ColorSet &set = vertices.colors.emplace_back();
                set.values.resize(file.vertex_colors.size());
                std::ranges::transform(file.vertex_colors, set.values.begin(), unit);
            }
            if (file.indexed_faces)
            {
                ctx.diagnostics.note("OFF: colormap-indexed face colors dropped");
            }
            if (!std::ranges::all_of(file.face_colors, has_form(Color::Form::None)))
            {
                faces.resize(file.face_colors.size());
                std::ranges::transform(file.face_colors, faces.begin(), unit);
            }
        }

        // The faces of the topology that `size` corners make: points, lines, or triangles for 3 and more.
        void add_face(
            scene::Primitive &out,
            std::span<const uint32_t> corners,
            const std::vector<vec3> &positions,
            PolygonTriangulator &triangulator
        )
        {
            if (corners.size() <= 3)
            {
                out.indices.insert(out.indices.end(), corners.begin(), corners.end());
                return;
            }
            std::vector<vec3> polygon(corners.size());
            std::ranges::transform(corners, polygon.begin(), [&](uint32_t v) { return positions[v]; });
            std::vector<uint32_t> triangles;
            triangulator.triangulate(polygon.data(), polygon.size(), triangles);
            for (const uint32_t corner : triangles)
            {
                out.indices.push_back(corners[corner]);
            }
        }
    } // namespace

    bool load_off(ImportContext &ctx, scene::Scene &out)
    {
        std::vector<uint8_t> bytes;
        if (!read_file(ctx.path, bytes))
        {
            ctx.fail("could not read the file");
            return false;
        }
        File file;
        // NOLINTNEXTLINE(cppcoreguidelines-pro-type-reinterpret-cast): char view of the same bytes
        if (!read_text({ reinterpret_cast<const char *>(bytes.data()), bytes.size() }, file, ctx))
        {
            return false;
        }

        const auto position = [&](size_t v) { return file.positions[v]; };
        VertexUse use(file.positions.size());
        size_t corner = 0;
        for (const uint32_t size : file.sizes)
        {
            use.add(size, [&](size_t k) { return file.corners[corner + k]; }, position);
            corner += size;
        }
        // A file without faces is a point cloud.
        if (file.sizes.empty())
        {
            use.add_all();
        }
        const BoundsCenter bounds = use.bounds(position);
        if (!bounds.fits_float())
        {
            ctx.fail("OFF vertex positions span more than float range");
            return false;
        }

        scene::Mesh mesh;
        mesh.origin = bounds.center();
        scene::VertexData vertices = vertices_of(file, use, mesh.origin);
        std::vector<vec4> face_colors;
        read_colors(file, vertices, face_colors, ctx);

        std::array<scene::Primitive, 3> parts; // by corners per face: 1, 2, more
        parts[0].topology = scene::Topology::Points;
        parts[1].topology = scene::Topology::Lines;
        const bool polygons = std::ranges::any_of(file.sizes, [](uint32_t size) { return size > 3; });
        PolygonTriangulator triangulator;
        size_t first = 0;
        for (size_t f = 0; f < file.sizes.size(); ++f)
        {
            const uint32_t size = file.sizes[f];
            if (size == 0)
            {
                continue;
            }
            scene::Primitive &part = parts[std::min(size, 3U) - 1];
            add_face(part, std::span(file.corners).subspan(first, size), vertices.positions, triangulator);
            first += size;
            if (size >= 3 && polygons)
            {
                part.polygon_sizes.push_back(size);
            }
            if (!face_colors.empty())
            {
                part.faces.colors.push_back(face_colors[f]);
            }
        }
        for (scene::Primitive &part : parts)
        {
            const bool cloud = file.sizes.empty() && part.topology == scene::Topology::Points;
            if (part.indices.empty() && !cloud)
            {
                continue;
            }
            part.vertices = vertices;
            for (scene::ColorSet &set : part.vertices.colors)
            {
                const auto translucent = [&set](uint32_t v) { return set.values[v].w < 1.0f; };
                set.has_alpha = cloud ? std::ranges::any_of(set.values, [](const vec4 &c) { return c.w < 1.0f; })
                                      : std::ranges::any_of(part.indices, translucent);
            }
            mesh.primitives.push_back(std::move(part));
        }
        if (mesh.primitives.empty())
        {
            ctx.fail("OFF has only faces without corners");
            return false;
        }

        out.meshes.push_back(std::move(mesh));
        scene::Node node;
        node.mesh = 0;
        out.nodes.push_back(std::move(node));
        scene::SceneRoot root;
        root.nodes.push_back(0);
        out.scenes.push_back(std::move(root));
        out.default_scene = 0;
        out.source.format = "OFF";
        return true;
    }
} // namespace importer

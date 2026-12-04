#include "src/import/formats/formats.h"

#include "src/import/byte_reader.h"
#include "src/import/context.h"
#include "src/import/numbers.h"
#include "src/math/linalg.h"
#include "src/platform/file.h"
#include "src/scene/scene.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <limits>
#include <memory>
#include <optional>
#include <string>
#include <string_view>
#include <unordered_map>
#include <utility>
#include <vector>

namespace importer
{
    namespace
    {
        constexpr size_t kHeaderBytes = 80;
        constexpr uint64_t kBinaryPreambleBytes = 84;
        constexpr uint64_t kRecordBytes = 50;
        constexpr size_t kRecordsPerChunk = 4096;
        constexpr size_t kAsciiChunkBytes = size_t{ 64 } * 1024;
        constexpr size_t kMaxAsciiLineBytes = size_t{ 64 } * 1024;
        // Indices are uint32_t and UINT32_MAX stays reserved for NONE.
        constexpr size_t kMaxVertices = std::numeric_limits<uint32_t>::max() - 1;

        constexpr std::string_view kUtf8Bom = "\xEF\xBB\xBF";

        // The whitespace within a line.
        constexpr bool is_separator(char c) noexcept
        {
            return c == ' ' || c == '\t' || c == '\v' || c == '\f';
        }

        // LF, CRLF and the old Macintosh CR all end a line.
        constexpr bool is_line_end(char c) noexcept
        {
            return c == '\n' || c == '\r';
        }

        // Whether text can hold this byte; 0x80 and up may be part of a UTF-8 solid name.
        constexpr bool is_text_byte(uint8_t byte) noexcept
        {
            return (byte >= 0x20U && byte != 0x7FU) || (byte >= 0x09U && byte <= 0x0DU);
        }

        // DOS text tools end a file with ^Z, and some writers pad one with zero bytes.
        constexpr bool is_padding_byte(uint8_t byte) noexcept
        {
            return byte == 0x00U || byte == 0x1AU;
        }

        struct PositionKey
        {
            uint32_t x = 0;
            uint32_t y = 0;
            uint32_t z = 0;

            bool operator==(const PositionKey &other) const noexcept
            {
                return x == other.x && y == other.y && z == other.z;
            }
        };

        struct PositionKeyHash
        {
            size_t operator()(const PositionKey &key) const noexcept
            {
                size_t hash = key.x;
                hash ^= static_cast<size_t>(key.y) + 0x9E3779B9U + (hash << 6U) + (hash >> 2U);
                hash ^= static_cast<size_t>(key.z) + 0x9E3779B9U + (hash << 6U) + (hash >> 2U);
                return hash;
            }
        };

        uint32_t float_bits(float value) noexcept
        {
            if (value == 0.0f)
            {
                return 0; // +0 and -0 are one position.
            }
            uint32_t bits = 0;
            std::memcpy(&bits, &value, sizeof(bits));
            return bits;
        }

        // One STL solid. Positions are shared by exact coordinates; triangles stay in file order.
        struct SolidBuilder
        {
            scene::Primitive primitive;
            std::unordered_map<PositionKey, uint32_t, PositionKeyHash> by_position;

            bool vertex_index(const vec3 &position, uint32_t &index, ImportContext &ctx)
            {
                const PositionKey key{ float_bits(position.x), float_bits(position.y), float_bits(position.z) };
                const auto found = by_position.find(key);
                if (found != by_position.end())
                {
                    index = found->second;
                    return true;
                }
                if (primitive.vertices.positions.size() >= kMaxVertices)
                {
                    ctx.fail("STL holds too many vertices");
                    return false;
                }
                index = static_cast<uint32_t>(primitive.vertices.positions.size());
                primitive.vertices.positions.push_back(position);
                by_position.emplace(key, index);
                return true;
            }
        };

        bool
        add_triangle(SolidBuilder &solid, const vec3 &normal, const std::array<vec3, 3> &corners, ImportContext &ctx)
        {
            if (solid.primitive.indices.size() > std::numeric_limits<size_t>::max() - 3)
            {
                ctx.fail("STL holds too many triangles");
                return false;
            }
            std::array<uint32_t, 3> indices{};
            for (size_t corner = 0; corner < corners.size(); corner++)
            {
                if (!solid.vertex_index(corners[corner], indices[corner], ctx))
                {
                    return false;
                }
            }
            solid.primitive.faces.normals.push_back(normal);
            solid.primitive.indices.push_back(indices[0]);
            solid.primitive.indices.push_back(indices[1]);
            solid.primitive.indices.push_back(indices[2]);
            return true;
        }

        vec4 color_from_viscam_attribute(uint16_t attribute) noexcept
        {
            constexpr float SCALE = 1.0f / 31.0f;
            const uint32_t bits = attribute;
            return { static_cast<float>((bits >> 10U) & 0x1FU) * SCALE,
                     static_cast<float>((bits >> 5U) & 0x1FU) * SCALE, static_cast<float>(bits & 0x1FU) * SCALE, 1.0f };
        }

        vec4 color_from_magics_attribute(uint16_t attribute) noexcept
        {
            constexpr float SCALE = 1.0f / 31.0f;
            const uint32_t bits = attribute;
            return { static_cast<float>(bits & 0x1FU) * SCALE, static_cast<float>((bits >> 5U) & 0x1FU) * SCALE,
                     static_cast<float>((bits >> 10U) & 0x1FU) * SCALE, 1.0f };
        }

        constexpr vec4 kWhite = { 1.0f, 1.0f, 1.0f, 1.0f };

        bool finish_scene(
            scene::Scene &out,
            std::vector<SolidBuilder> &solids,
            const std::string &root_name,
            const char *encoding,
            ImportContext &ctx
        )
        {
            scene::Mesh mesh;
            for (SolidBuilder &solid : solids)
            {
                if (!solid.primitive.indices.empty())
                {
                    mesh.primitives.push_back(std::move(solid.primitive));
                }
            }
            if (mesh.primitives.empty())
            {
                ctx.fail("no triangles");
                return false;
            }

            out.meshes.push_back(std::move(mesh));

            scene::Node node;
            node.name = root_name;
            node.mesh = 0;
            // STL states no up axis; Z-up is the convention of the CAD and 3D printing tools that
            // write it.
            node.local.trs.rotation = { -std::sqrt(0.5), 0.0, 0.0, std::sqrt(0.5) };
            out.nodes.push_back(std::move(node));

            scene::SceneRoot root;
            root.nodes.push_back(0);
            out.scenes.push_back(std::move(root));
            out.default_scene = 0;

            out.source.format = "STL";
            out.source.handedness = scene::Handedness::Right; // facets follow the right-hand rule
            out.extras.properties.push_back({ "encoding", encoding });
            return true;
        }

        bool parse_binary(
            std::FILE *file,
            const uint8_t *header,
            size_t header_size,
            uint32_t triangle_count,
            scene::Scene &out,
            ImportContext &ctx
        )
        {
            if (std::fseek(file, static_cast<long>(kBinaryPreambleBytes), SEEK_SET) != 0)
            {
                ctx.fail("could not seek to the binary STL records");
                return false;
            }

            std::array<uint8_t, 4> magics = {};
            bool has_magics = false;
            for (size_t i = 0; i + 10 <= header_size; i++)
            {
                if (std::memcmp(header + i, "COLOR=", 6) == 0)
                {
                    magics = { header[i + 6], header[i + 7], header[i + 8], header[i + 9] };
                    has_magics = true;
                    break;
                }
            }
            constexpr float BYTE_SCALE = 1.0f / 255.0f;
            const vec4 magics_default = { static_cast<float>(magics[0]) * BYTE_SCALE,
                                          static_cast<float>(magics[1]) * BYTE_SCALE,
                                          static_cast<float>(magics[2]) * BYTE_SCALE,
                                          static_cast<float>(magics[3]) * BYTE_SCALE };

            std::vector<SolidBuilder> solids(1);
            scene::Primitive &primitive = solids[0].primitive;
            size_t index_count = 0;
            if (!checked_mul(static_cast<size_t>(triangle_count), 3, index_count))
            {
                ctx.fail("STL holds too many triangles");
                return false;
            }
            primitive.indices.reserve(index_count);
            primitive.faces.normals.reserve(triangle_count);

            std::vector<uint8_t> chunk(kRecordsPerChunk * kRecordBytes);
            bool viscam_colors_started = false;
            uint32_t remaining = triangle_count;
            while (remaining > 0)
            {
                const size_t records = std::min<size_t>(remaining, kRecordsPerChunk);
                const size_t bytes = records * kRecordBytes;
                if (std::fread(chunk.data(), 1, bytes, file) != bytes)
                {
                    ctx.fail("binary STL data is truncated");
                    return false;
                }

                ByteReader reader(chunk.data(), bytes);
                for (size_t record = 0; record < records; record++)
                {
                    const auto nx = reader.read<float>();
                    const auto ny = reader.read<float>();
                    const auto nz = reader.read<float>();
                    std::array<vec3, 3> corners{};
                    for (vec3 &corner : corners)
                    {
                        corner.x = reader.read<float>();
                        corner.y = reader.read<float>();
                        corner.z = reader.read<float>();
                    }
                    const auto attribute = reader.read<uint16_t>();
                    if (!reader.ok())
                    {
                        ctx.fail("binary STL data is truncated");
                        return false;
                    }

                    if (!add_triangle(solids[0], vec3{ nx, ny, nz }, corners, ctx))
                    {
                        return false;
                    }

                    const size_t triangle = primitive.faces.normals.size() - 1;
                    const bool has_record_color = (attribute & 0x8000U) != 0;
                    if (has_magics)
                    {
                        primitive.faces.colors.push_back(
                            has_record_color ? magics_default : color_from_magics_attribute(attribute)
                        );
                    }
                    else if (has_record_color)
                    {
                        if (!viscam_colors_started)
                        {
                            viscam_colors_started = true;
                            primitive.faces.colors.assign(triangle, kWhite);
                        }
                        primitive.faces.colors.push_back(color_from_viscam_attribute(attribute));
                    }
                    else if (viscam_colors_started)
                    {
                        primitive.faces.colors.push_back(kWhite);
                    }
                }
                remaining -= static_cast<uint32_t>(records);
            }

            return finish_scene(out, solids, "", "binary", ctx);
        }

        void split_tokens(std::string_view line, std::vector<std::string_view> &tokens)
        {
            tokens.clear();
            size_t i = 0;
            while (i < line.size())
            {
                while (i < line.size() && is_separator(line[i]))
                {
                    i++;
                }
                const size_t start = i;
                while (i < line.size() && !is_separator(line[i]))
                {
                    i++;
                }
                if (i > start)
                {
                    tokens.push_back(line.substr(start, i - start));
                }
            }
        }

        bool parse_number(std::string_view token, float &value)
        {
            return parse_float(std::string(token), value) == Parsed::Number;
        }

        // The solid name is the rest of the line after `solid` and one separator, trimmed.
        std::string solid_name(std::string_view line)
        {
            size_t start = 0;
            while (start < line.size() && is_separator(line[start]))
            {
                start++;
            }
            start += 5; // the `solid` token
            if (start < line.size())
            {
                start++;
            }
            size_t end = line.size();
            while (end > start && is_separator(line[end - 1]))
            {
                end--;
            }
            while (start < end && is_separator(line[start]))
            {
                start++;
            }
            return std::string(line.substr(start, end - start));
        }

        struct AsciiParser
        {
            ImportContext *ctx_ = nullptr;
            std::vector<SolidBuilder> solids;
            std::optional<size_t> current;
            bool facet_open = false;
            size_t facet_vertices = 0;
            vec3 facet_normal;
            std::array<vec3, 3> facet_corners = {};
            std::string first_solid_name;
            bool have_solid_line = false;
            std::vector<std::string_view> tokens;

            explicit AsciiParser(ImportContext &context) : ctx_(&context) {}

            bool process(std::string_view line, size_t line_number)
            {
                if (line_number == 1 && line.substr(0, kUtf8Bom.size()) == kUtf8Bom)
                {
                    line.remove_prefix(kUtf8Bom.size());
                }
                split_tokens(line, tokens);
                if (tokens.empty())
                {
                    return true;
                }

                const std::string_view keyword = tokens[0];
                if (keyword == "solid")
                {
                    if (facet_open)
                    {
                        ctx_->fail("solid inside a facet at line " + std::to_string(line_number));
                        return false;
                    }
                    solids.emplace_back();
                    current = solids.size() - 1;
                    solids.back().primitive.name = solid_name(line);
                    if (!have_solid_line)
                    {
                        first_solid_name = solids.back().primitive.name;
                        have_solid_line = true;
                    }
                    return true;
                }
                if (keyword == "facet")
                {
                    if (facet_open)
                    {
                        ctx_->fail("nested facet at line " + std::to_string(line_number));
                        return false;
                    }
                    if (tokens.size() < 5 || tokens[1] != "normal")
                    {
                        ctx_->fail("facet needs normal and three numbers at line " + std::to_string(line_number));
                        return false;
                    }
                    if (!parse_number(tokens[2], facet_normal.x) || !parse_number(tokens[3], facet_normal.y) ||
                        !parse_number(tokens[4], facet_normal.z))
                    {
                        ctx_->fail("invalid facet normal at line " + std::to_string(line_number));
                        return false;
                    }
                    if (!current)
                    {
                        solids.emplace_back();
                        current = solids.size() - 1;
                    }
                    facet_open = true;
                    facet_vertices = 0;
                    return true;
                }
                if (keyword == "outer")
                {
                    if (tokens.size() < 2 || tokens[1] != "loop")
                    {
                        ctx_->fail("expecting outer loop at line " + std::to_string(line_number));
                        return false;
                    }
                    return true;
                }
                if (keyword == "vertex")
                {
                    if (!facet_open)
                    {
                        ctx_->fail("vertex outside a facet at line " + std::to_string(line_number));
                        return false;
                    }
                    if (tokens.size() < 4)
                    {
                        ctx_->fail("vertex needs three numbers at line " + std::to_string(line_number));
                        return false;
                    }
                    vec3 corner;
                    if (!parse_number(tokens[1], corner.x) || !parse_number(tokens[2], corner.y) ||
                        !parse_number(tokens[3], corner.z))
                    {
                        ctx_->fail("invalid vertex at line " + std::to_string(line_number));
                        return false;
                    }
                    if (facet_vertices < facet_corners.size())
                    {
                        facet_corners[facet_vertices] = corner;
                    }
                    facet_vertices++;
                    return true;
                }
                if (keyword == "endloop")
                {
                    return true;
                }
                if (keyword == "endfacet")
                {
                    if (!facet_open || !current)
                    {
                        ctx_->fail("endfacet without a facet at line " + std::to_string(line_number));
                        return false;
                    }
                    if (facet_vertices != facet_corners.size())
                    {
                        ctx_->fail(
                            "facet has " + std::to_string(facet_vertices) + " vertices at line " +
                            std::to_string(line_number)
                        );
                        return false;
                    }
                    facet_open = false;
                    return add_triangle(solids[*current], facet_normal, facet_corners, *ctx_);
                }
                if (keyword == "endsolid")
                {
                    if (facet_open)
                    {
                        ctx_->fail("endsolid inside a facet at line " + std::to_string(line_number));
                        return false;
                    }
                    current.reset();
                    return true;
                }
                return true;
            }

            // Reads the first `text_bytes` bytes, which must all be text.
            bool run(std::FILE *file, uint64_t text_bytes)
            {
                if (std::fseek(file, 0, SEEK_SET) != 0)
                {
                    ctx_->fail("could not rewind the STL file");
                    return false;
                }
                std::clearerr(file);

                std::array<char, kAsciiChunkBytes> buffer = {};
                std::string line;
                size_t line_number = 1;
                bool after_cr = false;
                for (;;)
                {
                    // A failed fread returns short, which ends the loop before the next read.
                    // NOLINTNEXTLINE(clang-analyzer-unix.Stream)
                    const size_t want = static_cast<size_t>(std::min<uint64_t>(buffer.size(), text_bytes));
                    const size_t got = std::fread(buffer.data(), 1, want, file);
                    text_bytes -= got;
                    size_t begin = 0;
                    for (size_t i = 0; i < got; i++)
                    {
                        if (!is_text_byte(static_cast<uint8_t>(buffer[i])))
                        {
                            ctx_->fail("ASCII STL has a binary byte at line " + std::to_string(line_number));
                            return false;
                        }
                        const bool completes_crlf = after_cr && buffer[i] == '\n';
                        after_cr = buffer[i] == '\r';
                        if (completes_crlf)
                        {
                            begin = i + 1;
                            continue;
                        }
                        if (!is_line_end(buffer[i]))
                        {
                            continue;
                        }
                        line.append(buffer.data() + begin, i - begin);
                        if (line.size() > kMaxAsciiLineBytes)
                        {
                            ctx_->fail("ASCII STL line longer than 64 KB");
                            return false;
                        }
                        if (!process(line, line_number))
                        {
                            return false;
                        }
                        line.clear();
                        line_number++;
                        begin = i + 1;
                    }
                    line.append(buffer.data() + begin, got - begin);
                    if (line.size() > kMaxAsciiLineBytes)
                    {
                        ctx_->fail("ASCII STL line longer than 64 KB");
                        return false;
                    }
                    if (got < want || text_bytes == 0)
                    {
                        if (std::ferror(file) != 0)
                        {
                            ctx_->fail("could not read the ASCII STL");
                            return false;
                        }
                        break;
                    }
                }
                if (!line.empty() && !process(line, line_number))
                {
                    return false;
                }
                if (facet_open)
                {
                    ctx_->fail("end of file inside a facet at line " + std::to_string(line_number));
                    return false;
                }
                return true;
            }
        };

        bool parse_ascii(std::FILE *file, uint64_t text_bytes, scene::Scene &out, ImportContext &ctx)
        {
            AsciiParser parser{ ctx };
            if (!parser.run(file, text_bytes))
            {
                return false;
            }
            return finish_scene(out, parser.solids, parser.first_solid_name, "ascii", ctx);
        }

        // Whether the file's first word, after a BOM and any amount of whitespace, starts with
        // `solid`. It is matched case-insensitively; the parser keeps the spec's case.
        bool starts_with_solid(std::FILE *file, const uint8_t *header)
        {
            const bool has_bom = std::memcmp(header, kUtf8Bom.data(), kUtf8Bom.size()) == 0;
            if (std::fseek(file, has_bom ? static_cast<long>(kUtf8Bom.size()) : 0L, SEEK_SET) != 0)
            {
                return false;
            }
            int c = std::fgetc(file);
            while (c != EOF && (is_separator(static_cast<char>(c)) || is_line_end(static_cast<char>(c))))
            {
                c = std::fgetc(file);
            }
            for (const char expected : std::string_view("solid"))
            {
                if (c == EOF || (static_cast<uint32_t>(c) | 0x20U) != static_cast<uint32_t>(expected))
                {
                    return false;
                }
                c = std::fgetc(file);
            }
            return true;
        }
        // Where the run of padding bytes that ends the file starts, or `size` without one.
        bool padding_start(std::FILE *file, uint64_t size, uint64_t &start)
        {
            std::array<uint8_t, 4096> buffer = {};
            start = size;
            while (start > 0)
            {
                const uint64_t chunk = std::min<uint64_t>(buffer.size(), start);
                if (!platform::seek(file, start - chunk) ||
                    std::fread(buffer.data(), 1, static_cast<size_t>(chunk), file) != chunk)
                {
                    return false;
                }
                for (auto i = static_cast<size_t>(chunk); i > 0; i--)
                {
                    if (!is_padding_byte(buffer[i - 1]))
                    {
                        return true;
                    }
                    start--;
                }
            }
            return true;
        }
    } // namespace

    bool load_stl(ImportContext &ctx, scene::Scene &out)
    {
        const std::unique_ptr<std::FILE, int (*)(std::FILE *)> file(std::fopen(ctx.path.c_str(), "rb"), std::fclose);
        if (!file)
        {
            ctx.fail("could not open the file");
            return false;
        }

        uint8_t header[kHeaderBytes] = {};
        const size_t header_size = std::fread(header, 1, sizeof(header), file.get());
        if (header_size < 5)
        {
            ctx.fail("file is too short for an STL header");
            return false;
        }

        bool ascii = starts_with_solid(file.get(), header);

        // Reset after a partial fread because its resulting position may be indeterminate.
        uint8_t count_bytes[4] = {};
        const bool have_triangle_count =
            std::fseek(file.get(), static_cast<long>(kHeaderBytes), SEEK_SET) == 0 &&
            std::fread(count_bytes, 1, sizeof(count_bytes), file.get()) == sizeof(count_bytes);
        const uint32_t triangle_count = have_triangle_count ? load_le<uint32_t>(count_bytes) : 0U;

        const int64_t file_size = platform::file_size(file.get());
        const uint64_t expected_binary = kBinaryPreambleBytes + (kRecordBytes * static_cast<uint64_t>(triangle_count));
        const bool fits_binary =
            have_triangle_count && file_size >= 0 && static_cast<uint64_t>(file_size) >= expected_binary;

        // Padding that ends a solid-prefixed file is not part of its text. A short ASCII file
        // can end within the count bytes, and those that are padding say nothing.
        uint64_t text_bytes = file_size < 0 ? UINT64_MAX : static_cast<uint64_t>(file_size);
        if (ascii && file_size >= 0 && !padding_start(file.get(), text_bytes, text_bytes))
        {
            ctx.fail("could not read the STL file");
            return false;
        }

        // A solid-prefixed file is binary when it holds the triangles it declares, with trailing
        // bytes allowed, or when its count is not text. Four text bytes read as a count of at
        // least 151 million, over 7 GB of records, so a truncated binary file has some other byte.
        // One that is all text then still fails as ASCII on a byte of its records.
        bool count_is_text = true;
        for (size_t k = 0; k < sizeof(count_bytes); k++)
        {
            count_is_text = count_is_text && (kHeaderBytes + k >= text_bytes || is_text_byte(count_bytes[k]));
        }
        if ((fits_binary && triangle_count > 0) || (have_triangle_count && !count_is_text))
        {
            ascii = false;
        }

        if (!ascii)
        {
            if (!have_triangle_count)
            {
                ctx.fail("file is too short for a binary STL triangle count");
                return false;
            }
            if (file_size < 0)
            {
                ctx.fail("could not determine the file size");
                return false;
            }
            if (!fits_binary)
            {
                const uint64_t present = static_cast<uint64_t>(file_size) >= kBinaryPreambleBytes
                                             ? (static_cast<uint64_t>(file_size) - kBinaryPreambleBytes) / kRecordBytes
                                             : 0U;
                ctx.fail(
                    "binary STL declares " + std::to_string(triangle_count) + " triangles but the file holds " +
                    std::to_string(present)
                );
                return false;
            }
            if (triangle_count == 0)
            {
                ctx.fail("no triangles");
                return false;
            }
            return parse_binary(file.get(), header, header_size, triangle_count, out, ctx);
        }
        return parse_ascii(file.get(), text_bytes, out, ctx);
    }
} // namespace importer

#include "src/import/formats/formats.h"

#include "src/import/context.h"
#include "src/import/formats/ply_reader.h"
#include "src/import/images.h"
#include "src/import/triangulate.h"
#include "src/scene/attributes.h"
#include "src/scene/image.h"
#include "src/scene/material.h"
#include "src/scene/scene.h"
#include "src/scene/types.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <initializer_list>
#include <limits>
#include <new>
#include <string>
#include <string_view>
#include <unordered_map>
#include <utility>
#include <vector>

namespace importer
{
    namespace
    {
        constexpr size_t kMissing = std::numeric_limits<size_t>::max();
        // KHR_gaussian_splatting's degree-0 spherical harmonic basis value.
        constexpr double kShBase = 0.2820947917738781;

        bool is_integer_type(ply::Type type) noexcept
        {
            return type == ply::Type::Int8 || type == ply::Type::UInt8 || type == ply::Type::Int16 ||
                   type == ply::Type::UInt16 || type == ply::Type::Int32 || type == ply::Type::UInt32;
        }

        bool is_float_type(ply::Type type) noexcept
        {
            return type == ply::Type::Float32 || type == ply::Type::Float64;
        }

        bool color_type_supported(ply::Type type) noexcept
        {
            return type == ply::Type::UInt8 || type == ply::Type::UInt16 || is_float_type(type);
        }

        float color_component(const ply::Column &column, size_t row) noexcept
        {
            const double value = column.value(row);
            switch (column.type)
            {
            case ply::Type::UInt8:
                return static_cast<float>(value / 255.0);
            case ply::Type::UInt16:
                return static_cast<float>(value / 65535.0);
            case ply::Type::Float32:
            case ply::Type::Float64:
                return static_cast<float>(value);
            default:
                return 0.0f;
            }
        }

        // 3DGS stores the opacity as a logit; the scene keeps the post-sigmoid value.
        double sigmoid_opacity(const ply::Column &column, size_t row) noexcept
        {
            return 1.0 / (1.0 + std::exp(-column.value(row)));
        }

        size_t find_element(const ply::Header &header, std::string_view name) noexcept
        {
            for (size_t i = 0; i < header.elements.size(); i++)
            {
                if (header.elements[i].name == name)
                {
                    return i;
                }
            }
            return kMissing;
        }

        size_t find_property(const ply::Element &element, std::string_view name) noexcept
        {
            for (size_t i = 0; i < element.properties.size(); i++)
            {
                if (element.properties[i].name == name)
                {
                    return i;
                }
            }
            return kMissing;
        }

        size_t find_scalar_property(const ply::Element &element, std::string_view name) noexcept
        {
            const size_t index = find_property(element, name);
            return index != kMissing && !element.properties[index].is_list ? index : kMissing;
        }

        // Fills `found` with the property indices when every name is a scalar property.
        bool find_scalar_set(
            const ply::Element &element, std::initializer_list<std::string_view> names, std::vector<size_t> &found
        )
        {
            found.clear();
            for (const std::string_view name : names)
            {
                const size_t index = find_scalar_property(element, name);
                if (index == kMissing)
                {
                    found.clear();
                    return false;
                }
                found.push_back(index);
            }
            return true;
        }

        void claim(const std::vector<size_t> &indices, std::vector<bool> &claimed)
        {
            for (const size_t index : indices)
            {
                claimed[index] = true;
            }
        }

        uint32_t float_bits(float value) noexcept
        {
            uint32_t bits = 0;
            std::memcpy(&bits, &value, sizeof(bits));
            return bits;
        }

        // MeshLab names the texture in a header line `comment TextureFile <path>`.
        std::string ply_texture_file(const std::vector<std::string> &comments)
        {
            const auto is_ws = [](char c) { return c == ' ' || c == '\t' || c == '\r' || c == '\n'; };
            static const std::string token = "TextureFile";
            for (const std::string &comment : comments)
            {
                size_t i = 0;
                while (i < comment.size() && is_ws(comment[i]))
                {
                    i++;
                }
                if (comment.compare(i, token.size(), token) != 0)
                {
                    continue;
                }
                size_t j = i + token.size();
                if (j < comment.size() && !is_ws(comment[j]))
                {
                    continue;
                }
                while (j < comment.size() && is_ws(comment[j]))
                {
                    j++;
                }
                size_t end = comment.size();
                while (end > j && is_ws(comment[end - 1]))
                {
                    end--;
                }
                if (end > j)
                {
                    return comment.substr(j, end - j);
                }
            }
            return "";
        }

        struct VertexLayout
        {
            size_t x = kMissing;
            size_t y = kMissing;
            size_t z = kMissing;
            size_t alpha = kMissing;
            size_t opacity = kMissing;
            std::array<size_t, 2> uv = { kMissing, kMissing };
            std::array<size_t, 3> normal = { kMissing, kMissing, kMissing };
            std::array<size_t, 3> color = { kMissing, kMissing, kMissing };
            std::array<size_t, 3> scale = { kMissing, kMissing, kMissing };
            std::array<size_t, 3> base_color = { kMissing, kMissing, kMissing };
            std::vector<size_t> f_rest; // property indices in coefficient order
            std::vector<size_t> custom;
            std::array<size_t, 4> rotation = { kMissing, kMissing, kMissing, kMissing };
            bool has_normals = false;
            bool has_uvs = false;
            bool has_colors = false;
            bool has_alpha = false;
            bool splat = false;
        };

        bool detect_vertex(const ply::File &file, size_t element_index, VertexLayout &layout, ImportContext &ctx)
        {
            const ply::Element &element = file.header.elements[element_index];
            std::vector<bool> claimed(element.properties.size(), false);
            std::vector<size_t> found;

            layout.x = find_scalar_property(element, "x");
            layout.y = find_scalar_property(element, "y");
            layout.z = find_scalar_property(element, "z");
            if (layout.x == kMissing || layout.y == kMissing || layout.z == kMissing)
            {
                ctx.fail("PLY vertex element has no x, y, z");
                return false;
            }
            claimed[layout.x] = true;
            claimed[layout.y] = true;
            claimed[layout.z] = true;

            if (find_scalar_set(element, { "nx", "ny", "nz" }, found))
            {
                layout.has_normals = true;
                std::copy(found.begin(), found.end(), layout.normal.begin());
                claim(found, claimed);
            }

            const std::initializer_list<std::initializer_list<std::string_view>> uv_sets = {
                { "u", "v" }, { "s", "t" }, { "texture_u", "texture_v" }, { "texture_s", "texture_t" }
            };
            const auto has_uv_set = [&element, &found](const std::initializer_list<std::string_view> &names)
            { return find_scalar_set(element, names, found); };
            if (std::any_of(uv_sets.begin(), uv_sets.end(), has_uv_set))
            {
                layout.has_uvs = true;
                std::copy(found.begin(), found.end(), layout.uv.begin());
                claim(found, claimed);
            }

            std::vector<size_t> scale_set;
            std::vector<size_t> rotation_set;
            std::vector<size_t> base_color_set;
            bool splat = find_scalar_set(element, { "scale_0", "scale_1", "scale_2" }, scale_set);
            if (splat)
            {
                splat = find_scalar_set(element, { "rot_0", "rot_1", "rot_2", "rot_3" }, rotation_set);
            }
            if (splat)
            {
                layout.opacity = find_scalar_property(element, "opacity");
                splat = layout.opacity != kMissing;
            }
            if (splat)
            {
                splat = find_scalar_set(element, { "f_dc_0", "f_dc_1", "f_dc_2" }, base_color_set);
            }
            if (splat)
            {
                std::copy(scale_set.begin(), scale_set.end(), layout.scale.begin());
                std::copy(rotation_set.begin(), rotation_set.end(), layout.rotation.begin());
                std::copy(base_color_set.begin(), base_color_set.end(), layout.base_color.begin());
                claim(scale_set, claimed);
                claim(rotation_set, claimed);
                claim(base_color_set, claimed);
                claimed[layout.opacity] = true;
            }
            layout.splat = splat;

            const std::initializer_list<std::initializer_list<std::string_view>> color_sets = {
                { "red", "green", "blue" }, { "r", "g", "b" }
            };
            const auto has_color_set = [&element, &found](const std::initializer_list<std::string_view> &names)
            { return find_scalar_set(element, names, found); };
            const bool colors = std::any_of(color_sets.begin(), color_sets.end(), has_color_set);
            if (colors)
            {
                std::copy(found.begin(), found.end(), layout.color.begin());
                if (layout.splat)
                {
                    claim(found, claimed);
                    std::string note = "ignored vertex color set in a 3DGS file";
                    ctx.diagnostics.note(std::move(note));
                }
                else
                {
                    const auto unsupported = [&element](size_t index)
                    { return !color_type_supported(element.properties[index].type); };
                    if (std::any_of(found.begin(), found.end(), unsupported))
                    {
                        ctx.fail("vertex color has an unsupported type");
                        return false;
                    }
                    layout.has_colors = true;
                    claim(found, claimed);

                    const size_t alpha = find_scalar_property(element, "alpha");
                    const size_t short_alpha = find_scalar_property(element, "a");
                    layout.alpha = alpha != kMissing ? alpha : short_alpha;
                    if (layout.alpha != kMissing)
                    {
                        if (!color_type_supported(element.properties[layout.alpha].type))
                        {
                            ctx.fail("vertex color has an unsupported type");
                            return false;
                        }
                        layout.has_alpha = true;
                        claimed[layout.alpha] = true;
                    }
                }
            }

            if (layout.splat)
            {
                std::vector<size_t> rest;
                for (size_t p = 0; p < element.properties.size(); p++)
                {
                    const ply::Property &property = element.properties[p];
                    if (property.is_list || property.name.compare(0, 7, "f_rest_") != 0)
                    {
                        continue;
                    }
                    const std::string digits = property.name.substr(7);
                    if (digits.empty() ||
                        !std::all_of(digits.begin(), digits.end(), [](char c) { return c >= '0' && c <= '9'; }))
                    {
                        continue;
                    }
                    rest.push_back(p);
                }
                if (!rest.empty())
                {
                    const size_t count = rest.size();
                    bool contiguous = true;
                    for (size_t i = 0; i < count; i++)
                    {
                        const std::string expected = "f_rest_" + std::to_string(i);
                        if (element.properties[rest[i]].name != expected)
                        {
                            contiguous = false;
                            break;
                        }
                    }
                    if (!contiguous || (count != 9 && count != 24 && count != 45))
                    {
                        ctx.fail("f_rest count " + std::to_string(count) + " is not a full spherical-harmonics degree");
                        return false;
                    }
                    layout.f_rest = std::move(rest);
                    claim(layout.f_rest, claimed);
                }
            }

            for (size_t p = 0; p < element.properties.size(); p++)
            {
                if (claimed[p])
                {
                    continue;
                }
                const ply::Property &property = element.properties[p];
                if (property.is_list)
                {
                    ctx.diagnostics.note("ignored vertex list property '" + property.name + "'");
                }
                else
                {
                    layout.custom.push_back(p);
                }
            }
            return true;
        }

        scene::VertexData
        read_vertices(const ply::File &file, size_t element_index, const VertexLayout &layout, scene::dvec3 &origin)
        {
            const std::vector<ply::Column> &columns = file.columns[element_index];
            const size_t count = columns[layout.x].size();
            scene::VertexData vertices;
            vertices.positions.resize(count);

            origin = {};
            const bool double_positions = columns[layout.x].type == ply::Type::Float64 ||
                                          columns[layout.y].type == ply::Type::Float64 ||
                                          columns[layout.z].type == ply::Type::Float64;
            if (double_positions && count > 0)
            {
                double min_x = columns[layout.x].value(0);
                double max_x = min_x;
                double min_y = columns[layout.y].value(0);
                double max_y = min_y;
                double min_z = columns[layout.z].value(0);
                double max_z = min_z;
                for (size_t row = 1; row < count; row++)
                {
                    const double x = columns[layout.x].value(row);
                    const double y = columns[layout.y].value(row);
                    const double z = columns[layout.z].value(row);
                    min_x = std::min(min_x, x);
                    max_x = std::max(max_x, x);
                    min_y = std::min(min_y, y);
                    max_y = std::max(max_y, y);
                    min_z = std::min(min_z, z);
                    max_z = std::max(max_z, z);
                }
                origin = { (min_x + max_x) * 0.5, (min_y + max_y) * 0.5, (min_z + max_z) * 0.5 };
            }

            // The origin stays zero for float positions, so this subtraction is exact then.
            for (size_t row = 0; row < count; row++)
            {
                vertices.positions[row] = {
                    static_cast<float>(columns[layout.x].value(row) - origin.x),
                    static_cast<float>(columns[layout.y].value(row) - origin.y),
                    static_cast<float>(columns[layout.z].value(row) - origin.z),
                };
            }

            if (layout.has_normals)
            {
                vertices.normals.resize(count);
                for (size_t row = 0; row < count; row++)
                {
                    vertices.normals[row] = {
                        static_cast<float>(columns[layout.normal[0]].value(row)),
                        static_cast<float>(columns[layout.normal[1]].value(row)),
                        static_cast<float>(columns[layout.normal[2]].value(row)),
                    };
                }
            }

            if (layout.has_uvs)
            {
                scene::UvSet uvs;
                uvs.values.resize(count);
                for (size_t row = 0; row < count; row++)
                {
                    uvs.values[row] = {
                        static_cast<float>(columns[layout.uv[0]].value(row)),
                        static_cast<float>(columns[layout.uv[1]].value(row)),
                    };
                }
                vertices.uvs.push_back(std::move(uvs));
            }

            if (layout.splat)
            {
                scene::ColorSet colors;
                colors.has_alpha = true;
                colors.values.resize(count);
                for (size_t row = 0; row < count; row++)
                {
                    const double opacity = sigmoid_opacity(columns[layout.opacity], row);
                    colors.values[row] = {
                        static_cast<float>(0.5 + (kShBase * columns[layout.base_color[0]].value(row))),
                        static_cast<float>(0.5 + (kShBase * columns[layout.base_color[1]].value(row))),
                        static_cast<float>(0.5 + (kShBase * columns[layout.base_color[2]].value(row))),
                        static_cast<float>(opacity),
                    };
                }
                vertices.colors.push_back(std::move(colors));

                scene::CustomAttribute scale;
                scale.name = "splat:scale";
                scale.components = 3;
                scale.values.resize(count * scale.components);
                for (size_t row = 0; row < count; row++)
                {
                    for (size_t c = 0; c < 3; c++)
                    {
                        scale.values[(row * 3) + c] = static_cast<float>(std::exp(columns[layout.scale[c]].value(row)));
                    }
                }
                vertices.custom.push_back(std::move(scale));

                scene::CustomAttribute rotation;
                rotation.name = "splat:rotation";
                rotation.components = 4;
                rotation.values.resize(count * rotation.components);
                for (size_t row = 0; row < count; row++)
                {
                    // 3DGS stores w first; the scene keeps glTF's x y z w order.
                    std::array<double, 4> q = { columns[layout.rotation[1]].value(row),
                                                columns[layout.rotation[2]].value(row),
                                                columns[layout.rotation[3]].value(row),
                                                columns[layout.rotation[0]].value(row) };
                    const double length = std::sqrt((q[0] * q[0]) + (q[1] * q[1]) + (q[2] * q[2]) + (q[3] * q[3]));
                    if (length > 0.0)
                    {
                        std::transform(
                            q.begin(), q.end(), q.begin(), [length](double value) { return value / length; }
                        );
                    }
                    else
                    {
                        q = { 0.0, 0.0, 0.0, 1.0 };
                    }
                    for (size_t c = 0; c < 4; c++)
                    {
                        rotation.values[(row * 4) + c] = static_cast<float>(q[c]);
                    }
                }
                vertices.custom.push_back(std::move(rotation));

                scene::CustomAttribute splat_opacity;
                splat_opacity.name = "splat:opacity";
                splat_opacity.components = 1;
                splat_opacity.values.resize(count);
                for (size_t row = 0; row < count; row++)
                {
                    splat_opacity.values[row] = static_cast<float>(sigmoid_opacity(columns[layout.opacity], row));
                }
                vertices.custom.push_back(std::move(splat_opacity));

                if (!layout.f_rest.empty())
                {
                    const size_t coefficients = layout.f_rest.size() / 3;
                    scene::CustomAttribute sh;
                    sh.name = "splat:sh";
                    sh.components = static_cast<uint32_t>(layout.f_rest.size());
                    sh.values.resize(count * layout.f_rest.size());
                    for (size_t row = 0; row < count; row++)
                    {
                        for (size_t k = 0; k < coefficients; k++)
                        {
                            for (size_t c = 0; c < 3; c++)
                            {
                                sh.values[(row * layout.f_rest.size()) + (3 * k) + c] =
                                    static_cast<float>(columns[layout.f_rest[(c * coefficients) + k]].value(row));
                            }
                        }
                    }
                    vertices.custom.push_back(std::move(sh));
                }
            }
            else if (layout.has_colors)
            {
                scene::ColorSet colors;
                colors.has_alpha = layout.has_alpha;
                colors.values.resize(count);
                for (size_t row = 0; row < count; row++)
                {
                    const float alpha = layout.has_alpha ? color_component(columns[layout.alpha], row) : 1.0f;
                    colors.values[row] = { color_component(columns[layout.color[0]], row),
                                           color_component(columns[layout.color[1]], row),
                                           color_component(columns[layout.color[2]], row), alpha };
                }
                vertices.colors.push_back(std::move(colors));
            }

            for (const size_t property : layout.custom)
            {
                scene::CustomAttribute attribute;
                attribute.name = file.header.elements[element_index].properties[property].name;
                attribute.components = 1;
                attribute.values.resize(count);
                const ply::Column &column = columns[property];
                for (size_t row = 0; row < count; row++)
                {
                    attribute.values[row] = static_cast<float>(column.value(row));
                }
                vertices.custom.push_back(std::move(attribute));
            }
            return vertices;
        }

        struct FaceLayout
        {
            size_t element = kMissing;
            size_t indices = kMissing;
            size_t texcoords = kMissing;
            std::array<size_t, 3> color = { kMissing, kMissing, kMissing };
            bool has_colors = false;
        };

        bool detect_faces(const ply::File &file, FaceLayout &layout, ImportContext &ctx)
        {
            layout.element = find_element(file.header, "face");
            if (layout.element == kMissing)
            {
                return true;
            }
            const ply::Element &element = file.header.elements[layout.element];
            std::vector<bool> claimed(element.properties.size(), false);

            for (const std::string_view name : { "vertex_indices", "vertex_index" })
            {
                const size_t index = find_property(element, name);
                if (index != kMissing)
                {
                    layout.indices = index;
                    break;
                }
            }
            if (layout.indices == kMissing)
            {
                ctx.fail("PLY face element has no vertex_indices");
                return false;
            }
            const ply::Property &indices = element.properties[layout.indices];
            if (!indices.is_list || !is_integer_type(indices.type))
            {
                ctx.fail("face vertex_indices is not an integer list");
                return false;
            }
            claimed[layout.indices] = true;

            for (const std::string_view name : { "texcoord", "texture_uv" })
            {
                const size_t index = find_property(element, name);
                if (index != kMissing)
                {
                    layout.texcoords = index;
                    break;
                }
            }
            if (layout.texcoords != kMissing)
            {
                const ply::Property &texcoords = element.properties[layout.texcoords];
                if (!texcoords.is_list || !is_float_type(texcoords.type))
                {
                    ctx.fail("face texcoord is not a float list");
                    return false;
                }
                claimed[layout.texcoords] = true;
            }

            for (const std::initializer_list<std::string_view> &names :
                 { std::initializer_list<std::string_view>{ "red", "green", "blue" },
                   std::initializer_list<std::string_view>{ "r", "g", "b" } })
            {
                std::vector<size_t> found;
                if (!find_scalar_set(element, names, found))
                {
                    continue;
                }
                const auto unsupported = [&element](size_t index)
                { return !color_type_supported(element.properties[index].type); };
                if (std::any_of(found.begin(), found.end(), unsupported))
                {
                    ctx.fail("face color has an unsupported type");
                    return false;
                }
                std::copy(found.begin(), found.end(), layout.color.begin());
                layout.has_colors = true;
                claim(found, claimed);
                break;
            }

            for (size_t p = 0; p < element.properties.size(); p++)
            {
                if (!claimed[p])
                {
                    ctx.diagnostics.note("ignored face property '" + element.properties[p].name + "'");
                }
            }
            return true;
        }

        struct EdgeLayout
        {
            size_t element = kMissing;
            size_t first = kMissing;
            size_t second = kMissing;
        };

        bool detect_edges(const ply::File &file, EdgeLayout &layout, ImportContext &ctx)
        {
            layout.element = find_element(file.header, "edge");
            if (layout.element == kMissing)
            {
                return true;
            }
            const ply::Element &element = file.header.elements[layout.element];
            layout.first = find_scalar_property(element, "vertex1");
            layout.second = find_scalar_property(element, "vertex2");
            if (layout.first == kMissing || layout.second == kMissing)
            {
                ctx.fail("PLY edge element has no vertex1 and vertex2");
                return false;
            }
            if (!is_integer_type(element.properties[layout.first].type) ||
                !is_integer_type(element.properties[layout.second].type))
            {
                ctx.fail("edge vertex1 and vertex2 are not integers");
                return false;
            }
            for (size_t p = 0; p < element.properties.size(); p++)
            {
                if (p != layout.first && p != layout.second)
                {
                    ctx.diagnostics.note("ignored edge property '" + element.properties[p].name + "'");
                }
            }
            return true;
        }

        bool edge_index(const ply::Column &column, size_t row, size_t vertex_count, size_t edge, ImportContext &ctx)
        {
            const double value = column.value(row);
            if (value < 0.0 || value >= static_cast<double>(vertex_count))
            {
                ctx.fail(
                    "edge " + std::to_string(edge) + " index " + std::to_string(static_cast<long long>(value)) +
                    " is out of range"
                );
                return false;
            }
            return true;
        }

        struct CornerKey
        {
            uint32_t position = 0;
            uint32_t u = 0;
            uint32_t v = 0;

            bool operator==(const CornerKey &other) const noexcept
            {
                return position == other.position && u == other.u && v == other.v;
            }
        };

        struct CornerKeyHash
        {
            size_t operator()(const CornerKey &key) const noexcept
            {
                uint64_t hash = key.position;
                hash = (hash * 0x9E3779B97F4A7C15ULL) ^ key.u;
                hash = (hash * 0x9E3779B97F4A7C15ULL) ^ key.v;
                hash ^= hash >> 32u;
                return static_cast<size_t>(hash);
            }
        };

        bool build_faces(
            const ply::File &file,
            const FaceLayout &faces,
            const scene::VertexData &read,
            const scene::dvec3 &origin,
            scene::Primitive &out,
            ImportContext &ctx
        )
        {
            const size_t vertex_count = read.positions.size();
            const std::vector<ply::Column> &columns = file.columns[faces.element];
            const ply::Column &indices = columns[faces.indices];
            const size_t face_count = indices.offsets.empty() ? 0 : indices.offsets.size() - 1;
            const ply::Column *texcoords = faces.texcoords == kMissing ? nullptr : &columns[faces.texcoords];
            PolygonTriangulator triangulator;
            std::vector<vec3> polygon;
            std::vector<uint32_t> triangles;

            for (size_t face = 0; face < face_count; face++)
            {
                const size_t begin = indices.offsets[face];
                const size_t end = indices.offsets[face + 1];
                const size_t corners = end - begin;
                if (corners < 3)
                {
                    ctx.fail("face " + std::to_string(face) + " has " + std::to_string(corners) + " indices");
                    return false;
                }
                if (texcoords != nullptr)
                {
                    const uint64_t values = texcoords->offsets[face + 1] - texcoords->offsets[face];
                    if (values != static_cast<uint64_t>(corners) * 2)
                    {
                        ctx.fail(
                            "face " + std::to_string(face) + " has " + std::to_string(values) +
                            " texcoord values for " + std::to_string(corners) + " corners"
                        );
                        return false;
                    }
                }
                for (size_t i = begin; i < end; i++)
                {
                    const double value = indices.value(i);
                    if (value < 0.0 || value >= static_cast<double>(vertex_count))
                    {
                        ctx.fail(
                            "face " + std::to_string(face) + " index " + std::to_string(static_cast<long long>(value)) +
                            " is out of range"
                        );
                        return false;
                    }
                }
            }

            out.topology = scene::Topology::Triangles;
            out.origin = origin;
            if (texcoords == nullptr)
            {
                out.vertices = read;
                out.indices.reserve(indices.size());
                for (size_t face = 0; face < face_count; face++)
                {
                    const size_t begin = indices.offsets[face];
                    const size_t end = indices.offsets[face + 1];
                    const size_t corners = end - begin;
                    if (corners == 3)
                    {
                        out.indices.push_back(static_cast<uint32_t>(indices.value(begin)));
                        out.indices.push_back(static_cast<uint32_t>(indices.value(begin + 1)));
                        out.indices.push_back(static_cast<uint32_t>(indices.value(begin + 2)));
                    }
                    else
                    {
                        polygon.resize(corners);
                        for (size_t k = 0; k < corners; k++)
                        {
                            polygon[k] = read.positions[static_cast<size_t>(indices.value(begin + k))];
                        }
                        triangles.clear();
                        triangulator.triangulate(polygon.data(), polygon.size(), triangles);
                        for (const uint32_t corner : triangles)
                        {
                            out.indices.push_back(static_cast<uint32_t>(indices.value(begin + corner)));
                        }
                    }
                }
            }
            else
            {
                scene::VertexData vertices;
                if (!read.normals.empty())
                {
                    vertices.normals.reserve(read.normals.size());
                }
                if (!read.colors.empty())
                {
                    vertices.colors.emplace_back();
                    vertices.colors[0].name = read.colors[0].name;
                    vertices.colors[0].space = read.colors[0].space;
                    vertices.colors[0].has_alpha = read.colors[0].has_alpha;
                    vertices.colors[0].values.reserve(read.positions.size());
                }
                for (const scene::CustomAttribute &attribute : read.custom)
                {
                    scene::CustomAttribute copy;
                    copy.name = attribute.name;
                    copy.components = attribute.components;
                    copy.values.reserve(attribute.values.size());
                    vertices.custom.push_back(std::move(copy));
                }
                vertices.uvs.emplace_back();
                vertices.uvs[0].values.reserve(read.positions.size());
                vertices.positions.reserve(read.positions.size());
                vertices.source_position.reserve(read.positions.size());

                std::unordered_map<CornerKey, uint32_t, CornerKeyHash> by_corner;
                std::vector<uint32_t> corner_vertices;
                for (size_t face = 0; face < face_count; face++)
                {
                    const size_t begin = indices.offsets[face];
                    const size_t end = indices.offsets[face + 1];
                    const size_t corners = end - begin;
                    corner_vertices.resize(corners);
                    for (size_t corner = 0; corner < corners; corner++)
                    {
                        const auto position = static_cast<uint32_t>(indices.value(begin + corner));
                        const auto u = static_cast<float>(texcoords->value(texcoords->offsets[face] + (2 * corner)));
                        const auto v =
                            static_cast<float>(texcoords->value(texcoords->offsets[face] + (2 * corner) + 1));
                        const CornerKey key{ position, float_bits(u), float_bits(v) };
                        const auto [found, inserted] =
                            by_corner.emplace(key, static_cast<uint32_t>(vertices.positions.size()));
                        if (inserted)
                        {
                            vertices.positions.push_back(read.positions[position]);
                            if (!read.normals.empty())
                            {
                                vertices.normals.push_back(read.normals[position]);
                            }
                            if (!read.colors.empty())
                            {
                                vertices.colors[0].values.push_back(read.colors[0].values[position]);
                            }
                            for (size_t c = 0; c < read.custom.size(); c++)
                            {
                                const scene::CustomAttribute &source = read.custom[c];
                                for (size_t component = 0; component < source.components; component++)
                                {
                                    vertices.custom[c].values.push_back(
                                        source.values[(static_cast<size_t>(position) * source.components) + component]
                                    );
                                }
                            }
                            vertices.uvs[0].values.emplace_back(u, v);
                            vertices.source_position.push_back(position);
                        }
                        corner_vertices[corner] = found->second;
                    }
                    if (corners == 3)
                    {
                        out.indices.push_back(corner_vertices[0]);
                        out.indices.push_back(corner_vertices[1]);
                        out.indices.push_back(corner_vertices[2]);
                    }
                    else
                    {
                        polygon.resize(corners);
                        for (size_t k = 0; k < corners; k++)
                        {
                            polygon[k] = read.positions[static_cast<size_t>(indices.value(begin + k))];
                        }
                        triangles.clear();
                        triangulator.triangulate(polygon.data(), polygon.size(), triangles);
                        for (const uint32_t corner : triangles)
                        {
                            out.indices.push_back(corner_vertices[corner]);
                        }
                    }
                }
                out.vertices = std::move(vertices);
            }

            bool polygons = false;
            for (size_t face = 0; face < face_count; face++)
            {
                if (indices.offsets[face + 1] - indices.offsets[face] > 3)
                {
                    polygons = true;
                    break;
                }
            }
            if (polygons)
            {
                out.polygon_sizes.reserve(face_count);
                for (size_t face = 0; face < face_count; face++)
                {
                    out.polygon_sizes.push_back(indices.offsets[face + 1] - indices.offsets[face]);
                }
            }

            if (faces.has_colors)
            {
                out.faces.colors.resize(face_count);
                for (size_t face = 0; face < face_count; face++)
                {
                    out.faces.colors[face] = { color_component(columns[faces.color[0]], face),
                                               color_component(columns[faces.color[1]], face),
                                               color_component(columns[faces.color[2]], face), 1.0f };
                }
            }
            return true;
        }

        bool build_edges(
            const ply::File &file,
            const EdgeLayout &edges,
            const scene::VertexData &read,
            const scene::dvec3 &origin,
            scene::Primitive &out,
            ImportContext &ctx
        )
        {
            const size_t vertex_count = read.positions.size();
            const std::vector<ply::Column> &columns = file.columns[edges.element];
            const ply::Column &first = columns[edges.first];
            const ply::Column &second = columns[edges.second];
            const size_t edge_count = first.size();

            out.topology = scene::Topology::Lines;
            out.origin = origin;
            out.vertices = read;
            out.indices.reserve(edge_count * 2);
            for (size_t edge = 0; edge < edge_count; edge++)
            {
                if (!edge_index(first, edge, vertex_count, edge, ctx) ||
                    !edge_index(second, edge, vertex_count, edge, ctx))
                {
                    return false;
                }
                out.indices.push_back(static_cast<uint32_t>(first.value(edge)));
                out.indices.push_back(static_cast<uint32_t>(second.value(edge)));
            }
            return true;
        }
    } // namespace

    bool load_ply(ImportContext &ctx, scene::Scene &out)
    {
        ply::File file;
        std::string error;
        if (!ply::read_file(ctx.path, file, error))
        {
            ctx.fail(std::move(error));
            return false;
        }

        for (const std::string &line : file.header.ignored_lines)
        {
            ctx.diagnostics.note("ignored header line '" + line + "'");
        }
        for (const std::string &comment : file.header.comments)
        {
            out.extras.properties.push_back({ "comment", comment });
        }
        for (const std::string &text : file.header.obj_info)
        {
            out.extras.properties.push_back({ "obj_info", text });
        }

        const size_t vertex_element = find_element(file.header, "vertex");
        if (vertex_element == kMissing || file.header.elements[vertex_element].count == 0)
        {
            ctx.fail("PLY has no vertex element");
            return false;
        }

        VertexLayout vertex_layout;
        if (!detect_vertex(file, vertex_element, vertex_layout, ctx))
        {
            return false;
        }
        const size_t vertex_count = file.columns[vertex_element][vertex_layout.x].size();
        if (vertex_count > std::numeric_limits<uint32_t>::max())
        {
            ctx.fail("PLY holds too many vertices");
            return false;
        }

        FaceLayout face_layout;
        EdgeLayout edge_layout;
        if (!detect_faces(file, face_layout, ctx) || !detect_edges(file, edge_layout, ctx))
        {
            return false;
        }

        for (size_t e = 0; e < file.header.elements.size(); e++)
        {
            if (e != vertex_element && e != face_layout.element && e != edge_layout.element)
            {
                ctx.diagnostics.note("ignored element '" + file.header.elements[e].name + "'");
            }
        }

        scene::dvec3 origin;
        scene::VertexData vertices;
        try
        {
            vertices = read_vertices(file, vertex_element, vertex_layout, origin);
        }
        catch (const std::bad_alloc &)
        {
            ctx.fail("out of memory");
            return false;
        }

        const bool has_faces = face_layout.element != kMissing && file.header.elements[face_layout.element].count > 0;
        const bool has_edges = edge_layout.element != kMissing && file.header.elements[edge_layout.element].count > 0;

        scene::Mesh mesh;
        if (has_faces)
        {
            scene::Primitive triangles;
            if (!build_faces(file, face_layout, vertices, origin, triangles, ctx))
            {
                return false;
            }

            const std::string texture_name = ply_texture_file(file.header.comments);
            if (!texture_name.empty() && !triangles.vertices.uvs.empty())
            {
                const uint32_t image = add_image_file(ctx, out, texture_name);
                scene::Texture texture;
                texture.image = image;
                out.textures.push_back(std::move(texture));

                scene::Material material;
                material.model = scene::ShadingModel::Phong;
                material.phong.emplace();
                material.phong->diffuse = { 1.0f, 1.0f, 1.0f };
                material.phong->diffuse_texture.texture = 0;
                out.materials.push_back(std::move(material));
                triangles.material = 0;
            }
            mesh.primitives.push_back(std::move(triangles));
        }

        if (has_edges)
        {
            scene::Primitive lines;
            if (!build_edges(file, edge_layout, vertices, origin, lines, ctx))
            {
                return false;
            }
            mesh.primitives.push_back(std::move(lines));
        }
        else if (!has_faces)
        {
            scene::Primitive points;
            points.topology = scene::Topology::Points;
            points.origin = origin;
            points.vertices = vertices;
            mesh.primitives.push_back(std::move(points));
        }

        out.meshes.push_back(std::move(mesh));

        scene::Node node;
        node.mesh = 0;
        out.nodes.push_back(std::move(node));

        scene::SceneRoot root;
        root.nodes.push_back(0);
        out.scenes.push_back(std::move(root));
        out.default_scene = 0;

        const char *token = "ascii";
        if (file.header.format == ply::Format::BinaryLittleEndian)
        {
            token = "binary_little_endian";
        }
        else if (file.header.format == ply::Format::BinaryBigEndian)
        {
            token = "binary_big_endian";
        }
        out.source.format = "PLY";
        out.source.version = std::string(token) + " " + file.header.version;
        return true;
    }
} // namespace importer

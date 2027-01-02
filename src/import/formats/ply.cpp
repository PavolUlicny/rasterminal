#include "src/import/formats/formats.h"

#include "src/import/bounds.h"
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
#include <iterator>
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

        // MeshLab names each texture in a header line `comment TextureFile <path>`; a face's
        // texnumber picks one by its order.
        std::vector<std::string> ply_texture_files(const std::vector<std::string> &comments)
        {
            std::vector<std::string> files;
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
                    files.push_back(comment.substr(j, end - j));
                }
            }
            return files;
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
                std::ranges::copy(found, layout.normal.begin());
                claim(found, claimed);
            }

            const std::initializer_list<std::initializer_list<std::string_view>> uv_sets = {
                { "u", "v" }, { "s", "t" }, { "texture_u", "texture_v" }, { "texture_s", "texture_t" }
            };
            const auto has_uv_set = [&element, &found](const std::initializer_list<std::string_view> &names)
            { return find_scalar_set(element, names, found); };
            if (std::ranges::any_of(uv_sets, has_uv_set))
            {
                layout.has_uvs = true;
                std::ranges::copy(found, layout.uv.begin());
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
                std::ranges::copy(scale_set, layout.scale.begin());
                std::ranges::copy(rotation_set, layout.rotation.begin());
                std::ranges::copy(base_color_set, layout.base_color.begin());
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
            const bool colors = std::ranges::any_of(color_sets, has_color_set);
            if (colors)
            {
                std::ranges::copy(found, layout.color.begin());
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
                    if (std::ranges::any_of(found, unsupported))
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
                // Exporters list the coefficients in any order; each name says its index.
                std::vector<std::pair<size_t, size_t>> numbered; // (coefficient, property)
                bool canonical = true;
                for (size_t p = 0; p < element.properties.size(); p++)
                {
                    const ply::Property &property = element.properties[p];
                    if (property.is_list || !property.name.starts_with("f_rest_"))
                    {
                        continue;
                    }
                    const std::string digits = property.name.substr(7);
                    if (digits.empty() || !std::ranges::all_of(digits, [](char c) { return c >= '0' && c <= '9'; }))
                    {
                        continue;
                    }
                    const size_t coefficient = digits.size() <= 4 ? std::stoul(digits) : SIZE_MAX;
                    canonical = canonical && coefficient != SIZE_MAX && std::to_string(coefficient) == digits;
                    numbered.emplace_back(coefficient, p);
                }
                std::ranges::sort(numbered);
                std::vector<size_t> rest;
                rest.reserve(numbered.size());
                for (size_t i = 0; i < numbered.size(); i++)
                {
                    canonical = canonical && numbered[i].first == i;
                    rest.push_back(numbered[i].second);
                }
                if (!rest.empty())
                {
                    const size_t count = rest.size();
                    if (!canonical)
                    {
                        ctx.fail("f_rest properties are not numbered 0 to " + std::to_string(count - 1));
                        return false;
                    }
                    if (count != 9 && count != 24 && count != 45)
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
                else if (property.name.starts_with("splat:") || property.name.starts_with("skin:"))
                {
                    ctx.diagnostics.note("ignored vertex property '" + property.name + "': the name is reserved");
                }
                else
                {
                    layout.custom.push_back(p);
                }
            }
            return true;
        }

        // Float and integer positions keep a zero origin.
        bool has_origin(const std::vector<ply::Column> &vertices, const VertexLayout &layout)
        {
            return vertices[layout.x].type == ply::Type::Float64 || vertices[layout.y].type == ply::Type::Float64 ||
                   vertices[layout.z].type == ply::Type::Float64;
        }

        scene::dvec3 row_position(const std::vector<ply::Column> &vertices, const VertexLayout &layout, size_t row)
        {
            return { vertices[layout.x].value(row), vertices[layout.y].value(row), vertices[layout.z].value(row) };
        }

        // The origin double positions are stored against.
        bool position_origin(
            const ply::File &file,
            size_t element_index,
            const VertexLayout &layout,
            const VertexUse &use,
            scene::dvec3 &origin,
            ImportContext &ctx
        )
        {
            origin = {};
            const std::vector<ply::Column> &columns = file.columns[element_index];
            if (!has_origin(columns, layout))
            {
                return true;
            }
            const BoundsCenter bounds = use.bounds([&](size_t row) { return row_position(columns, layout, row); });
            if (!bounds.fits_float())
            {
                ctx.fail("PLY vertex positions span more than float range");
                return false;
            }
            origin = bounds.center();
            return true;
        }

        // Unused rows get a zero position: the origin ignores them, so their offsets may not fit a
        // float.
        scene::VertexData read_vertices(
            const ply::File &file,
            size_t element_index,
            const VertexLayout &layout,
            const VertexUse &use,
            const scene::dvec3 &origin,
            ImportContext &ctx
        )
        {
            const std::vector<ply::Column> &columns = file.columns[element_index];
            const size_t count = columns[layout.x].size();
            scene::VertexData vertices;
            vertices.positions.resize(count);

            // The origin stays zero for float positions, so this subtraction is exact then.
            for (size_t row = 0; row < count; row++)
            {
                if (!use.used(row))
                {
                    continue;
                }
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
                // 3DGS stores w first and leaves normalizing to the renderer; the scene keeps
                // glTF's x y z w order of a unit quaternion. A zero or non-finite one rotates
                // nothing and becomes the identity.
                size_t degenerate = 0;
                for (size_t row = 0; row < count; row++)
                {
                    std::array<double, 4> q = { columns[layout.rotation[1]].value(row),
                                                columns[layout.rotation[2]].value(row),
                                                columns[layout.rotation[3]].value(row),
                                                columns[layout.rotation[0]].value(row) };
                    // Scaling by the largest component first keeps double components near the
                    // range's ends from overflowing or underflowing the squared norm. A NaN
                    // component can lose the max but still makes the length NaN.
                    const double largest =
                        std::max({ std::fabs(q[0]), std::fabs(q[1]), std::fabs(q[2]), std::fabs(q[3]) });
                    double magnitude = 0.0;
                    if (largest > 0.0 && std::isfinite(largest))
                    {
                        q = { q[0] / largest, q[1] / largest, q[2] / largest, q[3] / largest };
                        magnitude = std::sqrt((q[0] * q[0]) + (q[1] * q[1]) + (q[2] * q[2]) + (q[3] * q[3]));
                    }
                    if (!(magnitude > 0.0) || !std::isfinite(magnitude))
                    {
                        q = { 0.0, 0.0, 0.0, 1.0 };
                        magnitude = 1.0;
                        degenerate++;
                    }
                    for (size_t c = 0; c < 4; c++)
                    {
                        rotation.values[(row * 4) + c] = static_cast<float>(q[c] / magnitude);
                    }
                }
                if (degenerate > 0)
                {
                    ctx.diagnostics.note(
                        std::to_string(degenerate) + (degenerate == 1 ? " splat has" : " splats have") +
                        " a zero or non-finite rotation, read as none"
                    );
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
            size_t alpha = kMissing;
            std::array<size_t, 3> normal = { kMissing, kMissing, kMissing };
            size_t texnumber = kMissing;
            bool has_colors = false;
            bool has_normals = false;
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
                if (std::ranges::any_of(found, unsupported))
                {
                    ctx.fail("face color has an unsupported type");
                    return false;
                }
                std::ranges::copy(found, layout.color.begin());
                layout.has_colors = true;
                claim(found, claimed);

                const size_t alpha = find_scalar_property(element, "alpha");
                layout.alpha = alpha != kMissing ? alpha : find_scalar_property(element, "a");
                if (layout.alpha != kMissing)
                {
                    if (!color_type_supported(element.properties[layout.alpha].type))
                    {
                        ctx.fail("face color has an unsupported type");
                        return false;
                    }
                    claimed[layout.alpha] = true;
                }
                break;
            }

            layout.texnumber = find_scalar_property(element, "texnumber");
            if (layout.texnumber != kMissing)
            {
                if (!is_integer_type(element.properties[layout.texnumber].type))
                {
                    ctx.fail("face texnumber is not an integer");
                    return false;
                }
                claimed[layout.texnumber] = true;
            }

            std::vector<size_t> normal;
            if (find_scalar_set(element, { "nx", "ny", "nz" }, normal))
            {
                layout.has_normals = true;
                std::ranges::copy(normal, layout.normal.begin());
                claim(normal, claimed);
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

        // The tristrips element (Greg Turk's PLY tools): one vertex_indices list holding strips
        // separated by -1.
        struct StripLayout
        {
            size_t element = kMissing;
            size_t indices = kMissing;
        };

        bool detect_strips(const ply::File &file, StripLayout &layout, ImportContext &ctx)
        {
            layout.element = find_element(file.header, "tristrips");
            if (layout.element == kMissing)
            {
                return true;
            }
            const ply::Element &element = file.header.elements[layout.element];
            layout.indices = find_property(element, "vertex_indices");
            if (layout.indices == kMissing)
            {
                ctx.fail("PLY tristrips element has no vertex_indices");
                return false;
            }
            const ply::Property &indices = element.properties[layout.indices];
            if (!indices.is_list || !is_integer_type(indices.type))
            {
                ctx.fail("tristrips vertex_indices is not an integer list");
                return false;
            }
            for (size_t p = 0; p < element.properties.size(); p++)
            {
                if (p != layout.indices)
                {
                    ctx.diagnostics.note("ignored tristrips property '" + element.properties[p].name + "'");
                }
            }
            return true;
        }

        // Triangle indices of every strip row, in file order. Every other triangle of a strip is
        // wound backwards, so its first two corners swap. A triangle that repeats a corner only
        // joins two strips and has no area, so it is left out.
        bool strip_triangles(
            const ply::File &file,
            const StripLayout &strips,
            size_t vertex_count,
            std::vector<uint32_t> &out,
            ImportContext &ctx
        )
        {
            const ply::Column &indices = file.columns[strips.element][strips.indices];
            const size_t row_count = indices.offsets.empty() ? 0 : indices.offsets.size() - 1;
            std::array<uint32_t, 3> window = {};
            size_t run_length = 0;
            // Degenerate triangles in a longer run join strips and are dropped. A run of three
            // indices is one triangle and is kept like a face with a repeated index.
            const auto end_run = [&]
            {
                if (run_length == 3 && (window[0] == window[1] || window[1] == window[2] || window[0] == window[2]))
                {
                    out.insert(out.end(), window.begin(), window.end());
                }
                run_length = 0;
            };
            for (size_t row = 0; row < row_count; row++)
            {
                for (size_t i = indices.offsets[row]; i < indices.offsets[row + 1]; i++)
                {
                    const double value = indices.value(i);
                    if (value == -1.0)
                    {
                        end_run();
                        continue;
                    }
                    if (value < 0.0 || value >= static_cast<double>(vertex_count))
                    {
                        ctx.fail(
                            "tristrips " + std::to_string(row) + " index " +
                            std::to_string(static_cast<long long>(value)) + " is out of range"
                        );
                        return false;
                    }
                    window[0] = window[1];
                    window[1] = window[2];
                    window[2] = static_cast<uint32_t>(value);
                    run_length++;
                    if (run_length < 3 || window[0] == window[1] || window[1] == window[2] || window[0] == window[2])
                    {
                        continue;
                    }
                    const bool odd = (run_length % 2) == 0;
                    out.push_back(odd ? window[1] : window[0]);
                    out.push_back(odd ? window[0] : window[1]);
                    out.push_back(window[2]);
                }
                end_run();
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
                    const float alpha = faces.alpha == kMissing ? 1.0f : color_component(columns[faces.alpha], face);
                    out.faces.colors[face] = { color_component(columns[faces.color[0]], face),
                                               color_component(columns[faces.color[1]], face),
                                               color_component(columns[faces.color[2]], face), alpha };
                }
            }
            if (faces.has_normals)
            {
                out.faces.normals.resize(face_count);
                for (size_t face = 0; face < face_count; face++)
                {
                    out.faces.normals[face] = {
                        static_cast<float>(columns[faces.normal[0]].value(face)),
                        static_cast<float>(columns[faces.normal[1]].value(face)),
                        static_cast<float>(columns[faces.normal[2]].value(face)),
                    };
                }
            }
            return true;
        }

        template <typename T>
        std::vector<T> gather(const std::vector<T> &values, const std::vector<uint32_t> &order, size_t width = 1)
        {
            std::vector<T> out;
            if (values.empty())
            {
                return out;
            }
            out.reserve(order.size() * width);
            for (const uint32_t index : order)
            {
                out.insert(
                    out.end(), values.begin() + static_cast<std::ptrdiff_t>(index * width),
                    values.begin() + static_cast<std::ptrdiff_t>((index + 1) * width)
                );
            }
            return out;
        }

        // The faces of `all` listed in `faces`, with only the vertices they use, in their order of
        // first use, then the vertices in `unused`. A face is a polygon_sizes entry, or a triangle
        // without them; `first_corner` gives where each face's triangle indices start. `remap`
        // holds UINT32_MAX for every vertex on entry and on return, so one buffer serves every call.
        scene::Primitive select_faces(
            const scene::Primitive &all,
            const size_t *faces,
            size_t face_count,
            const std::vector<size_t> &first_corner,
            const std::vector<uint32_t> &unused,
            std::vector<uint32_t> &remap
        )
        {
            scene::Primitive out;
            out.topology = all.topology;
            out.faces.smoothing_kind = all.faces.smoothing_kind;
            out.faces.color_space = all.faces.color_space;
            std::vector<uint32_t> order;
            for (size_t i = 0; i < face_count; i++)
            {
                const size_t face = faces[i];
                for (size_t k = first_corner[face]; k < first_corner[face + 1]; k++)
                {
                    const uint32_t vertex = all.indices[k];
                    if (remap[vertex] == UINT32_MAX)
                    {
                        remap[vertex] = static_cast<uint32_t>(order.size());
                        order.push_back(vertex);
                    }
                    out.indices.push_back(remap[vertex]);
                }
                if (!all.polygon_sizes.empty())
                {
                    out.polygon_sizes.push_back(all.polygon_sizes[face]);
                }
                if (!all.faces.colors.empty())
                {
                    out.faces.colors.push_back(all.faces.colors[face]);
                }
                if (!all.faces.normals.empty())
                {
                    out.faces.normals.push_back(all.faces.normals[face]);
                }
                if (!all.faces.smoothing_groups.empty())
                {
                    out.faces.smoothing_groups.push_back(all.faces.smoothing_groups[face]);
                }
            }
            for (const uint32_t vertex : order)
            {
                remap[vertex] = UINT32_MAX;
            }
            order.insert(order.end(), unused.begin(), unused.end());

            const scene::VertexData &from = all.vertices;
            scene::VertexData &to = out.vertices;
            to.positions = gather(from.positions, order);
            to.normals = gather(from.normals, order);
            to.tangents = gather(from.tangents, order);
            to.tangent_uv_set = from.tangent_uv_set;
            // Without source points each vertex is its own PLY vertex, which the split renumbers.
            to.source_position = from.source_position.empty() ? order : gather(from.source_position, order);
            for (const scene::UvSet &set : from.uvs)
            {
                to.uvs.push_back({ set.name, gather(set.values, order) });
            }
            for (const scene::ColorSet &set : from.colors)
            {
                to.colors.push_back({ set.name, set.space, set.has_alpha, gather(set.values, order) });
            }
            for (const scene::CustomAttribute &attribute : from.custom)
            {
                to.custom.push_back({ attribute.name, attribute.components,
                                      gather(attribute.values, order, attribute.components) });
            }
            return out;
        }

        // One Phong material per TextureFile that a textured triangle primitive uses: the face's
        // texnumber, or the first file. A texnumber of -1 leaves the face without a material. Faces
        // on several textures split into one primitive each. Without TextureFile lines only -1 is
        // a valid texnumber: VCGLib writes the column only for two or more files.
        bool assign_textures(
            const ply::File &file,
            const FaceLayout &faces,
            const std::vector<std::string> &files,
            bool has_faces,
            ImportContext &ctx,
            scene::Scene &out,
            scene::Mesh &mesh
        )
        {
            std::vector<uint32_t> materials(files.size(), scene::NONE);
            const auto material_for = [&](uint32_t texture)
            {
                if (materials[texture] == scene::NONE)
                {
                    scene::Texture entry;
                    entry.image = add_image_file(ctx, out, files[texture]);
                    out.textures.push_back(std::move(entry));

                    scene::Material material;
                    material.model = scene::ShadingModel::Phong;
                    material.phong.emplace();
                    material.phong->diffuse = { 1.0f, 1.0f, 1.0f };
                    material.phong->diffuse_texture.texture = static_cast<uint32_t>(out.textures.size() - 1);
                    materials[texture] = static_cast<uint32_t>(out.materials.size());
                    out.materials.push_back(std::move(material));
                }
                return materials[texture];
            };
            const auto material_or_none = [&](uint32_t texture)
            { return texture == scene::NONE ? scene::NONE : material_for(texture); };

            // Face texture buckets in order of first use; the last slot of `bucket_of` is the
            // untextured one. Checked even when no primitive has UVs to use them.
            std::vector<uint32_t> bucket_texture;
            std::vector<uint32_t> face_bucket;
            if (has_faces && faces.texnumber != kMissing)
            {
                const ply::Column &column = file.columns[faces.element][faces.texnumber];
                std::vector<uint32_t> bucket_of(files.size() + 1, scene::NONE);
                face_bucket.resize(column.size());
                for (size_t face = 0; face < column.size(); face++)
                {
                    const double value = column.value(face);
                    // VCGLib writes -1 for a face without a texture.
                    const bool untextured = value == -1.0;
                    if (!untextured && (value < 0.0 || value >= static_cast<double>(files.size())))
                    {
                        ctx.fail(
                            "face " + std::to_string(face) + " texnumber " +
                            std::to_string(static_cast<long long>(value)) + " names no TextureFile"
                        );
                        return false;
                    }
                    const size_t slot = untextured ? files.size() : static_cast<size_t>(value);
                    if (bucket_of[slot] == scene::NONE)
                    {
                        bucket_of[slot] = static_cast<uint32_t>(bucket_texture.size());
                        bucket_texture.push_back(untextured ? scene::NONE : static_cast<uint32_t>(value));
                    }
                    face_bucket[face] = bucket_of[slot];
                }
            }
            if (files.empty())
            {
                return true;
            }

            std::vector<scene::Primitive> split;
            for (size_t p = 0; p < mesh.primitives.size(); p++)
            {
                scene::Primitive &primitive = mesh.primitives[p];
                if (primitive.topology != scene::Topology::Triangles || primitive.vertices.uvs.empty())
                {
                    continue;
                }
                // The face primitive comes first and is the only one with texnumbers.
                if (p != 0 || bucket_texture.empty())
                {
                    primitive.material = material_for(0);
                    continue;
                }
                if (bucket_texture.size() == 1)
                {
                    primitive.material = material_or_none(bucket_texture[0]);
                    continue;
                }

                // Faces grouped by bucket, each group in file order.
                const size_t face_count = face_bucket.size();
                std::vector<size_t> bucket_start(bucket_texture.size() + 1, 0);
                for (const uint32_t bucket : face_bucket)
                {
                    bucket_start[bucket + 1]++;
                }
                for (size_t b = 0; b < bucket_texture.size(); b++)
                {
                    bucket_start[b + 1] += bucket_start[b];
                }
                std::vector<size_t> grouped(face_count);
                std::vector<size_t> next(bucket_start.begin(), bucket_start.end() - 1);
                std::vector<size_t> first_corner(face_count + 1, 0);
                for (size_t face = 0; face < face_count; face++)
                {
                    grouped[next[face_bucket[face]]++] = face;
                    const size_t corners =
                        primitive.polygon_sizes.empty() ? 3 : (size_t{ primitive.polygon_sizes[face] } - 2) * 3;
                    first_corner[face + 1] = first_corner[face] + corners;
                }

                // Vertices no face uses stay with the first primitive, as they do without a split.
                std::vector<uint32_t> remap(primitive.vertices.count(), UINT32_MAX);
                for (const uint32_t vertex : primitive.indices)
                {
                    remap[vertex] = 0;
                }
                std::vector<uint32_t> unused;
                const std::vector<uint32_t> none;
                for (size_t vertex = 0; vertex < remap.size(); vertex++)
                {
                    if (remap[vertex] == UINT32_MAX)
                    {
                        unused.push_back(static_cast<uint32_t>(vertex));
                    }
                    remap[vertex] = UINT32_MAX;
                }
                for (size_t b = 0; b < bucket_texture.size(); b++)
                {
                    split.push_back(select_faces(
                        primitive, grouped.data() + bucket_start[b], bucket_start[b + 1] - bucket_start[b],
                        first_corner, b == 0 ? unused : none, remap
                    ));
                    split.back().material = material_or_none(bucket_texture[b]);
                }
                primitive = std::move(split.front());
                split.erase(split.begin());
            }
            // Without faces or strips the mesh has no primitive yet, and begin() + 1 would be undefined.
            if (!split.empty())
            {
                mesh.primitives.insert(
                    mesh.primitives.begin() + 1, std::make_move_iterator(split.begin()),
                    std::make_move_iterator(split.end())
                );
            }
            return true;
        }

        bool build_edges(
            const ply::File &file,
            const EdgeLayout &edges,
            const scene::VertexData &read,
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

        // The rows that the elements use. Finding out is worth it only for a file with an origin or
        // with per-corner texture coordinates, where unused rows are not copied. Other files and
        // point clouds use every row.
        VertexUse used_rows(
            const ply::File &file,
            size_t vertex_element,
            const VertexLayout &vertex_layout,
            const FaceLayout *faces,
            const EdgeLayout *edges,
            const std::vector<uint32_t> &strip_indices
        )
        {
            const std::vector<ply::Column> &rows = file.columns[vertex_element];
            const size_t row_count = rows[vertex_layout.x].size();
            VertexUse use(row_count);
            const bool point_cloud = faces == nullptr && edges == nullptr && strip_indices.empty();
            const bool split = faces != nullptr && faces->texcoords != kMissing;
            if (point_cloud || (!split && !has_origin(rows, vertex_layout)))
            {
                use.add_all();
                return use;
            }

            const auto place = [&](size_t row) { return row_position(rows, vertex_layout, row); };
            const auto row_at = [&](const ply::Column &column, size_t i)
            {
                const double index = column.value(i);
                return index >= 0.0 && index < static_cast<double>(row_count) ? static_cast<size_t>(index) : kMissing;
            };
            if (faces != nullptr)
            {
                const ply::Column &indices = file.columns[faces->element][faces->indices];
                std::vector<size_t> face;
                for (size_t f = 0; f + 1 < indices.offsets.size(); f++)
                {
                    face.clear();
                    for (size_t i = indices.offsets[f]; i < indices.offsets[f + 1]; i++)
                    {
                        face.push_back(row_at(indices, i));
                    }
                    use.add(face.size(), [&](size_t k) { return face[k]; }, place);
                }
            }
            for (size_t i = 0; i < strip_indices.size(); i += 3)
            {
                use.add(3, [&](size_t k) { return size_t{ strip_indices[i + k] }; }, place);
            }
            if (edges != nullptr)
            {
                const ply::Column &first = file.columns[edges->element][edges->first];
                const ply::Column &second = file.columns[edges->element][edges->second];
                for (size_t e = 0; e < first.size(); e++)
                {
                    use.add(2, [&](size_t k) { return row_at(k == 0 ? first : second, e); }, place);
                }
            }
            return use;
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
        StripLayout strip_layout;
        if (!detect_faces(file, face_layout, ctx) || !detect_edges(file, edge_layout, ctx) ||
            !detect_strips(file, strip_layout, ctx))
        {
            return false;
        }

        for (size_t e = 0; e < file.header.elements.size(); e++)
        {
            if (e != vertex_element && e != face_layout.element && e != edge_layout.element &&
                e != strip_layout.element)
            {
                ctx.diagnostics.note("ignored element '" + file.header.elements[e].name + "'");
            }
        }

        const bool has_faces = face_layout.element != kMissing && file.header.elements[face_layout.element].count > 0;
        const bool has_edges = edge_layout.element != kMissing && file.header.elements[edge_layout.element].count > 0;
        std::vector<uint32_t> strip_indices;
        if (strip_layout.element != kMissing && !strip_triangles(file, strip_layout, vertex_count, strip_indices, ctx))
        {
            return false;
        }

        scene::dvec3 origin;
        scene::VertexData vertices;
        try
        {
            const VertexUse use = used_rows(
                file, vertex_element, vertex_layout, has_faces ? &face_layout : nullptr,
                has_edges ? &edge_layout : nullptr, strip_indices
            );
            if (!position_origin(file, vertex_element, vertex_layout, use, origin, ctx))
            {
                return false;
            }
            vertices = read_vertices(file, vertex_element, vertex_layout, use, origin, ctx);
        }
        catch (const std::bad_alloc &)
        {
            ctx.fail("out of memory");
            return false;
        }

        scene::Mesh mesh;
        mesh.origin = origin;
        if (has_faces)
        {
            scene::Primitive triangles;
            if (!build_faces(file, face_layout, vertices, triangles, ctx))
            {
                return false;
            }
            mesh.primitives.push_back(std::move(triangles));
        }
        const bool has_strips = !strip_indices.empty();
        if (has_strips)
        {
            scene::Primitive strips;
            strips.topology = scene::Topology::Triangles;
            strips.indices = std::move(strip_indices);
            strips.vertices = vertices;
            mesh.primitives.push_back(std::move(strips));
        }

        const std::vector<std::string> texture_files = ply_texture_files(file.header.comments);
        if ((!texture_files.empty() || face_layout.texnumber != kMissing) &&
            !assign_textures(file, face_layout, texture_files, has_faces, ctx, out, mesh))
        {
            return false;
        }

        if (has_edges)
        {
            scene::Primitive lines;
            if (!build_edges(file, edge_layout, vertices, lines, ctx))
            {
                return false;
            }
            mesh.primitives.push_back(std::move(lines));
        }
        else if (!has_faces && !has_strips)
        {
            scene::Primitive points;
            points.topology = scene::Topology::Points;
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
        out.source.version = file.header.version;
        out.extras.properties.push_back({ "encoding", token });
        return true;
    }
} // namespace importer

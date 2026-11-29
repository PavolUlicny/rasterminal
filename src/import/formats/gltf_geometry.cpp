#include "src/import/formats/gltf_geometry.h"

#include "src/import/byte_reader.h"
#include "src/import/context.h"
#include "src/import/decode/draco.h"
#include "src/import/formats/gltf_accessors.h"
#include "src/import/formats/gltf_document.h"
#include "src/import/formats/gltf_extensions.h"
#include "src/math/linalg.h"
#include "src/scene/attributes.h"
#include "src/scene/scene.h"

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <iterator>
#include <limits>
#include <map>
#include <string>
#include <utility>
#include <vector>

#include "cgltf.h"

namespace importer::gltf
{
    namespace
    {
        std::string primitive_path(size_t mesh, size_t primitive)
        {
            return "mesh " + std::to_string(mesh) + " primitive " + std::to_string(primitive);
        }

        std::string attribute_name(const cgltf_attribute &attribute)
        {
            return json_text(attribute.name);
        }

        // One primitive attribute and the Draco request that carries its data, -1 when it
        // comes from its accessor.
        struct AttributeSource
        {
            const cgltf_attribute *attribute = nullptr;
            int decoded = -1;
        };

        // The KHR_gaussian_splatting attributes of a valid splat primitive, in the order the
        // scene's custom attributes use.
        struct SplatSources
        {
            AttributeSource scale;
            AttributeSource rotation;
            AttributeSource opacity;
            AttributeSource base_color;
            std::vector<AttributeSource> sh;
        };

        struct PrimitiveAttributes
        {
            AttributeSource position;
            AttributeSource normal;
            AttributeSource tangent;
            std::map<int, AttributeSource> texcoords;
            std::map<int, AttributeSource> colors;
            std::map<int, AttributeSource> joints;
            std::map<int, AttributeSource> weights;
            std::vector<AttributeSource> custom;
            SplatSources splat;
            bool has_splat = false;
        };

        bool same_semantic(const cgltf_attribute &a, const cgltf_attribute &b)
        {
            if (a.type != b.type || a.index != b.index)
            {
                return false;
            }
            // Extension attribute names are the only identity cgltf has for them.
            if (a.type != cgltf_attribute_type_custom && a.type != cgltf_attribute_type_invalid)
            {
                return true;
            }
            return json_text(a.name) == json_text(b.name);
        }

        const cgltf_attribute *find_draco_attribute(const cgltf_primitive &primitive, const cgltf_attribute &attribute)
        {
            const cgltf_draco_mesh_compression &compression = primitive.draco_mesh_compression;
            for (size_t i = 0; i < compression.attributes_count; ++i)
            {
                if (same_semantic(compression.attributes[i], attribute))
                {
                    return &compression.attributes[i];
                }
            }
            return nullptr;
        }

        bool
        check_components(const cgltf_attribute &attribute, size_t expected, const std::string &path, ImportContext &ctx)
        {
            const size_t actual = component_count(*attribute.data);
            if (actual != expected)
            {
                ctx.fail(
                    path + ": attribute " + attribute_name(attribute) + " has " + std::to_string(actual) +
                    " components, expected " + std::to_string(expected)
                );
                return false;
            }
            return true;
        }

        bool check_color_components(const cgltf_attribute &attribute, const std::string &path, ImportContext &ctx)
        {
            const size_t actual = component_count(*attribute.data);
            if (actual != 3 && actual != 4)
            {
                ctx.fail(
                    path + ": attribute " + attribute_name(attribute) + " has " + std::to_string(actual) +
                    " components, expected 3 or 4"
                );
                return false;
            }
            return true;
        }

        bool check_set_gaps(
            const std::map<int, AttributeSource> &sets,
            const char *semantic,
            const std::string &path,
            ImportContext &ctx
        )
        {
            size_t expected = 0;
            for (const auto &entry : sets)
            {
                if (entry.first != static_cast<int>(expected))
                {
                    ctx.fail(path + ": " + semantic + " sets have a gap at " + std::to_string(expected));
                    return false;
                }
                ++expected;
            }
            return true;
        }

        bool classify_attributes(
            const cgltf_primitive &primitive,
            const GaussianSplat &splat,
            PrimitiveAttributes &out,
            const std::string &path,
            ImportContext &ctx
        )
        {
            const bool splat_primitive = splat.present && splat.reason.empty();
            for (size_t i = 0; i < primitive.attributes_count; ++i)
            {
                const cgltf_attribute &attribute = primitive.attributes[i];
                const AttributeSource source{ &attribute, -1 };
                if (splat_primitive)
                {
                    AttributeSource *splat_source = nullptr;
                    if (&attribute == splat.scale)
                    {
                        splat_source = &out.splat.scale;
                    }
                    else if (&attribute == splat.rotation)
                    {
                        splat_source = &out.splat.rotation;
                    }
                    else if (&attribute == splat.opacity)
                    {
                        splat_source = &out.splat.opacity;
                    }
                    else if (&attribute == splat.base_color)
                    {
                        splat_source = &out.splat.base_color;
                    }
                    else
                    {
                        const auto entry = std::find(splat.sh.begin(), splat.sh.end(), &attribute);
                        if (entry != splat.sh.end())
                        {
                            const size_t index = static_cast<size_t>(entry - splat.sh.begin());
                            if (out.splat.sh.size() <= index)
                            {
                                out.splat.sh.resize(index + 1);
                            }
                            splat_source = &out.splat.sh[index];
                        }
                    }
                    if (splat_source != nullptr)
                    {
                        *splat_source = source;
                        out.has_splat = true;
                        continue;
                    }
                }
                switch (attribute.type)
                {
                case cgltf_attribute_type_position:
                    out.position = source;
                    break;
                case cgltf_attribute_type_normal:
                    out.normal = source;
                    break;
                case cgltf_attribute_type_tangent:
                    out.tangent = source;
                    break;
                case cgltf_attribute_type_texcoord:
                    out.texcoords[attribute.index] = source;
                    break;
                case cgltf_attribute_type_color:
                    out.colors[attribute.index] = source;
                    break;
                case cgltf_attribute_type_joints:
                    out.joints[attribute.index] = source;
                    break;
                case cgltf_attribute_type_weights:
                    out.weights[attribute.index] = source;
                    break;
                case cgltf_attribute_type_custom:
                    out.custom.push_back(source);
                    break;
                case cgltf_attribute_type_invalid:
                case cgltf_attribute_type_max_enum:
                    ctx.diagnostics.note(path + ": attribute " + attribute_name(attribute) + " is not supported");
                    break;
                }
            }

            // A missing POSITION is the caller's failure; the checks below name attributes.
            if (out.position.attribute == nullptr)
            {
                return true;
            }

            if (!check_components(*out.position.attribute, 3, path, ctx))
            {
                return false;
            }
            if (out.normal.attribute != nullptr && !check_components(*out.normal.attribute, 3, path, ctx))
            {
                return false;
            }
            if (out.tangent.attribute != nullptr && !check_components(*out.tangent.attribute, 4, path, ctx))
            {
                return false;
            }
            if (!std::all_of(
                    out.texcoords.begin(), out.texcoords.end(),
                    [&](const auto &entry) { return check_components(*entry.second.attribute, 2, path, ctx); }
                ))
            {
                return false;
            }
            if (!std::all_of(
                    out.colors.begin(), out.colors.end(),
                    [&](const auto &entry) { return check_color_components(*entry.second.attribute, path, ctx); }
                ))
            {
                return false;
            }
            if (!std::all_of(
                    out.joints.begin(), out.joints.end(),
                    [&](const auto &entry) { return check_components(*entry.second.attribute, 4, path, ctx); }
                ))
            {
                return false;
            }
            if (!std::all_of(
                    out.weights.begin(), out.weights.end(),
                    [&](const auto &entry) { return check_components(*entry.second.attribute, 4, path, ctx); }
                ))
            {
                return false;
            }

            if (!check_set_gaps(out.texcoords, "TEXCOORD", path, ctx) ||
                !check_set_gaps(out.colors, "COLOR", path, ctx) || !check_set_gaps(out.joints, "JOINTS", path, ctx))
            {
                return false;
            }

            const auto missing_weight = std::find_if(
                out.joints.begin(), out.joints.end(),
                [&](const auto &entry) { return out.weights.find(entry.first) == out.weights.end(); }
            );
            if (missing_weight != out.joints.end())
            {
                ctx.fail(
                    path + ": " + attribute_name(*missing_weight->second.attribute) + " has no WEIGHTS_" +
                    std::to_string(missing_weight->first)
                );
                return false;
            }
            const auto missing_joint = std::find_if(
                out.weights.begin(), out.weights.end(),
                [&](const auto &entry) { return out.joints.find(entry.first) == out.joints.end(); }
            );
            if (missing_joint != out.weights.end())
            {
                ctx.fail(
                    path + ": " + attribute_name(*missing_joint->second.attribute) + " has no JOINTS_" +
                    std::to_string(missing_joint->first)
                );
                return false;
            }
            return true;
        }

        bool assign_draco_streams(
            const cgltf_data &data,
            const cgltf_primitive &primitive,
            PrimitiveAttributes &attributes,
            std::vector<decode::DracoAttribute> &requests,
            const std::string &path,
            ImportContext &ctx
        )
        {
            std::vector<AttributeSource *> sources;
            if (attributes.position.attribute != nullptr)
            {
                sources.push_back(&attributes.position);
            }
            if (attributes.normal.attribute != nullptr)
            {
                sources.push_back(&attributes.normal);
            }
            if (attributes.tangent.attribute != nullptr)
            {
                sources.push_back(&attributes.tangent);
            }
            const auto collect = [&sources](std::map<int, AttributeSource> &sets)
            {
                std::transform(
                    sets.begin(), sets.end(), std::back_inserter(sources),
                    [](std::pair<const int, AttributeSource> &entry) { return &entry.second; }
                );
            };
            collect(attributes.texcoords);
            collect(attributes.colors);
            collect(attributes.joints);
            collect(attributes.weights);
            std::transform(
                attributes.custom.begin(), attributes.custom.end(), std::back_inserter(sources),
                [](AttributeSource &entry) { return &entry; }
            );
            if (attributes.has_splat)
            {
                sources.push_back(&attributes.splat.scale);
                sources.push_back(&attributes.splat.rotation);
                sources.push_back(&attributes.splat.opacity);
                sources.push_back(&attributes.splat.base_color);
                std::transform(
                    attributes.splat.sh.begin(), attributes.splat.sh.end(), std::back_inserter(sources),
                    [](AttributeSource &entry) { return &entry; }
                );
            }

            for (AttributeSource *source : sources)
            {
                const cgltf_attribute *entry = find_draco_attribute(primitive, *source->attribute);
                if (entry == nullptr)
                {
                    // An attribute outside the bitstream is read from its accessor; without a
                    // buffer view or sparse data that accessor is all zeros, which in a Draco
                    // primitive means the writer left the attribute out of the extension.
                    const cgltf_accessor &accessor = *source->attribute->data;
                    if (accessor.buffer_view == nullptr && accessor.is_sparse == 0)
                    {
                        ctx.fail(
                            path + ": attribute " + attribute_name(*source->attribute) +
                            " is neither in the Draco bitstream nor in a buffer"
                        );
                        return false;
                    }
                    continue;
                }
                if (entry->data == nullptr)
                {
                    ctx.fail(path + ": a Draco attribute has no accessor");
                    return false;
                }
                decode::DracoAttribute request;
                request.unique_id = static_cast<uint32_t>(cgltf_accessor_index(&data, entry->data));
                request.components = static_cast<uint32_t>(component_count(*source->attribute->data));
                request.integer = source->attribute->type == cgltf_attribute_type_joints;
                requests.push_back(request);
                source->decoded = static_cast<int>(requests.size() - 1);
            }
            return true;
        }

        bool decode_draco_primitive(
            const cgltf_primitive &primitive,
            size_t vertex_count,
            std::vector<decode::DracoAttribute> &requests,
            std::vector<decode::DracoAttribute> &streams,
            decode::DracoGeometry &geometry,
            const std::string &path,
            ImportContext &ctx
        )
        {
            const cgltf_buffer_view *view = primitive.draco_mesh_compression.buffer_view;
            if (view == nullptr)
            {
                ctx.fail(path + ": Draco extension has no buffer view");
                return false;
            }
            const uint8_t *bytes = cgltf_buffer_view_data(view);
            if (bytes == nullptr)
            {
                ctx.fail(path + ": Draco buffer view has no data");
                return false;
            }
            std::string error;
            if (!decode::decode_draco(bytes, view->size, requests, geometry, error))
            {
                ctx.fail(path + ": " + error);
                return false;
            }
            if (geometry.points != vertex_count)
            {
                ctx.fail(
                    path + ": Draco decoded " + std::to_string(geometry.points) + " points, the accessors hold " +
                    std::to_string(vertex_count)
                );
                return false;
            }
            streams = std::move(requests);
            return true;
        }

        bool draco_topology(
            const cgltf_primitive &primitive,
            decode::DracoGeometry &geometry,
            scene::Primitive &out,
            const std::string &path,
            ImportContext &ctx
        )
        {
            const bool point_cloud = geometry.indices.empty();
            switch (primitive.type)
            {
            case cgltf_primitive_type_points:
                if (!point_cloud)
                {
                    ctx.fail(path + ": Draco mesh in a points primitive");
                    return false;
                }
                out.topology = scene::Topology::Points;
                return true;
            case cgltf_primitive_type_triangles:
            case cgltf_primitive_type_triangle_strip:
            case cgltf_primitive_type_triangle_fan:
                if (point_cloud)
                {
                    ctx.fail(path + ": Draco point cloud in a triangle primitive");
                    return false;
                }
                out.topology = scene::Topology::Triangles;
                out.indices = std::move(geometry.indices);
                return true;
            case cgltf_primitive_type_lines:
            case cgltf_primitive_type_line_loop:
            case cgltf_primitive_type_line_strip:
                ctx.fail(
                    path +
                    (point_cloud ? ": Draco point cloud in a line primitive" : ": Draco mesh in a line primitive")
                );
                return false;
            case cgltf_primitive_type_invalid:
            case cgltf_primitive_type_max_enum:
                break;
            }
            ctx.fail(path + ": primitive mode is invalid");
            return false;
        }

        bool check_multiple(size_t count, size_t corners, const std::string &path, ImportContext &ctx)
        {
            if (count % corners != 0)
            {
                ctx.fail(
                    path + ": " + std::to_string(count) + " indices are not a multiple of " + std::to_string(corners)
                );
                return false;
            }
            return true;
        }

        bool expand_topology(
            const cgltf_primitive &primitive,
            size_t vertex_count,
            scene::Primitive &out,
            bool &keep,
            const std::string &path,
            ImportContext &ctx
        )
        {
            std::vector<uint32_t> source_indices;
            const bool indexed = primitive.indices != nullptr;
            if (indexed)
            {
                std::string error;
                if (!read_uints(*primitive.indices, source_indices, error))
                {
                    ctx.fail(path + ": " + error);
                    return false;
                }
            }
            const auto value_at = [&](size_t element) -> uint32_t
            { return indexed ? source_indices[element] : static_cast<uint32_t>(element); };
            const size_t count = indexed ? source_indices.size() : vertex_count;

            switch (primitive.type)
            {
            case cgltf_primitive_type_points:
                out.topology = scene::Topology::Points;
                if (indexed)
                {
                    out.indices = std::move(source_indices);
                }
                return true;
            case cgltf_primitive_type_lines:
                out.topology = scene::Topology::Lines;
                if (!check_multiple(count, 2, path, ctx))
                {
                    return false;
                }
                if (indexed)
                {
                    out.indices = std::move(source_indices);
                }
                return true;
            case cgltf_primitive_type_triangles:
                out.topology = scene::Topology::Triangles;
                if (!check_multiple(count, 3, path, ctx))
                {
                    return false;
                }
                if (indexed)
                {
                    out.indices = std::move(source_indices);
                }
                return true;
            case cgltf_primitive_type_line_strip:
                out.topology = scene::Topology::Lines;
                if (count < 2)
                {
                    ctx.diagnostics.note(path + ": too few vertices for one element");
                    keep = false;
                    return true;
                }
                out.indices.resize((count - 1) * 2);
                for (size_t i = 0; i + 1 < count; ++i)
                {
                    out.indices[(i * 2) + 0] = value_at(i);
                    out.indices[(i * 2) + 1] = value_at(i + 1);
                }
                return true;
            case cgltf_primitive_type_line_loop:
                out.topology = scene::Topology::Lines;
                if (count < 2)
                {
                    ctx.diagnostics.note(path + ": too few vertices for one element");
                    keep = false;
                    return true;
                }
                out.indices.resize(count * 2);
                for (size_t i = 0; i < count; ++i)
                {
                    out.indices[(i * 2) + 0] = value_at(i);
                    out.indices[(i * 2) + 1] = value_at((i + 1) % count);
                }
                return true;
            case cgltf_primitive_type_triangle_strip:
                out.topology = scene::Topology::Triangles;
                if (count < 3)
                {
                    ctx.diagnostics.note(path + ": too few vertices for one element");
                    keep = false;
                    return true;
                }
                out.indices.resize((count - 2) * 3);
                for (size_t i = 0; i + 2 < count; ++i)
                {
                    if (i % 2 == 0)
                    {
                        out.indices[(i * 3) + 0] = value_at(i);
                        out.indices[(i * 3) + 1] = value_at(i + 1);
                    }
                    else
                    {
                        out.indices[(i * 3) + 0] = value_at(i + 1);
                        out.indices[(i * 3) + 1] = value_at(i);
                    }
                    out.indices[(i * 3) + 2] = value_at(i + 2);
                }
                return true;
            case cgltf_primitive_type_triangle_fan:
                out.topology = scene::Topology::Triangles;
                if (count < 3)
                {
                    ctx.diagnostics.note(path + ": too few vertices for one element");
                    keep = false;
                    return true;
                }
                out.indices.resize((count - 2) * 3);
                for (size_t i = 0; i + 2 < count; ++i)
                {
                    out.indices[(i * 3) + 0] = value_at(0);
                    out.indices[(i * 3) + 1] = value_at(i + 1);
                    out.indices[(i * 3) + 2] = value_at(i + 2);
                }
                return true;
            case cgltf_primitive_type_invalid:
            case cgltf_primitive_type_max_enum:
                break;
            }
            ctx.fail(path + ": primitive mode is invalid");
            return false;
        }

        // Each Draco stream backs exactly one attribute, so its values move out.
        bool attribute_floats(
            const AttributeSource &source,
            std::vector<decode::DracoAttribute> &streams,
            const std::string &path,
            ImportContext &ctx,
            std::vector<float> &values
        )
        {
            if (source.decoded >= 0)
            {
                values = std::move(streams[static_cast<size_t>(source.decoded)].floats);
                return true;
            }
            std::string error;
            if (!read_floats(*source.attribute->data, values, error))
            {
                ctx.fail(path + ": attribute " + attribute_name(*source.attribute) + ": " + error);
                return false;
            }
            return true;
        }

        bool attribute_uints(
            const AttributeSource &source,
            std::vector<decode::DracoAttribute> &streams,
            const std::string &path,
            ImportContext &ctx,
            std::vector<uint32_t> &values
        )
        {
            if (source.decoded >= 0)
            {
                values = std::move(streams[static_cast<size_t>(source.decoded)].uints);
                return true;
            }
            std::string error;
            if (!read_uints(*source.attribute->data, values, error))
            {
                ctx.fail(path + ": attribute " + attribute_name(*source.attribute) + ": " + error);
                return false;
            }
            return true;
        }

        std::vector<vec3> as_vec3(const std::vector<float> &values)
        {
            std::vector<vec3> out(values.size() / 3);
            for (size_t i = 0; i < out.size(); ++i)
            {
                out[i] = vec3{ values[(i * 3) + 0], values[(i * 3) + 1], values[(i * 3) + 2] };
            }
            return out;
        }

        std::vector<vec4> as_vec4(const std::vector<float> &values)
        {
            std::vector<vec4> out(values.size() / 4);
            for (size_t i = 0; i < out.size(); ++i)
            {
                out[i] = vec4{ values[(i * 4) + 0], values[(i * 4) + 1], values[(i * 4) + 2], values[(i * 4) + 3] };
            }
            return out;
        }

        std::vector<vec2> as_uvs(const std::vector<float> &values)
        {
            std::vector<vec2> out(values.size() / 2);
            for (size_t i = 0; i < out.size(); ++i)
            {
                out[i] = vec2{ values[(i * 2) + 0], 1.0f - values[(i * 2) + 1] };
            }
            return out;
        }

        std::vector<vec4> as_colors(const std::vector<float> &values, size_t components)
        {
            std::vector<vec4> out(values.size() / components);
            for (size_t i = 0; i < out.size(); ++i)
            {
                out[i] = vec4{ values[(i * components) + 0], values[(i * components) + 1], values[(i * components) + 2],
                               components == 4 ? values[(i * components) + 3] : 1.0f };
            }
            return out;
        }

        bool fill_vertices(
            const PrimitiveAttributes &attributes,
            std::vector<decode::DracoAttribute> &streams,
            scene::Primitive &out,
            const std::string &path,
            ImportContext &ctx
        )
        {
            std::vector<float> values;
            if (!attribute_floats(attributes.position, streams, path, ctx, values))
            {
                return false;
            }
            out.vertices.positions = as_vec3(values);
            if (attributes.normal.attribute != nullptr)
            {
                if (!attribute_floats(attributes.normal, streams, path, ctx, values))
                {
                    return false;
                }
                out.vertices.normals = as_vec3(values);
            }
            if (attributes.tangent.attribute != nullptr)
            {
                if (!attribute_floats(attributes.tangent, streams, path, ctx, values))
                {
                    return false;
                }
                out.vertices.tangents = as_vec4(values);
            }

            if (!attributes.texcoords.empty())
            {
                out.vertices.uvs.resize(attributes.texcoords.size());
                size_t set = 0;
                for (const auto &entry : attributes.texcoords)
                {
                    if (!attribute_floats(entry.second, streams, path, ctx, values))
                    {
                        return false;
                    }
                    out.vertices.uvs[set].values = as_uvs(values);
                    ++set;
                }
            }

            if (!attributes.colors.empty())
            {
                out.vertices.colors.resize(attributes.colors.size());
                size_t set = 0;
                for (const auto &entry : attributes.colors)
                {
                    const size_t components = component_count(*entry.second.attribute->data);
                    if (!attribute_floats(entry.second, streams, path, ctx, values))
                    {
                        return false;
                    }
                    scene::ColorSet &color_set = out.vertices.colors[set];
                    color_set.space = scene::ColorSpace::Linear;
                    color_set.has_alpha = components == 4;
                    color_set.values = as_colors(values, components);
                    ++set;
                }
            }

            if (!attributes.joints.empty())
            {
                out.vertices.joints.resize(attributes.joints.size());
                size_t set = 0;
                for (const auto &entry : attributes.joints)
                {
                    std::vector<uint32_t> joint_values;
                    if (!attribute_uints(entry.second, streams, path, ctx, joint_values))
                    {
                        return false;
                    }
                    const auto too_large = std::find_if(
                        joint_values.begin(), joint_values.end(),
                        [](uint32_t value) { return value > std::numeric_limits<uint16_t>::max(); }
                    );
                    if (too_large != joint_values.end())
                    {
                        ctx.fail(
                            path + ": attribute " + attribute_name(*entry.second.attribute) + " has a joint value of " +
                            std::to_string(*too_large) + ", above 65535"
                        );
                        return false;
                    }
                    std::vector<float> weight_values;
                    if (!attribute_floats(attributes.weights.at(entry.first), streams, path, ctx, weight_values))
                    {
                        return false;
                    }
                    scene::JointSet &joint_set = out.vertices.joints[set];
                    joint_set.joints.resize(joint_values.size() / 4);
                    for (size_t i = 0; i < joint_set.joints.size(); ++i)
                    {
                        joint_set.joints[i] = std::array<uint16_t, 4>{
                            static_cast<uint16_t>(joint_values[(i * 4) + 0]),
                            static_cast<uint16_t>(joint_values[(i * 4) + 1]),
                            static_cast<uint16_t>(joint_values[(i * 4) + 2]),
                            static_cast<uint16_t>(joint_values[(i * 4) + 3]),
                        };
                    }
                    joint_set.weights = as_vec4(weight_values);
                    ++set;
                }
            }

            for (const AttributeSource &source : attributes.custom)
            {
                const size_t components = component_count(*source.attribute->data);
                if (!attribute_floats(source, streams, path, ctx, values))
                {
                    return false;
                }
                scene::CustomAttribute custom;
                custom.name = attribute_name(*source.attribute);
                custom.components = static_cast<uint32_t>(components);
                custom.values = std::move(values);
                out.vertices.custom.push_back(std::move(custom));
            }
            return true;
        }

        bool add_splat_data(
            const PrimitiveAttributes &attributes,
            const GaussianSplat &splat,
            std::vector<decode::DracoAttribute> &streams,
            scene::Primitive &out,
            const std::string &path,
            ImportContext &ctx
        )
        {
            // KHR_gaussian_splatting's degree-0 spherical harmonic basis value.
            constexpr float kShBase = 0.2820947917738781f;
            const size_t count = out.vertices.positions.size();

            std::vector<float> scale;
            std::vector<float> rotation;
            std::vector<float> opacity;
            std::vector<float> base_color;
            if (!attribute_floats(attributes.splat.scale, streams, path, ctx, scale) ||
                !attribute_floats(attributes.splat.rotation, streams, path, ctx, rotation) ||
                !attribute_floats(attributes.splat.opacity, streams, path, ctx, opacity) ||
                !attribute_floats(attributes.splat.base_color, streams, path, ctx, base_color))
            {
                return false;
            }

            scene::ColorSet colors;
            colors.has_alpha = true;
            colors.space = splat.color_space;
            colors.values.resize(count);
            for (size_t i = 0; i < count; ++i)
            {
                colors.values[i] = { 0.5f + (kShBase * base_color[(i * 3) + 0]),
                                     0.5f + (kShBase * base_color[(i * 3) + 1]),
                                     0.5f + (kShBase * base_color[(i * 3) + 2]), opacity[i] };
            }

            scene::CustomAttribute scale_attribute;
            scale_attribute.name = "splat:scale";
            scale_attribute.components = 3;
            scale_attribute.values = std::move(scale);
            out.vertices.custom.push_back(std::move(scale_attribute));

            scene::CustomAttribute rotation_attribute;
            rotation_attribute.name = "splat:rotation";
            rotation_attribute.components = 4;
            rotation_attribute.values = std::move(rotation);
            out.vertices.custom.push_back(std::move(rotation_attribute));

            scene::CustomAttribute opacity_attribute;
            opacity_attribute.name = "splat:opacity";
            opacity_attribute.components = 1;
            opacity_attribute.values = std::move(opacity);
            out.vertices.custom.push_back(std::move(opacity_attribute));

            if (!attributes.splat.sh.empty())
            {
                scene::CustomAttribute sh;
                sh.name = "splat:sh";
                const size_t components = attributes.splat.sh.size() * 3;
                size_t value_count = 0;
                if (!checked_mul(count, components, value_count))
                {
                    ctx.fail(path + ": splat harmonics are too large");
                    return false;
                }
                sh.components = static_cast<uint32_t>(components);
                sh.values.resize(value_count);
                std::vector<float> coefficient;
                for (size_t k = 0; k < attributes.splat.sh.size(); ++k)
                {
                    if (!attribute_floats(attributes.splat.sh[k], streams, path, ctx, coefficient))
                    {
                        return false;
                    }
                    for (size_t i = 0; i < count; ++i)
                    {
                        for (size_t c = 0; c < 3; ++c)
                        {
                            sh.values[((i * sh.components) + (k * 3)) + c] = coefficient[(i * 3) + c];
                        }
                    }
                }
                out.vertices.custom.push_back(std::move(sh));
            }

            if (out.vertices.colors.empty())
            {
                out.vertices.colors.push_back(std::move(colors));
            }
            else
            {
                out.vertices.colors[0] = std::move(colors);
            }
            return true;
        }

        std::vector<vec2> as_uv_deltas(const std::vector<float> &values)
        {
            std::vector<vec2> out(values.size() / 2);
            for (size_t i = 0; i < out.size(); ++i)
            {
                out[i] = vec2{ values[(i * 2) + 0], -values[(i * 2) + 1] };
            }
            return out;
        }

        std::vector<vec4> as_color_deltas(const std::vector<float> &values, size_t components)
        {
            std::vector<vec4> out(values.size() / components);
            for (size_t i = 0; i < out.size(); ++i)
            {
                out[i] = vec4{ values[(i * components) + 0], values[(i * components) + 1], values[(i * components) + 2],
                               components == 4 ? values[(i * components) + 3] : 0.0f };
            }
            return out;
        }

        bool target_floats(
            const cgltf_attribute &attribute, std::vector<float> &values, const std::string &path, ImportContext &ctx
        )
        {
            std::string error;
            if (!read_floats(*attribute.data, values, error))
            {
                ctx.fail(path + ": attribute " + attribute_name(attribute) + ": " + error);
                return false;
            }
            return true;
        }

        bool read_targets(
            const cgltf_data &data, size_t mesh_index, size_t primitive_index, scene::Primitive &out, ImportContext &ctx
        )
        {
            const cgltf_mesh &mesh = data.meshes[mesh_index];
            const cgltf_primitive &primitive = mesh.primitives[primitive_index];
            out.targets.resize(primitive.targets_count);
            for (size_t t = 0; t < primitive.targets_count; ++t)
            {
                scene::MorphTarget &target = out.targets[t];
                if (mesh.target_names != nullptr && t < mesh.target_names_count && mesh.target_names[t] != nullptr)
                {
                    target.name = json_text(mesh.target_names[t]);
                }
                const std::string path = primitive_path(mesh_index, primitive_index) + " target " + std::to_string(t);
                scene::MorphShape shape;
                for (size_t a = 0; a < primitive.targets[t].attributes_count; ++a)
                {
                    const cgltf_attribute &attribute = primitive.targets[t].attributes[a];
                    std::vector<float> values;
                    switch (attribute.type)
                    {
                    case cgltf_attribute_type_position:
                        if (!check_components(attribute, 3, path, ctx) || !target_floats(attribute, values, path, ctx))
                        {
                            return false;
                        }
                        shape.positions = as_vec3(values);
                        break;
                    case cgltf_attribute_type_normal:
                        if (!check_components(attribute, 3, path, ctx) || !target_floats(attribute, values, path, ctx))
                        {
                            return false;
                        }
                        shape.normals = as_vec3(values);
                        break;
                    case cgltf_attribute_type_tangent:
                        if (!check_components(attribute, 3, path, ctx) || !target_floats(attribute, values, path, ctx))
                        {
                            return false;
                        }
                        shape.tangents = as_vec3(values);
                        break;
                    case cgltf_attribute_type_texcoord:
                        if (!check_components(attribute, 2, path, ctx) || !target_floats(attribute, values, path, ctx))
                        {
                            return false;
                        }
                        if (shape.uvs.size() <= static_cast<size_t>(attribute.index))
                        {
                            shape.uvs.resize(static_cast<size_t>(attribute.index) + 1);
                        }
                        shape.uvs[static_cast<size_t>(attribute.index)] = as_uv_deltas(values);
                        break;
                    case cgltf_attribute_type_color:
                    {
                        if (!check_color_components(attribute, path, ctx) ||
                            !target_floats(attribute, values, path, ctx))
                        {
                            return false;
                        }
                        const size_t components = component_count(*attribute.data);
                        if (shape.colors.size() <= static_cast<size_t>(attribute.index))
                        {
                            shape.colors.resize(static_cast<size_t>(attribute.index) + 1);
                        }
                        shape.colors[static_cast<size_t>(attribute.index)] = as_color_deltas(values, components);
                        break;
                    }
                    case cgltf_attribute_type_invalid:
                    case cgltf_attribute_type_joints:
                    case cgltf_attribute_type_weights:
                    case cgltf_attribute_type_custom:
                    case cgltf_attribute_type_max_enum:
                        ctx.diagnostics.note(path + ": attribute " + attribute_name(attribute) + " is not supported");
                        break;
                    }
                }
                target.shapes.push_back(std::move(shape));
            }
            return true;
        }

        void read_variant_mappings(const cgltf_data &data, const cgltf_primitive &primitive, scene::Primitive &out)
        {
            for (size_t i = 0; i < primitive.mappings_count; ++i)
            {
                const cgltf_material_mapping &mapping = primitive.mappings[i];
                const auto material = static_cast<uint32_t>(cgltf_material_index(&data, mapping.material));
                const auto variant = static_cast<uint32_t>(mapping.variant);
                const auto existing = std::find_if(
                    out.variants.begin(), out.variants.end(),
                    [material](const scene::VariantMapping &entry) { return entry.material == material; }
                );
                if (existing == out.variants.end())
                {
                    out.variants.push_back(scene::VariantMapping{ material, {} });
                    out.variants.back().variants.push_back(variant);
                }
                else
                {
                    existing->variants.push_back(variant);
                }
            }
        }

        bool read_primitive(
            const cgltf_data &data,
            size_t mesh_index,
            size_t primitive_index,
            scene::Primitive &out,
            bool &keep,
            ImportContext &ctx
        )
        {
            const cgltf_primitive &primitive = data.meshes[mesh_index].primitives[primitive_index];
            const std::string path = primitive_path(mesh_index, primitive_index);
            keep = true;

            const GaussianSplat splat = read_gaussian_splat(primitive);
            const bool splat_primitive = splat.present && splat.reason.empty();
            if (splat.present && !splat_primitive)
            {
                ctx.diagnostics.note(path + ": KHR_gaussian_splatting " + splat.reason + ", loaded as plain points");
            }

            PrimitiveAttributes attributes;
            if (!classify_attributes(primitive, splat, attributes, path, ctx))
            {
                return false;
            }
            if (attributes.position.attribute == nullptr)
            {
                // glTF: a client should skip a primitive without positions.
                ctx.diagnostics.note(path + ": no POSITION attribute, skipped");
                keep = false;
                return true;
            }
            const size_t vertex_count = attributes.position.attribute->data->count;

            std::vector<decode::DracoAttribute> streams;
            if (primitive.has_draco_mesh_compression != 0)
            {
                std::vector<decode::DracoAttribute> requests;
                decode::DracoGeometry geometry;
                if (!assign_draco_streams(data, primitive, attributes, requests, path, ctx) ||
                    !decode_draco_primitive(primitive, vertex_count, requests, streams, geometry, path, ctx) ||
                    !draco_topology(primitive, geometry, out, path, ctx))
                {
                    return false;
                }
            }
            else if (!expand_topology(primitive, vertex_count, out, keep, path, ctx))
            {
                return false;
            }
            if (!keep)
            {
                return true;
            }

            if (!fill_vertices(attributes, streams, out, path, ctx))
            {
                return false;
            }
            if (splat_primitive && !add_splat_data(attributes, splat, streams, out, path, ctx))
            {
                return false;
            }
            if (!read_targets(data, mesh_index, primitive_index, out, ctx))
            {
                return false;
            }
            read_variant_mappings(data, primitive, out);
            if (splat_primitive)
            {
                read_passthrough(
                    primitive.extras, primitive.extensions, primitive.extensions_count, out.extras,
                    { "KHR_gaussian_splatting" }
                );
            }
            else
            {
                read_passthrough(primitive.extras, primitive.extensions, primitive.extensions_count, out.extras);
            }
            return true;
        }
    } // namespace

    bool read_mesh(const cgltf_data &data, size_t index, scene::Mesh &out, ImportContext &ctx)
    {
        const cgltf_mesh &mesh = data.meshes[index];
        out.name = json_text(mesh.name);
        read_mesh_passthrough(data, mesh, out.extras);
        if (mesh.weights != nullptr)
        {
            out.morph_weights.assign(mesh.weights, mesh.weights + mesh.weights_count);
        }

        for (size_t p = 0; p < mesh.primitives_count; ++p)
        {
            scene::Primitive primitive;
            if (mesh.primitives[p].material != nullptr)
            {
                primitive.material = static_cast<uint32_t>(cgltf_material_index(&data, mesh.primitives[p].material));
            }
            bool keep = true;
            if (!read_primitive(data, index, p, primitive, keep, ctx))
            {
                return false;
            }
            if (keep)
            {
                out.primitives.push_back(std::move(primitive));
            }
        }
        return true;
    }
} // namespace importer::gltf

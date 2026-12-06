#include "src/import/formats/gltf_geometry.h"

#include "src/import/byte_reader.h"
#include "src/import/context.h"
#include "src/import/decode/draco.h"
#include "src/import/formats/gltf_accessors.h"
#include "src/import/formats/gltf_document.h"
#include "src/import/formats/gltf_extensions.h"
#include "src/import/formats/gltf_validate.h"
#include "src/math/linalg.h"
#include "src/scene/attributes.h"
#include "src/scene/scene.h"
#include "src/scene/types.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <iterator>
#include <limits>
#include <map>
#include <optional>
#include <string>
#include <tuple>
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

        // What makes two attributes the same semantic. Extension attribute names are the only
        // identity cgltf has for them; the other types need none.
        using Semantic = std::tuple<cgltf_attribute_type, int, std::string>;

        Semantic semantic(const cgltf_attribute &attribute)
        {
            const bool named =
                attribute.type == cgltf_attribute_type_custom || attribute.type == cgltf_attribute_type_invalid;
            return { attribute.type, attribute.index, named ? json_text(attribute.name) : std::string() };
        }

        // DracoAttribute::normalize_by for an accessor; unset for float accessors.
        std::optional<float> normalize_divisor(const cgltf_accessor &accessor) noexcept
        {
            float divisor = 0.0f;
            switch (accessor.component_type)
            {
            case cgltf_component_type_r_8:
                divisor = 127.0f;
                break;
            case cgltf_component_type_r_8u:
                divisor = 255.0f;
                break;
            case cgltf_component_type_r_16:
                divisor = 32767.0f;
                break;
            case cgltf_component_type_r_16u:
                divisor = 65535.0f;
                break;
            case cgltf_component_type_r_32u:
                break;
            case cgltf_component_type_r_32f:
            case cgltf_component_type_invalid:
            case cgltf_component_type_max_enum:
                return std::nullopt;
            }
            return accessor.normalized != 0 ? divisor : 0.0f;
        }

        // The slot of each Draco attribute by semantic; the first of a repeated one counts.
        std::map<Semantic, size_t> draco_slots(const cgltf_primitive &primitive)
        {
            std::map<Semantic, size_t> slots;
            const cgltf_draco_mesh_compression &compression = primitive.draco_mesh_compression;
            for (size_t i = 0; i < compression.attributes_count; ++i)
            {
                slots.emplace(semantic(compression.attributes[i]), i);
            }
            return slots;
        }

        // KHR_mesh_quantization widens the component types POSITION, NORMAL, TANGENT and
        // TEXCOORD may use beyond the core table.
        bool quantization_used(const cgltf_data &data)
        {
            for (size_t i = 0; i < data.extensions_used_count; ++i)
            {
                if (json_text(data.extensions_used[i]) == "KHR_mesh_quantization")
                {
                    return true;
                }
            }
            return false;
        }

        bool component_type_allowed(const cgltf_attribute &attribute, bool quantized) noexcept
        {
            const cgltf_component_type type = attribute.data->component_type;
            const bool normalized = attribute.data->normalized != 0;
            const bool byte_or_short = type == cgltf_component_type_r_8 || type == cgltf_component_type_r_8u ||
                                       type == cgltf_component_type_r_16 || type == cgltf_component_type_r_16u;
            const bool signed_byte_or_short = type == cgltf_component_type_r_8 || type == cgltf_component_type_r_16;
            const bool unsigned_byte_or_short = type == cgltf_component_type_r_8u || type == cgltf_component_type_r_16u;
            switch (attribute.type)
            {
            case cgltf_attribute_type_position:
                return type == cgltf_component_type_r_32f || (quantized && byte_or_short);
            case cgltf_attribute_type_normal:
            case cgltf_attribute_type_tangent:
                return type == cgltf_component_type_r_32f || (quantized && normalized && signed_byte_or_short);
            case cgltf_attribute_type_texcoord:
                return type == cgltf_component_type_r_32f || (normalized && unsigned_byte_or_short) ||
                       (quantized && byte_or_short);
            case cgltf_attribute_type_color:
            case cgltf_attribute_type_weights:
                return type == cgltf_component_type_r_32f || (normalized && unsigned_byte_or_short);
            case cgltf_attribute_type_joints:
                return unsigned_byte_or_short && !normalized;
            case cgltf_attribute_type_custom:
            case cgltf_attribute_type_invalid:
            case cgltf_attribute_type_max_enum:
                return true;
            }
            return true;
        }

        bool check_attribute_type(
            const cgltf_attribute &attribute, bool quantized, const std::string &path, ImportContext &ctx
        )
        {
            if (component_type_allowed(attribute, quantized))
            {
                return true;
            }
            ctx.fail(
                path + ": " + attribute_name(attribute) + " component type " +
                component_type_name(attribute.data->component_type) + " is not allowed"
            );
            return false;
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
            const cgltf_data &data,
            const cgltf_primitive &primitive,
            const GaussianSplat &splat,
            PrimitiveAttributes &out,
            const std::string &path,
            ImportContext &ctx
        )
        {
            const bool quantized = quantization_used(data);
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

            if (!check_attribute_type(*out.position.attribute, quantized, path, ctx) ||
                !check_components(*out.position.attribute, 3, path, ctx))
            {
                return false;
            }
            if (out.normal.attribute != nullptr &&
                (!check_attribute_type(*out.normal.attribute, quantized, path, ctx) ||
                 !check_components(*out.normal.attribute, 3, path, ctx)))
            {
                return false;
            }
            if (out.tangent.attribute != nullptr &&
                (!check_attribute_type(*out.tangent.attribute, quantized, path, ctx) ||
                 !check_components(*out.tangent.attribute, 4, path, ctx)))
            {
                return false;
            }
            if (!std::all_of(
                    out.texcoords.begin(), out.texcoords.end(),
                    [&](const auto &entry)
                    {
                        return check_attribute_type(*entry.second.attribute, quantized, path, ctx) &&
                               check_components(*entry.second.attribute, 2, path, ctx);
                    }
                ))
            {
                return false;
            }
            if (!std::all_of(
                    out.colors.begin(), out.colors.end(),
                    [&](const auto &entry)
                    {
                        return check_attribute_type(*entry.second.attribute, quantized, path, ctx) &&
                               check_color_components(*entry.second.attribute, path, ctx);
                    }
                ))
            {
                return false;
            }
            if (!std::all_of(
                    out.joints.begin(), out.joints.end(),
                    [&](const auto &entry)
                    {
                        return check_attribute_type(*entry.second.attribute, quantized, path, ctx) &&
                               check_components(*entry.second.attribute, 4, path, ctx);
                    }
                ))
            {
                return false;
            }
            if (!std::all_of(
                    out.weights.begin(), out.weights.end(),
                    [&](const auto &entry)
                    {
                        return check_attribute_type(*entry.second.attribute, quantized, path, ctx) &&
                               check_components(*entry.second.attribute, 4, path, ctx);
                    }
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

        // Every attribute, and the indices if any, carry data of their own: a buffer view, or
        // sparse values over zeros. An accessor with neither is one Draco fills.
        bool has_uncompressed_data(const cgltf_primitive &primitive) noexcept
        {
            const auto has_data = [](const cgltf_accessor &accessor)
            { return accessor.buffer_view != nullptr || accessor.is_sparse != 0; };
            return std::all_of(
                       primitive.attributes, primitive.attributes + primitive.attributes_count,
                       [&](const cgltf_attribute &attribute) { return has_data(*attribute.data); }
                   ) &&
                   (primitive.indices == nullptr || has_data(*primitive.indices));
        }

        bool assign_draco_streams(
            const cgltf_primitive &primitive,
            const std::vector<uint32_t> *draco_ids,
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

            const std::map<Semantic, size_t> slots = draco_slots(primitive);
            for (AttributeSource *source : sources)
            {
                const auto entry = slots.find(semantic(*source->attribute));
                if (entry == slots.end())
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
                if (draco_ids == nullptr || draco_ids->size() != primitive.draco_mesh_compression.attributes_count)
                {
                    ctx.fail(path + ": the Draco attribute ids could not be read");
                    return false;
                }
                decode::DracoAttribute request;
                request.unique_id = (*draco_ids)[entry->second];
                request.components = static_cast<uint32_t>(component_count(*source->attribute->data));
                request.integer = source->attribute->type == cgltf_attribute_type_joints;
                request.normalize_by = normalize_divisor(*source->attribute->data);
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
            // For a triangle list the accessor describes the decoded indices, so their counts must
            // agree, as the point count does above. A strip's accessor counts strip corners,
            // while Draco decodes the strip's triangles as a list.
            if (primitive.type == cgltf_primitive_type_triangles && primitive.indices != nullptr &&
                primitive.indices->count != geometry.indices.size())
            {
                ctx.fail(
                    path + ": Draco decoded " + std::to_string(geometry.indices.size()) +
                    " indices, the index accessor holds " + std::to_string(primitive.indices->count)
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
            case cgltf_primitive_type_triangle_fan:
                ctx.fail(path + ": KHR_draco_mesh_compression allows triangles and triangle strips, not fans");
                return false;
            case cgltf_primitive_type_triangles:
            case cgltf_primitive_type_triangle_strip:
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
            const cgltf_accessor &position,
            scene::Primitive &out,
            bool &keep,
            const std::string &path,
            ImportContext &ctx,
            ZeroFillBudget &budget
        )
        {
            const bool indexed = primitive.indices != nullptr;
            const size_t count = indexed ? primitive.indices->count : position.count;
            // Ragged lists fail before the indices are read, so a bad count costs no allocation.
            if ((primitive.type == cgltf_primitive_type_lines && !check_multiple(count, 2, path, ctx)) ||
                (primitive.type == cgltf_primitive_type_triangles && !check_multiple(count, 3, path, ctx)))
            {
                return false;
            }
            // Strips, loops and fans expand to at most three indices per source element. Without
            // index data and without position data, only the declared count sizes them, so the
            // expansion is charged to the zero-fill budget.
            const bool expands = primitive.type == cgltf_primitive_type_line_strip ||
                                 primitive.type == cgltf_primitive_type_line_loop ||
                                 primitive.type == cgltf_primitive_type_triangle_strip ||
                                 primitive.type == cgltf_primitive_type_triangle_fan;
            size_t expanded = 0;
            if (expands && (!checked_mul(count, 3, expanded) || expanded > UINT32_MAX))
            {
                ctx.fail(path + ": " + std::to_string(count) + " elements are too many");
                return false;
            }
            if (expands && !indexed && position.buffer_view == nullptr &&
                !budget.take(uint64_t{ expanded } * sizeof(uint32_t)))
            {
                ctx.fail(
                    path + ": " + std::to_string(count) +
                    " zero-filled vertices expand to more indices than the file can justify"
                );
                return false;
            }

            std::vector<uint32_t> source_indices;
            if (indexed)
            {
                std::string error;
                if (!read_uints(*primitive.indices, source_indices, budget, error))
                {
                    ctx.fail(path + ": " + error);
                    return false;
                }
                if (primitive.indices->is_sparse != 0 && std::any_of(
                                                             source_indices.begin(), source_indices.end(),
                                                             [&](uint32_t index) { return index >= position.count; }
                                                         ))
                {
                    ctx.fail(path + ": an index is past the vertex count");
                    return false;
                }
            }
            const auto value_at = [&](size_t element) -> uint32_t
            { return indexed ? source_indices[element] : static_cast<uint32_t>(element); };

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
                if (indexed)
                {
                    out.indices = std::move(source_indices);
                }
                return true;
            case cgltf_primitive_type_triangles:
                out.topology = scene::Topology::Triangles;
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
            ZeroFillBudget &budget,
            std::vector<float> &values
        )
        {
            if (source.decoded >= 0)
            {
                values = std::move(streams[static_cast<size_t>(source.decoded)].floats);
                return true;
            }
            std::string error;
            if (!read_floats(*source.attribute->data, values, budget, error))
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
            ZeroFillBudget &budget,
            std::vector<uint32_t> &values
        )
        {
            if (source.decoded >= 0)
            {
                values = std::move(streams[static_cast<size_t>(source.decoded)].uints);
                return true;
            }
            std::string error;
            if (!read_uints(*source.attribute->data, values, budget, error))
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
            ImportContext &ctx,
            ZeroFillBudget &budget
        )
        {
            std::vector<float> values;
            if (!attribute_floats(attributes.position, streams, path, ctx, budget, values))
            {
                return false;
            }
            out.vertices.positions = as_vec3(values);
            if (attributes.normal.attribute != nullptr)
            {
                if (!attribute_floats(attributes.normal, streams, path, ctx, budget, values))
                {
                    return false;
                }
                out.vertices.normals = as_vec3(values);
            }
            if (attributes.tangent.attribute != nullptr)
            {
                if (!attribute_floats(attributes.tangent, streams, path, ctx, budget, values))
                {
                    return false;
                }
                out.vertices.tangents = as_vec4(values);
                // TANGENT's w is a sign; rounded and quantized files store it near +1 or -1.
                for (size_t v = 0; v < out.vertices.tangents.size(); v++)
                {
                    float &sign = out.vertices.tangents[v].w;
                    if (!std::isfinite(sign) || sign == 0.0f)
                    {
                        ctx.fail(path + ": TANGENT " + std::to_string(v) + " has a w that is not a sign");
                        return false;
                    }
                    sign = sign < 0.0f ? -1.0f : 1.0f;
                }
            }

            if (!attributes.texcoords.empty())
            {
                out.vertices.uvs.resize(attributes.texcoords.size());
                size_t set = 0;
                for (const auto &entry : attributes.texcoords)
                {
                    if (!attribute_floats(entry.second, streams, path, ctx, budget, values))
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
                    if (!attribute_floats(entry.second, streams, path, ctx, budget, values))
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
                    if (!attribute_uints(entry.second, streams, path, ctx, budget, joint_values))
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
                    if (!attribute_floats(
                            attributes.weights.at(entry.first), streams, path, ctx, budget, weight_values
                        ))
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
                if (!attribute_floats(source, streams, path, ctx, budget, values))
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
            ImportContext &ctx,
            ZeroFillBudget &budget
        )
        {
            // KHR_gaussian_splatting's degree-0 spherical harmonic basis value.
            constexpr float kShBase = 0.2820947917738781f;
            const size_t count = out.vertices.positions.size();

            std::vector<float> scale;
            std::vector<float> rotation;
            std::vector<float> opacity;
            std::vector<float> base_color;
            if (!attribute_floats(attributes.splat.scale, streams, path, ctx, budget, scale) ||
                !attribute_floats(attributes.splat.rotation, streams, path, ctx, budget, rotation) ||
                !attribute_floats(attributes.splat.opacity, streams, path, ctx, budget, opacity) ||
                !attribute_floats(attributes.splat.base_color, streams, path, ctx, budget, base_color))
            {
                return false;
            }

            // The extension stores unit quaternions, so renderers skip normalizing. snorm8
            // rounding moves the length by up to 2 * 0.5 / 127, under the tolerance; anything
            // further is not a rotation.
            constexpr double kRotationTolerance = 0.01;
            for (size_t i = 0; i < count; ++i)
            {
                float *q = &rotation[i * 4];
                double squared = 0.0;
                for (size_t c = 0; c < 4; ++c)
                {
                    const auto component = static_cast<double>(q[c]);
                    squared += component * component;
                }
                const double length = std::sqrt(squared);
                if (!(std::fabs(length - 1.0) <= kRotationTolerance))
                {
                    ctx.fail(
                        path + ": KHR_gaussian_splatting:ROTATION " + std::to_string(i) + " is not a unit quaternion"
                    );
                    return false;
                }
                for (size_t c = 0; c < 4; ++c)
                {
                    q[c] = static_cast<float>(static_cast<double>(q[c]) / length);
                }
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
                    if (!attribute_floats(attributes.splat.sh[k], streams, path, ctx, budget, coefficient))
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
                // An authored COLOR_0 is the fallback for renderers without splats. It moves to
                // the end so the sets after it keep their places.
                std::swap(out.vertices.colors[0], colors);
                colors.name = "COLOR_0";
                out.vertices.colors.push_back(std::move(colors));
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
            const cgltf_attribute &attribute,
            std::vector<float> &values,
            const std::string &path,
            ImportContext &ctx,
            ZeroFillBudget &budget
        )
        {
            std::string error;
            if (!read_floats(*attribute.data, values, budget, error))
            {
                ctx.fail(path + ": attribute " + attribute_name(attribute) + ": " + error);
                return false;
            }
            return true;
        }

        bool read_targets(
            const cgltf_data &data,
            size_t mesh_targets,
            size_t mesh_index,
            size_t primitive_index,
            const PrimitiveAttributes &base,
            scene::Primitive &out,
            ImportContext &ctx,
            ZeroFillBudget &budget
        )
        {
            const cgltf_mesh &mesh = data.meshes[mesh_index];
            const cgltf_primitive &primitive = mesh.primitives[primitive_index];
            if (primitive.targets_count == 0)
            {
                // Beside primitives with targets, this one has as many, none of which move it.
                // Few bytes of JSON can ask for many of them, so they count as zero fill.
                if (!budget.take(uint64_t{ mesh_targets } * (sizeof(scene::MorphTarget) + sizeof(scene::MorphShape))))
                {
                    ctx.fail(
                        primitive_path(mesh_index, primitive_index) + ": " + std::to_string(mesh_targets) +
                        " implied morph targets exceed what the file can justify"
                    );
                    return false;
                }
                scene::MorphTarget still;
                still.shapes.emplace_back();
                out.targets.assign(mesh_targets, still);
                return true;
            }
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
                        if (!check_components(attribute, 3, path, ctx) ||
                            !target_floats(attribute, values, path, ctx, budget))
                        {
                            return false;
                        }
                        shape.positions = as_vec3(values);
                        break;
                    case cgltf_attribute_type_normal:
                        if (!check_components(attribute, 3, path, ctx) ||
                            !target_floats(attribute, values, path, ctx, budget))
                        {
                            return false;
                        }
                        shape.normals = as_vec3(values);
                        break;
                    case cgltf_attribute_type_tangent:
                        if (!check_components(attribute, 3, path, ctx) ||
                            !target_floats(attribute, values, path, ctx, budget))
                        {
                            return false;
                        }
                        shape.tangents = as_vec3(values);
                        break;
                    case cgltf_attribute_type_texcoord:
                        if (base.texcoords.find(attribute.index) == base.texcoords.end())
                        {
                            ctx.fail(path + ": TEXCOORD_" + std::to_string(attribute.index) + " has no base set");
                            return false;
                        }
                        if (!check_components(attribute, 2, path, ctx) ||
                            !target_floats(attribute, values, path, ctx, budget))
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
                        if (base.colors.find(attribute.index) == base.colors.end())
                        {
                            ctx.fail(path + ": COLOR_" + std::to_string(attribute.index) + " has no base set");
                            return false;
                        }
                        if (!check_color_components(attribute, path, ctx) ||
                            !target_floats(attribute, values, path, ctx, budget))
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
            std::map<uint32_t, size_t> entry_of_material;
            for (size_t i = 0; i < primitive.mappings_count; ++i)
            {
                const cgltf_material_mapping &mapping = primitive.mappings[i];
                const auto material = static_cast<uint32_t>(cgltf_material_index(&data, mapping.material));
                const auto variant = static_cast<uint32_t>(mapping.variant);
                const auto [entry, added] = entry_of_material.emplace(material, out.variants.size());
                if (added)
                {
                    out.variants.push_back(scene::VariantMapping{ material, {} });
                }
                out.variants[entry->second].variants.push_back(variant);
            }
        }

        bool read_primitive(
            const cgltf_data &data,
            size_t mesh_targets,
            const std::vector<uint32_t> *draco_ids,
            size_t mesh_index,
            size_t primitive_index,
            scene::Primitive &out,
            bool &keep,
            ImportContext &ctx,
            ZeroFillBudget &budget
        )
        {
            const cgltf_primitive &primitive = data.meshes[mesh_index].primitives[primitive_index];
            const std::string path = primitive_path(mesh_index, primitive_index);
            keep = true;

            const GaussianSplat splat = read_gaussian_splat(primitive);
            const bool splat_primitive = splat.present && splat.reason.empty();
            if (splat.present && !splat_primitive &&
                !may_degrade(
                    data, "KHR_gaussian_splatting",
                    path + ": KHR_gaussian_splatting " + splat.reason + ", loaded as plain points", ctx
                ))
            {
                return false;
            }

            PrimitiveAttributes attributes;
            if (!classify_attributes(data, primitive, splat, attributes, path, ctx))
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
            // Draco decodes on little-endian hosts only. Elsewhere a primitive whose accessors
            // carry the data uncompressed as well, which the optional extension allows, uses it.
            const bool use_draco = primitive.has_draco_mesh_compression != 0 &&
                                   (HOST_ORDER == ByteOrder::Little || !has_uncompressed_data(primitive) ||
                                    extension_required(data, "KHR_draco_mesh_compression"));
            if (use_draco)
            {
                std::vector<decode::DracoAttribute> requests;
                decode::DracoGeometry geometry;
                if (!assign_draco_streams(primitive, draco_ids, attributes, requests, path, ctx) ||
                    !decode_draco_primitive(primitive, vertex_count, requests, streams, geometry, path, ctx) ||
                    !draco_topology(primitive, geometry, out, path, ctx))
                {
                    return false;
                }
            }
            else if (!expand_topology(primitive, *attributes.position.attribute->data, out, keep, path, ctx, budget))
            {
                return false;
            }
            if (!keep)
            {
                return true;
            }

            if (!fill_vertices(attributes, streams, out, path, ctx, budget))
            {
                return false;
            }
            if (splat_primitive && !add_splat_data(attributes, splat, streams, out, path, ctx, budget))
            {
                return false;
            }
            if (!read_targets(data, mesh_targets, mesh_index, primitive_index, attributes, out, ctx, budget))
            {
                return false;
            }
            // add_splat_data put the splat color at set 0 and moved an authored COLOR_0 behind the
            // other sets, so its morph deltas move there too.
            if (splat_primitive && !attributes.colors.empty())
            {
                const size_t moved = attributes.colors.size();
                for (scene::MorphTarget &target : out.targets)
                {
                    for (scene::MorphShape &shape : target.shapes)
                    {
                        if (!shape.colors.empty() && !shape.colors[0].empty())
                        {
                            shape.colors.resize(std::max(shape.colors.size(), moved + 1));
                            shape.colors[moved] = std::move(shape.colors[0]);
                            shape.colors[0].clear();
                        }
                    }
                }
            }
            read_variant_mappings(data, primitive, out);
            // KHR_gaussian_splatting stays whole in extras, so values the scene does not model,
            // such as projection and sortingMethod, survive with the rest.
            read_passthrough(data, primitive.extras, primitive.extensions, primitive.extensions_count, out.extras);
            return true;
        }
    } // namespace

    bool read_mesh(
        const cgltf_data &data,
        const DracoIds &draco_ids,
        size_t index,
        scene::Mesh &out,
        ImportContext &ctx,
        ZeroFillBudget &budget
    )
    {
        const cgltf_mesh &mesh = data.meshes[index];
        out.name = json_text(mesh.name);
        read_passthrough(data, mesh.extras, mesh.extensions, mesh.extensions_count, out.extras);
        if (mesh.weights != nullptr)
        {
            out.morph_weights.assign(mesh.weights, mesh.weights + mesh.weights_count);
        }

        const size_t mesh_targets = morph_target_count(mesh);
        for (size_t p = 0; p < mesh.primitives_count; ++p)
        {
            scene::Primitive primitive;
            if (mesh.primitives[p].material != nullptr)
            {
                primitive.material = static_cast<uint32_t>(cgltf_material_index(&data, mesh.primitives[p].material));
            }
            bool keep = true;
            const std::vector<uint32_t> *ids =
                index < draco_ids.size() && p < draco_ids[index].size() ? &draco_ids[index][p] : nullptr;
            if (!read_primitive(data, mesh_targets, ids, index, p, primitive, keep, ctx, budget))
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

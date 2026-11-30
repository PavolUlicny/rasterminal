// The checks in this file are ported from cgltf_validate in cgltf (Johannes Kuhlmann, MIT
// License, see THIRD_PARTY_NOTICES): same checks, same order, same conditions. Only the
// arithmetic differs: sizes are overflow-checked and index scans read little-endian.

#include "src/import/formats/gltf_validate.h"

#include "src/import/byte_reader.h"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

#include "cgltf.h"

namespace importer::gltf
{
    namespace
    {
        // "kind index: what", the shape of every message this file returns.
        std::string message(const char *kind, size_t index, const char *what)
        {
            return std::string(kind) + ' ' + std::to_string(index) + ": " + what;
        }

        // "kind index subkind subindex: what", for the checks inside meshes and animations.
        std::string message(const char *kind, size_t index, const char *subkind, size_t subindex, const char *what)
        {
            return std::string(kind) + ' ' + std::to_string(index) + ' ' + subkind + ' ' + std::to_string(subindex) +
                   ": " + what;
        }

        // Whether the bytes a scan reads, [view.offset + offset, view.offset + offset +
        // count * component_size), lie inside the buffer, with no sum wrapping. cgltf scans
        // sparse indices before the buffer-view loop has checked a view against its buffer,
        // so without this gate a scan could read past a loaded buffer.
        bool scan_fits(
            const cgltf_buffer_view &view,
            const cgltf_buffer &buffer,
            size_t offset,
            size_t count,
            size_t component_size
        ) noexcept
        {
            size_t start = 0;
            size_t span = 0;
            if (!checked_add(view.offset, offset, start) || !checked_mul(count, component_size, span))
            {
                return false;
            }
            return in_bounds(start, span, buffer.size);
        }

        // cgltf_calc_index_bound: the largest index value, read little-endian at byte
        // offsets instead of through cgltf's host-order casts. The caller has proved the
        // range inside buffer->size bytes, which Document guarantees the loaded data holds
        // at least, so the loads stay inside the buffer.
        size_t
        index_bound(const cgltf_buffer_view &view, size_t offset, cgltf_component_type type, size_t count) noexcept
        {
            const uint8_t *const data = static_cast<const uint8_t *>(view.buffer->data) + view.offset + offset;
            size_t bound = 0;
            switch (type)
            {
            case cgltf_component_type_r_8u:
                for (size_t i = 0; i < count; ++i)
                {
                    bound = std::max<size_t>(bound, load_le<uint8_t>(data + i));
                }
                break;
            case cgltf_component_type_r_16u:
                for (size_t i = 0; i < count; ++i)
                {
                    bound = std::max<size_t>(bound, load_le<uint16_t>(data + (i * 2)));
                }
                break;
            case cgltf_component_type_r_32u:
                for (size_t i = 0; i < count; ++i)
                {
                    bound = std::max<size_t>(bound, load_le<uint32_t>(data + (i * 4)));
                }
                break;
            default:
                break;
            }
            return bound;
        }
    } // namespace

    size_t morph_target_count(const cgltf_mesh &mesh) noexcept
    {
        const cgltf_primitive *const begin = mesh.primitives;
        const cgltf_primitive *const end = begin + mesh.primitives_count;
        const cgltf_primitive *const first =
            std::find_if(begin, end, [](const cgltf_primitive &p) { return p.targets_count != 0; });
        return first != end ? first->targets_count : 0;
    }

    std::string validate(const cgltf_data &data)
    {
        // Pointers cgltf dereferences without checking (sparse buffer views and their
        // buffers, attribute accessors, scene nodes, animation samplers and their accessors)
        // are null-checked here and fail with a message instead; a parsed document never
        // holds a null one, so this changes no accept or reject outcome.

        for (size_t i = 0; i < data.accessors_count; ++i)
        {
            const cgltf_accessor &accessor = data.accessors[i];

            if (accessor.component_type == cgltf_component_type_invalid)
            {
                return message("accessor", i, "component type is invalid");
            }
            if (accessor.type == cgltf_type_invalid)
            {
                return message("accessor", i, "type is invalid");
            }

            // A padded matrix's last column ends at its last component; the padding after it
            // may lie past the buffer view.
            const size_t element_size = cgltf_calc_size(accessor.type, accessor.component_type);
            const size_t component_size = cgltf_component_size(accessor.component_type);
            const size_t dim = accessor.type == cgltf_type_mat2   ? 2
                               : accessor.type == cgltf_type_mat3 ? 3
                               : accessor.type == cgltf_type_mat4 ? 4
                                                                  : 0;
            const size_t last_element = dim != 0 && component_size < 4
                                            ? element_size - (element_size / dim) + (dim * component_size)
                                            : element_size;

            if (accessor.buffer_view != nullptr)
            {
                if (accessor.count == 0)
                {
                    // With count 0, cgltf's wrapped stride * (count - 1) turns its
                    // requirement into offset + element_size - stride, which is just
                    // offset for a tightly packed accessor.
                    if (accessor.offset > accessor.buffer_view->size)
                    {
                        return message("accessor", i, "data runs past its buffer view");
                    }
                }
                else
                {
                    size_t span = 0;
                    size_t last = 0;
                    size_t required = 0;
                    if (!checked_mul(accessor.stride, accessor.count - 1, span) ||
                        !checked_add(accessor.offset, span, last) || !checked_add(last, last_element, required) ||
                        accessor.buffer_view->size < required)
                    {
                        return message("accessor", i, "data runs past its buffer view");
                    }
                }
            }

            if (accessor.is_sparse != 0)
            {
                const cgltf_accessor_sparse &sparse = accessor.sparse;
                if (sparse.indices_buffer_view == nullptr)
                {
                    return message("accessor", i, "sparse indices have no buffer view");
                }
                if (sparse.values_buffer_view == nullptr)
                {
                    return message("accessor", i, "sparse values have no buffer view");
                }

                const size_t indices_component_size = cgltf_component_size(sparse.indices_component_type);
                size_t indices_span = 0;
                size_t values_span = 0;
                size_t indices_required = 0;
                size_t values_required = 0;
                if (!checked_mul(indices_component_size, sparse.count, indices_span) ||
                    !checked_add(sparse.indices_byte_offset, indices_span, indices_required) ||
                    !checked_mul(element_size, sparse.count == 0 ? 0 : sparse.count - 1, values_span) ||
                    !checked_add(values_span, sparse.count == 0 ? 0 : last_element, values_span) ||
                    !checked_add(sparse.values_byte_offset, values_span, values_required) ||
                    sparse.indices_buffer_view->size < indices_required ||
                    sparse.values_buffer_view->size < values_required)
                {
                    return message("accessor", i, "sparse indices or values run past their buffer view");
                }

                if (sparse.indices_component_type != cgltf_component_type_r_8u &&
                    sparse.indices_component_type != cgltf_component_type_r_16u &&
                    sparse.indices_component_type != cgltf_component_type_r_32u)
                {
                    return message("accessor", i, "sparse indices component type is not unsigned");
                }

                const cgltf_buffer_view &indices_view = *sparse.indices_buffer_view;
                if (indices_view.buffer == nullptr)
                {
                    return message("accessor", i, "sparse indices have no buffer");
                }
                if (indices_view.buffer->data != nullptr)
                {
                    if (!scan_fits(
                            indices_view, *indices_view.buffer, sparse.indices_byte_offset, sparse.count,
                            indices_component_size
                        ))
                    {
                        return message("accessor", i, "sparse indices run past their buffer");
                    }
                    if (index_bound(
                            indices_view, sparse.indices_byte_offset, sparse.indices_component_type, sparse.count
                        ) >= accessor.count)
                    {
                        return message("accessor", i, "a sparse index is out of range");
                    }
                }
            }
        }

        for (size_t i = 0; i < data.buffer_views_count; ++i)
        {
            const cgltf_buffer_view &view = data.buffer_views[i];

            size_t required = 0;
            if (!checked_add(view.offset, view.size, required) ||
                (view.buffer != nullptr && view.buffer->size < required))
            {
                return message("buffer view", i, "runs past its buffer");
            }

            if (view.has_meshopt_compression != 0)
            {
                const cgltf_meshopt_compression &compressed = view.meshopt_compression;

                size_t source_end = 0;
                if (compressed.buffer == nullptr || !checked_add(compressed.offset, compressed.size, source_end) ||
                    compressed.buffer->size < source_end)
                {
                    return message("buffer view", i, "meshopt source runs past its buffer");
                }

                if (view.stride != 0 && compressed.stride != view.stride)
                {
                    return message("buffer view", i, "meshopt stride disagrees with the view stride");
                }

                size_t decoded_size = 0;
                if (!checked_mul(compressed.stride, compressed.count, decoded_size) || view.size != decoded_size)
                {
                    return message("buffer view", i, "size is not stride * count");
                }

                if (compressed.mode == cgltf_meshopt_compression_mode_invalid)
                {
                    return message("buffer view", i, "meshopt mode is invalid");
                }
                if (compressed.mode == cgltf_meshopt_compression_mode_attributes &&
                    (compressed.stride % 4 != 0 || compressed.stride > 256))
                {
                    return message(
                        "buffer view", i, "meshopt attributes stride must be a multiple of 4 and at most 256"
                    );
                }
                if (compressed.mode == cgltf_meshopt_compression_mode_triangles && compressed.count % 3 != 0)
                {
                    return message("buffer view", i, "meshopt triangles count is not a multiple of 3");
                }
                if ((compressed.mode == cgltf_meshopt_compression_mode_triangles ||
                     compressed.mode == cgltf_meshopt_compression_mode_indices) &&
                    compressed.stride != 2 && compressed.stride != 4)
                {
                    return message("buffer view", i, "meshopt indices stride must be 2 or 4");
                }
                if ((compressed.mode == cgltf_meshopt_compression_mode_triangles ||
                     compressed.mode == cgltf_meshopt_compression_mode_indices) &&
                    compressed.filter != cgltf_meshopt_compression_filter_none)
                {
                    return message("buffer view", i, "meshopt indices do not accept a filter");
                }
                if (compressed.filter == cgltf_meshopt_compression_filter_octahedral && compressed.stride != 4 &&
                    compressed.stride != 8)
                {
                    return message("buffer view", i, "meshopt octahedral filter stride must be 4 or 8");
                }
                if (compressed.filter == cgltf_meshopt_compression_filter_quaternion && compressed.stride != 8)
                {
                    return message("buffer view", i, "meshopt quaternion filter stride must be 8");
                }
                if (compressed.filter == cgltf_meshopt_compression_filter_color && compressed.stride != 4 &&
                    compressed.stride != 8)
                {
                    return message("buffer view", i, "meshopt color filter stride must be 4 or 8");
                }
            }
        }

        std::vector<size_t> targets_of(data.meshes_count, 0);
        std::transform(data.meshes, data.meshes + data.meshes_count, targets_of.begin(), morph_target_count);
        for (size_t i = 0; i < data.meshes_count; ++i)
        {
            const cgltf_mesh &mesh = data.meshes[i];

            if (mesh.weights != nullptr && mesh.primitives_count != 0 && targets_of[i] != mesh.weights_count)
            {
                return message("mesh", i, "weights do not match its targets count");
            }
            if (mesh.target_names != nullptr && mesh.primitives_count != 0 && targets_of[i] != mesh.target_names_count)
            {
                return message("mesh", i, "target names do not match its targets count");
            }

            for (size_t j = 0; j < mesh.primitives_count; ++j)
            {
                const cgltf_primitive &primitive = mesh.primitives[j];

                if (primitive.type == cgltf_primitive_type_invalid)
                {
                    return message("mesh", i, "primitive", j, "type is invalid");
                }
                if (primitive.targets_count != 0 && primitive.targets_count != targets_of[i])
                {
                    return message("mesh", i, "primitive", j, "targets count disagrees with the mesh's");
                }
                if (primitive.attributes_count == 0)
                {
                    return message("mesh", i, "primitive", j, "has no attributes");
                }
                if (primitive.attributes[0].data == nullptr)
                {
                    return message("mesh", i, "primitive", j, "first attribute has no accessor");
                }
                const cgltf_accessor &first = *primitive.attributes[0].data;

                if (first.count == 0)
                {
                    return message("mesh", i, "primitive", j, "first attribute count is zero");
                }

                for (size_t k = 0; k < primitive.attributes_count; ++k)
                {
                    if (primitive.attributes[k].data == nullptr)
                    {
                        return message("mesh", i, "primitive", j, "an attribute has no accessor");
                    }
                    if (primitive.attributes[k].data->count != first.count)
                    {
                        return message("mesh", i, "primitive", j, "attribute counts disagree");
                    }
                }

                for (size_t k = 0; k < primitive.targets_count; ++k)
                {
                    for (size_t m = 0; m < primitive.targets[k].attributes_count; ++m)
                    {
                        if (primitive.targets[k].attributes[m].data == nullptr)
                        {
                            return message("mesh", i, "primitive", j, "a target attribute has no accessor");
                        }
                        if (primitive.targets[k].attributes[m].data->count != first.count)
                        {
                            return message("mesh", i, "primitive", j, "target attribute counts disagree");
                        }
                    }
                }

                const cgltf_accessor *const indices = primitive.indices;

                if (indices != nullptr && indices->component_type != cgltf_component_type_r_8u &&
                    indices->component_type != cgltf_component_type_r_16u &&
                    indices->component_type != cgltf_component_type_r_32u)
                {
                    return message("mesh", i, "primitive", j, "indices component type is not unsigned");
                }
                if (indices != nullptr && indices->type != cgltf_type_scalar)
                {
                    return message("mesh", i, "primitive", j, "indices are not SCALAR");
                }
                if (indices != nullptr && indices->stride != cgltf_component_size(indices->component_type))
                {
                    return message("mesh", i, "primitive", j, "indices stride is not the component size");
                }

                if (indices != nullptr && indices->buffer_view != nullptr)
                {
                    const cgltf_buffer_view &view = *indices->buffer_view;
                    if (view.buffer == nullptr)
                    {
                        return message("mesh", i, "primitive", j, "indices have no buffer");
                    }
                    if (view.buffer->data != nullptr)
                    {
                        if (!scan_fits(
                                view, *view.buffer, indices->offset, indices->count,
                                cgltf_component_size(indices->component_type)
                            ))
                        {
                            return message("mesh", i, "primitive", j, "indices run past their buffer");
                        }
                        // Sparse substitution can replace an out-of-range base index, so those
                        // indices are checked after reading (expand_topology).
                        if (indices->is_sparse == 0 &&
                            index_bound(view, indices->offset, indices->component_type, indices->count) >= first.count)
                        {
                            return message("mesh", i, "primitive", j, "an index is past the vertex count");
                        }
                    }
                }

                for (size_t k = 0; k < primitive.mappings_count; ++k)
                {
                    if (primitive.mappings[k].variant >= data.variants_count)
                    {
                        return message("mesh", i, "primitive", j, "material mapping variant is out of range");
                    }
                }
            }
        }

        for (size_t i = 0; i < data.nodes_count; ++i)
        {
            const cgltf_node &node = data.nodes[i];

            if (node.weights != nullptr && node.mesh != nullptr && node.mesh->primitives_count != 0 &&
                targets_of[cgltf_mesh_index(&data, node.mesh)] != node.weights_count)
            {
                return message("node", i, "weights do not match its mesh targets count");
            }

            if (node.has_mesh_gpu_instancing != 0)
            {
                if (node.mesh == nullptr)
                {
                    return message("node", i, "GPU instancing has no mesh");
                }
                if (node.mesh_gpu_instancing.attributes_count == 0)
                {
                    return message("node", i, "GPU instancing has no attributes");
                }
                if (node.mesh_gpu_instancing.attributes[0].data == nullptr)
                {
                    return message("node", i, "GPU instancing first attribute has no accessor");
                }
                const cgltf_accessor &first = *node.mesh_gpu_instancing.attributes[0].data;
                for (size_t k = 0; k < node.mesh_gpu_instancing.attributes_count; ++k)
                {
                    if (node.mesh_gpu_instancing.attributes[k].data == nullptr)
                    {
                        return message("node", i, "GPU instancing attribute has no accessor");
                    }
                    if (node.mesh_gpu_instancing.attributes[k].data->count != first.count)
                    {
                        return message("node", i, "GPU instancing attribute counts disagree");
                    }
                }
            }
        }

        // Each walk stops at a node an earlier walk has cleared, so the whole check is linear:
        // meeting this walk's own stamp is a cycle, an earlier one is a cleared chain.
        std::vector<size_t> walked_by(data.nodes_count, 0);
        for (size_t i = 0; i < data.nodes_count; ++i)
        {
            const size_t stamp = i + 1;
            for (const cgltf_node *node = &data.nodes[i]; node != nullptr; node = node->parent)
            {
                size_t &walker = walked_by[cgltf_node_index(&data, node)];
                if (walker == stamp)
                {
                    return message("node", i, "is its own ancestor");
                }
                if (walker != 0)
                {
                    break;
                }
                walker = stamp;
            }
        }

        for (size_t i = 0; i < data.scenes_count; ++i)
        {
            const cgltf_scene &scene = data.scenes[i];
            for (size_t j = 0; j < scene.nodes_count; ++j)
            {
                if (scene.nodes[j] == nullptr)
                {
                    return message("scene", i, "root node is missing");
                }
                if (scene.nodes[j]->parent != nullptr)
                {
                    return message("scene", i, "root node has a parent");
                }
            }
        }

        for (size_t i = 0; i < data.variants_count; ++i)
        {
            if (data.variants[i].name == nullptr)
            {
                return message("variant", i, "has no name");
            }
        }

        return {};
    }
} // namespace importer::gltf

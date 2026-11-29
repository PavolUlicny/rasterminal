#include "src/import/formats/formats.h"

#include "src/import/context.h"
#include "src/import/formats/gltf_accessors.h"
#include "src/import/formats/gltf_animation.h"
#include "src/import/formats/gltf_document.h"
#include "src/import/formats/gltf_extensions.h"
#include "src/import/formats/gltf_geometry.h"
#include "src/import/formats/gltf_materials.h"
#include "src/import/formats/gltf_meshopt.h"
#include "src/import/formats/gltf_objects.h"
#include "src/import/formats/gltf_validate.h"
#include "src/scene/scene.h"
#include "src/scene/types.h"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <optional>
#include <string>
#include <utility>
#include <vector>

#include "cgltf.h"

namespace importer
{
    namespace
    {
        void read_source(const cgltf_data &data, scene::SourceInfo &source)
        {
            source.format = "glTF";
            source.version = gltf::json_text(data.asset.version);
            source.generator = gltf::json_text(data.asset.generator);
            source.copyright = gltf::json_text(data.asset.copyright);
            source.up = scene::Axis::PosY;
            source.front = scene::Axis::PosZ;
            source.handedness = scene::Handedness::Right;
            source.meters_per_unit = 1.0;
        }

        void read_transform(const cgltf_node &node, scene::Transform &transform)
        {
            if (node.has_matrix != 0)
            {
                scene::dmat4 matrix;
                for (size_t i = 0; i < matrix.m.size(); ++i)
                {
                    matrix.m[i] = static_cast<double>(node.matrix[i]);
                }
                transform.matrix = matrix;
                return;
            }
            transform.trs.translation = { static_cast<double>(node.translation[0]),
                                          static_cast<double>(node.translation[1]),
                                          static_cast<double>(node.translation[2]) };
            transform.trs.rotation = { static_cast<double>(node.rotation[0]), static_cast<double>(node.rotation[1]),
                                       static_cast<double>(node.rotation[2]), static_cast<double>(node.rotation[3]) };
            transform.trs.scale = { static_cast<double>(node.scale[0]), static_cast<double>(node.scale[1]),
                                    static_cast<double>(node.scale[2]) };
        }

        // EXT_mesh_gpu_instancing: TRANSLATION and SCALE are float; ROTATION is float or a
        // normalized BYTE or SHORT.
        bool instance_attribute_allowed(const cgltf_attribute &attribute, bool rotation) noexcept
        {
            const cgltf_component_type type = attribute.data->component_type;
            return type == cgltf_component_type_r_32f ||
                   (rotation && attribute.data->normalized != 0 &&
                    (type == cgltf_component_type_r_8 || type == cgltf_component_type_r_16));
        }

        bool read_instance_floats(
            const cgltf_attribute &attribute,
            size_t expected,
            const std::string &path,
            ImportContext &ctx,
            gltf::ZeroFillBudget &budget,
            std::vector<float> &values
        )
        {
            const std::string name = gltf::json_text(attribute.name);
            if (!instance_attribute_allowed(attribute, name == "ROTATION"))
            {
                ctx.fail(
                    path + ": " + name + " component type " +
                    gltf::component_type_name(attribute.data->component_type) + " is not allowed"
                );
                return false;
            }
            const size_t components = gltf::component_count(*attribute.data);
            if (components != expected)
            {
                ctx.fail(
                    path + ": instance attribute " + name + " has " + std::to_string(components) +
                    " components, expected " + std::to_string(expected)
                );
                return false;
            }
            std::string error;
            if (!gltf::read_floats(*attribute.data, values, budget, error))
            {
                ctx.fail(path + ": instance attribute " + name + ": " + error);
                return false;
            }
            return true;
        }

        bool read_instances(
            const cgltf_node &node, size_t index, scene::Node &out, ImportContext &ctx, gltf::ZeroFillBudget &budget
        )
        {
            if (node.has_mesh_gpu_instancing == 0)
            {
                return true;
            }
            const cgltf_mesh_gpu_instancing &instancing = node.mesh_gpu_instancing;
            const std::string path = "node " + std::to_string(index);
            std::vector<float> translations;
            std::vector<float> rotations;
            std::vector<float> scales;
            bool has_translation = false;
            bool has_rotation = false;
            bool has_scale = false;
            std::string unsupported;
            size_t unsupported_count = 0;

            for (size_t i = 0; i < instancing.attributes_count; ++i)
            {
                const cgltf_attribute &attribute = instancing.attributes[i];
                const std::string name = gltf::json_text(attribute.name);
                if (name == "TRANSLATION")
                {
                    if (!read_instance_floats(attribute, 3, path, ctx, budget, translations))
                    {
                        return false;
                    }
                    has_translation = true;
                }
                else if (name == "ROTATION")
                {
                    if (!read_instance_floats(attribute, 4, path, ctx, budget, rotations))
                    {
                        return false;
                    }
                    has_rotation = true;
                }
                else if (name == "SCALE")
                {
                    if (!read_instance_floats(attribute, 3, path, ctx, budget, scales))
                    {
                        return false;
                    }
                    has_scale = true;
                }
                else
                {
                    unsupported += (unsupported.empty() ? "" : ", ") + name;
                    ++unsupported_count;
                }
            }
            if (unsupported_count != 0)
            {
                const bool plural = unsupported_count > 1;
                ctx.diagnostics.note(
                    path + ": instance attribute" + (plural ? "s " : " ") + unsupported +
                    (plural ? " are not supported" : " is not supported")
                );
            }

            // Validation has checked that every instance attribute has the same count.
            size_t count = 0;
            if (has_translation)
            {
                count = translations.size() / 3;
            }
            else if (has_rotation)
            {
                count = rotations.size() / 4;
            }
            else if (has_scale)
            {
                count = scales.size() / 3;
            }

            out.instances.resize(count);
            for (size_t i = 0; i < count; ++i)
            {
                scene::Trs &instance = out.instances[i];
                if (has_translation)
                {
                    instance.translation = { static_cast<double>(translations[(i * 3) + 0]),
                                             static_cast<double>(translations[(i * 3) + 1]),
                                             static_cast<double>(translations[(i * 3) + 2]) };
                }
                if (has_rotation)
                {
                    instance.rotation = { static_cast<double>(rotations[(i * 4) + 0]),
                                          static_cast<double>(rotations[(i * 4) + 1]),
                                          static_cast<double>(rotations[(i * 4) + 2]),
                                          static_cast<double>(rotations[(i * 4) + 3]) };
                }
                if (has_scale)
                {
                    instance.scale = { static_cast<double>(scales[(i * 3) + 0]),
                                       static_cast<double>(scales[(i * 3) + 1]),
                                       static_cast<double>(scales[(i * 3) + 2]) };
                }
            }
            return true;
        }

        // MSFT_lod may name any node as a level, but a level that is an ancestor of its group
        // makes drawing through the group reach the group again, which the scene rejects. The
        // extension is optional, so such a group is dropped with a note instead of failing the
        // file. Preorder stamps answer each ancestor test in constant time.
        void drop_ancestor_lod_groups(scene::Scene &out, ImportContext &ctx)
        {
            const size_t count = out.nodes.size();
            if (std::none_of(
                    out.nodes.begin(), out.nodes.end(), [](const scene::Node &n) { return n.lod.has_value(); }
                ))
            {
                return;
            }
            std::vector<size_t> enter(count, 0);
            std::vector<size_t> leave(count, 0);
            std::vector<uint8_t> seen(count, 0);
            std::vector<std::pair<uint32_t, size_t>> stack;
            size_t clock = 1;
            for (size_t root = 0; root < count; ++root)
            {
                if (out.nodes[root].parent != scene::NONE || seen[root] != 0)
                {
                    continue;
                }
                seen[root] = 1;
                enter[root] = clock++;
                stack.emplace_back(static_cast<uint32_t>(root), 0);
                while (!stack.empty())
                {
                    auto &[node, next] = stack.back();
                    const std::vector<uint32_t> &children = out.nodes[node].children;
                    if (next < children.size())
                    {
                        const uint32_t child = children[next++];
                        // A malformed hierarchy is left to scene validation.
                        if (child < count && seen[child] == 0)
                        {
                            seen[child] = 1;
                            enter[child] = clock++;
                            stack.emplace_back(child, 0);
                        }
                        continue;
                    }
                    leave[node] = clock++;
                    stack.pop_back();
                }
            }
            for (size_t i = 0; i < count; ++i)
            {
                std::optional<scene::LodGroup> &lod = out.nodes[i].lod;
                if (!lod || seen[i] == 0)
                {
                    continue;
                }
                const auto ancestor = std::find_if(
                    lod->levels.begin(), lod->levels.end(),
                    [&](uint32_t level) {
                        return level != i && level < count && seen[level] != 0 && enter[level] < enter[i] &&
                               leave[i] < leave[level];
                    }
                );
                if (ancestor != lod->levels.end())
                {
                    ctx.diagnostics.note(
                        "node " + std::to_string(i) + ": MSFT_lod level " + std::to_string(*ancestor) +
                        " is an ancestor of the node, LOD group dropped"
                    );
                    lod.reset();
                }
            }
        }

        bool read_node(
            const cgltf_data &data, size_t index, scene::Node &out, ImportContext &ctx, gltf::ZeroFillBudget &budget
        )
        {
            const cgltf_node &node = data.nodes[index];
            out.name = gltf::json_text(node.name);
            if (node.parent != nullptr)
            {
                out.parent = static_cast<uint32_t>(cgltf_node_index(&data, node.parent));
            }
            out.children.resize(node.children_count);
            for (size_t i = 0; i < node.children_count; ++i)
            {
                out.children[i] = static_cast<uint32_t>(cgltf_node_index(&data, node.children[i]));
            }
            if (node.mesh != nullptr)
            {
                out.mesh = static_cast<uint32_t>(cgltf_mesh_index(&data, node.mesh));
            }
            if (node.skin != nullptr)
            {
                out.skin = static_cast<uint32_t>(cgltf_skin_index(&data, node.skin));
            }
            if (node.camera != nullptr)
            {
                out.camera = static_cast<uint32_t>(cgltf_camera_index(&data, node.camera));
            }
            if (node.light != nullptr)
            {
                out.light = static_cast<uint32_t>(cgltf_light_index(&data, node.light));
            }
            if (node.weights != nullptr)
            {
                out.morph_weights.assign(node.weights, node.weights + node.weights_count);
            }
            read_transform(node, out.local);
            if (!read_instances(node, index, out, ctx, budget))
            {
                return false;
            }
            return gltf::read_node_extensions(data, index, node, out, ctx);
        }
    } // namespace

    bool load_gltf(ImportContext &ctx, scene::Scene &out)
    {
        gltf::Document document;
        if (!document.load(ctx))
        {
            return false;
        }
        cgltf_data *data = document.data();
        if (!gltf::check_required_extensions(*data, ctx))
        {
            return false;
        }
        std::string problem = gltf::validate(*data);
        if (!problem.empty())
        {
            ctx.fail(std::move(problem));
            return false;
        }
        std::string error;
        if (!gltf::decode_meshopt(*data, error))
        {
            ctx.fail(std::move(error));
            return false;
        }

        // Accessors without a buffer view materialize zeros; one budget scales with what the
        // file itself carries.
        gltf::ZeroFillBudget budget(*data, gltf::zero_fill_limit(document.loaded_bytes()));

        read_source(*data, out.source);
        gltf::read_document_extensions(*data, out);
        gltf::read_image_based_lights(*data, out, ctx);

        if (!gltf::read_materials(*data, out, ctx))
        {
            return false;
        }

        if (!gltf::read_objects(*data, out, ctx, budget))
        {
            return false;
        }

        out.meshes.reserve(data->meshes_count);
        for (size_t i = 0; i < data->meshes_count; ++i)
        {
            scene::Mesh mesh;
            if (!gltf::read_mesh(*data, i, mesh, ctx, budget))
            {
                return false;
            }
            out.meshes.push_back(std::move(mesh));
        }

        out.nodes.resize(data->nodes_count);
        for (size_t i = 0; i < data->nodes_count; ++i)
        {
            if (!read_node(*data, i, out.nodes[i], ctx, budget))
            {
                return false;
            }
        }
        drop_ancestor_lod_groups(out, ctx);

        gltf::read_animations(*data, out, ctx, budget);

        out.scenes.resize(data->scenes_count);
        for (size_t i = 0; i < data->scenes_count; ++i)
        {
            const cgltf_scene &source = data->scenes[i];
            scene::SceneRoot &root = out.scenes[i];
            root.name = gltf::json_text(source.name);
            gltf::read_scene_image_based_light(source, i, out.image_based_lights.size(), root, ctx);
            gltf::read_passthrough(
                *data, source.extras, source.extensions, source.extensions_count, root.extras,
                { "EXT_lights_image_based" }
            );
            root.nodes.resize(source.nodes_count);
            for (size_t j = 0; j < source.nodes_count; ++j)
            {
                root.nodes[j] = static_cast<uint32_t>(cgltf_node_index(data, source.nodes[j]));
            }
        }
        if (data->scene != nullptr)
        {
            out.default_scene = static_cast<uint32_t>(cgltf_scene_index(data, data->scene));
        }
        else
        {
            out.default_scene = data->scenes_count > 0 ? 0 : scene::NONE;
        }
        return true;
    }
} // namespace importer

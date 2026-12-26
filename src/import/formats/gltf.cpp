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
#include "src/scene/material.h"
#include "src/scene/scene.h"
#include "src/scene/types.h"

#include <algorithm>
#include <array>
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

        // The authored numbers in double where the document read them, else cgltf's floats.
        template <size_t count>
        std::array<double, count>
        transform_values(const std::optional<std::array<double, count>> *authored, const float *parsed)
        {
            if (authored != nullptr && authored->has_value())
            {
                return **authored;
            }
            std::array<double, count> out{};
            for (size_t i = 0; i < count; ++i)
            {
                out[i] = static_cast<double>(parsed[i]);
            }
            return out;
        }

        void read_transform(const cgltf_node &node, const gltf::NodeTransform *authored, scene::Transform &transform)
        {
            if (node.has_matrix != 0)
            {
                scene::dmat4 matrix;
                matrix.m = transform_values<16>(authored != nullptr ? &authored->matrix : nullptr, node.matrix);
                transform.matrix = matrix;
                return;
            }
            const std::array<double, 3> t =
                transform_values<3>(authored != nullptr ? &authored->translation : nullptr, node.translation);
            const std::array<double, 4> r =
                transform_values<4>(authored != nullptr ? &authored->rotation : nullptr, node.rotation);
            const std::array<double, 3> s =
                transform_values<3>(authored != nullptr ? &authored->scale : nullptr, node.scale);
            transform.trs.translation = { t[0], t[1], t[2] };
            transform.trs.rotation = { r[0], r[1], r[2], r[3] };
            transform.trs.scale = { s[0], s[1], s[2] };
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
            bool zero_filled = false;
            std::string unsupported;
            size_t unsupported_count = 0;

            for (size_t i = 0; i < instancing.attributes_count; ++i)
            {
                const cgltf_attribute &attribute = instancing.attributes[i];
                const std::string name = gltf::json_text(attribute.name);
                if (name == "TRANSLATION" || name == "ROTATION" || name == "SCALE")
                {
                    zero_filled = zero_filled || attribute.data->buffer_view == nullptr;
                }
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

            // Validation has checked that every instance attribute has the same count. Omitted
            // standard attributes are identity, so custom attributes alone still set the count.
            const size_t count = instancing.attributes_count != 0 && instancing.attributes[0].data != nullptr
                                     ? instancing.attributes[0].data->count
                                     : 0;
            // The declared count alone sizes the instances when an attribute has no stored data, or
            // when every attribute is a custom one, which is never read. A transform is far larger
            // than the values read_floats has charged for.
            const bool declared_only = zero_filled || (!has_translation && !has_rotation && !has_scale);
            const auto instances = static_cast<uint64_t>(count);
            if (declared_only &&
                (instances > UINT64_MAX / sizeof(scene::Trs) || !budget.take(instances * sizeof(scene::Trs))))
            {
                ctx.fail(path + ": " + std::to_string(count) + " instances exceed what the file can justify");
                return false;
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

        // MSFT_lod may name any node as a level, but a level whose subtree or levels lead back
        // to the group (an ancestor of the owner, or two groups naming each other) makes drawing
        // through the group reach it again, which the scene rejects. The group that closes such
        // a cycle is dropped with a note, or fails the import when the file requires the
        // extension. A depth-first walk over child and LOD edges; a dropped group's edges are
        // skipped from then on.
        bool drop_cyclic_lod_groups(const cgltf_data &data, scene::Scene &out, ImportContext &ctx)
        {
            const size_t count = out.nodes.size();
            if (std::ranges::none_of(out.nodes, [](const scene::Node &n) { return n.lod.has_value(); }))
            {
                return true;
            }
            struct Frame
            {
                uint32_t node;
                size_t next;
                uint32_t owner; // NONE when a child edge entered the node
            };
            enum class Visit : uint8_t
            {
                Unseen,
                Open,
                Done,
            };
            std::vector<Visit> state(count, Visit::Unseen);
            std::vector<Frame> stack;
            const auto drop = [&](uint32_t owner, uint32_t level)
            {
                out.nodes[owner].lod.reset();
                return gltf::may_degrade(
                    data, "MSFT_lod",
                    "node " + std::to_string(owner) + ": MSFT_lod level " + std::to_string(level) +
                        " leads back to the node, LOD group dropped",
                    ctx
                );
            };
            for (size_t start = 0; start < count; ++start)
            {
                if (state[start] != Visit::Unseen)
                {
                    continue;
                }
                state[start] = Visit::Open;
                stack.push_back({ static_cast<uint32_t>(start), 0, scene::NONE });
                while (!stack.empty())
                {
                    Frame &top = stack.back();
                    const scene::Node &node = out.nodes[top.node];
                    const size_t child_count = node.children.size();
                    const std::vector<uint32_t> *levels = node.lod ? &node.lod->levels : nullptr;
                    const size_t level_count = levels != nullptr ? levels->size() : 0;
                    if (top.next >= child_count + level_count)
                    {
                        state[top.node] = Visit::Done;
                        stack.pop_back();
                        continue;
                    }
                    const size_t edge = top.next++;
                    const bool lod_edge = edge >= child_count;
                    const uint32_t target = lod_edge ? (*levels)[edge - child_count] : node.children[edge];
                    // A malformed hierarchy is left to scene validation.
                    if (target >= count || (lod_edge && target == top.node))
                    {
                        continue;
                    }
                    if (state[target] == Visit::Open)
                    {
                        if (lod_edge)
                        {
                            if (!drop(top.node, target))
                            {
                                return false;
                            }
                            continue;
                        }
                        for (auto frame = stack.rbegin(); frame->node != target; ++frame)
                        {
                            if (frame->owner != scene::NONE)
                            {
                                if (!drop(frame->owner, frame->node))
                                {
                                    return false;
                                }
                                // The frames entered through the dropped edge no longer lie
                                // on a path from the owner, so they go back to unseen; left
                                // open, a later edge into them would read as another cycle.
                                // Their finished descendants stay done: each back edge they
                                // had was cut when it was found.
                                const auto entered = static_cast<size_t>(frame.base() - stack.begin()) - 1;
                                for (size_t i = entered; i < stack.size(); ++i)
                                {
                                    state[stack[i].node] = Visit::Unseen;
                                }
                                stack.resize(entered);
                                break;
                            }
                        }
                        continue;
                    }
                    if (state[target] == Visit::Unseen)
                    {
                        state[target] = Visit::Open;
                        stack.push_back({ target, 0, lod_edge ? top.node : scene::NONE });
                    }
                }
            }
            return true;
        }

        bool read_node(
            const cgltf_data &data,
            const gltf::NodeTransform *authored,
            size_t index,
            scene::Node &out,
            ImportContext &ctx,
            gltf::ZeroFillBudget &budget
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
            read_transform(node, authored, out.local);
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
        if (!gltf::read_image_based_lights(*data, out, ctx))
        {
            return false;
        }

        if (!gltf::read_materials(*data, out, ctx))
        {
            return false;
        }

        if (!gltf::read_objects(*data, document.camera_values(), out, ctx, budget))
        {
            return false;
        }

        const bool quantized = gltf::extension_used(*data, "KHR_mesh_quantization");
        out.meshes.reserve(data->meshes_count);
        for (size_t i = 0; i < data->meshes_count; ++i)
        {
            scene::Mesh mesh;
            if (!gltf::read_mesh(*data, quantized, document.draco_ids(), i, mesh, ctx, budget))
            {
                return false;
            }
            // glTF tangents serve the normal texture, so they follow its texture coordinates.
            for (scene::Primitive &primitive : mesh.primitives)
            {
                if (!primitive.vertices.tangents.empty() && primitive.material != scene::NONE)
                {
                    const scene::TextureRef &normal = out.materials[primitive.material].normal_texture;
                    const bool follows = normal.valid() && normal.uv_set < primitive.vertices.uvs.size();
                    primitive.vertices.tangent_uv_set = follows ? normal.uv_set : 0;
                }
            }
            out.meshes.push_back(std::move(mesh));
        }

        out.nodes.resize(data->nodes_count);
        for (size_t i = 0; i < data->nodes_count; ++i)
        {
            const std::vector<gltf::NodeTransform> &transforms = document.node_transforms();
            const gltf::NodeTransform *authored = i < transforms.size() ? &transforms[i] : nullptr;
            if (!read_node(*data, authored, i, out.nodes[i], ctx, budget))
            {
                return false;
            }
            scene::Node &node = out.nodes[i];
            if (node.mesh != scene::NONE && out.meshes[node.mesh].primitives.empty())
            {
                node.morph_weights.clear();
            }
        }
        if (!drop_cyclic_lod_groups(*data, out, ctx))
        {
            return false;
        }

        gltf::read_animations(*data, out, ctx, budget);

        out.scenes.resize(data->scenes_count);
        for (size_t i = 0; i < data->scenes_count; ++i)
        {
            const cgltf_scene &source = data->scenes[i];
            scene::SceneRoot &root = out.scenes[i];
            root.name = gltf::json_text(source.name);
            if (!gltf::read_scene_image_based_light(*data, i, out.image_based_lights, root, ctx))
            {
                return false;
            }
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

#include "src/import/formats/fbx_deformers.h"

#include "src/import/context.h"
#include "src/import/formats/fbx_props.h"
#include "src/math/linalg.h"
#include "src/scene/attributes.h"
#include "src/scene/scene.h"
#include "src/scene/types.h"

#include <algorithm>
#include <cmath>
#include <array>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <numeric>
#include <string>
#include <utility>
#include <vector>

#include "ufbx.h"

// NOLINTBEGIN(cppcoreguidelines-pro-type-union-access) ufbx public structs store fields in anonymous unions

namespace importer::fbx
{
    namespace
    {
        scene::SkinningMethod skinning_method(ufbx_skinning_method method) noexcept
        {
            switch (method)
            {
            case UFBX_SKINNING_METHOD_DUAL_QUATERNION:
                return scene::SkinningMethod::DualQuaternion;
            case UFBX_SKINNING_METHOD_BLENDED_DQ_LINEAR:
                return scene::SkinningMethod::Blended;
            case UFBX_SKINNING_METHOD_LINEAR:
            case UFBX_SKINNING_METHOD_RIGID:
            case UFBX_SKINNING_METHOD_FORCE_32BIT:
                return scene::SkinningMethod::Linear;
            }
            return scene::SkinningMethod::Linear;
        }

        // The joints array next to it indexes components, but vec4 does not, so a slot's weight
        // lands through here.
        void set_slot(vec4 &weights, size_t slot, float value) noexcept
        {
            switch (slot)
            {
            case 0:
                weights.x = value;
                break;
            case 1:
                weights.y = value;
                break;
            case 2:
                weights.z = value;
                break;
            default:
                weights.w = value;
                break;
            }
        }

        // A control point's influence count, 0 when the skin lists no entry for it.
        size_t influence_count(const ufbx_skin_deformer &skin, uint32_t point) noexcept
        {
            return point < skin.vertices.count ? static_cast<size_t>(skin.vertices.data[point].num_weights) : 0;
        }

        // Four influences per joint set, as glTF JOINTS_0. ufbx hands a vertex's weights over
        // sorted by decreasing weight, so its strongest influences sit in the first set.
        void read_joint_sets(const ufbx_skin_deformer &skin, scene::Primitive &out)
        {
            const std::vector<uint32_t> &sources = out.vertices.source_position;
            const size_t count = sources.size();

            const size_t max_influences = std::accumulate(
                sources.begin(), sources.end(), static_cast<size_t>(0),
                [&skin](size_t largest, uint32_t point) { return std::max(largest, influence_count(skin, point)); }
            );

            const size_t set_count = std::max<size_t>(1, (max_influences + 3) / 4);
            out.vertices.joints.assign(set_count, scene::JointSet{});
            for (scene::JointSet &set : out.vertices.joints)
            {
                set.joints.assign(count, std::array<uint16_t, 4>{});
                set.weights.assign(count, vec4{});
            }

            for (size_t v = 0; v < count; v++)
            {
                const uint32_t point = sources[v];
                if (point >= skin.vertices.count)
                {
                    continue;
                }
                const ufbx_skin_vertex &vertex = skin.vertices.data[point];
                for (size_t k = 0; k < vertex.num_weights; k++)
                {
                    const ufbx_skin_weight &weight = skin.weights.data[vertex.weight_begin + k];
                    scene::JointSet &set = out.vertices.joints[k / 4];
                    set.joints[v][k % 4] = static_cast<uint16_t>(weight.cluster_index);
                    set_slot(set.weights[v], k % 4, static_cast<float>(weight.weight));
                }
            }
        }

        // The per-vertex share of dual quaternion skinning, 1 for the dual quaternion result.
        void read_dq_weights(const ufbx_skin_deformer &skin, scene::Primitive &out)
        {
            const std::vector<uint32_t> &sources = out.vertices.source_position;
            scene::CustomAttribute attribute;
            attribute.name = "skin:dq_weight";
            attribute.components = 1;
            attribute.values.resize(sources.size());
            for (size_t v = 0; v < sources.size(); v++)
            {
                const uint32_t point = sources[v];
                attribute.values[v] =
                    point < skin.vertices.count ? static_cast<float>(skin.vertices.data[point].dq_weight) : 0.0f;
            }
            out.vertices.custom.push_back(std::move(attribute));
        }

        // One keyframe shape of a blend channel. ufbx sorts a shape's offset_vertices
        // ascending and documents that they may hold entries at or past the mesh's vertex
        // count, which are ignored.
        struct ShapeFrame
        {
            const ufbx_blend_shape *shape = nullptr;
            double weight = 0.0;
        };

        bool
        read_channel(const ufbx_mesh &mesh, const ufbx_blend_channel &channel, ImportContext &ctx, scene::Mesh &out)
        {
            const std::string name = text(channel.name);
            if (channel.keyframes.count == 0)
            {
                ctx.fail("FBX blend channel '" + name + "' has no shapes");
                return false;
            }

            std::vector<ShapeFrame> frames;
            frames.reserve(channel.keyframes.count);
            for (size_t k = 0; k < channel.keyframes.count; k++)
            {
                const ufbx_blend_keyframe &keyframe = channel.keyframes.data[k];
                if (!std::isfinite(keyframe.target_weight))
                {
                    ctx.fail("FBX blend channel '" + name + "' has a shape with a non-finite weight");
                    return false;
                }
                if (keyframe.target_weight == 0.0)
                {
                    ctx.fail("FBX blend channel '" + name + "' has a shape at weight 0, where the base shape sits");
                    return false;
                }
                ShapeFrame frame;
                frame.shape = keyframe.shape;
                frame.weight = keyframe.target_weight;
                frames.push_back(frame);
            }

            // In-between shapes reach full effect below the channel's weight 1, so the shapes
            // are ordered by ascending weight to interpolate between neighbors.
            std::stable_sort(
                frames.begin(), frames.end(),
                [](const ShapeFrame &a, const ShapeFrame &b) { return a.weight < b.weight; }
            );
            for (size_t k = 1; k < frames.size(); k++)
            {
                if (frames[k - 1].weight == frames[k].weight)
                {
                    ctx.fail(
                        "FBX blend channel '" + name + "' has two shapes at weight " + number_text(frames[k].weight)
                    );
                    return false;
                }
            }

            for (scene::Primitive &primitive : out.primitives)
            {
                scene::MorphTarget target;
                target.name = name;
                const std::vector<uint32_t> &sources = primitive.vertices.source_position;
                for (const ShapeFrame &frame : frames)
                {
                    target.shapes.emplace_back();
                    scene::MorphShape &shape = target.shapes.back();
                    shape.weight = static_cast<float>(frame.weight);
                    for (size_t v = 0; v < sources.size(); v++)
                    {
                        const uint32_t point = sources[v];
                        if (point >= mesh.num_vertices)
                        {
                            continue;
                        }
                        // ufbx stable-sorts the offsets by vertex; a vertex listed twice takes its
                        // last offset, as the file's later entry overrides the earlier one.
                        const uint32_t *begin = frame.shape->offset_vertices.data;
                        const uint32_t *end = begin + frame.shape->offset_vertices.count;
                        const uint32_t *last = std::upper_bound(begin, end, point);
                        if (last == begin || *(last - 1) != point)
                        {
                            continue;
                        }
                        const auto offset = static_cast<size_t>(last - 1 - begin);
                        shape.vertices.push_back(static_cast<uint32_t>(v));
                        const double scale =
                            frame.shape->offset_weights.count > 0 ? frame.shape->offset_weights.data[offset] : 1.0;
                        // Offsets, not positions: the primitive's origin does not apply to them.
                        const ufbx_vec3 &position = frame.shape->position_offsets.data[offset];
                        shape.positions.emplace_back(
                            static_cast<float>(position.x * scale), static_cast<float>(position.y * scale),
                            static_cast<float>(position.z * scale)
                        );
                        if (frame.shape->normal_offsets.count > 0)
                        {
                            const ufbx_vec3 &normal = frame.shape->normal_offsets.data[offset];
                            shape.normals.emplace_back(
                                static_cast<float>(normal.x * scale), static_cast<float>(normal.y * scale),
                                static_cast<float>(normal.z * scale)
                            );
                        }
                    }
                }
                primitive.targets.push_back(std::move(target));
            }

            out.morph_weights.push_back(static_cast<float>(channel.weight));
            return true;
        }
    } // namespace

    bool read_skins(const ufbx_scene &fbx, ImportContext &ctx, scene::Scene &out)
    {
        out.skins.resize(fbx.skin_deformers.count);
        for (size_t i = 0; i < fbx.skin_deformers.count; i++)
        {
            const ufbx_skin_deformer &skin = *fbx.skin_deformers.data[i];
            scene::Skin &target = out.skins[skin.typed_id];
            target.name = text(skin.name);
            target.extras.properties = properties(skin.props, true);
            target.method = skinning_method(skin.skinning_method);

            if (skin.clusters.count > std::numeric_limits<uint16_t>::max())
            {
                ctx.fail("FBX skin '" + target.name + "' has more than 65535 bones");
                return false;
            }

            target.joints.reserve(skin.clusters.count);
            target.inverse_bind_matrices.reserve(skin.clusters.count);
            for (size_t k = 0; k < skin.clusters.count; k++)
            {
                const ufbx_skin_cluster &cluster = *skin.clusters.data[k];
                target.joints.push_back(cluster.bone_node->typed_id);
                // ufbx_matrix keeps the three basis columns and the translation; the scene wants
                // the full column-major 4x4, which is glTF's inverse bind matrix.
                const ufbx_matrix &bind = cluster.geometry_to_bone;
                target.inverse_bind_matrices.push_back({ { bind.m00, bind.m10, bind.m20, 0.0, bind.m01, bind.m11,
                                                           bind.m21, 0.0, bind.m02, bind.m12, bind.m22, 0.0, bind.m03,
                                                           bind.m13, bind.m23, 1.0 } });
            }
        }
        return true;
    }

    bool read_deformers(const ufbx_mesh &mesh, ImportContext &ctx, scene::Mesh &out)
    {
        // ufbx drops clusters whose bone is missing, which can leave a skin with no joints;
        // such a skin binds nothing.
        if (mesh.skin_deformers.count > 0 && mesh.skin_deformers.data[0]->clusters.count > 0)
        {
            const ufbx_skin_deformer &skin = *mesh.skin_deformers.data[0];
            const bool blended = skin.skinning_method == UFBX_SKINNING_METHOD_BLENDED_DQ_LINEAR;
            for (scene::Primitive &primitive : out.primitives)
            {
                read_joint_sets(skin, primitive);
                if (blended)
                {
                    read_dq_weights(skin, primitive);
                }
            }
        }

        for (size_t d = 0; d < mesh.blend_deformers.count; d++)
        {
            const ufbx_blend_deformer &deformer = *mesh.blend_deformers.data[d];
            for (size_t c = 0; c < deformer.channels.count; c++)
            {
                if (!read_channel(mesh, *deformer.channels.data[c], ctx, out))
                {
                    return false;
                }
            }
        }
        return true;
    }
} // namespace importer::fbx

// NOLINTEND(cppcoreguidelines-pro-type-union-access)

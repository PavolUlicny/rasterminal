#include "src/frame/hierarchy.h"

#include "src/frame/animation.h"
#include "src/frame/deform.h"
#include "src/math/bounds.h"
#include "src/math/dlinalg.h"
#include "src/math/linalg.h"
#include "src/prep/prepared_scene.h"
#include "src/scene/animation_target.h"
#include "src/scene/scene.h"
#include "src/scene/types.h"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <optional>
#include <span>
#include <vector>

namespace frame::detail
{
    namespace
    {
        dmat4 local_matrix(const scene::Transform &transform) noexcept
        {
            if (transform.matrix.has_value())
            {
                return *transform.matrix;
            }
            const scene::Trs &trs = transform.trs;
            return from_trs(trs.translation, normalize(trs.rotation), trs.scale);
        }

        // Parents before children, following world_parent.
        void sort_parents_first(Hierarchy &h)
        {
            const size_t count = h.world_parent.size();
            std::vector<uint8_t> placed(count, 0);
            std::vector<uint32_t> chain;
            h.order.reserve(count);
            for (size_t start = 0; start < count; ++start)
            {
                chain.clear();
                for (auto n = static_cast<uint32_t>(start); n != scene::NONE && placed[n] == 0; n = h.world_parent[n])
                {
                    placed[n] = 1;
                    chain.push_back(n);
                }
                for (size_t i = chain.size(); i-- > 0;)
                {
                    h.order.push_back(chain[i]);
                }
            }
        }

        // Marks the nodes that a key of some animation shows in `ever`, and takes those that one hides out
        // of `always`.
        void mark_animated(const scene::Scene &scene, std::vector<uint8_t> &ever, std::vector<uint8_t> &always)
        {
            for (const scene::Animation &animation : scene.animations)
            {
                for (const scene::AnimationChannel &channel : animation.channels)
                {
                    const std::optional<scene::AnimationTarget> target = scene::animation_target(scene, channel).target;
                    if (!target || target->kind != scene::AnimationTarget::Kind::Visible ||
                        channel.sampler >= animation.samplers.size())
                    {
                        continue;
                    }
                    const std::vector<float> &keys = animation.samplers[channel.sampler].values;
                    if (std::ranges::any_of(keys, [](float key) { return key != 0.0f; }))
                    {
                        ever[target->index] = 1;
                    }
                    if (std::ranges::any_of(keys, [](float key) { return key == 0.0f; }))
                    {
                        always[target->index] = 0;
                    }
                }
            }
        }
    } // namespace

    Hierarchy build_hierarchy(const scene::Scene &scene)
    {
        const size_t count = scene.nodes.size();
        Hierarchy h;
        h.local.resize(count);
        h.world_parent.resize(count);
        h.visible.resize(count);
        h.is_level.assign(count, 0);
        h.group_of.assign(count, scene::NONE);
        for (size_t i = 0; i < count; ++i)
        {
            h.local[i] = local_matrix(scene.nodes[i].local);
            h.world_parent[i] = scene.nodes[i].parent;
            h.visible[i] = scene.nodes[i].visible ? 1 : 0;
        }
        h.ever_visible = h.visible;
        h.always_visible = h.visible;
        mark_animated(scene, h.ever_visible, h.always_visible);

        // scene.h: a level with no parent takes the owner's place, under the owner's parent. A
        // node that is a level of several groups takes the first group's place.
        std::vector<uint8_t> placed(count, 0);
        for (size_t i = 0; i < count; ++i)
        {
            const scene::Node &owner = scene.nodes[i];
            if (!owner.lod.has_value())
            {
                continue;
            }
            const auto index = static_cast<uint32_t>(i);
            h.group_of[i] = static_cast<uint32_t>(h.groups.size());
            const scene::LodGroup &lod = *owner.lod;
            h.groups.push_back({ index, &lod, std::ranges::find(lod.levels, index) != lod.levels.end() });
            for (const uint32_t level : lod.levels)
            {
                if (level == index)
                {
                    continue;
                }
                h.is_level[level] = 1;
                if (scene.nodes[level].parent == scene::NONE && placed[level] == 0)
                {
                    placed[level] = 1;
                    h.world_parent[level] = owner.parent;
                }
            }
        }
        sort_parents_first(h);

        // scene.h: without a scene list, every root node is drawn.
        if (scene.default_scene < scene.scenes.size())
        {
            h.roots = scene.scenes[scene.default_scene].nodes;
        }
        else
        {
            for (size_t i = 0; i < count; ++i)
            {
                if (scene.nodes[i].parent == scene::NONE)
                {
                    h.roots.push_back(static_cast<uint32_t>(i));
                }
            }
        }
        std::erase_if(h.roots, [&](uint32_t root) { return h.is_level[root] != 0; });
        return h;
    }

    dmat4 up_rotation(scene::Axis up) noexcept
    {
        dvec3 axis{ 0.0, 1.0, 0.0 };
        switch (up)
        {
        case scene::Axis::PosX:
            axis = { 1.0, 0.0, 0.0 };
            break;
        case scene::Axis::NegX:
            axis = { -1.0, 0.0, 0.0 };
            break;
        case scene::Axis::NegY:
            axis = { 0.0, -1.0, 0.0 };
            break;
        case scene::Axis::PosZ:
            axis = { 0.0, 0.0, 1.0 };
            break;
        case scene::Axis::NegZ:
            axis = { 0.0, 0.0, -1.0 };
            break;
        case scene::Axis::Unknown:
        case scene::Axis::PosY:
            break;
        }
        return rotation_to_y(axis);
    }

    void
    compute_worlds(const Hierarchy &hierarchy, std::span<const dmat4> local, const dmat4 &up, std::vector<dmat4> &world)
    {
        world.resize(local.size());
        for (const uint32_t n : hierarchy.order)
        {
            const uint32_t parent = hierarchy.world_parent[n];
            world[n] = (parent == scene::NONE ? up : world[parent]) * local[n];
        }
    }

    // Shepperd's method: divides by the largest of the four diagonal combinations, so no
    // rotation loses precision.
    dquat rotation_quat(const dvec3 &x, const dvec3 &y, const dvec3 &z) noexcept
    {
        const double trace = x.x + y.y + z.z;
        dquat q;
        if (trace > 0.0)
        {
            const double s = 2.0 * std::sqrt(trace + 1.0);
            q = { (y.z - z.y) / s, (z.x - x.z) / s, (x.y - y.x) / s, 0.25 * s };
        }
        else if (x.x > y.y && x.x > z.z)
        {
            const double s = 2.0 * std::sqrt(1.0 + x.x - y.y - z.z);
            q = { 0.25 * s, (y.x + x.y) / s, (z.x + x.z) / s, (y.z - z.y) / s };
        }
        else if (y.y > z.z)
        {
            const double s = 2.0 * std::sqrt(1.0 + y.y - x.x - z.z);
            q = { (y.x + x.y) / s, 0.25 * s, (z.y + y.z) / s, (z.x - x.z) / s };
        }
        else
        {
            const double s = 2.0 * std::sqrt(1.0 + z.z - x.x - y.y);
            q = { (z.x + x.z) / s, (z.y + y.z) / s, 0.25 * s, (x.y - y.x) / s };
        }
        return normalize(q);
    }

    dmat4 model_matrix(
        const prep::PreparedScene &scene, const std::vector<dmat4> &world, uint32_t node, uint32_t instance
    ) noexcept
    {
        const scene::Node &n = scene.metadata.nodes[node];
        dmat4 m = world[node];
        if (instance != scene::NONE)
        {
            const scene::Trs &trs = n.instances[instance];
            m = m * from_trs(trs.translation, normalize(trs.rotation), trs.scale);
        }
        if (n.mesh < scene.meshes.size())
        {
            const dvec3 t = transform_point(m, scene.meshes[n.mesh].origin);
            m.m[12] = t.x;
            m.m[13] = t.y;
            m.m[14] = t.z;
        }
        return m;
    }

    RestShapes::RestShapes(const prep::PreparedScene &scene, platform::ThreadPool *pool)
        : m_scene(&scene), m_defaults(scene.metadata, scene.meshes), m_pool(pool)
    {
    }

    bool RestShapes::deform_at_rest(
        uint32_t node, const prep::PreparedMesh &mesh, const prep::PreparedPrimitive &primitive, const SkinPose *pose
    )
    {
        m_terms.clear();
        const std::span<const float> weights = m_defaults.weights(node);
        for (size_t t = 0; t < std::min(weights.size(), primitive.targets.size()); ++t)
        {
            add_morph_terms(primitive.targets[t], weights[t], m_terms);
        }
        if (pose == nullptr && m_terms.empty())
        {
            return false;
        }
        DeformSource source;
        source.primitive = &primitive;
        source.terms = m_terms;
        source.origin = mesh.origin;
        source.skin = pose;
        deform(source, m_streams, m_pool);
        return true;
    }

    dbox RestShapes::local_box(uint32_t node, const prep::PreparedMesh &mesh, const prep::PreparedPrimitive &primitive)
    {
        if (!deform_at_rest(node, mesh, primitive, nullptr))
        {
            const prep::Bounds &b = primitive.bounds;
            return { to_dvec3(b.min), to_dvec3(b.max), false };
        }
        dbox box;
        for (const vec3 &p : m_streams.positions)
        {
            box.extend(to_dvec3(p));
        }
        return box;
    }

    dbox RestShapes::skinned_box(
        std::span<const dmat4> world,
        uint32_t node,
        const prep::PreparedMesh &mesh,
        const prep::PreparedPrimitive &primitive
    )
    {
        const scene::Skin &skin = m_scene->metadata.skins[m_scene->metadata.nodes[node].skin];
        pose_skin(skin, world, node, skinning_method(skin), m_pose);
        deform_at_rest(node, mesh, primitive, &m_pose);
        // The streams are relative to the anchor, which is added back in double.
        dbox box;
        for (const vec3 &p : m_streams.positions)
        {
            box.extend(to_dvec3(p) + m_pose.anchor);
        }
        return box;
    }

    void add_drawn_bounds(
        const prep::PreparedScene &scene,
        const Hierarchy &hierarchy,
        const std::vector<dmat4> &world,
        std::span<const uint32_t> starts,
        std::span<const uint8_t> visible,
        std::vector<uint32_t> &stack,
        dbox &box,
        RestShapes *rest
    )
    {
        const scene::Scene &meta = scene.metadata;
        const auto first_level = [](uint32_t /*group*/) { return uint32_t{ 0 }; };
        const auto add = [&](uint32_t index)
        {
            const scene::Node &node = meta.nodes[index];
            if (node.mesh >= scene.meshes.size())
            {
                return;
            }
            const prep::PreparedMesh &mesh = scene.meshes[node.mesh];
            const bool many = instanced(node);
            const size_t count = many ? node.instances.size() : 1;
            for (const prep::PreparedPrimitive &primitive : mesh.primitives)
            {
                if (primitive.vertex_count == 0)
                {
                    continue;
                }
                if (rest != nullptr && skinned(meta, node, primitive))
                {
                    box.merge(rest->skinned_box(world, index, mesh, primitive));
                    continue;
                }
                const prep::Bounds &b = primitive.bounds;
                const dbox local = rest != nullptr ? rest->local_box(index, mesh, primitive)
                                                   : dbox{ to_dvec3(b.min), to_dvec3(b.max), false };
                for (size_t j = 0; j < count; ++j)
                {
                    const dmat4 model =
                        model_matrix(scene, world, index, many ? static_cast<uint32_t>(j) : scene::NONE);
                    box.merge(transformed(local, model));
                }
            }
        };
        walk(meta, hierarchy, starts, visible, stack, first_level, add);
    }
} // namespace frame::detail

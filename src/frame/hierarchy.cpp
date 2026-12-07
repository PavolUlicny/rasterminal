#include "src/frame/hierarchy.h"

#include "src/math/bounds.h"
#include "src/math/dlinalg.h"
#include "src/math/linalg.h"
#include "src/prep/prepared_scene.h"
#include "src/scene/scene.h"
#include "src/scene/types.h"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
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

        dvec3 widen(const vec3 &v) noexcept
        {
            return { static_cast<double>(v.x), static_cast<double>(v.y), static_cast<double>(v.z) };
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
    } // namespace

    Hierarchy build_hierarchy(const scene::Scene &scene)
    {
        const size_t count = scene.nodes.size();
        Hierarchy h;
        h.local.resize(count);
        h.world_parent.resize(count);
        h.is_level.assign(count, 0);
        h.group_of.assign(count, scene::NONE);
        for (size_t i = 0; i < count; ++i)
        {
            h.local[i] = local_matrix(scene.nodes[i].local);
            h.world_parent[i] = scene.nodes[i].parent;
        }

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

    void add_drawn_bounds(
        const prep::PreparedScene &scene,
        const Hierarchy &hierarchy,
        const std::vector<dmat4> &world,
        std::span<const uint32_t> starts,
        std::vector<uint32_t> &stack,
        dbox &box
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
            const bool many = instanced(node);
            const size_t count = many ? node.instances.size() : 1;
            for (size_t j = 0; j < count; ++j)
            {
                const dmat4 model = model_matrix(scene, world, index, many ? static_cast<uint32_t>(j) : scene::NONE);
                for (const prep::PreparedPrimitive &primitive : scene.meshes[node.mesh].primitives)
                {
                    if (primitive.positions.empty())
                    {
                        continue;
                    }
                    const prep::Bounds &b = primitive.bounds;
                    const dbox local{ widen(b.min), widen(b.max), false };
                    box.merge(transformed(local, model));
                }
            }
        };
        walk(meta, hierarchy, starts, stack, first_level, add);
    }
} // namespace frame::detail

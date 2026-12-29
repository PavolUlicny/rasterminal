#pragma once

// The node hierarchy as the runtime walks it: world transforms in double and the nodes drawn
// from the default scene's roots through visibility and LOD groups. Internal to src/frame.

#include "src/frame/animation.h"
#include "src/frame/deform.h"
#include "src/frame/frame_desc.h"
#include "src/math/bounds.h"
#include "src/math/dlinalg.h"
#include "src/prep/prepared_scene.h"
#include "src/scene/scene.h"
#include "src/scene/types.h"

#include <cstdint>
#include <span>
#include <vector>

namespace platform
{
    class ThreadPool;
} // namespace platform

namespace frame::detail
{
    struct Group
    {
        uint32_t owner = scene::NONE;
        const scene::LodGroup *lod = nullptr; // the owner's, in the scene
        bool owner_is_level = false;          // the owner's mesh and children belong to the group
    };

    // What does not change while the scene is loaded.
    struct Hierarchy
    {
        std::vector<dmat4> local; // at the rest pose
        // The node whose world transform a node's local one applies to: the parent, or for a LOD
        // level without one, the parent of the first group's owner.
        std::vector<uint32_t> world_parent;
        std::vector<uint32_t> order;    // every node, each after its world parent
        std::vector<uint8_t> is_level;  // a level of some group other than its owner
        std::vector<uint32_t> group_of; // index into `groups` for an owner, else NONE
        std::vector<Group> groups;
        std::vector<uint32_t> roots; // the default scene's roots that are not levels
        // Per node, whether it shows apart from its ancestors: at the rest pose, there or in some
        // animation, and there and in all of them. The second one decides what the bounds hold, so that what
        // appears later is in view.
        std::vector<uint8_t> visible;
        std::vector<uint8_t> ever_visible;
        std::vector<uint8_t> always_visible;
    };

    [[nodiscard]] Hierarchy build_hierarchy(const scene::Scene &scene);

    // The rotation that turns the file's up axis to +Y; Unknown is +Y.
    [[nodiscard]] dmat4 up_rotation(scene::Axis up) noexcept;

    // World transforms of every node from `local` (one per node, Hierarchy::local or a pose), `up`
    // applied at the root.
    void compute_worlds(
        const Hierarchy &hierarchy, std::span<const dmat4> local, const dmat4 &up, std::vector<dmat4> &world
    );

    // The unit quaternion of the rotation matrix with columns x, y and z, which must be
    // orthonormal and right-handed.
    [[nodiscard]] dquat rotation_quat(const dvec3 &x, const dvec3 &y, const dvec3 &z) noexcept;

    // Calls visit(node) for each node drawn from `starts`, depth first: a node that `visible` (one
    // entry per node) hides takes its subtree with it, children that are LOD levels are left to their group, and each
    // group draws the level select(group) returns (an index into LodGroup::levels, or NONE for none). `stack` is
    // scratch space, kept to reuse its capacity.
    template <class Select, class Visit>
    void walk(
        const scene::Scene &scene,
        const Hierarchy &hierarchy,
        std::span<const uint32_t> starts,
        std::span<const uint8_t> visible,
        std::vector<uint32_t> &stack,
        const Select &select,
        const Visit &visit
    )
    {
        stack.clear();
        for (size_t i = starts.size(); i-- > 0;)
        {
            stack.push_back(starts[i]);
        }
        while (!stack.empty())
        {
            const uint32_t index = stack.back();
            stack.pop_back();
            if (visible[index] == 0)
            {
                continue;
            }
            const scene::Node &node = scene.nodes[index];
            bool own = true;
            const uint32_t group = hierarchy.group_of[index];
            if (group != scene::NONE)
            {
                const std::vector<uint32_t> &levels = hierarchy.groups[group].lod->levels;
                const uint32_t level = select(group);
                const uint32_t chosen = level < levels.size() ? levels[level] : scene::NONE;
                // Pushed first, so the level is drawn after the owner's own subtree.
                if (chosen != scene::NONE && chosen != index)
                {
                    stack.push_back(chosen);
                }
                own = !hierarchy.groups[group].owner_is_level || chosen == index;
            }
            if (!own)
            {
                continue;
            }
            visit(index);
            for (size_t i = node.children.size(); i-- > 0;)
            {
                const uint32_t child = node.children[i];
                if (hierarchy.is_level[child] == 0)
                {
                    stack.push_back(child);
                }
            }
        }
    }

    // The transform from a primitive's stored positions to world space: the node's world
    // transform, the instance (NONE for none) and the mesh origin.
    [[nodiscard]] dmat4 model_matrix(
        const prep::PreparedScene &scene, const std::vector<dmat4> &world, uint32_t node, uint32_t instance
    ) noexcept;

    // Whether a node draws its mesh once per Node::instances entry; otherwise it draws once, with
    // instance NONE. A skinned node draws once: its instances do not apply (scene.h, Skin).
    [[nodiscard]] inline bool instanced(const scene::Node &node) noexcept
    {
        return node.skin == scene::NONE && !node.instances.empty();
    }

    // Whether the primitive draws through the joints of the node's skin rather than through the
    // node's model matrix (scene.h, Skin).
    [[nodiscard]] inline bool
    skinned(const scene::Scene &scene, const scene::Node &node, const prep::PreparedPrimitive &primitive) noexcept
    {
        return node.skin < scene.skins.size() && !primitive.joints.empty() && primitive.vertex_count != 0;
    }

    // The boxes of skinned and morphed primitives as they are drawn at the rest pose: skinned
    // through the joints, morphed by the node's default weights. Keeps the scratch it deforms
    // into.
    class RestShapes
    {
      public:
        // The scene, and the pool when given, must outlive this. The pool deforms large
        // primitives in parallel; the boxes do not depend on it.
        RestShapes(const prep::PreparedScene &scene, platform::ThreadPool *pool);

        // The box, in its stored space, of a primitive of `node` that does not skin: its stored
        // bounds, or with nonzero default weights, the box of its morphed positions.
        [[nodiscard]] dbox
        local_box(uint32_t node, const prep::PreparedMesh &mesh, const prep::PreparedPrimitive &primitive);

        // The world box of a skinned primitive of `node`, with `world` the rest pose.
        [[nodiscard]] dbox skinned_box(
            std::span<const dmat4> world,
            uint32_t node,
            const prep::PreparedMesh &mesh,
            const prep::PreparedPrimitive &primitive
        );

      private:
        // Deforms the primitive into m_streams. False, deforming nothing, when it would come out
        // as stored: no skin and no morph terms at the default weights.
        bool deform_at_rest(
            uint32_t node,
            const prep::PreparedMesh &mesh,
            const prep::PreparedPrimitive &primitive,
            const SkinPose *pose
        );

        const prep::PreparedScene *m_scene;
        Animator m_defaults; // never updated, so its weights are the defaults
        platform::ThreadPool *m_pool;
        SkinPose m_pose;
        std::vector<MorphTerm> m_terms;
        Deformed m_streams;
    };

    // Adds the world boxes of every primitive drawn from `starts` (see walk), with every group at level 0.
    // Without `rest`, each box is the primitive's stored bounds through its model matrix. With
    // it, `world` must be the rest pose, and skinned and morphed primitives are deformed as drawn.
    void add_drawn_bounds(
        const prep::PreparedScene &scene,
        const Hierarchy &hierarchy,
        const std::vector<dmat4> &world,
        std::span<const uint32_t> starts,
        std::span<const uint8_t> visible,
        std::vector<uint32_t> &stack,
        dbox &box,
        RestShapes *rest = nullptr
    );
} // namespace frame::detail

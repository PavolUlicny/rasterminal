#pragma once

// The scene runtime: per-scene state that turns a prepared scene and the viewer's frame
// input into a frame description each frame.

#include "src/frame/animation.h"
#include "src/frame/deform.h"
#include "src/frame/frame_desc.h"
#include "src/frame/frame_input.h"
#include "src/frame/hierarchy.h"
#include "src/frame/shadows.h"
#include "src/math/bounds.h"
#include "src/math/dlinalg.h"
#include "src/prep/prepared_scene.h"
#include "src/scene/scene.h"

#include <array>
#include <cstdint>
#include <span>
#include <string>
#include <vector>

namespace platform
{
    class ThreadPool;
} // namespace platform

namespace frame
{
    // Whether a node may draw the primitive deformed, morphed by its targets or skinned through
    // its joint sets. The runtime reads such a primitive's positions, normals and tangents every
    // frame it deforms them, so a backend that copied them at upload must leave them.
    [[nodiscard]] inline bool deformable(const prep::PreparedPrimitive &primitive) noexcept
    {
        return !primitive.targets.empty() || !primitive.joints.empty();
    }

    class Runtime
    {
      public:
        // The scene, and the pool when given, must outlive the runtime. The pool deforms large
        // primitives in parallel; null deforms on the caller. Only animation channels are
        // resolved here; nothing is placed until the first update.
        explicit Runtime(const prep::PreparedScene &scene, platform::ThreadPool *pool = nullptr);

        // Fills `out` in place, keeping its arrays' capacity. Pass the same `out` every frame:
        // deformed streams and materials are rewritten only when they change. With the same scene and only the
        // camera moving, or the same animation playing, nothing is allocated.
        void update(const FrameInput &input, FrameDesc &out) { fill(input, out, false); }

        // update for an `out` that no backend rendered since the last fill: what that fill marked
        // changed stays marked, in FrameDesc::dirty, Deformed::changed and MaterialValues::changed.
        void refill(const FrameInput &input, FrameDesc &out) { fill(input, out, true); }

        // Frames that need, for Backend::ready, every pipeline that `now`, the last frame filled, does under
        // its look while the scene's animations change how materials draw and what shows. Empty when they
        // change neither. They cannot be rendered. A node that its animation mirrors keeps the winding it has in
        // `now`.
        void ahead(const FrameDesc &now, std::vector<FrameDesc> &out) const;

        // World bounds at the rest pose for the current up axis (world_bounds below), valid after
        // an update. Animation does not move them, so the shadow anchor stays put.
        [[nodiscard]] const prep::WorldBounds &bounds() const noexcept { return m_bounds; }

        // The file's cameras as the last update shows them, their lens animated too.
        [[nodiscard]] const std::vector<scene::Camera> &cameras() const noexcept { return m_animator.cameras(); }

        // Load notes the runtime adds after the first update, one per kind.
        [[nodiscard]] const std::vector<std::string> &notes() const noexcept { return m_notes; }

      private:
        // One drawn primitive instance while the draw list is built.
        struct Item
        {
            DrawClass draw_class = DrawClass::Opaque;
            bool flip = false;
            uint32_t mesh = 0;
            uint32_t primitive = 0;
            uint32_t material = 0;
            uint32_t node = 0;
            uint32_t instance = scene::NONE;
            uint32_t deformed = scene::NONE; // index into m_entries
            uint32_t sequence = 0;           // generation order, which keeps the sort stable
        };

        // One primitive of one node that is morphed or skinned: FrameDesc::deformed at the same
        // index.
        struct Entry
        {
            uint32_t node = 0;
            uint32_t mesh = 0;
            uint32_t primitive = 0;
            uint32_t skin = scene::NONE; // index into m_skins when skinned
            bool drawn = false;
            bool valid = false; // the streams in FrameDesc::deformed match the current inputs
            // The streams' positions: in world space when skinned, else in the stored space.
            dbox box;
        };

        struct SkinState
        {
            uint32_t node = 0;
            uint32_t skin = 0;
            scene::SkinningMethod method = scene::SkinningMethod::Linear;
            detail::SkinPose pose;
            bool changed = true;
        };

        // A primitive instance's transform to world space: the linear part in float, row-major,
        // as it is sent, and the translation in double until the eye is subtracted.
        struct Placement
        {
            std::array<float, 9> linear = {};
            dvec3 translation;
        };

        struct LightNode
        {
            uint32_t node = 0;
            uint32_t light = 0;
            dvec3 position;  // world
            dvec3 direction; // world, the node's -Z
        };

        struct Eye
        {
            dvec3 position;
            std::array<dvec3, 3> axes; // camera right, up and back (+X, +Y, +Z) in world space
            scene::Projection projection = scene::Projection::Perspective;
            double yfov = 0.0;
            double ymag = 0.0;
            double znear = 0.0;
            double zfar = 0.0; // infinity for none
        };

        void fill(const FrameInput &input, FrameDesc &out, bool keep_changes);
        void start();
        void find_deformed();
        void place_rest(scene::Axis up);
        [[nodiscard]] bool pose_nodes(const FrameInput &input, bool up_changed);
        void place_groups();
        // Per node, whether it shows now.
        [[nodiscard]] std::span<const uint8_t> visible() const noexcept
        {
            return m_animator.visible().empty() ? m_hierarchy.visible : m_animator.visible();
        }
        [[nodiscard]] Eye eye_for(const FrameInput &input) const;
        static void fill_view(const FrameInput &input, const Eye &eye, View &view);
        [[nodiscard]] bool select_levels(const Eye &eye, double aspect);
        [[nodiscard]] Placement placement_of(const Item &item, bool &flip) const;
        // What of the animated materials changed since the last frame.
        struct MaterialChanges
        {
            bool classes = false; // which draw class one has
            bool casters = false; // how one casts shadows
        };
        [[nodiscard]] MaterialChanges fill_materials(FrameDesc &out, bool all, bool keep_changes);
        void build_draws(uint32_t variant, const FrameDesc &out);
        [[nodiscard]] bool place_items();
        void place_lights();
        [[nodiscard]] bool lights_moved() const;
        [[nodiscard]] bool deform_entries(FrameDesc &out, bool keep_changes);
        void fill_draws(const FrameInput &input, const dvec3 &eye, FrameDesc &out) const;
        void fill_lights(const FrameInput &input, const Eye &eye, FrameDesc &out) const;
        void note_casters();
        void fit_posed_bounds();
        void fill_shadows(const FrameInput &input, const dmat4 &environment_rotation, FrameDesc &out);
        void fill_ground(const FrameInput &input, const dvec3 &eye, FrameDesc &out) const;

        const prep::PreparedScene *m_scene; // never null
        platform::ThreadPool *m_pool;
        bool m_started = false;
        FrameInput m_previous;

        detail::Hierarchy m_hierarchy;
        detail::Animator m_animator;
        dmat4 m_up;
        std::vector<dmat4> m_local; // the pose: Hierarchy::local with animated nodes replaced
        std::vector<dmat4> m_world;
        std::vector<dmat4> m_previous_world;
        prep::WorldBounds m_bounds;
        // The rest bounds grown to the pose, which the shadow maps fit. Stale after anything
        // moved until a frame with shadows fits it again.
        prep::WorldBounds m_posed_bounds;
        bool m_posed_stale = true;
        std::vector<uint32_t> m_camera_nodes; // per scene camera, the node carrying it

        std::vector<SkinState> m_skins;
        std::vector<uint32_t> m_skin_of;     // per node, index into m_skins or NONE
        std::vector<Entry> m_entries;        // by node, then primitive
        std::vector<uint32_t> m_entry_first; // per node, its first entry or NONE
        std::vector<detail::MorphTerm> m_terms;

        // Per LOD group: the bounding sphere screen coverage measures, the owner's world origin
        // distance measures, and the level drawn this frame (NONE for none).
        std::vector<dvec3> m_group_centers;
        std::vector<double> m_group_radii;
        std::vector<dvec3> m_group_origins;
        std::vector<uint32_t> m_levels;

        std::vector<uint32_t> m_stack;
        MaterialValues m_converted; // kept for its capacity
        std::vector<Item> m_items;
        std::vector<Placement> m_item_placements; // by Item::sequence
        std::vector<Draw> m_draws;
        std::vector<Placement> m_placements; // per instance, in draw order
        std::vector<uint32_t> m_instance_nodes;
        std::vector<LightNode> m_lights;
        std::vector<ShadowLight> m_shadow_lights; // per m_lights entry, while shadows are on
        std::vector<uint32_t> m_casters;

        std::vector<std::string> m_notes;
    };

    // The world bounds of every primitive drawn at the rest pose of the default scene, with what an
    // animation shows later, every LOD group at level 0, after rotating `up` to +Y. Skinned and morphed primitives
    // count as they are drawn: through the joints, at the default morph weights. The app frames the launch camera with
    // them.
    [[nodiscard]] prep::WorldBounds world_bounds(const prep::PreparedScene &scene, scene::Axis up);

    // Whether a node drawn from the default scene, every LOD group at level 0, carries a light
    // other than an ambient one: the lights FrameDesc::lights holds before any animation or LOD
    // switch.
    [[nodiscard]] bool has_direct_light(const scene::Scene &scene);
} // namespace frame

#pragma once

// The scene runtime (PLAN 4.6): per-scene state that turns a prepared scene and the viewer's
// frame input into a frame description each frame.

#include "src/frame/frame_desc.h"
#include "src/frame/frame_input.h"
#include "src/frame/hierarchy.h"
#include "src/math/dlinalg.h"
#include "src/prep/prepared_scene.h"
#include "src/scene/scene.h"

#include <array>
#include <cstdint>
#include <string>
#include <vector>

namespace frame
{
    class Runtime
    {
      public:
        // The scene must outlive the runtime. Nothing is computed until the first update.
        explicit Runtime(const prep::PreparedScene &scene);

        // Fills `out` in place, keeping its arrays' capacity. With the same scene and only the
        // camera moving, nothing is allocated.
        void update(const FrameInput &input, FrameDesc &out);

        // World bounds for the current up axis (world_bounds below), valid after an update.
        [[nodiscard]] const prep::WorldBounds &bounds() const noexcept { return m_bounds; }

        // Load notes the runtime adds, one per kind, after the first update.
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
            uint32_t sequence = 0; // generation order, which keeps the sort stable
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

        void start();
        void place_scene(scene::Axis up);
        [[nodiscard]] Eye eye_for(const FrameInput &input) const;
        static void fill_view(const FrameInput &input, const Eye &eye, View &view);
        [[nodiscard]] bool select_levels(const Eye &eye, double aspect);
        void build_draws(uint32_t variant);
        void fill_draws(const FrameInput &input, const dvec3 &eye, FrameDesc &out) const;
        void fill_lights(const FrameInput &input, const Eye &eye, FrameDesc &out) const;

        const prep::PreparedScene *m_scene; // never null
        bool m_started = false;
        FrameInput m_previous;

        detail::Hierarchy m_hierarchy;
        std::vector<dmat4> m_world;
        prep::WorldBounds m_bounds;
        std::vector<uint32_t> m_camera_nodes; // per scene camera, the node carrying it

        // Per LOD group: the bounding sphere screen coverage measures, the owner's world origin
        // distance measures, and the level drawn this frame (NONE for none).
        std::vector<dvec3> m_group_centers;
        std::vector<double> m_group_radii;
        std::vector<dvec3> m_group_origins;
        std::vector<uint32_t> m_levels;

        std::vector<uint32_t> m_stack;
        std::vector<Item> m_items;
        std::vector<Placement> m_item_placements; // by Item::sequence
        std::vector<Draw> m_draws;
        std::vector<Placement> m_placements; // per instance, in draw order
        std::vector<uint32_t> m_instance_nodes;
        std::vector<LightNode> m_lights;

        std::vector<std::string> m_notes;
    };

    // The world bounds of every primitive drawn at the rest pose of the default scene, every LOD
    // group at level 0, after rotating `up` to +Y. The app calls it once after preparation to
    // fill PreparedScene::bounds.
    [[nodiscard]] prep::WorldBounds world_bounds(const prep::PreparedScene &scene, scene::Axis up);
} // namespace frame

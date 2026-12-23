#pragma once

// The CPU backend's shadow maps: their storage, kept per slot of frame::FrameDesc::shadow_maps
// between frames while it stays valid, and the render of a map's faces: the front end bins the
// casters for each face, and the depth-only tile raster draws them on the pool straight into the
// map, in the tile layout ShadeShadowMap states.

#include "src/frame/frame_desc.h"
#include "src/prep/prepared_scene.h"
#include "src/render/cpu/data/frame.h"
#include "src/render/cpu/data/scene.h"
#include "src/render/cpu/front/front_end.h"
#include "src/render/cpu/kernels.h"

#include <cstddef>
#include <cstdint>
#include <vector>

namespace platform
{
    class ThreadPool;
}

namespace render::cpu
{
    class ShadowMaps
    {
      public:
        // Renders each map of `frame` whose slot is not valid for it and returns whether it
        // rendered any. A slot stays valid while the casters are unchanged
        // (frame::Dirty::shadow_casters_changed), same_shadow_map holds for the map it rendered
        // and the textures toggle is the same. `inputs` holds the frame's shading inputs, which
        // masked casters read. A frame without maps frees them all. Throws as FrontEnd::run does,
        // and std::invalid_argument for a map whose size is not a positive multiple of TILE_SIZE.
        bool update(
            const frame::FrameDesc &frame,
            const prep::PreparedScene *scene,
            const FrameInputs &inputs,
            const Kernels &kernels,
            platform::ThreadPool &pool
        );

        // The depth of map `map` of the last update, in the layout of ShadeShadowMap::depth.
        [[nodiscard]] const float *depth(size_t map) const { return m_slots.at(map).depth.data(); }

        // Frees every map and the render's scratch, as for a new scene.
        void clear();

        // What the maps' storage holds, from the vectors' capacities.
        [[nodiscard]] uint64_t bytes() const;

      private:
        struct Slot
        {
            frame::ShadowMap map;
            bool textures = true;
            bool valid = false;
            std::vector<float> depth;
        };

        void render(
            const frame::FrameDesc &frame,
            const prep::PreparedScene *scene,
            const FrameInputs &inputs,
            const Kernels &kernels,
            platform::ThreadPool &pool,
            Slot &slot
        );

        std::vector<Slot> m_slots;
        // The render's scratch, kept while every frame renders a map and freed by the first that
        // renders none: the bins of one face and, when a caster is masked, the frame's instances
        // with that face's clip rows.
        FrontEnd m_front_end;
        std::vector<ShadeInstance> m_instances;
    };
} // namespace render::cpu

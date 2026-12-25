#pragma once

// How a scene's environments and material textures share the GPU memory left for them.

#include "src/prep/prepared_scene.h"
#include "src/render/gpu/environments.h"
#include "src/render/gpu/scene_materials.h"

#include <cstdint>

namespace render::gpu
{
    struct MemoryPlan
    {
        EnvironmentPlan environments;
        TexturePlan textures;
        bool fits = false;
    };

    // The largest levels whose bytes fit `available`. When not everything does, the larger of the
    // backgrounds and the material textures loses levels first, so a large environment does not cost
    // the model its textures, nor the reverse. Without a fit, both are at their smallest.
    [[nodiscard]] MemoryPlan
    plan_memory(const prep::PreparedScene &scene, uint32_t max_texture_size, uint64_t available);
} // namespace render::gpu

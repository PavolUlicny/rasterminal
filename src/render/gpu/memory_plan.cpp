#include "src/render/gpu/memory_plan.h"

#include "src/prep/prepared_scene.h"
#include "src/render/gpu/environments.h"
#include "src/render/gpu/scene_materials.h"

#include <cstdint>
#include <utility>

namespace render::gpu
{
    MemoryPlan plan_memory(const prep::PreparedScene &scene, uint32_t max_texture_size, uint64_t available)
    {
        for (uint32_t dropped = 0;; ++dropped)
        {
            MemoryPlan out;
            out.environments = Environments::plan(scene, max_texture_size, dropped);
            const uint64_t left = available > out.environments.bytes ? available - out.environments.bytes : 0;
            out.textures = SceneMaterials::plan(scene, max_texture_size, left);
            out.fits =
                out.environments.bytes <= available && out.textures.texel_bytes + out.textures.table_bytes <= left;
            const bool balanced =
                out.textures.dropped == 0 || out.environments.background_bytes <= out.textures.texel_bytes;
            if ((!out.fits || !balanced) && !out.environments.smallest)
            {
                continue;
            }
            // What the backgrounds gave up may be too little for the textures to gain a level, so they
            // take back what still fits beside the chosen textures.
            const uint64_t textures = out.textures.texel_bytes + out.textures.table_bytes;
            for (; out.fits && dropped > 0; --dropped)
            {
                EnvironmentPlan larger = Environments::plan(scene, max_texture_size, dropped - 1);
                if (larger.bytes + textures > available)
                {
                    break;
                }
                out.environments = std::move(larger);
            }
            return out;
        }
    }
} // namespace render::gpu

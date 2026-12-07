#pragma once

// Turns the textures materials sample into prepared images, samplers and textures (PLAN 6.3).

#include "src/prep/materials.h"
#include "src/prep/prepared_scene.h"
#include "src/scene/scene.h"

#include <string>
#include <vector>

namespace platform
{
    class Progress;
    class ThreadPool;
} // namespace platform

namespace prep
{
    struct TextureResult
    {
        std::vector<PreparedImage> images;
        std::vector<Sampler> samplers;
        std::vector<Texture> textures; // same order as MaterialResult::textures
        std::vector<std::string> notes;
    };

    // `scene` must have passed scene::validate and `materials` come from prepare_materials on it.
    // Textures that read one scene image share one prepared image unless a derived source or its
    // parameters differ; samplers are shared by value. The pool runs images and the rows of large
    // ones, and null runs everything on the caller; the result does not depend on it. `progress`
    // may be null; a cancelled run returns an empty result.
    [[nodiscard]] TextureResult prepare_textures(
        const scene::Scene &scene,
        const MaterialResult &materials,
        platform::ThreadPool *pool,
        platform::Progress *progress
    );
} // namespace prep

#pragma once

// One call from an imported scene to everything the backends draw (PLAN 4.2, startup step 2).

#include "src/platform/expected.h"
#include "src/prep/geometry.h"
#include "src/prep/prepared_scene.h"
#include "src/scene/scene.h"

#include <cstdint>
#include <functional>
#include <string>

namespace platform
{
    class Progress;
    class ThreadPool;
} // namespace platform

namespace prep
{
    struct PrepareOptions
    {
        // Environment [0]: prepare_environment's result for the --environment image or the
        // built-in default (importer::default_environment()), or empty for `none`. Called once,
        // after the scene's own stages, so the caller can prepare it beside them.
        std::function<platform::Expected<Environment, std::string>()> environment;
        GeometryOptions geometry;
        uint32_t max_anisotropy = 8; // --max-anisotropy, from 1
    };

    // Moves the scene's meshes, images and textures into the prepared arrays and keeps the rest
    // as `metadata`, freeing each source array once read. `scene` must have passed
    // scene::validate, as import_scene's result has. Without an environment, environments[0] is
    // all zero: black radiance, SH and light, in the shape a prepared file environment has. An
    // environment error fails the call as "environment: <error>". A file image-based light that
    // does not decode fails the whole call, since the environments after [0] are addressed by
    // their index in the scene.
    //
    // The pool runs every stage, and null runs everything on the caller; the result does not
    // depend on it. `progress` may be null; it sees the stages "materials", "geometry",
    // "textures", "image-based lights", "brdf table" and, without an environment,
    // "environment", and once it is cancelled the call returns the error "cancelled" and
    // nothing else.
    [[nodiscard]] platform::Expected<PreparedScene, std::string> prepare_scene(
        scene::Scene &&scene, const PrepareOptions &options, platform::ThreadPool *pool, platform::Progress *progress
    );
} // namespace prep

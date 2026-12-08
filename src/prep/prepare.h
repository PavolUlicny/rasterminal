#pragma once

// One call from an imported scene to everything the backends draw (PLAN 4.2, startup step 2).

#include "src/platform/expected.h"
#include "src/prep/geometry.h"
#include "src/prep/prepared_scene.h"
#include "src/scene/image.h"
#include "src/scene/scene.h"

#include <optional>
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
        // Environment [0]: the decoded --environment image, the built-in default
        // (importer::default_environment()) or nothing for `none`. The caller decodes.
        std::optional<scene::Image> environment;
        GeometryOptions geometry;
    };

    // Moves the scene's meshes, images and textures into the prepared arrays and keeps the rest
    // as `metadata`. `scene` must have passed scene::validate, as import_scene's result has.
    // Without an environment image, environments[0] is all zero: black radiance, SH and light,
    // in the shape a prepared file environment has. A file image-based light that does not
    // decode fails the whole call, since the environments after [0] are addressed by their
    // index in the scene.
    //
    // `bounds` is left empty: the world bounds need the node hierarchy, which frame owns, so the
    // caller fills them with frame::world_bounds.
    //
    // The pool runs every stage, and null runs everything on the caller; the result does not
    // depend on it. `progress` may be null; it sees the stages "materials", "geometry",
    // "textures", "environment", "image-based lights" and "brdf table", and once it is
    // cancelled the call returns the error "cancelled" and nothing else.
    [[nodiscard]] platform::Expected<PreparedScene, std::string> prepare_scene(
        scene::Scene &&scene, const PrepareOptions &options, platform::ThreadPool *pool, platform::Progress *progress
    );
} // namespace prep

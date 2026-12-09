#pragma once

// Environments for image-based light and the split-sum BRDF table (PLAN 6.4).

#include "src/math/linalg.h"
#include "src/platform/expected.h"
#include "src/prep/prepared_scene.h"
#include "src/scene/image.h"
#include "src/scene/scene.h"

#include <array>
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

namespace platform
{
    class Progress;
    class ThreadPool;
} // namespace platform

namespace prep
{
    inline constexpr uint32_t SPECULAR_SIZE = 256;
    inline constexpr uint32_t SPECULAR_LEVELS = 6; // level k holds roughness k / 5
    inline constexpr uint32_t BACKGROUND_MAX_WIDTH = 2048;
    inline constexpr uint32_t BRDF_TABLE_SIZE = 128;

    // An equirectangular (2:1) image to an Environment. RGBA8 and RGBA16 are sRGB, RGBA32F is
    // linear; alpha is ignored. A non-finite or negative texel is an error naming its position.
    // Takes the image by value and frees it once converted to float, before the larger stages.
    // The pool runs rows, and null runs everything on the caller; the result does not depend on
    // it. `progress` may be null; a cancelled run returns the error "cancelled".
    [[nodiscard]] platform::Expected<Environment, std::string>
    prepare_environment(scene::Image equirect, platform::ThreadPool *pool, platform::Progress *progress);

    // A file's EXT_lights_image_based, whose face images `scene` holds decoded. Six levels halving
    // from 256 are used as stored; anything else has level 0 resampled to 256 and prefiltered, with
    // a note in `notes`. `background` stays empty.
    [[nodiscard]] platform::Expected<Environment, std::string> prepare_image_based_light(
        const scene::Scene &scene,
        const scene::ImageBasedLight &light,
        platform::ThreadPool *pool,
        std::vector<std::string> &notes
    );

    // One level of EXT_lights_image_based faces as linear radiance in FloatCube layout, each face
    // flipped back about its vertical axis. 8- and 16-bit faces whose source channels are RGBA are
    // RGBD (RGB divided by alpha, linear), other 8- and 16-bit faces are sRGB, float faces are
    // linear. Sets `size` to the face size.
    [[nodiscard]] platform::Expected<std::vector<vec3>, std::string>
    decode_ibl_level(const scene::Scene &scene, const std::array<uint32_t, 6> &faces, uint32_t &size);

    // The split-sum table: R the scale and G the bias applied to F0 for N.V along u and roughness
    // along v, 128 by 128 RGBA16F. Computed on the first call, on that call's pool, then shared;
    // safe to call from several threads.
    [[nodiscard]] std::shared_ptr<const PreparedImage> brdf_table(platform::ThreadPool *pool);
} // namespace prep

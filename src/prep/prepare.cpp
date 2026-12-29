#include "src/prep/prepare.h"

#include "src/platform/expected.h"
#include "src/platform/progress.h"
#include "src/platform/thread_pool.h"
#include "src/prep/environment.h"
#include "src/prep/geometry.h"
#include "src/prep/materials.h"
#include "src/prep/panorama.h"
#include "src/prep/prepared_scene.h"
#include "src/prep/texture_mips.h"
#include "src/prep/textures.h"
#include "src/scene/scene.h"
#include "src/scene/types.h"

#include <cstddef>
#include <cstdint>
#include <cstring>
#include <iterator>
#include <string>
#include <utility>
#include <vector>

namespace prep
{
    namespace
    {
        using platform::Unexpected;

        constexpr const char *CANCELLED = "cancelled";

        // RGBA16F texels with zero radiance and alpha 1, as prepared environments store them.
        void fill_black(PreparedImage &image, size_t texels)
        {
            const uint16_t one = float_to_half(1.0f);
            image.texels.assign(texels * 8, 0);
            for (size_t i = 0; i < texels; ++i)
            {
                std::memcpy(image.texels.data() + (i * 8) + 6, &one, sizeof(one));
            }
        }

        // --environment none: what prepare_environment would make of a black image, without the
        // work. The background is the smallest 2:1 equirect.
        Environment black_environment()
        {
            Environment env;
            env.specular.format = TexelFormat::RGBA16F;
            env.specular.layers = 6;
            env.specular.linear = true;
            size_t texels = 0;
            for (uint32_t k = 0; k < SPECULAR_LEVELS; ++k)
            {
                const uint32_t size = SPECULAR_SIZE >> k;
                env.specular.levels.push_back(MipLevel{ size, size, texels * 8 });
                texels += size_t{ size } * size * 6;
            }
            fill_black(env.specular, texels);
            env.background = panorama_layout(2, 1);
            return env;
        }

        void append(std::vector<std::string> &notes, std::vector<std::string> more)
        {
            notes.insert(notes.end(), std::make_move_iterator(more.begin()), std::make_move_iterator(more.end()));
        }
    } // namespace

    platform::Expected<PreparedScene, std::string> prepare_scene(
        scene::Scene &&scene, const PrepareOptions &options, platform::ThreadPool *pool, platform::Progress *progress
    )
    {
        const auto stopped = [progress] { return progress != nullptr && progress->cancelled(); };
        const auto begin = [progress](const char *stage, uint64_t total)
        {
            if (progress != nullptr)
            {
                progress->begin(stage, total);
            }
        };
        const auto advance = [progress]
        {
            if (progress != nullptr)
            {
                progress->advance();
            }
        };
        if (stopped())
        {
            return Unexpected{ std::string(CANCELLED) };
        }

        PreparedScene out;

        begin("materials", 1);
        MaterialResult materials = prepare_materials(scene, pool);
        advance();
        if (stopped())
        {
            return Unexpected{ std::string(CANCELLED) };
        }

        GeometryResult geometry = prepare_geometry(scene, materials, options.geometry, pool, progress);
        // Each source array is freed once nothing reads it, so the scene and its prepared form
        // overlap in memory as little as the stage order allows.
        scene.meshes = {};
        if (stopped())
        {
            return Unexpected{ std::string(CANCELLED) };
        }

        TextureResult textures = prepare_textures(scene, materials, options.max_anisotropy, pool, progress);
        if (stopped())
        {
            return Unexpected{ std::string(CANCELLED) };
        }

        std::vector<std::string> environment_notes;
        // [0] stays for the chosen environment, which comes last.
        out.environments.resize(1);
        const uint32_t light = scene.default_scene < scene.scenes.size()
                                   ? scene.scenes[scene.default_scene].image_based_light
                                   : scene::NONE;
        if (light != scene::NONE)
        {
            begin("image-based light", 1);
            platform::Expected<Environment, std::string> prepared =
                prepare_image_based_light(scene, scene.image_based_lights[light], pool, environment_notes);
            if (!prepared)
            {
                return Unexpected{ std::move(prepared.error()) };
            }
            out.environments.push_back(std::move(*prepared));
            advance();
            if (stopped())
            {
                return Unexpected{ std::string(CANCELLED) };
            }
        }

        scene.images = {};
        scene.textures = {};

        begin("brdf table", 1);
        out.brdf_table = brdf_table(pool);
        advance();
        if (stopped())
        {
            return Unexpected{ std::string(CANCELLED) };
        }

        if (options.environment)
        {
            platform::Expected<Environment, std::string> chosen = options.environment();
            if (!chosen)
            {
                return Unexpected{ stopped() ? std::string(CANCELLED) : "environment: " + chosen.error() };
            }
            out.environments[0] = std::move(*chosen);
        }
        else
        {
            begin("environment", 1);
            out.environments[0] = black_environment();
            advance();
        }
        if (stopped())
        {
            return Unexpected{ std::string(CANCELLED) };
        }

        out.meshes = std::move(geometry.meshes);
        out.materials = std::move(materials.materials);
        out.layer_table = std::move(materials.layer_table);
        out.animated_materials = std::move(materials.animated);
        out.transmission = materials.transmission;
        out.images = std::move(textures.images);
        out.samplers = std::move(textures.samplers);
        out.textures = std::move(textures.textures);
        append(out.notes, std::move(materials.notes));
        append(out.notes, std::move(geometry.notes));
        append(out.notes, std::move(textures.notes));
        append(out.notes, std::move(environment_notes));
        out.metadata = std::move(scene);
        return out;
    }
} // namespace prep

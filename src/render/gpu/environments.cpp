#include "src/render/gpu/environments.h"

#include "src/platform/progress.h"
#include "src/prep/prepared_scene.h"
#include "src/render/background.h"
#include "src/render/gpu/layer.h"

#include <cstddef>
#include <cstdint>
#include <span>
#include <stdexcept>
#include <vector>

namespace render::gpu
{
    namespace
    {
        constexpr uint64_t MEBIBYTE = uint64_t{ 1 } << 20U;
        constexpr uint64_t HALF4_BYTES = 8;
        constexpr uint64_t RGB9E5_BYTES = 4;

        // Bytes of the first `levels` levels of an RGBA16F image, every layer.
        uint64_t image_bytes(const prep::PreparedImage &image, size_t levels)
        {
            uint64_t sum = 0;
            for (size_t l = 0; l < levels && l < image.levels.size(); ++l)
            {
                sum += uint64_t{ image.levels[l].width } * image.levels[l].height * HALF4_BYTES * image.layers;
            }
            return sum;
        }

        void check_half_float(const prep::PreparedImage &image)
        {
            if (image.format != prep::TexelFormat::RGBA16F)
            {
                throw std::invalid_argument("environment images and the BRDF table must be RGBA16F");
            }
        }
    } // namespace

    Environments::Environments(Device &device) : m_device(&device)
    {
        m_device->set_sampler_slot(
            EQUIRECT_SAMPLER, m_device->create_sampler({ .wrap_u = Wrap::Repeat, .wrap_v = Wrap::ClampToEdge })
        );
        m_device->set_sampler_slot(
            CUBE_SAMPLER, m_device->create_sampler(
                              { .mip = Filter::Nearest, .wrap_u = Wrap::ClampToEdge, .wrap_v = Wrap::ClampToEdge }
                          )
        );
        m_device->set_sampler_slot(
            TRILINEAR_CLAMP_SAMPLER,
            m_device->create_sampler({ .wrap_u = Wrap::ClampToEdge, .wrap_v = Wrap::ClampToEdge })
        );
    }

    Environments::~Environments()
    {
        release();
    }

    void Environments::release()
    {
        for (const UploadedEnvironment &env : m_environments)
        {
            m_device->destroy(env.specular);
            m_device->destroy(env.background);
        }
        m_device->destroy(m_brdf_table);
        m_environments.clear();
        m_brdf_table = {};
        m_bytes = 0;
    }

    EnvironmentPlan Environments::plan(const prep::PreparedScene &scene, uint32_t max_texture_size, uint32_t dropped)
    {
        EnvironmentPlan out;
        out.bytes = scene.brdf_table ? image_bytes(*scene.brdf_table, 1) : 0;
        for (const prep::Environment &env : scene.environments)
        {
            out.bytes += image_bytes(env.specular, env.specular.levels.size());
            const std::vector<prep::Panorama::Level> &levels = env.background.levels;
            size_t first = 0;
            while (first + 1 < levels.size() && (first < dropped || levels[first].width > max_texture_size))
            {
                ++first;
            }
            out.first_levels.push_back(static_cast<uint32_t>(first));
            out.smallest = out.smallest && first + 1 >= levels.size();
            for (size_t l = first; l < levels.size(); ++l)
            {
                out.background_bytes += uint64_t{ levels[l].width } * levels[l].height * RGB9E5_BYTES;
            }
        }
        out.bytes += out.background_bytes;
        return out;
    }

    uint64_t Environments::progress_units(const EnvironmentPlan &plan)
    {
        return (plan.bytes / MEBIBYTE) + 1;
    }

    uint32_t Environments::slots_used(const prep::PreparedScene &scene)
    {
        return specular_slot(static_cast<uint32_t>(scene.environments.size()));
    }

    TextureHandle Environments::upload_image(
        const prep::PreparedImage &image,
        TextureKind kind,
        uint32_t levels,
        const char *name,
        platform::Progress &progress
    )
    {
        check_half_float(image);
        const TextureHandle texture = m_device->create_texture({ .kind = kind,
                                                                 .format = Format::RGBA16Float,
                                                                 .width = image.levels[0].width,
                                                                 .height = image.levels[0].height,
                                                                 .levels = levels,
                                                                 .usage = { .sampled = true },
                                                                 .name = name });
        for (uint32_t l = 0; l < levels; ++l)
        {
            const prep::MipLevel &level = image.levels[l];
            const size_t face = size_t{ level.width } * level.height * HALF4_BYTES;
            for (uint32_t layer = 0; layer < image.layers; ++layer)
            {
                const auto first = static_cast<ptrdiff_t>(level.offset + (layer * face));
                m_device->write_texture(
                    texture, l, layer, std::as_bytes(std::span(image.texels.begin() + first, face))
                );
            }
            count_uploaded(uint64_t{ face } * image.layers, progress);
        }
        return texture;
    }

    void Environments::count_uploaded(uint64_t bytes, platform::Progress &progress)
    {
        const uint64_t before = m_bytes / MEBIBYTE;
        m_bytes += bytes;
        progress.advance((m_bytes / MEBIBYTE) - before);
    }

    TextureHandle
    Environments::upload_panorama(const prep::Panorama &panorama, uint32_t first, platform::Progress &progress)
    {
        const std::span<const prep::Panorama::Level> levels = std::span(panorama.levels).subspan(first);
        const TextureHandle texture = m_device->create_texture({ .format = Format::RGB9E5Float,
                                                                 .width = levels[0].width,
                                                                 .height = levels[0].height,
                                                                 .levels = static_cast<uint32_t>(levels.size()),
                                                                 .usage = { .sampled = true },
                                                                 .name = "environment background" });
        for (uint32_t l = 0; l < levels.size(); ++l)
        {
            const std::span<const uint32_t> texels =
                std::span(panorama.texels).subspan(levels[l].first, size_t{ levels[l].width } * levels[l].height);
            m_device->write_texture(texture, l, 0, std::as_bytes(texels));
            count_uploaded(texels.size_bytes(), progress);
        }
        return texture;
    }

    void
    Environments::upload(const prep::PreparedScene &scene, const EnvironmentPlan &plan, platform::Progress &progress)
    {
        if (plan.first_levels.size() != scene.environments.size())
        {
            throw std::invalid_argument("an environment plan for a different number of environments");
        }
        release();
        if (scene.brdf_table)
        {
            m_brdf_table = upload_image(*scene.brdf_table, TextureKind::Flat, 1, "brdf table", progress);
            m_device->set_texture_slot(BRDF_SLOT, m_brdf_table, View::Default);
        }
        for (size_t i = 0; i < scene.environments.size(); ++i)
        {
            const prep::Environment &source = scene.environments[i];
            UploadedEnvironment env;
            env.source = environment_source(source);
            env.intensity = source.intensity;
            env.irradiance = source.irradiance;
            env.light_direction = source.light_direction;
            env.ambient = source.ambient;
            const auto index = static_cast<uint32_t>(i);
            if (!source.specular.levels.empty())
            {
                env.specular = upload_image(
                    source.specular, TextureKind::Cube, static_cast<uint32_t>(source.specular.levels.size()),
                    "environment specular", progress
                );
                m_device->set_texture_slot(specular_slot(index), env.specular, View::Default);
            }
            if (!source.background.levels.empty())
            {
                const uint32_t first = plan.first_levels[i];
                env.background = upload_panorama(source.background, first, progress);
                env.background_height = source.background.levels[first].height;
                m_device->set_texture_slot(background_slot(index), env.background, View::Default);
            }
            m_environments.push_back(env);
        }
        progress.advance();
    }

    const UploadedEnvironment &Environments::at(uint32_t index) const
    {
        return index < m_environments.size() ? m_environments[index] : m_none;
    }
} // namespace render::gpu

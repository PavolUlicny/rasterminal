#include "src/render/gpu/environments.h"

#include "src/prep/prepared_scene.h"
#include "src/render/background.h"
#include "src/render/gpu/layer.h"

#include <cstddef>
#include <cstdint>
#include <numeric>
#include <span>
#include <stdexcept>

namespace render::gpu
{
    namespace
    {
        constexpr uint64_t HALF4_BYTES = 8;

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
            EQUIRECT_SAMPLER,
            m_device->create_sampler({ .mip = Filter::Nearest, .wrap_u = Wrap::Repeat, .wrap_v = Wrap::ClampToEdge })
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

    uint64_t Environments::bytes_needed(const prep::PreparedScene &scene)
    {
        return std::accumulate(
            scene.environments.begin(), scene.environments.end(),
            scene.brdf_table ? image_bytes(*scene.brdf_table, 1) : 0, [](uint64_t sum, const prep::Environment &env)
            { return sum + image_bytes(env.specular, env.specular.levels.size()) + image_bytes(env.background, 1); }
        );
    }

    uint32_t Environments::slots_used(const prep::PreparedScene &scene)
    {
        return specular_slot(static_cast<uint32_t>(scene.environments.size()));
    }

    TextureHandle
    Environments::upload_image(const prep::PreparedImage &image, TextureKind kind, uint32_t levels, const char *name)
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
            m_bytes += uint64_t{ face } * image.layers;
        }
        return texture;
    }

    void Environments::upload(const prep::PreparedScene &scene)
    {
        release();
        if (scene.brdf_table)
        {
            m_brdf_table = upload_image(*scene.brdf_table, TextureKind::Flat, 1, "brdf table");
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
                    "environment specular"
                );
                m_device->set_texture_slot(specular_slot(index), env.specular, View::Default);
            }
            // The background is sampled at level 0 only (prep::Environment).
            if (!source.background.levels.empty())
            {
                env.background = upload_image(source.background, TextureKind::Flat, 1, "environment background");
                m_device->set_texture_slot(background_slot(index), env.background, View::Default);
            }
            m_environments.push_back(env);
        }
    }

    const UploadedEnvironment &Environments::at(uint32_t index) const
    {
        return index < m_environments.size() ? m_environments[index] : m_none;
    }
} // namespace render::gpu

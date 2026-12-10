#include "src/render/gpu/scene_materials.h"

#include "src/math/linalg.h"
#include "src/platform/progress.h"
#include "src/prep/material.h"
#include "src/prep/prepared_scene.h"
#include "src/prep/texture_mips.h"
#include "src/render/gpu/environments.h"
#include "src/render/gpu/layer.h"

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <numeric>
#include <span>
#include <stdexcept>
#include <string>
#include <tuple>
#include <vector>

namespace render::gpu
{
    namespace
    {
        constexpr uint64_t MEBIBYTE = uint64_t{ 1 } << 20U;
        constexpr uint32_t NONE = 0xFFFFFFFFU;
        constexpr float HALF_MAX = 65504.0f;
        static_assert(sizeof(MaterialSlot) == 48);
        static_assert(sizeof(MaterialRecord) == 240);

        // RGBA8 keeps its bytes; every other format becomes RGBA16Unorm or RGBA16F (PLAN 5.11.2).
        uint64_t device_texel_bytes(prep::TexelFormat format)
        {
            return format == prep::TexelFormat::RGBA8 ? 4 : 8;
        }

        uint64_t image_bytes(const prep::PreparedImage &image)
        {
            const uint64_t texel = device_texel_bytes(image.format) * image.layers;
            return std::accumulate(
                image.levels.begin(), image.levels.end(), uint64_t{ 0 },
                [texel](uint64_t sum, const prep::MipLevel &level)
                { return sum + (uint64_t{ level.width } * level.height * texel); }
            );
        }

        uint64_t all_image_bytes(const prep::PreparedScene &scene)
        {
            return std::accumulate(
                scene.images.begin(), scene.images.end(), uint64_t{ 0 },
                [](uint64_t sum, const prep::PreparedImage &image) { return sum + image_bytes(image); }
            );
        }

        uint32_t views_of(const prep::PreparedImage &image)
        {
            return image.format == prep::TexelFormat::RGBA8 && image.srgb && image.linear ? 2 : 1;
        }

        // The texels of one level as `format`, texture_format's choice, stores them.
        std::span<const std::byte> device_texels(
            const prep::PreparedImage &image, const prep::MipLevel &level, Format format, std::vector<uint16_t> &scratch
        )
        {
            const size_t count = size_t{ level.width } * level.height * 4;
            const uint8_t *source = image.texels.data() + level.offset;
            switch (image.format)
            {
            case prep::TexelFormat::RGBA8:
                return std::as_bytes(std::span(source, count));
            case prep::TexelFormat::RGBA16F:
                return std::as_bytes(std::span(source, count * 2));
            case prep::TexelFormat::RGBA16:
                // Prep stores host byte order and Vulkan reads UNORM16 little-endian, which every
                // target this builds for is.
                if (format == Format::RGBA16Unorm)
                {
                    return std::as_bytes(std::span(source, count * 2));
                }
                scratch.resize(count);
                for (size_t i = 0; i < count; ++i)
                {
                    uint16_t value = 0;
                    std::memcpy(&value, source + (i * 2), 2);
                    scratch[i] = prep::float_to_half(static_cast<float>(value) / 65535.0f);
                }
                return std::as_bytes(std::span(scratch));
            case prep::TexelFormat::RGBA32F:
                scratch.resize(count);
                for (size_t i = 0; i < count; ++i)
                {
                    float value = 0.0f;
                    std::memcpy(&value, source + (i * 4), 4);
                    scratch[i] = prep::float_to_half(std::clamp(value, -HALF_MAX, HALF_MAX));
                }
                return std::as_bytes(std::span(scratch));
            }
            throw std::invalid_argument("unknown texel format");
        }

        Filter filter_of(prep::Filter f)
        {
            return f == prep::Filter::Nearest ? Filter::Nearest : Filter::Linear;
        }

        Wrap wrap_of(prep::Wrap w)
        {
            switch (w)
            {
            case prep::Wrap::Repeat:
                return Wrap::Repeat;
            case prep::Wrap::MirroredRepeat:
                return Wrap::MirroredRepeat;
            case prep::Wrap::ClampToEdge:
                return Wrap::ClampToEdge;
            }
            return Wrap::Repeat;
        }

        std::array<float, 4> padded(const vec3 &v, float w)
        {
            return { v.x, v.y, v.z, w };
        }
    } // namespace

    Format texture_format(const prep::PreparedImage &image, const DeviceInfo &info)
    {
        switch (image.format)
        {
        case prep::TexelFormat::RGBA8:
            return image.srgb && !image.linear ? Format::RGBA8Srgb : Format::RGBA8Unorm;
        case prep::TexelFormat::RGBA16:
            return info.filters_rgba16_unorm ? Format::RGBA16Unorm : Format::RGBA16Float;
        case prep::TexelFormat::RGBA16F:
        case prep::TexelFormat::RGBA32F:
            break;
        }
        return Format::RGBA16Float;
    }

    SceneMaterials::~SceneMaterials()
    {
        release();
    }

    void SceneMaterials::release()
    {
        for (const TextureHandle texture : m_textures)
        {
            m_device->destroy(texture);
        }
        m_device->destroy(m_records);
        m_textures.clear();
        m_image_slots.clear();
        m_records = {};
        m_count = 0;
        m_bytes = 0;
    }

    uint64_t SceneMaterials::progress_units(const prep::PreparedScene &scene)
    {
        return (all_image_bytes(scene) + MEBIBYTE - 1) / MEBIBYTE;
    }

    uint64_t SceneMaterials::bytes_needed(const prep::PreparedScene &scene)
    {
        return (scene.materials.size() * sizeof(MaterialRecord)) + all_image_bytes(scene);
    }

    SamplerHandle SceneMaterials::sampler_for(const prep::Sampler &sampler)
    {
        const SamplerDesc desc{ .mag = filter_of(sampler.mag),
                                .min = filter_of(sampler.min),
                                .mip = filter_of(sampler.mip),
                                .wrap_u = wrap_of(sampler.wrap_u),
                                .wrap_v = wrap_of(sampler.wrap_v),
                                .anisotropy = sampler.anisotropy };
        const auto key = std::make_tuple(desc.mag, desc.min, desc.mip, desc.wrap_u, desc.wrap_v, desc.anisotropy);
        const auto found = m_samplers.find(key);
        if (found != m_samplers.end())
        {
            return found->second;
        }
        const SamplerHandle made = m_device->create_sampler(desc);
        m_samplers.emplace(key, made);
        return made;
    }

    MaterialSlot
    SceneMaterials::slot_of(const prep::PreparedScene &scene, const prep::TextureSlot &slot, bool srgb) const
    {
        MaterialSlot out;
        if (!slot.present())
        {
            return out;
        }
        if (slot.texture >= scene.textures.size())
        {
            throw std::invalid_argument("a material names a texture the scene does not have");
        }
        const prep::Texture &texture = scene.textures[slot.texture];
        if (texture.image >= scene.images.size() || texture.sampler >= scene.samplers.size())
        {
            throw std::invalid_argument("a texture names an image or sampler the scene does not have");
        }
        const ImageSlots &views = m_image_slots[texture.image];
        out.image = srgb ? views.srgb : views.linear;
        if (out.image == NONE)
        {
            throw std::invalid_argument(
                "a material reads image " + std::to_string(texture.image) + (srgb ? " as sRGB" : " as linear") +
                ", which preparation did not prepare for"
            );
        }
        out.sampler = FIRST_SCENE_SAMPLER + texture.sampler;
        out.uv_set = slot.uv_set;
        out.channel = slot.channel;
        const std::array<float, 6> &t = slot.transform;
        out.u_row = { t[0], t[1], t[2], 0.0f };
        out.v_row = { t[3], t[4], t[5], 0.0f };
        return out;
    }

    void SceneMaterials::upload(const prep::PreparedScene &scene, uint32_t first_slot, platform::Progress &progress)
    {
        release();
        const DeviceInfo &info = m_device->info();
        const uint64_t views = std::accumulate(
            scene.images.begin(), scene.images.end(), uint64_t{ 0 },
            [](uint64_t sum, const prep::PreparedImage &image) { return sum + views_of(image); }
        );
        if (first_slot + views > info.texture_slots)
        {
            throw std::runtime_error(
                "the scene needs " + std::to_string(first_slot + views) + " texture slots and the GPU has " +
                std::to_string(info.texture_slots)
            );
        }
        if (FIRST_SCENE_SAMPLER + scene.samplers.size() > info.sampler_slots)
        {
            throw std::runtime_error(
                "the scene needs " + std::to_string(FIRST_SCENE_SAMPLER + scene.samplers.size()) +
                " sampler slots and the GPU has " + std::to_string(info.sampler_slots)
            );
        }

        uint64_t written = 0;
        uint64_t reported = 0;
        std::vector<uint16_t> scratch;
        uint32_t next_slot = first_slot;
        for (const prep::PreparedImage &image : scene.images)
        {
            if (image.levels.empty() || image.layers != 1)
            {
                throw std::invalid_argument("a material image needs one layer and at least one level");
            }
            const prep::MipLevel &top = image.levels[0];
            // TODO(7.1): drop top mips until the texture fits instead of failing (PLAN 5.11.1).
            if (top.width > info.max_texture_size || top.height > info.max_texture_size)
            {
                throw std::runtime_error(
                    "a " + std::to_string(top.width) + " by " + std::to_string(top.height) +
                    " texture is larger than the GPU's limit of " + std::to_string(info.max_texture_size)
                );
            }
            const bool rgba8 = image.format == prep::TexelFormat::RGBA8;
            const bool both = rgba8 && image.srgb && image.linear;
            const Format format = texture_format(image, info);
            const TextureHandle texture =
                m_device->create_texture({ .format = format,
                                           .width = top.width,
                                           .height = top.height,
                                           .levels = static_cast<uint32_t>(image.levels.size()),
                                           .usage = { .sampled = true },
                                           .both_views = both,
                                           .name = "material texture" });
            m_textures.push_back(texture);
            for (uint32_t l = 0; l < image.levels.size(); ++l)
            {
                const std::span<const std::byte> texels = device_texels(image, image.levels[l], format, scratch);
                m_device->write_texture(texture, l, 0, texels);
                written += texels.size();
                progress.advance((written / MEBIBYTE) - reported);
                reported = written / MEBIBYTE;
            }
            m_bytes += image_bytes(image);

            // Only RGBA8 has an sRGB format; preparation decoded every other image that is read as
            // sRGB, so its one view serves both kinds of slot.
            ImageSlots slots;
            if (both)
            {
                slots.srgb = next_slot++;
                slots.linear = next_slot++;
                m_device->set_texture_slot(slots.srgb, texture, View::Srgb);
                m_device->set_texture_slot(slots.linear, texture, View::Linear);
            }
            else
            {
                const uint32_t slot = next_slot++;
                m_device->set_texture_slot(slot, texture, View::Default);
                slots.srgb = !rgba8 || image.srgb ? slot : NONE;
                slots.linear = !rgba8 || image.linear ? slot : NONE;
            }
            m_image_slots.push_back(slots);
        }
        progress.advance(progress_units(scene) - reported);

        for (size_t i = 0; i < scene.samplers.size(); ++i)
        {
            m_device->set_sampler_slot(FIRST_SCENE_SAMPLER + static_cast<uint32_t>(i), sampler_for(scene.samplers[i]));
        }

        std::vector<MaterialRecord> packed(scene.materials.size());
        // TODO(4.2a): unlit, specular-glossiness, normal and occlusion maps; until then every
        // material shades as metallic-roughness from its factors and base color.
        std::ranges::transform(
            scene.materials, packed.begin(),
            [&](const prep::Material &m)
            {
                return MaterialRecord{ .base_color = { m.base_color.x, m.base_color.y, m.base_color.z, m.base_color.w },
                                       .emissive_ior = padded(m.emissive, m.ior),
                                       .metallic_roughness = { m.metallic, m.roughness, 0.0f, 0.0f },
                                       .base_color_texture = slot_of(scene, m.base_color_texture, true),
                                       .metallic_texture = slot_of(scene, m.metallic_texture, false),
                                       .roughness_texture = slot_of(scene, m.roughness_texture, false),
                                       .emissive_texture = slot_of(scene, m.emissive_texture, true) };
            }
        );
        m_count = static_cast<uint32_t>(packed.size());
        m_records = m_device->create_buffer(
            { .size = packed.size() * sizeof(MaterialRecord), .usage = { .storage = true }, .name = "materials" }
        );
        m_device->write_buffer(m_records, 0, std::as_bytes(std::span(packed)));
        m_bytes += packed.size() * sizeof(MaterialRecord);
    }
} // namespace render::gpu

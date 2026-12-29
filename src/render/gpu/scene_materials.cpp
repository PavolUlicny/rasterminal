#include "src/render/gpu/scene_materials.h"

#include "src/frame/frame_desc.h"
#include "src/math/linalg.h"
#include "src/platform/progress.h"
#include "src/prep/material.h"
#include "src/prep/prepared_scene.h"
#include "src/prep/texture_mips.h"
#include "src/render/backend.h"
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
        static_assert(sizeof(MaterialRecord) == 528);
        static_assert(sizeof(TextureRecord) == 16);
        // shade.slang reads a layer block's prep::TextureSlot as these words.
        static_assert(sizeof(prep::TextureSlot) == 40 && offsetof(prep::TextureSlot, uv_set) == 4);
        static_assert(offsetof(prep::TextureSlot, transform) == 8 && offsetof(prep::TextureSlot, channel) == 32);
        // LAYER_WORDS in src/render/shaders/layers/layers.slang, and the hooks it calls, in
        // prep::Layer order.
        constexpr std::array<uint32_t, 11> SHADER_LAYER_WORDS = { 24, 24, 15, 11, 11, 15, 1, 24, 24, 36, 10 };
        constexpr std::array<prep::Hooks, 11> SHADER_LAYER_HOOKS = {
            prep::Hooks{ .surface = true },
            prep::Hooks{ .surface = true },
            prep::Hooks{ .surface = true },
            prep::Hooks{ .surface = true },
            prep::Hooks{ .surface = true, .lobe = true },
            prep::Hooks{ .surface = true },
            prep::Hooks{ .surface = true },
            prep::Hooks{ .surface = true, .lobe = true, .result = true },
            prep::Hooks{ .surface = true, .lobe = true, .result = true },
            prep::Hooks{ .surface = true, .lobe = true, .image = true, .result = true },
            prep::Hooks{ .result = true },
        };

        constexpr bool shader_layers_match()
        {
            if (SHADER_LAYER_WORDS.size() != prep::LAYERS.size())
            {
                return false;
            }
            for (size_t i = 0; i < SHADER_LAYER_WORDS.size(); ++i)
            {
                if (SHADER_LAYER_WORDS.at(i) != prep::LAYERS.at(i).words ||
                    SHADER_LAYER_HOOKS.at(i) != prep::LAYERS.at(i).hooks)
                {
                    return false;
                }
            }
            return true;
        }
        static_assert(shader_layers_match(), "layers.slang's block sizes or hook kinds differ from prep::LAYERS");

        // RGBA8 keeps its bytes; every other format becomes RGBA16Unorm or RGBA16F.
        uint64_t device_texel_bytes(prep::TexelFormat format)
        {
            return format == prep::TexelFormat::RGBA8 ? 4 : 8;
        }

        // Device bytes of the image's levels from `first` on.
        uint64_t image_bytes(const prep::PreparedImage &image, uint32_t first)
        {
            const uint64_t texel = device_texel_bytes(image.format) * image.layers;
            const std::span<const prep::MipLevel> levels = std::span(image.levels).subspan(first);
            return std::accumulate(
                levels.begin(), levels.end(), uint64_t{ 0 }, [texel](uint64_t sum, const prep::MipLevel &level)
                { return sum + (uint64_t{ level.width } * level.height * texel); }
            );
        }

        // The first level whose sides are at most `max_texture_size`.
        uint32_t first_fitting(const prep::PreparedImage &image, uint32_t max_texture_size)
        {
            for (uint32_t l = 0; l < image.levels.size(); ++l)
            {
                if (image.levels[l].width <= max_texture_size && image.levels[l].height <= max_texture_size)
                {
                    return l;
                }
            }
            if (image.levels.empty())
            {
                return 0;
            }
            const prep::MipLevel &top = image.levels[0];
            throw std::runtime_error(
                "a " + std::to_string(top.width) + " by " + std::to_string(top.height) +
                " texture has no level within the GPU's limit of " + std::to_string(max_texture_size)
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

        // The material records count twice: with textures and without.
        uint64_t table_bytes(const prep::PreparedScene &scene)
        {
            return (scene.materials.size() * sizeof(MaterialRecord) * 2) +
                   (scene.textures.size() * sizeof(TextureRecord)) + (scene.layer_table.size() * sizeof(uint32_t));
        }

        // Whether one sample of the specular texture serves the glossiness too: both slots read
        // the same image through the same sampler at the same coordinates, and the glossiness is
        // its alpha, which the sRGB view the specular slot uses leaves linear. Called once slot_of
        // accepted both slots.
        bool glossiness_in_specular(const prep::Material &m, std::span<const TextureRecord> textures)
        {
            const prep::TextureSlot &specular = m.specular_texture;
            const prep::TextureSlot &glossiness = m.glossiness_texture;
            if (!specular.present() || !glossiness.present() ||
                glossiness.channel != static_cast<uint32_t>(prep::Channel::A) || specular.uv_set != glossiness.uv_set ||
                specular.transform != glossiness.transform)
            {
                return false;
            }
            // No two images share a slot.
            const TextureRecord &a = textures[specular.texture];
            const TextureRecord &b = textures[glossiness.texture];
            return a.srgb == b.srgb && a.linear == b.linear && a.sampler == b.sampler;
        }

        // Every layer block a material names lies inside the table, and its mask names only
        // layers prep::LAYERS lists.
        void check_layers(const prep::Material &m, size_t table_words)
        {
            uint64_t words = 0;
            uint32_t known = 0;
            for (const prep::LayerInfo &info : prep::LAYERS)
            {
                known |= 1U << static_cast<uint32_t>(info.layer);
                words += prep::has_layer(m, info.layer) ? info.words : 0;
            }
            if ((m.layer_mask & ~known) != 0 || (m.layer_mask != 0 && uint64_t{ m.layer_offset } + words > table_words))
            {
                throw std::invalid_argument("a material names a layer block the layer table does not have");
            }
        }

        MaterialSlot slot_of(std::span<const TextureRecord> textures, const prep::TextureSlot &slot, bool srgb)
        {
            MaterialSlot out;
            if (!slot.present())
            {
                return out;
            }
            if (slot.texture >= textures.size())
            {
                throw std::invalid_argument("a material names a texture the scene does not have");
            }
            const TextureRecord &views = textures[slot.texture];
            out.image = srgb ? views.srgb : views.linear;
            // Alpha reads the same through either view, so preparation asks for neither on its
            // behalf (prep::TextureUse) and the slot takes the one the image has.
            if (!srgb && slot.channel == static_cast<uint32_t>(prep::Channel::A) && out.image == NONE)
            {
                out.image = views.srgb;
            }
            if (out.image == NONE)
            {
                throw std::invalid_argument(
                    "a material reads texture " + std::to_string(slot.texture) + (srgb ? " as sRGB" : " as linear") +
                    ", which preparation did not prepare for"
                );
            }
            out.sampler = views.sampler;
            out.uv_set = slot.uv_set;
            out.channel = slot.channel;
            const std::array<float, 6> &t = slot.transform;
            out.u_row = { t[0], t[1], t[2], 0.0f };
            out.v_row = { t[3], t[4], t[5], 0.0f };
            return out;
        }

        // The slot resolved opacity reads, by prep::Material::opacity_source.
        prep::TextureSlot opacity_slot(const prep::Material &m)
        {
            switch (m.opacity_source)
            {
            case prep::OpacitySource::Factor:
                break;
            case prep::OpacitySource::ColorAlpha:
            {
                prep::TextureSlot slot = m.base_color_texture;
                slot.channel = static_cast<uint32_t>(prep::Channel::A);
                return slot;
            }
            case prep::OpacitySource::OpacityTexture:
                return m.opacity_texture;
            }
            return {};
        }

        uint32_t layer_words(const prep::Material &m)
        {
            return std::accumulate(
                prep::LAYERS.begin(), prep::LAYERS.end(), 0U, [&m](uint32_t sum, const prep::LayerInfo &info)
                { return sum + (prep::has_layer(m, info.layer) ? info.words : 0); }
            );
        }

        // Writes to a buffer, neighboring places in one go: a scene may animate thousands of materials.
        class RunWriter
        {
          public:
            RunWriter(Device &device, BufferHandle buffer, std::vector<std::byte> &run)
                : m_device(&device), m_buffer(buffer), m_run(&run)
            {
                m_run->clear();
            }

            // `bytes` at `offset`, then zeros up to `size` in all.
            void add(uint64_t offset, std::span<const std::byte> bytes, size_t size)
            {
                if (offset != m_first + m_run->size())
                {
                    flush();
                    m_first = offset;
                }
                m_run->insert(m_run->end(), bytes.begin(), bytes.end());
                m_run->resize(m_run->size() + (size - bytes.size()));
            }

            void flush()
            {
                if (!m_run->empty())
                {
                    m_device->write_buffer(m_buffer, m_first, *m_run);
                    m_run->clear();
                }
            }

          private:
            Device *m_device;
            BufferHandle m_buffer;
            std::vector<std::byte> *m_run;
            uint64_t m_first = 0;
        };
    } // namespace

    MaterialRecord material_record(
        const prep::Material &m, std::span<const uint32_t> layer_table, std::span<const TextureRecord> textures
    )
    {
        check_layers(m, layer_table.size());
        const auto slot = [&](const prep::TextureSlot &texture, bool srgb) { return slot_of(textures, texture, srgb); };
        MaterialRecord record{ .base_color = { m.base_color.x, m.base_color.y, m.base_color.z, m.base_color.w },
                               .emissive_ior = padded(m.emissive, m.ior),
                               .metallic_roughness = { m.metallic, m.roughness, m.normal_texture.scale,
                                                       m.occlusion_texture.scale },
                               .specular = padded(m.specular, 0.0f),
                               .flags = { m.unlit ? MATERIAL_UNLIT : 0U, m.layer_mask, m.layer_offset,
                                          static_cast<uint32_t>(m.blend_mode) },
                               .opacity = { m.base_color.w, m.alpha_cutoff, 0.0f, 0.0f },
                               .base_color_texture = slot(m.base_color_texture, true),
                               .metallic_texture = slot(m.metallic_texture, false),
                               .roughness_texture = slot(m.roughness_texture, false),
                               .emissive_texture = slot(m.emissive_texture, true),
                               .normal_texture = slot(m.normal_texture, false),
                               .occlusion_texture = slot(m.occlusion_texture, false),
                               .specular_texture = slot(m.specular_texture, true),
                               .glossiness_texture = slot(m.glossiness_texture, false),
                               .opacity_texture = slot(opacity_slot(m), false) };
        if (m.blend_mode == prep::BlendMode::Transmission)
        {
            record.flags[0] |= m.coverage == prep::AlphaClass::Mask    ? MATERIAL_COVERAGE_MASK
                               : m.coverage == prep::AlphaClass::Blend ? MATERIAL_COVERAGE_BLEND
                                                                       : 0U;
        }
        const auto coat = prep::layer_params<prep::ClearcoatParams>(m, layer_table, prep::Layer::Clearcoat);
        const bool tangents =
            m.normal_texture.present() || coat.normal_texture.present() || prep::has_layer(m, prep::Layer::Anisotropy);
        record.flags[0] |= tangents ? MATERIAL_TANGENTS : 0U;
        if (m.specular_glossiness)
        {
            record.flags[0] |= MATERIAL_SPECULAR_GLOSSINESS;
            record.flags[0] |= glossiness_in_specular(m, textures) ? MATERIAL_GLOSSINESS_IN_SPECULAR : 0U;
        }
        return record;
    }

    std::vector<TextureRecord> texture_records(const prep::PreparedScene &scene, std::span<const ImageSlots> images)
    {
        if (images.size() != scene.images.size())
        {
            throw std::invalid_argument("image slots for a different number of images");
        }
        std::vector<TextureRecord> records(scene.textures.size());
        std::ranges::transform(
            scene.textures, records.begin(),
            [&](const prep::Texture &texture)
            {
                if (texture.image >= scene.images.size() || texture.sampler >= scene.samplers.size())
                {
                    throw std::invalid_argument("a texture names an image or sampler the scene does not have");
                }
                const ImageSlots &image = images[texture.image];
                return TextureRecord{ .srgb = image.srgb,
                                      .linear = image.linear,
                                      .sampler = FIRST_SCENE_SAMPLER + texture.sampler };
            }
        );
        return records;
    }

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

    ShadeFeatures shade_features(std::span<const MaterialRecord> records)
    {
        constexpr uint32_t none = 0xFFFFFFFFU;
        ShadeFeatures out;
        for (const MaterialRecord &r : records)
        {
            out.unlit = out.unlit || (r.flags[0] & MATERIAL_UNLIT) != 0;
            out.specular_glossiness = out.specular_glossiness || (r.flags[0] & MATERIAL_SPECULAR_GLOSSINESS) != 0;
            out.tangents = out.tangents || (r.flags[0] & MATERIAL_TANGENTS) != 0;
            out.occlusion = out.occlusion || r.occlusion_texture.image != none;
            out.layers |= r.flags[1];
        }
        return out;
    }

    uint32_t opaque_layers(std::span<const prep::Material> materials)
    {
        constexpr uint32_t transmission = (1U << static_cast<uint32_t>(prep::Layer::Transmission)) |
                                          (1U << static_cast<uint32_t>(prep::Layer::Dispersion));
        constexpr uint32_t volume = 1U << static_cast<uint32_t>(prep::Layer::Volume);
        uint32_t layers = 0;
        for (const prep::Material &m : materials)
        {
            const bool keeps_volume = prep::has_layer(m, prep::Layer::DiffuseTransmission);
            layers |= m.layer_mask & ~(keeps_volume ? transmission : transmission | volume);
        }
        return layers;
    }

    MaterialRecord untextured(const MaterialRecord &record)
    {
        MaterialRecord out = record;
        for (MaterialSlot *slot : { &out.base_color_texture, &out.metallic_texture, &out.roughness_texture,
                                    &out.emissive_texture, &out.normal_texture, &out.occlusion_texture,
                                    &out.specular_texture, &out.glossiness_texture, &out.opacity_texture })
        {
            *slot = MaterialSlot{};
        }
        const bool stretched = (record.flags[1] & (1U << static_cast<uint32_t>(prep::Layer::Anisotropy))) != 0;
        out.flags[0] &= ~(MATERIAL_GLOSSINESS_IN_SPECULAR | (stretched ? 0U : MATERIAL_TANGENTS));
        return out;
    }

    void SceneMaterials::release()
    {
        for (const TextureHandle texture : m_textures)
        {
            m_device->destroy(texture);
        }
        m_device->destroy(m_records);
        m_device->destroy(m_untextured);
        m_device->destroy(m_texture_table);
        m_device->destroy(m_layer_table);
        m_textures.clear();
        m_animated.clear();
        m_table_records.clear();
        m_records = {};
        m_untextured = {};
        m_texture_table = {};
        m_layer_table = {};
        m_count = 0;
        m_texture_count = 0;
        m_bytes = 0;
    }

    uint64_t SceneMaterials::progress_units(const TexturePlan &plan)
    {
        return (plan.texel_bytes + MEBIBYTE - 1) / MEBIBYTE;
    }

    TexturePlan SceneMaterials::plan(const prep::PreparedScene &scene, uint32_t max_texture_size, uint64_t available)
    {
        TexturePlan out;
        out.table_bytes = table_bytes(scene);
        std::vector<uint32_t> fitting(scene.images.size());
        size_t most_levels = 0;
        for (size_t i = 0; i < scene.images.size(); ++i)
        {
            fitting[i] = first_fitting(scene.images[i], max_texture_size);
            out.oversized += fitting[i] > 0 ? 1U : 0U;
            most_levels = std::max(most_levels, scene.images[i].levels.size());
        }
        out.first_levels.resize(scene.images.size());
        for (uint32_t dropped = 0;; ++dropped)
        {
            out.dropped = dropped;
            out.texel_bytes = 0;
            for (size_t i = 0; i < scene.images.size(); ++i)
            {
                const prep::PreparedImage &image = scene.images[i];
                const auto last = static_cast<uint32_t>(std::max<size_t>(image.levels.size(), 1) - 1);
                out.first_levels[i] = std::min(std::max(fitting[i], dropped), last);
                out.texel_bytes += image_bytes(image, out.first_levels[i]);
            }
            if (out.texel_bytes + out.table_bytes <= available || size_t{ dropped } + 1 >= most_levels)
            {
                return out;
            }
        }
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

    BufferHandle SceneMaterials::table(std::span<const std::byte> bytes, const char *name)
    {
        const uint64_t limit = m_device->info().max_buffer_bytes;
        if (bytes.size() > limit)
        {
            throw std::runtime_error(
                std::string("the scene's ") + name + " needs more than the GPU binds in one buffer (" +
                std::to_string(limit / MEBIBYTE) + " MiB)"
            );
        }
        const BufferHandle buffer =
            m_device->create_buffer({ .size = bytes.size(), .usage = { .storage = true }, .name = name });
        m_device->write_buffer(buffer, 0, bytes);
        return buffer;
    }

    void SceneMaterials::upload(
        const prep::PreparedScene &scene, const TexturePlan &plan, uint32_t first_slot, platform::Progress &progress
    )
    {
        if (plan.first_levels.size() != scene.images.size())
        {
            throw std::invalid_argument("a texture plan for a different number of images");
        }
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

        std::vector<ImageSlots> image_slots;
        image_slots.reserve(scene.images.size());
        uint64_t written = 0;
        uint64_t reported = 0;
        std::vector<uint16_t> scratch;
        uint32_t next_slot = first_slot;
        for (size_t i = 0; i < scene.images.size(); ++i)
        {
            const prep::PreparedImage &image = scene.images[i];
            const uint32_t first = plan.first_levels[i];
            if (image.levels.empty() || image.layers != 1 || first >= image.levels.size())
            {
                throw std::invalid_argument("a material image needs one layer and at least one level");
            }
            const prep::MipLevel &top = image.levels[first];
            const bool rgba8 = image.format == prep::TexelFormat::RGBA8;
            const bool both = rgba8 && image.srgb && image.linear;
            const Format format = texture_format(image, info);
            const TextureHandle texture =
                m_device->create_texture({ .format = format,
                                           .width = top.width,
                                           .height = top.height,
                                           .levels = static_cast<uint32_t>(image.levels.size()) - first,
                                           .usage = { .sampled = true },
                                           .both_views = both,
                                           .name = "material texture" });
            m_textures.push_back(texture);
            for (uint32_t l = first; l < image.levels.size(); ++l)
            {
                const std::span<const std::byte> texels = device_texels(image, image.levels[l], format, scratch);
                m_device->write_texture(texture, l - first, 0, texels);
                written += texels.size();
                progress.advance((written / MEBIBYTE) - reported);
                reported = written / MEBIBYTE;
            }
            m_bytes += image_bytes(image, first);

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
            image_slots.push_back(slots);
        }
        progress.advance(progress_units(plan) - reported);

        for (size_t i = 0; i < scene.samplers.size(); ++i)
        {
            m_device->set_sampler_slot(FIRST_SCENE_SAMPLER + static_cast<uint32_t>(i), sampler_for(scene.samplers[i]));
        }

        const std::vector<TextureRecord> textures = texture_records(scene, image_slots);
        std::vector<MaterialRecord> packed(scene.materials.size());
        std::ranges::transform(
            scene.materials, packed.begin(),
            [&](const prep::Material &m) { return material_record(m, scene.layer_table, textures); }
        );
        m_count = static_cast<uint32_t>(packed.size());
        // Points and lines draw in the opaque pass whatever their material, so it shades every material.
        const auto by_class = [&](std::span<const MaterialRecord> records, size_t first)
        {
            std::vector<MaterialRecord> blend;
            for (size_t i = 0; i < records.size(); ++i)
            {
                if (scene.materials[i].alpha_class == prep::AlphaClass::Blend)
                {
                    blend.push_back(records[i]);
                }
            }
            m_features.at(first) = shade_features(records);
            m_features.at(first).layers = opaque_layers(scene.materials);
            m_features.at(first + 1) = shade_features(blend);
        };
        by_class(packed, 0);
        m_texture_count = static_cast<uint32_t>(textures.size());
        m_records = table(std::as_bytes(std::span(packed)), "materials");
        std::ranges::transform(packed, packed.begin(), untextured);
        by_class(packed, 2);
        m_untextured = table(std::as_bytes(std::span(packed)), "untextured materials");
        m_texture_table = table(std::as_bytes(std::span(textures)), "texture table");
        m_layer_table = table(std::as_bytes(std::span(scene.layer_table)), "layer table");
        m_bytes += table_bytes(scene);

        for (const prep::AnimatedMaterial &animated : scene.animated_materials)
        {
            if (animated.material >= scene.materials.size() ||
                (!m_animated.empty() && animated.material <= m_animated.back().material))
            {
                throw std::invalid_argument("the animated materials are not materials of the scene in ascending order");
            }
            const prep::Material &m = scene.materials[animated.material];
            m_animated.push_back(
                { .material = animated.material, .layer_offset = m.layer_offset, .layer_words = layer_words(m) }
            );
        }
        if (!m_animated.empty())
        {
            m_table_records = textures;
            // The first frame writes the animated materials' places again, and writes between two executes must
            // not overlap.
            if (!m_device->execute({}))
            {
                throw DeviceLost("the GPU device was lost during an upload");
            }
        }
    }

    void SceneMaterials::mark(std::span<const frame::MaterialValues> materials)
    {
        if (!std::ranges::equal(materials, m_animated, {}, &frame::MaterialValues::material, &Animated::material))
        {
            throw std::invalid_argument("a frame has values for other materials than the uploaded scene animates");
        }
        for (size_t i = 0; i < materials.size(); ++i)
        {
            m_animated[i].marked = m_animated[i].marked || materials[i].changed;
        }
    }

    void SceneMaterials::write_marked(std::span<const frame::MaterialValues> materials)
    {
        const auto record_of = [&](size_t i)
        {
            const prep::Material &values = materials[i].values;
            if (layer_words(values) > m_animated[i].layer_words)
            {
                throw std::invalid_argument("a frame's material has more layer blocks than the uploaded scene's");
            }
            MaterialRecord record = material_record(values, materials[i].layers, m_table_records);
            record.flags[2] = m_animated[i].layer_offset;
            return record;
        };
        for (const bool textures : { true, false })
        {
            RunWriter writer(*m_device, records(textures), m_run);
            for (size_t i = 0; i < m_animated.size(); ++i)
            {
                if (m_animated[i].marked)
                {
                    const MaterialRecord record = textures ? record_of(i) : untextured(record_of(i));
                    const uint64_t offset = uint64_t{ m_animated[i].material } * sizeof(MaterialRecord);
                    writer.add(offset, std::as_bytes(std::span(&record, 1)), sizeof(MaterialRecord));
                }
            }
            writer.flush();
        }
        RunWriter writer(*m_device, m_layer_table, m_run);
        for (size_t i = 0; i < m_animated.size(); ++i)
        {
            Animated &animated = m_animated[i];
            if (animated.marked)
            {
                const prep::Material &values = materials[i].values;
                const std::span<const uint32_t> blocks =
                    std::span(materials[i].layers).subspan(values.layer_offset, layer_words(values));
                writer.add(
                    uint64_t{ animated.layer_offset } * sizeof(uint32_t), std::as_bytes(blocks),
                    animated.layer_words * sizeof(uint32_t)
                );
                animated.marked = false;
            }
        }
        writer.flush();
    }
} // namespace render::gpu

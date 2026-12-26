#include "src/prep/materials.h"

#include "src/math/linalg.h"
#include "src/platform/thread_pool.h"
#include "src/prep/material.h"
#include "src/scene/image.h"
#include "src/scene/material.h"
#include "src/scene/scene.h"
#include "src/scene/types.h"

#include <algorithm>
#include <array>
#include <atomic>
#include <bit>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <map>
#include <numeric>
#include <optional>
#include <span>
#include <string>
#include <tuple>
#include <utility>
#include <vector>

namespace prep
{
    namespace
    {
        // The reflectance at normal incidence is 1 to the last bit from here on. GPUs flush the reciprocal of a
        // much larger index to 0.
        constexpr float MAX_IOR = 1e8f;

        // The reflectance at normal incidence of a dielectric of index `ior`.
        float f0_of(float ior)
        {
            const float r = (ior - 1.0f) / (ior + 1.0f);
            return r * r;
        }

        float srgb_to_linear(float c)
        {
            return c <= 0.04045f ? c / 12.92f : std::pow((c + 0.055f) / 1.055f, 2.4f);
        }

        Channel resolve_channel(scene::Channel channel, Channel slot_default)
        {
            switch (channel)
            {
            case scene::Channel::Default:
                return slot_default;
            case scene::Channel::R:
                return Channel::R;
            case scene::Channel::G:
                return Channel::G;
            case scene::Channel::B:
                return Channel::B;
            case scene::Channel::A:
                return Channel::A;
            case scene::Channel::Luminance:
                return Channel::Luminance;
            }
            return slot_default;
        }

        // scene::UvTransform maps top-left coordinates (u, w) with w = 1 - v. Substituting
        // w = 1 - v on both sides gives the affine map on v-up coordinates.
        std::array<float, 6> uv_matrix(const std::optional<scene::UvTransform> &transform)
        {
            if (!transform)
            {
                return { 1.0f, 0.0f, 0.0f, 0.0f, 1.0f, 0.0f };
            }
            const float c = std::cos(transform->rotation);
            const float s = std::sin(transform->rotation);
            const float sx = transform->scale.x;
            const float sy = transform->scale.y;
            const vec2 offset = transform->offset;
            return { sx * c, -sy * s, offset.x + (sy * s), sx * s, sy * c, 1.0f - offset.y - (sy * c) };
        }

        // How the values a slot reads cover the surface: all full, only empty or full, or
        // anything else. Ordered so the combination of two parts is their maximum.
        enum class Coverage : uint8_t
        {
            Opaque,
            Binary,
            Partial,
        };

        // Component states: 0 empty, 1 in between, 2 full.
        uint8_t component_state(const uint8_t *texel, size_t component, scene::PixelFormat format)
        {
            switch (format)
            {
            case scene::PixelFormat::RGBA8:
            {
                const uint8_t value = texel[component];
                return value == 0 ? 0 : (value == UINT8_MAX ? 2 : 1);
            }
            case scene::PixelFormat::RGBA16:
            {
                uint16_t value = 0;
                std::memcpy(&value, texel + (component * sizeof(value)), sizeof(value));
                return value == 0 ? 0 : (value == UINT16_MAX ? 2 : 1);
            }
            case scene::PixelFormat::RGBA32F:
            {
                float value = 0.0f;
                std::memcpy(&value, texel + (component * sizeof(value)), sizeof(value));
                if (!std::isfinite(value))
                {
                    return 1;
                }
                return value <= 0.0f ? 0 : (value >= 1.0f ? 2 : 1);
            }
            }
            return 1;
        }

        size_t texel_bytes(scene::PixelFormat format)
        {
            switch (format)
            {
            case scene::PixelFormat::RGBA8:
                return 4;
            case scene::PixelFormat::RGBA16:
                return 8;
            case scene::PixelFormat::RGBA32F:
                return 16;
            }
            return 4;
        }

        Coverage scan_rows(const scene::Image &image, Channel channel, size_t first, size_t last)
        {
            const scene::ImageLevel &level = image.levels.front();
            const size_t stride = texel_bytes(image.format);
            const size_t row_bytes = static_cast<size_t>(level.width) * stride;
            bool any_empty = false;
            for (size_t y = first; y < last; ++y)
            {
                const uint8_t *row = level.pixels.data() + (y * row_bytes);
                for (size_t x = 0; x < level.width; ++x)
                {
                    const uint8_t *texel = row + (x * stride);
                    uint8_t state = 0;
                    if (channel == Channel::Luminance)
                    {
                        // Luminance weights are positive and sum to 1, so it is empty or full
                        // exactly when R, G and B all are.
                        const uint8_t r = component_state(texel, 0, image.format);
                        const uint8_t g = component_state(texel, 1, image.format);
                        const uint8_t b = component_state(texel, 2, image.format);
                        state = (r == g && g == b) ? r : 1;
                    }
                    else
                    {
                        state = component_state(texel, static_cast<size_t>(channel), image.format);
                    }
                    if (state == 1)
                    {
                        return Coverage::Partial;
                    }
                    any_empty = any_empty || state == 0;
                }
            }
            return any_empty ? Coverage::Binary : Coverage::Opaque;
        }

        // Texels per range when a scan runs on the pool.
        constexpr size_t SCAN_CHUNK_TEXELS = 65536;

        Coverage scan(const scene::Image &image, Channel channel, platform::ThreadPool *pool)
        {
            if (image.levels.empty())
            {
                return Coverage::Opaque;
            }
            if (channel == Channel::A)
            {
                switch (image.source_channels)
                {
                case scene::SourceChannels::Red:
                case scene::SourceChannels::Gray:
                case scene::SourceChannels::RG:
                case scene::SourceChannels::RGB:
                    return Coverage::Opaque;
                case scene::SourceChannels::Unknown:
                case scene::SourceChannels::Alpha:
                case scene::SourceChannels::GrayAlpha:
                case scene::SourceChannels::RGBA:
                    break;
                }
            }
            const scene::ImageLevel &level = image.levels.front();
            const size_t row_bytes = static_cast<size_t>(level.width) * texel_bytes(image.format);
            if (row_bytes == 0)
            {
                return Coverage::Opaque;
            }
            const size_t rows = std::min<size_t>(level.height, level.pixels.size() / row_bytes);
            const size_t grain = std::max<size_t>(1, SCAN_CHUNK_TEXELS / level.width);
            if (pool == nullptr || rows <= grain)
            {
                return scan_rows(image, channel, 0, rows);
            }
            std::vector<Coverage> parts((rows + grain - 1) / grain, Coverage::Opaque);
            // Partial is the maximum, so once a range finds it the others cannot change the result.
            std::atomic<bool> partial{ false };
            pool->parallel_for(
                rows, grain,
                [&](size_t begin, size_t end, size_t)
                {
                    if (partial.load(std::memory_order_relaxed))
                    {
                        return;
                    }
                    parts[begin / grain] = scan_rows(image, channel, begin, end);
                    if (parts[begin / grain] == Coverage::Partial)
                    {
                        partial.store(true, std::memory_order_relaxed);
                    }
                }
            );
            if (partial.load())
            {
                return Coverage::Partial;
            }
            return *std::ranges::max_element(parts);
        }

        float component_value(const uint8_t *texel, size_t component, scene::PixelFormat format)
        {
            switch (format)
            {
            case scene::PixelFormat::RGBA8:
                return static_cast<float>(texel[component]) / static_cast<float>(UINT8_MAX);
            case scene::PixelFormat::RGBA16:
            {
                uint16_t value = 0;
                std::memcpy(&value, texel + (component * sizeof(value)), sizeof(value));
                return static_cast<float>(value) / static_cast<float>(UINT16_MAX);
            }
            case scene::PixelFormat::RGBA32F:
            {
                float value = 0.0f;
                std::memcpy(&value, texel + (component * sizeof(value)), sizeof(value));
                // std::clamp returns NaN for NaN.
                return std::isfinite(value) ? std::clamp(value, 0.0f, 1.0f) : (value > 0.0f ? 1.0f : 0.0f);
            }
            }
            return 1.0f;
        }

        // The largest value of `channel` over rows [first, last), clamped to [0, 1]. Luminance
        // takes the largest of R, G and B, a bound on it whatever the weights.
        float max_rows(const scene::Image &image, Channel channel, size_t first, size_t last)
        {
            const scene::ImageLevel &level = image.levels.front();
            const size_t stride = texel_bytes(image.format);
            const size_t row_bytes = static_cast<size_t>(level.width) * stride;
            float out = 0.0f;
            for (size_t y = first; y < last && out < 1.0f; ++y)
            {
                const uint8_t *row = level.pixels.data() + (y * row_bytes);
                for (size_t x = 0; x < level.width; ++x)
                {
                    const uint8_t *texel = row + (x * stride);
                    if (channel == Channel::Luminance)
                    {
                        for (size_t c = 0; c < 3; ++c)
                        {
                            out = std::max(out, component_value(texel, c, image.format));
                        }
                    }
                    else
                    {
                        out = std::max(out, component_value(texel, static_cast<size_t>(channel), image.format));
                    }
                }
            }
            return out;
        }

        float max_texel(const scene::Image &image, Channel channel, platform::ThreadPool *pool)
        {
            if (image.levels.empty())
            {
                return 1.0f;
            }
            const scene::ImageLevel &level = image.levels.front();
            const size_t row_bytes = static_cast<size_t>(level.width) * texel_bytes(image.format);
            if (row_bytes == 0)
            {
                return 1.0f;
            }
            const size_t rows = std::min<size_t>(level.height, level.pixels.size() / row_bytes);
            const size_t grain = std::max<size_t>(1, SCAN_CHUNK_TEXELS / level.width);
            if (pool == nullptr || rows <= grain)
            {
                return max_rows(image, channel, 0, rows);
            }
            std::vector<float> parts((rows + grain - 1) / grain, 0.0f);
            pool->parallel_for(
                rows, grain,
                [&](size_t begin, size_t end, size_t) { parts[begin / grain] = max_rows(image, channel, begin, end); }
            );
            return *std::ranges::max_element(parts);
        }

        // What a slot needs from the texture it samples. Alpha reads the same through an sRGB
        // and a linear view, so it asks for neither.
        enum class View : uint8_t
        {
            Srgb,
            Linear,
            Alpha,
        };

        // Load notes, one per kind, listing the materials in order. Kinds keep the order in
        // which a material first raised them.
        class Notes
        {
          public:
            void add(const std::string &kind, uint32_t material)
            {
                auto [it, inserted] = m_index.try_emplace(kind, m_kinds.size());
                if (inserted)
                {
                    m_kinds.push_back({ kind, {} });
                }
                std::vector<uint32_t> &materials = m_kinds[it->second].materials;
                if (materials.empty() || materials.back() != material)
                {
                    materials.push_back(material);
                }
            }

            [[nodiscard]] std::vector<std::string> format(const std::vector<scene::Material> &materials) const
            {
                std::vector<std::string> out;
                out.reserve(m_kinds.size());
                for (const Kind &kind : m_kinds)
                {
                    std::string line = kind.materials.size() == 1 ? "material " : "materials ";
                    for (size_t i = 0; i < kind.materials.size(); ++i)
                    {
                        if (i > 0)
                        {
                            line += ", ";
                        }
                        const std::string &name = materials[kind.materials[i]].name;
                        line += name.empty() ? "#" + std::to_string(kind.materials[i]) : "'" + name + "'";
                    }
                    line += ": ";
                    line += kind.text;
                    out.push_back(std::move(line));
                }
                return out;
            }

          private:
            struct Kind
            {
                std::string text;
                std::vector<uint32_t> materials;
            };
            std::vector<Kind> m_kinds;
            std::map<std::string, size_t> m_index;
        };

        // For each scene material, the first of the materials linked to it, itself included. Two are
        // linked when one primitive can draw with both, directly or through others.
        std::vector<uint32_t> linked_materials(const scene::Scene &scene)
        {
            std::vector<uint32_t> first(scene.materials.size());
            std::iota(first.begin(), first.end(), uint32_t{ 0 });
            const auto root = [&first](uint32_t i)
            {
                while (first[i] != i)
                {
                    first[i] = first[first[i]];
                    i = first[i];
                }
                return i;
            };
            for (const scene::Mesh &mesh : scene.meshes)
            {
                for (const scene::Primitive &primitive : mesh.primitives)
                {
                    if (primitive.variants.empty())
                    {
                        continue;
                    }
                    // The default material, 0, reads no UVs and links nothing.
                    uint32_t joined = 0;
                    for (const uint32_t material : reachable_materials(primitive))
                    {
                        if (material == 0)
                        {
                            continue;
                        }
                        if (joined != 0)
                        {
                            const auto [low, high] = std::minmax({ root(joined - 1), root(material - 1) });
                            first[high] = low;
                        }
                        joined = material;
                    }
                }
            }
            for (uint32_t i = 0; i < first.size(); ++i)
            {
                first[i] = root(i);
            }
            return first;
        }

        // Numbers the UV sets of one material's slots: `linked` holds those of all materials linked to
        // it, so they agree on every number.
        struct UvNumbers
        {
            std::vector<UvSet> *linked = nullptr;
            std::vector<UvRead> reads;
        };

        class Builder
        {
          public:
            Builder(const scene::Scene &scene, platform::ThreadPool *pool)
                : m_scene(&scene), m_pool(pool), m_linked(linked_materials(scene)), m_uv_sets(scene.materials.size())
            {
            }

            MaterialResult run()
            {
                const size_t count = m_scene->materials.size() + 1;
                m_out.materials.reserve(count);
                m_out.uv_reads.reserve(count);
                m_out.normal_uvs.reserve(count);
                m_out.anisotropy_uvs.reserve(count);

                Material fallback;
                const float grey = srgb_to_linear(0.8f);
                fallback.base_color = { grey, grey, grey, 1.0f };
                fallback.roughness = 0.5f;
                fallback.metallic = 0.0f;
                fallback.double_sided = true;
                m_out.materials.push_back(fallback);
                m_out.uv_reads.emplace_back();
                m_out.normal_uvs.emplace_back();
                m_out.anisotropy_uvs.emplace_back();

                for (uint32_t i = 0; i < m_scene->materials.size(); ++i)
                {
                    prepare(m_scene->materials[i], i);
                }

                for (TextureUse &use : m_out.textures)
                {
                    if (!use.srgb && !use.linear)
                    {
                        use.linear = true;
                    }
                    std::ranges::sort(use.coverage_cutoffs);
                    const auto [first, last] = std::ranges::unique(use.coverage_cutoffs);
                    use.coverage_cutoffs.erase(first, last);
                }
                split_blended();
                m_out.notes = m_notes.format(m_scene->materials);
                return std::move(m_out);
            }

          private:
            struct Source
            {
                uint32_t image = scene::NONE;
                uint32_t sampler = scene::NONE;
                uint32_t uv_set = 0; // TextureSlot::uv_set
            };

            // The decoded image a scene texture samples: `image`, else `fallback`, else none.
            [[nodiscard]] std::optional<Source> decoded(const scene::TextureRef &ref) const
            {
                if (!ref.valid() || ref.texture >= m_scene->textures.size())
                {
                    return std::nullopt;
                }
                const scene::Texture &texture = m_scene->textures[ref.texture];
                for (const uint32_t image : { texture.image, texture.fallback })
                {
                    if (image < m_scene->images.size() && !m_scene->images[image].levels.empty())
                    {
                        return Source{ .image = image, .sampler = texture.sampler };
                    }
                }
                return std::nullopt;
            }

            // What a slot reads for `ref`; none when its texture did not decode or its UV set does not
            // fit. Every call numbers the set, so only ask for a slot the material keeps.
            std::optional<Source> resolve(const scene::TextureRef &ref, UvNumbers &sets)
            {
                std::optional<Source> source = decoded(ref);
                if (!source)
                {
                    return std::nullopt;
                }
                const std::optional<uint32_t> entry = uv_index(sets, ref);
                if (!entry)
                {
                    m_notes.add(
                        "reads a UV set past the limit of " + std::to_string(MAX_UV_SETS) + ", a texture is left out",
                        m_current
                    );
                    return std::nullopt;
                }
                source->uv_set = *entry;
                return source;
            }

            uint32_t use_index(const TextureUse &key, View view)
            {
                // Preparation changes the texels of the other formats for one of the two views.
                const bool data =
                    view == View::Linear && m_scene->images[key.image].format != scene::PixelFormat::RGBA8;
                const auto map_key = std::make_tuple(
                    key.source, key.image, key.sampler, key.bump_scale, key.shininess, key.channel, data
                );
                auto [it, inserted] = m_uses.try_emplace(map_key, static_cast<uint32_t>(m_out.textures.size()));
                if (inserted)
                {
                    m_out.textures.push_back(key);
                }
                TextureUse &use = m_out.textures[it->second];
                use.srgb = use.srgb || view == View::Srgb;
                use.linear = use.linear || view == View::Linear;
                return it->second;
            }

            static std::optional<uint32_t> uv_index(UvNumbers &sets, const scene::TextureRef &ref)
            {
                const UvSet wanted{ ref.uv_set, ref.uv_set_name };
                const auto entry =
                    static_cast<uint32_t>(std::ranges::find(*sets.linked, wanted) - sets.linked->begin());
                if (entry == MAX_UV_SETS)
                {
                    return std::nullopt;
                }
                if (entry == sets.linked->size())
                {
                    sets.linked->push_back(wanted);
                }
                if (std::ranges::find(sets.reads, entry, &UvRead::entry) == sets.reads.end())
                {
                    sets.reads.push_back({ entry, wanted });
                }
                return entry;
            }

            TextureSlot slot_for(const scene::TextureRef &ref, const Source &source, const TextureUse &key, View view)
            {
                TextureUse use = key;
                use.image = source.image;
                use.sampler = source.sampler;
                TextureSlot slot;
                slot.texture = use_index(use, view);
                slot.uv_set = source.uv_set;
                slot.transform = uv_matrix(ref.transform);
                return slot;
            }

            // A slot sampling the scene image itself; empty when the texture did not decode.
            TextureSlot scene_slot(const scene::TextureRef &ref, Channel channel, bool srgb, UvNumbers &sets)
            {
                const std::optional<Source> source = resolve(ref, sets);
                if (!source)
                {
                    return {};
                }
                const View view = srgb ? View::Srgb : (channel == Channel::A ? View::Alpha : View::Linear);
                TextureSlot slot = slot_for(ref, *source, TextureUse{}, view);
                slot.channel = static_cast<uint32_t>(channel);
                return slot;
            }

            // Fallbacks are in range, so the range checks below pass them unchanged.
            float finite(float value, float fallback, const char *field)
            {
                if (!std::isfinite(value))
                {
                    m_notes.add(std::string(field) + " is not finite, default used", m_current);
                    return fallback;
                }
                return value;
            }

            float in_range(float value, float lo, float hi, float fallback, const char *field, const char *range)
            {
                value = finite(value, fallback, field);
                if (value < lo || value > hi)
                {
                    m_notes.add(std::string(field) + " outside " + range + ", clamped", m_current);
                    return std::clamp(value, lo, hi);
                }
                return value;
            }

            float unit(float value, float fallback, const char *field)
            {
                return in_range(value, 0.0f, 1.0f, fallback, field, "[0, 1]");
            }

            float non_negative(float value, float fallback, const char *field)
            {
                value = finite(value, fallback, field);
                if (value < 0.0f)
                {
                    m_notes.add(std::string(field) + " below 0, clamped", m_current);
                    return 0.0f;
                }
                return value;
            }

            vec3 unit3(const vec3 &value, const vec3 &fallback, const char *field)
            {
                return { unit(value.x, fallback.x, field), unit(value.y, fallback.y, field),
                         unit(value.z, fallback.z, field) };
            }

            void prepare(const scene::Material &material, uint32_t index)
            {
                m_current = index;
                Material out;
                UvNumbers sets{ .linked = &m_uv_sets[m_linked[index]], .reads = {} };
                out.double_sided = material.sidedness != scene::Sidedness::Single;

                // scene::validate guarantees the model's block; checking it keeps the access safe
                // on its face.
                const scene::TextureRef *color = &material.base_color_texture;
                if (material.model == scene::ShadingModel::SpecularGlossiness && material.specular_glossiness)
                {
                    color = &specular_glossiness(material, *material.specular_glossiness, out, sets);
                }
                else if (material.model == scene::ShadingModel::Phong && material.phong)
                {
                    color = &phong(*material.phong, out, sets);
                }
                else
                {
                    const scene::Material defaults;
                    const vec3 base = unit3(material.base_color.xyz(), defaults.base_color.xyz(), "base color");
                    out.base_color = { base, unit(material.base_color.w, defaults.base_color.w, "base color") };
                    if (material.model == scene::ShadingModel::Unlit)
                    {
                        out.unlit = true;
                        out.metallic = 0.0f;
                    }
                    else
                    {
                        metallic_roughness(material, out, sets);
                    }
                }
                out.base_color_texture = scene_slot(*color, Channel::R, true, sets);
                out.opacity_texture = scene_slot(
                    material.opacity_texture, resolve_channel(material.opacity_texture.channel, Channel::Luminance),
                    false, sets
                );

                if (!out.unlit)
                {
                    lighting_slots(material, out, sets);
                }

                classify_alpha(material, *color, out);

                if (material.model == scene::ShadingModel::MetallicRoughness)
                {
                    extensions(material, out, sets);
                }
                else
                {
                    const std::pair<bool, const char *> dropped[] = {
                        { material.specular.has_value(), "specular" },
                        { material.iridescence.has_value(), "iridescence" },
                        { material.anisotropy.has_value(), "anisotropy" },
                        { material.diffuse_roughness != 0.0f, "diffuse roughness" },
                        { material.transmission.has_value(), "transmission" },
                        { material.volume.has_value(), "volume" },
                        { material.dispersion != 0.0f, "dispersion" },
                        { material.diffuse_transmission.has_value(), "diffuse transmission" },
                        { material.sheen.has_value(), "sheen" },
                        { material.clearcoat.has_value(), "clearcoat" },
                    };
                    for (const auto &[present, name] : dropped)
                    {
                        if (present)
                        {
                            m_notes.add(std::string(name) + " needs the metallic-roughness model, ignored", m_current);
                        }
                    }
                }
                if (!out.unlit)
                {
                    lightmap(material, out, sets);
                }
                if (out.alpha_class == AlphaClass::Mask ||
                    (out.blend_mode == BlendMode::Transmission && out.coverage == AlphaClass::Mask))
                {
                    add_coverage(out);
                }

                m_out.normal_uvs.push_back(normal_uvs(out, m_out.layer_table, *sets.linked));
                m_out.anisotropy_uvs.push_back(
                    anisotropy_uvs(out, m_out.layer_table, *sets.linked, !m_out.normal_uvs.back().empty())
                );
                m_out.materials.push_back(out);
                m_out.uv_reads.push_back(std::move(sets.reads));
            }

            static std::vector<UvSet>
            normal_uvs(const Material &out, std::span<const uint32_t> layer_table, std::span<const UvSet> sets)
            {
                std::vector<UvSet> uvs;
                for (const TextureSlot &slot :
                     { out.normal_texture,
                       layer_params<ClearcoatParams>(out, layer_table, Layer::Clearcoat).normal_texture })
                {
                    if (slot.present())
                    {
                        uvs.push_back(sets[slot.uv_set]);
                    }
                }
                return uvs;
            }

            static std::optional<UvSet> anisotropy_uvs(
                const Material &out,
                std::span<const uint32_t> layer_table,
                std::span<const UvSet> sets,
                bool normal_mapped
            )
            {
                if (!has_layer(out, Layer::Anisotropy))
                {
                    return std::nullopt;
                }
                const TextureSlot texture = layer_params<AnisotropyParams>(out, layer_table, Layer::Anisotropy).texture;
                if (texture.present())
                {
                    return sets[texture.uv_set];
                }
                return normal_mapped ? std::nullopt : std::optional(UvSet{});
            }

            void metallic_roughness(const scene::Material &material, Material &out, UvNumbers &sets)
            {
                const scene::Material defaults;
                out.metallic = unit(material.metallic, defaults.metallic, "metallic");
                out.roughness = unit(material.roughness, defaults.roughness, "roughness");
                if (material.metallic_roughness_texture.valid())
                {
                    const scene::TextureRef &packed = material.metallic_roughness_texture;
                    out.metallic_texture = scene_slot(packed, resolve_channel(packed.channel, Channel::B), false, sets);
                    out.roughness_texture =
                        scene_slot(packed, resolve_channel(packed.channel, Channel::G), false, sets);
                }
                else
                {
                    out.metallic_texture = scene_slot(
                        material.metallic_texture, resolve_channel(material.metallic_texture.channel, Channel::R),
                        false, sets
                    );
                    out.roughness_texture = scene_slot(
                        material.roughness_texture, resolve_channel(material.roughness_texture.channel, Channel::R),
                        false, sets
                    );
                }
                out.ior = ior(material.ior, "ior");
            }

            // KHR_materials_ior allows 0, which only glTF can author (the importers treat it as
            // unset elsewhere): F0 of 1, a mirror that transmits nothing unless the specular layer weakens
            // it.
            float ior(float value, const char *field)
            {
                value = finite(value, scene::Material{}.ior, field);
                if (value == 0.0f)
                {
                    return 0.0f;
                }
                if (value < 1.0f)
                {
                    m_notes.add(std::string(field) + " below 1, clamped", m_current);
                    return 1.0f;
                }
                return std::min(value, MAX_IOR);
            }

            // Returns the color texture, whose alpha is the opacity source.
            const scene::TextureRef &specular_glossiness(
                const scene::Material &material, const scene::SpecularGlossiness &sg, Material &out, UvNumbers &sets
            )
            {
                const scene::SpecularGlossiness defaults;
                const vec3 diffuse = unit3(sg.diffuse.xyz(), defaults.diffuse.xyz(), "diffuse");
                out.base_color = { diffuse, unit(sg.diffuse.w, defaults.diffuse.w, "diffuse") };
                out.specular_glossiness = true;
                out.metallic = 0.0f;
                out.specular = unit3(sg.specular, defaults.specular, "specular");
                out.roughness = 1.0f - unit(sg.glossiness, defaults.glossiness, "glossiness");
                const scene::TextureRef &packed = sg.specular_glossiness_texture;
                out.specular_texture = scene_slot(packed, Channel::R, true, sets);
                out.glossiness_texture = scene_slot(packed, resolve_channel(packed.channel, Channel::A), false, sets);
                out.ior = ior(material.ior, "ior");
                return sg.diffuse_texture;
            }

            // Returns the color texture, whose alpha is the opacity source.
            const scene::TextureRef &phong(const scene::Phong &phong, Material &out, UvNumbers &sets)
            {
                const scene::Phong defaults;
                const vec3 diffuse = unit3(phong.diffuse, defaults.diffuse, "diffuse");
                out.base_color = { diffuse, unit(phong.opacity, defaults.opacity, "opacity") };
                const float exponent = non_negative(phong.shininess, defaults.shininess, "shininess");
                out.metallic = 0.0f;
                out.roughness = phong_roughness(exponent);

                out.ior = 1.5f;
                if (phong.optical_density)
                {
                    const float ni = finite(*phong.optical_density, out.ior, "optical density");
                    // Exporters often write Ni 1.0, which would remove all specular.
                    if (ni >= 1.05f && ni <= 3.0f)
                    {
                        out.ior = ni;
                    }
                }

                const scene::TextureRef &shininess = phong.shininess_texture;
                if (const std::optional<Source> source = resolve(shininess, sets))
                {
                    TextureUse key;
                    key.source = TextureUse::Source::ShininessToRoughness;
                    key.shininess = exponent;
                    key.channel = resolve_channel(shininess.channel, Channel::R);
                    out.roughness_texture = slot_for(shininess, *source, key, View::Linear);
                    out.roughness = 1.0f;
                }
                return phong.diffuse_texture;
            }

            // Normal, occlusion and emission, which only lit materials read.
            void lighting_slots(const scene::Material &material, Material &out, UvNumbers &sets)
            {
                const scene::TextureRef &normal = material.normal_texture;
                out.normal_texture = scene_slot(normal, Channel::R, false, sets);
                if (out.normal_texture.present())
                {
                    out.normal_texture.scale = finite(normal.scale, 1.0f, "normal scale");
                }
                if (out.normal_texture.present())
                {
                    if (decoded(material.bump_texture))
                    {
                        m_notes.add("has both a normal map and a bump map, bump map ignored", m_current);
                    }
                }
                else if (const std::optional<Source> bump = resolve(material.bump_texture, sets))
                {
                    TextureUse key;
                    key.source = TextureUse::Source::BumpToNormal;
                    key.bump_scale = finite(material.bump_texture.scale, 1.0f, "bump scale");
                    key.channel = resolve_channel(material.bump_texture.channel, Channel::R);
                    out.normal_texture = slot_for(material.bump_texture, *bump, key, View::Linear);
                }

                const scene::TextureRef &occlusion = material.occlusion_texture;
                out.occlusion_texture =
                    scene_slot(occlusion, resolve_channel(occlusion.channel, Channel::R), false, sets);
                if (out.occlusion_texture.present())
                {
                    out.occlusion_texture.scale = unit(occlusion.scale, 1.0f, "occlusion strength");
                }

                const scene::Material defaults;
                const vec3 emissive = {
                    non_negative(material.emissive.x, defaults.emissive.x, "emissive"),
                    non_negative(material.emissive.y, defaults.emissive.y, "emissive"),
                    non_negative(material.emissive.z, defaults.emissive.z, "emissive"),
                };
                const float strength =
                    non_negative(material.emissive_strength, defaults.emissive_strength, "emissive strength");
                // Two large finite factors can overflow; the product stays finite.
                const float max = std::numeric_limits<float>::max();
                out.emissive = { std::min(emissive.x * strength, max), std::min(emissive.y * strength, max),
                                 std::min(emissive.z * strength, max) };
                out.emissive_texture = scene_slot(material.emissive_texture, Channel::R, true, sets);
            }

            // Blocks follow each other in Layer order from layer_offset, so a material adds its
            // layers in that order.
            template <class Params> void add_layer(Material &out, Layer layer, const Params &params)
            {
                const uint32_t bit = 1u << static_cast<uint32_t>(layer);
                if (out.layer_mask == 0)
                {
                    out.layer_offset = static_cast<uint32_t>(m_out.layer_table.size());
                }
                out.layer_mask |= bit;
                const auto words = std::bit_cast<std::array<uint32_t, block_words<Params>()>>(params);
                m_out.layer_table.insert(m_out.layer_table.end(), words.begin(), words.end());
            }

            void classify_alpha(const scene::Material &material, const scene::TextureRef &color, Material &out)
            {
                // Which source the model's rule picks; a texture that did not decode leaves the
                // factor alone.
                if (material.opacity_texture.valid())
                {
                    out.opacity_source =
                        out.opacity_texture.present() ? OpacitySource::OpacityTexture : OpacitySource::Factor;
                }
                else if (color.valid())
                {
                    out.opacity_source =
                        out.base_color_texture.present() ? OpacitySource::ColorAlpha : OpacitySource::Factor;
                }

                switch (material.alpha_mode)
                {
                case scene::AlphaMode::Opaque:
                    out.alpha_class = AlphaClass::Opaque;
                    return;
                case scene::AlphaMode::Mask:
                    out.alpha_class = AlphaClass::Mask;
                    out.alpha_cutoff = unit(material.alpha_cutoff, scene::Material{}.alpha_cutoff, "alpha cutoff");
                    return;
                case scene::AlphaMode::Additive:
                    out.alpha_class = AlphaClass::Blend;
                    out.blend_mode = BlendMode::Additive;
                    return;
                case scene::AlphaMode::Multiply:
                    out.alpha_class = AlphaClass::Blend;
                    out.blend_mode = BlendMode::Multiply;
                    return;
                case scene::AlphaMode::Blend:
                    if (m_scene->source.format == "glTF")
                    {
                        out.alpha_class = AlphaClass::Blend;
                        return;
                    }
                    break;
                case scene::AlphaMode::Unspecified:
                    break;
                }

                if (out.base_color.w < 1.0f)
                {
                    out.alpha_class = AlphaClass::Blend;
                    return;
                }
                const TextureSlot *slot = source_slot(out);
                if (slot == nullptr)
                {
                    out.alpha_class = AlphaClass::Opaque;
                    return;
                }
                const Coverage coverage = coverage_of(*slot, source_channel(out));
                if (coverage == Coverage::Opaque)
                {
                    out.alpha_class = AlphaClass::Opaque;
                }
                else if (coverage == Coverage::Binary)
                {
                    out.alpha_class = AlphaClass::Mask;
                    out.alpha_cutoff = 0.5f;
                }
                else
                {
                    out.alpha_class = AlphaClass::Blend;
                }
            }

            // The texture slot opacity reads; null when the factor stands alone.
            template <typename M> static auto source_slot(M &out) -> decltype(&out.opacity_texture)
            {
                switch (out.opacity_source)
                {
                case OpacitySource::Factor:
                    return nullptr;
                case OpacitySource::ColorAlpha:
                    return &out.base_color_texture;
                case OpacitySource::OpacityTexture:
                    return &out.opacity_texture;
                }
                return nullptr;
            }

            [[nodiscard]] static Channel source_channel(const Material &out)
            {
                return out.opacity_source == OpacitySource::ColorAlpha
                           ? Channel::A
                           : static_cast<Channel>(out.opacity_texture.channel);
            }

            Coverage coverage_of(const TextureSlot &slot, Channel channel)
            {
                const uint32_t image = m_out.textures[slot.texture].image;
                const auto key = std::make_pair(image, channel);
                const auto found = m_coverage.find(key);
                if (found != m_coverage.end())
                {
                    return found->second;
                }
                const Coverage coverage = scan(m_scene->images[image], channel, m_pool);
                m_coverage.emplace(key, coverage);
                return coverage;
            }

            // Coverage-preserving mips apply to the alpha channel, so only a mask that reads
            // alpha asks for them. The factor scales the texel before the cutoff compares it; past 1
            // no texel covers, and at 0 all do.
            void add_coverage(const Material &out)
            {
                const TextureSlot *slot = source_slot(out);
                const float cutoff = out.alpha_cutoff / out.base_color.w;
                if (slot != nullptr && source_channel(out) == Channel::A && cutoff > 0.0f && cutoff <= 1.0f)
                {
                    m_out.textures[slot->texture].coverage_cutoffs.push_back(cutoff);
                }
            }

            // Gives blended materials their own textures of the images whose mips keep a mask's
            // coverage.
            void split_blended()
            {
                std::vector<bool> masked(m_scene->images.size(), false);
                for (const TextureUse &use : m_out.textures)
                {
                    masked[use.image] = masked[use.image] || !use.coverage_cutoffs.empty();
                }
                std::map<uint32_t, uint32_t> split;
                for (Material &material : m_out.materials)
                {
                    const AlphaClass alpha =
                        material.blend_mode == BlendMode::Transmission ? material.coverage : material.alpha_class;
                    TextureSlot *slot = source_slot(material);
                    if (alpha != AlphaClass::Blend || slot == nullptr || source_channel(material) != Channel::A ||
                        !masked[m_out.textures[slot->texture].image])
                    {
                        continue;
                    }
                    const auto [it, inserted] =
                        split.try_emplace(slot->texture, static_cast<uint32_t>(m_out.textures.size()));
                    if (inserted)
                    {
                        TextureUse use = m_out.textures[slot->texture];
                        use.coverage_cutoffs.clear();
                        use.blended = true;
                        m_out.textures.push_back(std::move(use));
                    }
                    slot->texture = it->second;
                }
            }

            void extensions(const scene::Material &material, Material &out, UvNumbers &sets)
            {
                specular(material, out, sets);
                iridescence(material, out, sets);
                anisotropy(material, out, sets);
                diffuse_roughness(material, out, sets);
                const bool refracts = transmission(material, out, sets);
                const float through = diffuse_transmission_factor(material);
                if (material.volume)
                {
                    volume(*material.volume, out, sets, refracts, through > 0.0f);
                }
                dispersion(material, out);
                if (material.diffuse_transmission && through > 0.0f)
                {
                    diffuse_transmission(*material.diffuse_transmission, through, out, sets);
                }
                sheen(material, out, sets);
                clearcoat(material, out, sets);
                const std::pair<bool, const char *> ignored[] = {
                    { material.subsurface.has_value(), "subsurface" },
                    { material.thin_walled, "thin walled" },
                };
                for (const auto &[present, name] : ignored)
                {
                    if (present)
                    {
                        m_notes.add(std::string(name) + " is not supported yet, ignored", m_current);
                    }
                }
            }

            void specular(const scene::Material &material, Material &out, UvNumbers &sets)
            {
                if (!material.specular)
                {
                    return;
                }
                const scene::Specular &source = *material.specular;
                const scene::Specular defaults;
                const float weight = unit(source.factor, defaults.factor, "specular");
                const vec3 color = {
                    non_negative(source.color.x, defaults.color.x, "specular color"),
                    non_negative(source.color.y, defaults.color.y, "specular color"),
                    non_negative(source.color.z, defaults.color.z, "specular color"),
                };
                const TextureSlot color_texture = scene_slot(source.color_texture, Channel::R, true, sets);
                const TextureSlot weight_texture =
                    scene_slot(source.texture, resolve_channel(source.texture.channel, Channel::A), false, sets);
                if (weight == 1.0f && color.x == 1.0f && color.y == 1.0f && color.z == 1.0f &&
                    !color_texture.present() && !weight_texture.present())
                {
                    return;
                }
                const float f0 = f0_of(out.ior);
                add_layer(
                    out, Layer::Specular,
                    SpecularParams{
                        color_texture, weight_texture, { f0 * color.x, f0 * color.y, f0 * color.z }, weight }
                );
            }

            void iridescence(const scene::Material &material, Material &out, UvNumbers &sets)
            {
                if (!material.iridescence)
                {
                    return;
                }
                const scene::Iridescence &source = *material.iridescence;
                const scene::Iridescence defaults;
                IridescenceParams params;
                params.factor = unit(source.factor, defaults.factor, "iridescence");
                if (params.factor <= 0.0f)
                {
                    return;
                }
                params.ior = std::min(finite(source.ior, defaults.ior, "iridescence ior"), MAX_IOR);
                if (params.ior < 1.0f)
                {
                    m_notes.add("iridescence ior below 1, clamped", m_current);
                    params.ior = 1.0f;
                }
                params.thickness_min = non_negative(source.thickness_min, defaults.thickness_min, "film thickness");
                params.thickness_max = non_negative(source.thickness_max, defaults.thickness_max, "film thickness");
                const scene::TextureRef &thickness = source.thickness_texture;
                if (params.thickness_max <= 0.0f && (params.thickness_min <= 0.0f || !decoded(thickness)))
                {
                    return;
                }
                params.thickness_texture =
                    scene_slot(thickness, resolve_channel(thickness.channel, Channel::G), false, sets);
                params.factor_texture =
                    scene_slot(source.texture, resolve_channel(source.texture.channel, Channel::R), false, sets);
                add_layer(out, Layer::Iridescence, params);
            }

            void anisotropy(const scene::Material &material, Material &out, UvNumbers &sets)
            {
                if (!material.anisotropy)
                {
                    return;
                }
                const scene::Anisotropy &source = *material.anisotropy;
                const scene::Anisotropy defaults;
                AnisotropyParams params;
                params.strength = unit(source.strength, defaults.strength, "anisotropy");
                if (params.strength <= 0.0f)
                {
                    return;
                }
                const float rotation = finite(source.rotation, defaults.rotation, "anisotropy rotation");
                params.cosine = std::cos(rotation);
                params.sine = std::sin(rotation);
                params.rule = static_cast<uint32_t>(source.rule);
                params.texture =
                    scene_slot(source.texture, resolve_channel(source.texture.channel, Channel::B), false, sets);
                const bool directed = source.texture.channel == scene::Channel::Default;
                params.directed = params.texture.present() && directed ? 1 : 0;
                add_layer(out, Layer::Anisotropy, params);
            }

            void diffuse_roughness(const scene::Material &material, Material &out, UvNumbers &sets)
            {
                const float roughness = unit(material.diffuse_roughness, 0.0f, "diffuse roughness");
                if (roughness <= 0.0f)
                {
                    return;
                }
                const scene::TextureRef &texture = material.diffuse_roughness_texture;
                add_layer(
                    out, Layer::DiffuseRoughness,
                    DiffuseRoughnessParams{
                        scene_slot(texture, resolve_channel(texture.channel, Channel::R), false, sets), roughness }
                );
            }

            // Whether the material lets the background through.
            bool transmission(const scene::Material &material, Material &out, UvNumbers &sets)
            {
                const float factor =
                    material.transmission ? unit(material.transmission->factor, 0.0f, "transmission") : 0.0f;
                if (!material.transmission || factor <= 0.0f)
                {
                    return false;
                }
                if (out.alpha_class == AlphaClass::Blend && out.blend_mode != BlendMode::Blend)
                {
                    m_notes.add("transmission with additive or multiply blending, transmission ignored", m_current);
                    return false;
                }
                out.coverage = out.alpha_class;
                out.alpha_class = AlphaClass::Blend;
                out.blend_mode = BlendMode::Transmission;
                const scene::TextureRef &texture = material.transmission->texture;
                add_layer(
                    out, Layer::Transmission,
                    TransmissionParams{ scene_slot(texture, resolve_channel(texture.channel, Channel::R), false, sets),
                                        factor }
                );
                TransmissionFacts &facts = m_out.transmission;
                facts.present = true;
                const float untextured = out.roughness * std::clamp((2.0f * out.ior) - 2.0f, 0.0f, 1.0f);
                const float texel =
                    out.roughness_texture.present() ? std::min(max_texel_of(out.roughness_texture), 1.0f) : 1.0f;
                facts.max_untextured_blur = std::max(facts.max_untextured_blur, untextured);
                facts.max_blur = std::max(facts.max_blur, untextured * texel);
                return true;
            }

            float diffuse_transmission_factor(const scene::Material &material)
            {
                return material.diffuse_transmission
                           ? unit(material.diffuse_transmission->factor, 0.0f, "diffuse transmission")
                           : 0.0f;
            }

            void
            diffuse_transmission(const scene::DiffuseTransmission &source, float factor, Material &out, UvNumbers &sets)
            {
                const scene::DiffuseTransmission defaults;
                const vec3 color = unit3(source.color, defaults.color, "diffuse transmission color");
                const scene::TextureRef &factors = source.texture;
                add_layer(
                    out, Layer::DiffuseTransmission,
                    DiffuseTransmissionParams{
                        scene_slot(source.color_texture, Channel::R, true, sets),
                        scene_slot(factors, resolve_channel(factors.channel, Channel::A), false, sets),
                        { color.x, color.y, color.z },
                        factor }
                );
            }

            // Without a thickness the surface is thin, and its attenuation has nothing to act over.
            void volume(const scene::Volume &volume, Material &out, UvNumbers &sets, bool refracts, bool diffuse)
            {
                if (!refracts && !diffuse)
                {
                    m_notes.add("volume needs transmission, ignored", m_current);
                    return;
                }
                const scene::Volume defaults;
                const float thickness = non_negative(volume.thickness, defaults.thickness, "thickness");
                const vec3 color = unit3(volume.attenuation_color, defaults.attenuation_color, "attenuation color");
                float distance = 0.0f;
                const float authored = volume.attenuation_distance;
                const bool infinite = std::isinf(authored) && !std::signbit(authored);
                if (!infinite)
                {
                    if (std::isnan(authored) || authored <= 0.0f)
                    {
                        m_notes.add("attenuation distance is not positive, infinity used", m_current);
                    }
                    else
                    {
                        distance = authored;
                    }
                }
                if (thickness <= 0.0f)
                {
                    if (distance > 0.0f || color.x < 1.0f || color.y < 1.0f || color.z < 1.0f)
                    {
                        m_notes.add("attenuation without thickness has no effect", m_current);
                    }
                    return;
                }
                const scene::TextureRef &texture = volume.thickness_texture;
                add_layer(
                    out, Layer::Volume,
                    VolumeParams{ scene_slot(texture, resolve_channel(texture.channel, Channel::G), false, sets),
                                  thickness,
                                  distance,
                                  { color.x, color.y, color.z } }
                );
                // A boundary of a closed medium: its back faces are the medium's far side, which the
                // thickness already stands for.
                out.double_sided = false;
                TransmissionFacts &facts = m_out.transmission;
                facts.volume = facts.volume || refracts;
            }

            // Only a refracted ray that crosses a medium can split.
            void dispersion(const scene::Material &material, Material &out)
            {
                const float strength = non_negative(material.dispersion, 0.0f, "dispersion");
                if (strength <= 0.0f)
                {
                    return;
                }
                if (!has_layer(out, Layer::Transmission) || !has_layer(out, Layer::Volume) || out.ior <= 1.0f)
                {
                    m_notes.add("dispersion needs transmission, thickness and an ior above 1, ignored", m_current);
                    return;
                }
                add_layer(out, Layer::Dispersion, DispersionParams{ strength });
                m_out.transmission.dispersion = true;
            }

            void sheen(const scene::Material &material, Material &out, UvNumbers &sets)
            {
                if (!material.sheen)
                {
                    return;
                }
                const scene::Sheen &source = *material.sheen;
                const scene::Sheen defaults;
                const vec3 color = unit3(source.color, defaults.color, "sheen color");
                if (color.x <= 0.0f && color.y <= 0.0f && color.z <= 0.0f)
                {
                    return;
                }
                const scene::TextureRef &roughnesses = source.roughness_texture;
                add_layer(
                    out, Layer::Sheen,
                    SheenParams{ scene_slot(source.color_texture, Channel::R, true, sets),
                                 scene_slot(roughnesses, resolve_channel(roughnesses.channel, Channel::A), false, sets),
                                 { color.x, color.y, color.z },
                                 unit(source.roughness, defaults.roughness, "sheen roughness") }
                );
            }

            void clearcoat(const scene::Material &material, Material &out, UvNumbers &sets)
            {
                if (!material.clearcoat)
                {
                    return;
                }
                const scene::Clearcoat &source = *material.clearcoat;
                const scene::Clearcoat defaults;
                const float factor = unit(source.factor, defaults.factor, "clearcoat");
                if (factor <= 0.0f)
                {
                    return;
                }
                const scene::TextureRef &factors = source.texture;
                const scene::TextureRef &roughnesses = source.roughness_texture;
                ClearcoatParams params;
                params.factor_texture = scene_slot(factors, resolve_channel(factors.channel, Channel::R), false, sets);
                params.roughness_texture =
                    scene_slot(roughnesses, resolve_channel(roughnesses.channel, Channel::G), false, sets);
                params.normal_texture = scene_slot(source.normal_texture, Channel::R, false, sets);
                if (params.normal_texture.present())
                {
                    params.normal_texture.scale = finite(source.normal_texture.scale, 1.0f, "clearcoat normal scale");
                }
                params.factor = factor;
                params.roughness = unit(source.roughness, defaults.roughness, "clearcoat roughness");
                params.f0 = f0_of(ior(source.ior, "clearcoat ior"));
                const vec3 color = unit3(source.color, defaults.color, "clearcoat color");
                params.color = { color.x, color.y, color.z };
                add_layer(out, Layer::Clearcoat, params);
            }

            void lightmap(const scene::Material &material, Material &out, UvNumbers &sets)
            {
                const TextureSlot texture = scene_slot(material.lightmap_texture, Channel::R, true, sets);
                if (texture.present())
                {
                    add_layer(out, Layer::Lightmap, LightmapParams{ texture });
                }
            }

            float max_texel_of(const TextureSlot &slot)
            {
                const uint32_t image = m_out.textures[slot.texture].image;
                const auto key = std::make_pair(image, static_cast<Channel>(slot.channel));
                const auto found = m_max_texel.find(key);
                if (found != m_max_texel.end())
                {
                    return found->second;
                }
                const float value = max_texel(m_scene->images[image], key.second, m_pool);
                m_max_texel.emplace(key, value);
                return value;
            }

            const scene::Scene *m_scene;
            platform::ThreadPool *m_pool;
            std::vector<uint32_t> m_linked;            // linked_materials
            std::vector<std::vector<UvSet>> m_uv_sets; // per first linked material, by TextureSlot::uv_set
            MaterialResult m_out;
            Notes m_notes;
            uint32_t m_current = 0;
            std::map<std::tuple<TextureUse::Source, uint32_t, uint32_t, float, float, Channel, bool>, uint32_t> m_uses;
            std::map<std::pair<uint32_t, Channel>, Coverage> m_coverage;
            std::map<std::pair<uint32_t, Channel>, float> m_max_texel;
        };
    } // namespace

    std::vector<uint32_t> reachable_materials(const scene::Primitive &primitive)
    {
        std::vector<uint32_t> out{ prepared_material(primitive.material) };
        for (const scene::VariantMapping &mapping : primitive.variants)
        {
            const uint32_t material = prepared_material(mapping.material);
            if (std::ranges::find(out, material) == out.end())
            {
                out.push_back(material);
            }
        }
        return out;
    }

    float phong_roughness(float exponent)
    {
        // The Beckmann width matching Blinn-Phong, used as the GGX alpha.
        const float alpha = std::sqrt(2.0f / (exponent + 2.0f));
        return std::sqrt(alpha);
    }

    MaterialResult prepare_materials(const scene::Scene &scene, platform::ThreadPool *pool)
    {
        return Builder(scene, pool).run();
    }
} // namespace prep

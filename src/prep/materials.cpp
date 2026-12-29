#include "src/prep/materials.h"

#include "src/math/linalg.h"
#include "src/platform/thread_pool.h"
#include "src/prep/animated_materials.h"
#include "src/prep/material.h"
#include "src/prep/material_conversion.h"
#include "src/prep/prepared_scene.h"
#include "src/prep/texture_mips.h"
#include "src/scene/image.h"
#include "src/scene/material.h"
#include "src/scene/scene.h"
#include "src/scene/types.h"

#include <algorithm>
#include <array>
#include <atomic>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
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

        // SlotSource::coverage of rows [first, last). The result for two parts is their maximum.
        AlphaClass scan_rows(const scene::Image &image, Channel channel, size_t first, size_t last)
        {
            const scene::ImageLevel &level = image.levels.front();
            const size_t stride = scene::texel_size(image.format);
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
                        return AlphaClass::Blend;
                    }
                    any_empty = any_empty || state == 0;
                }
            }
            return any_empty ? AlphaClass::Mask : AlphaClass::Opaque;
        }

        // Texels per range when a scan runs on the pool.
        constexpr size_t SCAN_CHUNK_TEXELS = 65536;

        AlphaClass scan(const scene::Image &image, Channel channel, platform::ThreadPool *pool)
        {
            if (image.levels.empty())
            {
                return AlphaClass::Opaque;
            }
            if (channel == Channel::A)
            {
                switch (image.source_channels)
                {
                case scene::SourceChannels::Red:
                case scene::SourceChannels::Gray:
                case scene::SourceChannels::RG:
                case scene::SourceChannels::RGB:
                    return AlphaClass::Opaque;
                case scene::SourceChannels::Unknown:
                case scene::SourceChannels::Alpha:
                case scene::SourceChannels::GrayAlpha:
                case scene::SourceChannels::RGBA:
                    break;
                }
            }
            const scene::ImageLevel &level = image.levels.front();
            const size_t row_bytes = static_cast<size_t>(level.width) * scene::texel_size(image.format);
            if (row_bytes == 0)
            {
                return AlphaClass::Opaque;
            }
            const size_t rows = std::min<size_t>(level.height, level.pixels.size() / row_bytes);
            const size_t grain = std::max<size_t>(1, SCAN_CHUNK_TEXELS / level.width);
            if (pool == nullptr || rows <= grain)
            {
                return scan_rows(image, channel, 0, rows);
            }
            std::vector<AlphaClass> parts((rows + grain - 1) / grain, AlphaClass::Opaque);
            // Blend is the maximum, so once a range finds it the others cannot change the result.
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
                    if (parts[begin / grain] == AlphaClass::Blend)
                    {
                        partial.store(true, std::memory_order_relaxed);
                    }
                }
            );
            if (partial.load())
            {
                return AlphaClass::Blend;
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
            const size_t stride = scene::texel_size(image.format);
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
            const size_t row_bytes = static_cast<size_t>(level.width) * scene::texel_size(image.format);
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
        class Notes final : public NoteSink
        {
          public:
            // The scene material the next notes are about.
            void begin(uint32_t material) { m_current = material; }

            void add(const std::string &kind) override
            {
                auto [it, inserted] = m_index.try_emplace(kind, m_kinds.size());
                if (inserted)
                {
                    m_kinds.push_back({ kind, {} });
                }
                std::vector<uint32_t> &materials = m_kinds[it->second].materials;
                if (materials.empty() || materials.back() != m_current)
                {
                    materials.push_back(m_current);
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
            uint32_t m_current = 0;
        };

        // The notes of one conversion.
        class NoteList final : public NoteSink
        {
          public:
            void add(const std::string &note) override { m_notes.push_back(note); }
            void add_without_effect(const std::string &note) override { m_without_effect.push_back(note); }

            [[nodiscard]] const std::vector<std::string> &notes() const { return m_notes; }
            [[nodiscard]] const std::vector<std::string> &without_effect() const { return m_without_effect; }

          private:
            std::vector<std::string> m_notes;
            std::vector<std::string> m_without_effect;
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

        class Builder final : public SlotSource
        {
          public:
            Builder(const scene::Scene &scene, platform::ThreadPool *pool)
                : m_scene(&scene), m_pool(pool), m_linked(linked_materials(scene)), m_uv_sets(scene.materials.size()),
                  m_animated(animated_materials(scene))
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
                finish_animated();
                m_out.notes = m_notes.format(m_scene->materials);
                return std::move(m_out);
            }

            [[nodiscard]] bool decoded(const scene::TextureRef &ref) const override
            {
                return source_of(ref).has_value();
            }

            [[nodiscard]] TextureSlot slot(const scene::TextureRef &ref, Channel channel, bool srgb) override
            {
                const std::optional<Source> source = resolve(ref);
                if (!source)
                {
                    return {};
                }
                const View view = srgb ? View::Srgb : (channel == Channel::A ? View::Alpha : View::Linear);
                TextureSlot made = slot_for(ref, *source, TextureUse{}, view);
                made.channel = static_cast<uint32_t>(channel);
                return made;
            }

            [[nodiscard]] TextureSlot computed(const scene::TextureRef &ref, const TextureUse &key) override
            {
                const std::optional<Source> source = resolve(ref);
                return source ? slot_for(ref, *source, key, View::Linear) : TextureSlot{};
            }

            [[nodiscard]] AlphaClass coverage(const TextureSlot &slot, Channel channel) override
            {
                const uint32_t image = m_out.textures[slot.texture].image;
                const auto key = std::make_pair(image, channel);
                const auto found = m_coverage.find(key);
                if (found != m_coverage.end())
                {
                    return found->second;
                }
                const AlphaClass coverage = scan(m_scene->images[image], channel, m_pool);
                m_coverage.emplace(key, coverage);
                return coverage;
            }

          private:
            struct Source
            {
                uint32_t image = scene::NONE;
                uint32_t sampler = scene::NONE;
                uint32_t uv_set = 0; // TextureSlot::uv_set
            };

            // The decoded image a scene texture samples: `image`, else `fallback`, else none.
            [[nodiscard]] std::optional<Source> source_of(const scene::TextureRef &ref) const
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
            std::optional<Source> resolve(const scene::TextureRef &ref)
            {
                std::optional<Source> source = source_of(ref);
                if (!source)
                {
                    return std::nullopt;
                }
                const std::optional<uint32_t> entry = uv_index(ref);
                if (!entry)
                {
                    m_notes.add(
                        "reads a UV set past the limit of " + std::to_string(MAX_UV_SETS) + ", a texture is left out"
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

            std::optional<uint32_t> uv_index(const scene::TextureRef &ref)
            {
                const UvSet wanted{ ref.uv_set, ref.uv_set_name };
                const auto entry =
                    static_cast<uint32_t>(std::ranges::find(*m_sets.linked, wanted) - m_sets.linked->begin());
                if (entry == MAX_UV_SETS)
                {
                    return std::nullopt;
                }
                if (entry == m_sets.linked->size())
                {
                    m_sets.linked->push_back(wanted);
                }
                if (std::ranges::find(m_sets.reads, entry, &UvRead::entry) == m_sets.reads.end())
                {
                    m_sets.reads.push_back({ entry, wanted });
                }
                return entry;
            }

            TextureSlot slot_for(const scene::TextureRef &ref, const Source &source, const TextureUse &key, View view)
            {
                TextureUse use = key;
                use.image = source.image;
                use.sampler = source.sampler;
                TextureSlot out;
                out.texture = use_index(use, view);
                out.uv_set = source.uv_set;
                out.transform = uv_matrix(ref.transform);
                return out;
            }

            void prepare(const scene::Material &material, uint32_t index)
            {
                m_notes.begin(index);
                m_sets = { .linked = &m_uv_sets[m_linked[index]], .reads = {} };
                const auto animated = m_animated.find(index);
                const Material out = animated == m_animated.end()
                                         ? convert_material(*m_scene, material, *this, m_out.layer_table, &m_notes)
                                         : prepare_widest(material, animated->second.widest, index);
                if (animated == m_animated.end())
                {
                    add_coverage(out);
                }
                add_transmission(out);

                m_out.normal_uvs.push_back(normal_uvs(out, m_out.layer_table, *m_sets.linked));
                m_out.anisotropy_uvs.push_back(
                    anisotropy_uvs(out, m_out.layer_table, *m_sets.linked, !m_out.normal_uvs.back().empty())
                );
                m_out.materials.push_back(out);
                m_out.uv_reads.push_back(std::move(m_sets.reads));
            }

            // Everything prepared for an animated material is prepared once, for its widest form. While a layer
            // is at 0 that it has at other times, a frame can so differ a little from a file without the layer:
            // tangents a coat or an anisotropy needs come with normals of unit length, they run along another UV
            // set than the base's normal map would choose, the mips of an image that is both color and data are
            // those of the data, and the UV checker can show the layer's UV set.
            Material prepare_widest(const scene::Material &material, const scene::Material &widest, uint32_t index)
            {
                NoteList own_notes;
                std::vector<uint32_t> own_layers;
                // The mips keep the coverage of one cutoff. While an animation moves the cutoff or the base alpha, a
                // distant cutout can come out thinner or thicker than in a file made for that moment, and a base
                // alpha close to the cutoff can take its finest parts.
                add_coverage(convert_material(*m_scene, material, *this, own_layers, &own_notes));

                SlotRecorder recorder(*this);
                NoteList widest_notes;
                const Material out = convert_material(*m_scene, widest, recorder, m_out.layer_table, &widest_notes);
                m_out.animated.push_back({ .material = prepared_material(index),
                                           .slots = recorder.slots(),
                                           .texel_class = recorder.texel_class() });
                // The notes are about the file's values, as those of the widest form are partly about control
                // points. But the animation can bring what a layer without effect lacks.
                std::ranges::for_each(own_notes.notes(), [this](const std::string &note) { m_notes.add(note); });
                for (const std::string &note : own_notes.without_effect())
                {
                    if (std::ranges::find(widest_notes.without_effect(), note) != widest_notes.without_effect().end())
                    {
                        m_notes.add(note);
                    }
                }
                return out;
            }

            // What an animated material keeps of its finished widest form.
            void finish_animated()
            {
                for (AnimatedMaterial &animated : m_out.animated)
                {
                    const Material &widest = m_out.materials[animated.material];
                    const TextureSlot *opacity = opacity_slot(widest);
                    animated.opacity_texture = opacity != nullptr ? opacity->texture : NO_TEXTURE;
                    animated.traits =
                        reachable_traits(*m_scene, animated, widest.layer_mask, m_animated.at(animated.material - 1));
                }
            }

            static std::vector<UvSet>
            normal_uvs(const Material &out, std::span<const uint32_t> layer_table, std::span<const UvSet> sets)
            {
                std::vector<UvSet> uvs;
                for (const TextureSlot &normal :
                     { out.normal_texture,
                       layer_params<ClearcoatParams>(out, layer_table, Layer::Clearcoat).normal_texture })
                {
                    if (normal.present())
                    {
                        uvs.push_back(sets[normal.uv_set]);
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

            // Coverage-preserving mips are for masks and apply to the alpha channel, so only one that reads
            // alpha asks for them. The factor scales the texel before the cutoff compares it; past 1
            // no texel covers, and at 0 all do.
            void add_coverage(const Material &out)
            {
                if (out.alpha_class != AlphaClass::Mask &&
                    (out.blend_mode != BlendMode::Transmission || out.coverage != AlphaClass::Mask))
                {
                    return;
                }
                const TextureSlot *opacity = opacity_slot(out);
                const float cutoff = out.alpha_cutoff / out.base_color.w;
                if (opacity != nullptr && opacity_channel(out) == Channel::A && cutoff > 0.0f && cutoff <= 1.0f)
                {
                    m_out.textures[opacity->texture].coverage_cutoffs.push_back(cutoff);
                }
            }

            void add_transmission(const Material &out)
            {
                if (!has_layer(out, Layer::Transmission))
                {
                    return;
                }
                TransmissionFacts &facts = m_out.transmission;
                facts.present = true;
                facts.volume = facts.volume || has_layer(out, Layer::Volume);
                facts.dispersion = facts.dispersion || has_layer(out, Layer::Dispersion);
                const float untextured = out.roughness * std::clamp((2.0f * out.ior) - 2.0f, 0.0f, 1.0f);
                const float texel =
                    out.roughness_texture.present() ? std::min(max_texel_of(out.roughness_texture), 1.0f) : 1.0f;
                facts.max_untextured_blur = std::max(facts.max_untextured_blur, untextured);
                facts.max_blur = std::max(facts.max_blur, untextured * texel);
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
                    TextureSlot *opacity = opacity_slot(material);
                    if (alpha != AlphaClass::Blend || opacity == nullptr || opacity_channel(material) != Channel::A ||
                        !masked[m_out.textures[opacity->texture].image])
                    {
                        continue;
                    }
                    const auto [it, inserted] =
                        split.try_emplace(opacity->texture, static_cast<uint32_t>(m_out.textures.size()));
                    if (inserted)
                    {
                        TextureUse use = m_out.textures[opacity->texture];
                        use.coverage_cutoffs.clear();
                        use.blended = true;
                        m_out.textures.push_back(std::move(use));
                    }
                    opacity->texture = it->second;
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
            std::vector<uint32_t> m_linked;                  // linked_materials
            std::vector<std::vector<UvSet>> m_uv_sets;       // per first linked material, by TextureSlot::uv_set
            std::map<uint32_t, MaterialExtremes> m_animated; // by scene material
            MaterialResult m_out;
            Notes m_notes;
            UvNumbers m_sets; // of the material being prepared
            std::map<std::tuple<TextureUse::Source, uint32_t, uint32_t, float, float, Channel, bool>, uint32_t> m_uses;
            std::map<std::pair<uint32_t, Channel>, AlphaClass> m_coverage;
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

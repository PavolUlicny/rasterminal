#include "src/prep/material_conversion.h"

#include "src/math/linalg.h"
#include "src/prep/material.h"
#include "src/prep/materials.h"
#include "src/scene/material.h"
#include "src/scene/scene.h"

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstdint>
#include <limits>
#include <optional>
#include <string>
#include <string_view>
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

        class Converter
        {
          public:
            Converter(
                const scene::Scene &scene,
                const scene::Material &material,
                SlotSource &slots,
                std::vector<uint32_t> &layers,
                NoteSink *notes
            )
                : m_scene(&scene), m_material(&material), m_slots(&slots), m_layers(&layers), m_notes(notes)
            {
            }

            Material run()
            {
                const scene::Material &material = *m_material;
                Material out;
                out.double_sided = material.sidedness != scene::Sidedness::Single;

                // scene::validate guarantees the model's block; checking it keeps the access safe
                // on its face.
                const scene::TextureRef *color = &material.base_color_texture;
                if (material.model == scene::ShadingModel::SpecularGlossiness && material.specular_glossiness)
                {
                    color = &specular_glossiness(material, *material.specular_glossiness, out);
                }
                else if (material.model == scene::ShadingModel::Phong && material.phong)
                {
                    color = &phong(*material.phong, out);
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
                        metallic_roughness(material, out);
                    }
                }
                out.base_color_texture = slot(*color, Channel::R, true);
                out.opacity_texture = slot(
                    material.opacity_texture, resolve_channel(material.opacity_texture.channel, Channel::Luminance),
                    false
                );

                if (!out.unlit)
                {
                    lighting_slots(material, out);
                }

                classify_alpha(material, *color, out);

                if (material.model == scene::ShadingModel::MetallicRoughness)
                {
                    extensions(material, out);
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
                            note(name, " needs the metallic-roughness model, ignored");
                        }
                    }
                }
                if (!out.unlit)
                {
                    lightmap(material, out);
                }
                return out;
            }

          private:
            // An animated material is converted each frame, without a sink, and must not allocate then.
            void note_without_effect(std::string_view note)
            {
                if (m_notes != nullptr)
                {
                    m_notes->add_without_effect(std::string(note));
                }
            }

            template <class... Parts> void note(const Parts &...parts)
            {
                if (m_notes != nullptr)
                {
                    std::string text;
                    (text.append(parts), ...);
                    m_notes->add(text);
                }
            }

            TextureSlot slot(const scene::TextureRef &ref, Channel channel, bool srgb)
            {
                return m_slots->slot(ref, channel, srgb);
            }

            // Fallbacks are in range, so the range checks below pass them unchanged.
            float finite(float value, float fallback, const char *field)
            {
                if (!std::isfinite(value))
                {
                    note(field, " is not finite, default used");
                    return fallback;
                }
                return value;
            }

            float in_range(float value, float lo, float hi, float fallback, const char *field, const char *range)
            {
                value = finite(value, fallback, field);
                if (value < lo || value > hi)
                {
                    note(field, " outside ", range, ", clamped");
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
                    note(field, " below 0, clamped");
                    return 0.0f;
                }
                return value;
            }

            vec3 unit3(const vec3 &value, const vec3 &fallback, const char *field)
            {
                return { unit(value.x, fallback.x, field), unit(value.y, fallback.y, field),
                         unit(value.z, fallback.z, field) };
            }

            void metallic_roughness(const scene::Material &material, Material &out)
            {
                const scene::Material defaults;
                out.metallic = unit(material.metallic, defaults.metallic, "metallic");
                out.roughness = unit(material.roughness, defaults.roughness, "roughness");
                if (material.metallic_roughness_texture.valid())
                {
                    const scene::TextureRef &packed = material.metallic_roughness_texture;
                    out.metallic_texture = slot(packed, resolve_channel(packed.channel, Channel::B), false);
                    out.roughness_texture = slot(packed, resolve_channel(packed.channel, Channel::G), false);
                }
                else
                {
                    out.metallic_texture = slot(
                        material.metallic_texture, resolve_channel(material.metallic_texture.channel, Channel::R), false
                    );
                    out.roughness_texture = slot(
                        material.roughness_texture, resolve_channel(material.roughness_texture.channel, Channel::R),
                        false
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
                    note(field, " below 1, clamped");
                    return 1.0f;
                }
                return std::min(value, MAX_IOR);
            }

            // Returns the color texture, whose alpha is the opacity source.
            const scene::TextureRef &
            specular_glossiness(const scene::Material &material, const scene::SpecularGlossiness &sg, Material &out)
            {
                const scene::SpecularGlossiness defaults;
                const vec3 diffuse = unit3(sg.diffuse.xyz(), defaults.diffuse.xyz(), "diffuse");
                out.base_color = { diffuse, unit(sg.diffuse.w, defaults.diffuse.w, "diffuse") };
                out.specular_glossiness = true;
                out.metallic = 0.0f;
                out.specular = unit3(sg.specular, defaults.specular, "specular");
                out.roughness = 1.0f - unit(sg.glossiness, defaults.glossiness, "glossiness");
                const scene::TextureRef &packed = sg.specular_glossiness_texture;
                out.specular_texture = slot(packed, Channel::R, true);
                out.glossiness_texture = slot(packed, resolve_channel(packed.channel, Channel::A), false);
                out.ior = ior(material.ior, "ior");
                return sg.diffuse_texture;
            }

            // Returns the color texture, whose alpha is the opacity source.
            const scene::TextureRef &phong(const scene::Phong &phong, Material &out)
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
                if (m_slots->decoded(shininess))
                {
                    TextureUse key;
                    key.source = TextureUse::Source::ShininessToRoughness;
                    key.shininess = exponent;
                    key.channel = resolve_channel(shininess.channel, Channel::R);
                    out.roughness_texture = m_slots->computed(shininess, key);
                    out.roughness = out.roughness_texture.present() ? 1.0f : out.roughness;
                }
                return phong.diffuse_texture;
            }

            // Normal, occlusion and emission, which only lit materials read.
            void lighting_slots(const scene::Material &material, Material &out)
            {
                const scene::TextureRef &normal = material.normal_texture;
                out.normal_texture = slot(normal, Channel::R, false);
                if (out.normal_texture.present())
                {
                    out.normal_texture.scale = finite(normal.scale, 1.0f, "normal scale");
                }
                if (out.normal_texture.present())
                {
                    if (m_slots->decoded(material.bump_texture))
                    {
                        note("has both a normal map and a bump map, bump map ignored");
                    }
                }
                else if (m_slots->decoded(material.bump_texture))
                {
                    TextureUse key;
                    key.source = TextureUse::Source::BumpToNormal;
                    key.bump_scale = finite(material.bump_texture.scale, 1.0f, "bump scale");
                    key.channel = resolve_channel(material.bump_texture.channel, Channel::R);
                    out.normal_texture = m_slots->computed(material.bump_texture, key);
                }

                const scene::TextureRef &occlusion = material.occlusion_texture;
                out.occlusion_texture = slot(occlusion, resolve_channel(occlusion.channel, Channel::R), false);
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
                out.emissive_texture = slot(material.emissive_texture, Channel::R, true);
            }

            // Blocks follow each other in Layer order from layer_offset, so a material adds its
            // layers in that order.
            template <class Params> void add_layer(Material &out, Layer layer, const Params &params)
            {
                const uint32_t bit = 1u << static_cast<uint32_t>(layer);
                if (out.layer_mask == 0)
                {
                    out.layer_offset = static_cast<uint32_t>(m_layers->size());
                }
                out.layer_mask |= bit;
                const auto words = std::bit_cast<std::array<uint32_t, block_words<Params>()>>(params);
                m_layers->insert(m_layers->end(), words.begin(), words.end());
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
                const TextureSlot *opacity = opacity_slot(out);
                if (opacity == nullptr)
                {
                    out.alpha_class = AlphaClass::Opaque;
                    return;
                }
                out.alpha_class = m_slots->coverage(*opacity, opacity_channel(out));
                if (out.alpha_class == AlphaClass::Mask)
                {
                    out.alpha_cutoff = 0.5f;
                }
            }

            void extensions(const scene::Material &material, Material &out)
            {
                specular(material, out);
                iridescence(material, out);
                anisotropy(material, out);
                diffuse_roughness(material, out);
                const bool refracts = transmission(material, out);
                const float through = diffuse_transmission_factor(material);
                if (material.volume)
                {
                    volume(*material.volume, out, refracts, through > 0.0f);
                }
                dispersion(material, out);
                if (material.diffuse_transmission && through > 0.0f)
                {
                    diffuse_transmission(*material.diffuse_transmission, through, out);
                }
                sheen(material, out);
                clearcoat(material, out);
                const std::pair<bool, const char *> ignored[] = {
                    { material.subsurface.has_value(), "subsurface" },
                    { material.thin_walled, "thin walled" },
                };
                for (const auto &[present, name] : ignored)
                {
                    if (present)
                    {
                        note(name, " is not supported yet, ignored");
                    }
                }
            }

            void specular(const scene::Material &material, Material &out)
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
                const TextureSlot color_texture = slot(source.color_texture, Channel::R, true);
                const TextureSlot weight_texture =
                    slot(source.texture, resolve_channel(source.texture.channel, Channel::A), false);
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

            void iridescence(const scene::Material &material, Material &out)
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
                    note("iridescence ior below 1, clamped");
                    params.ior = 1.0f;
                }
                params.thickness_min = non_negative(source.thickness_min, defaults.thickness_min, "film thickness");
                params.thickness_max = non_negative(source.thickness_max, defaults.thickness_max, "film thickness");
                const scene::TextureRef &thickness = source.thickness_texture;
                if (params.thickness_max <= 0.0f && (params.thickness_min <= 0.0f || !m_slots->decoded(thickness)))
                {
                    return;
                }
                params.thickness_texture = slot(thickness, resolve_channel(thickness.channel, Channel::G), false);
                params.factor_texture =
                    slot(source.texture, resolve_channel(source.texture.channel, Channel::R), false);
                add_layer(out, Layer::Iridescence, params);
            }

            void anisotropy(const scene::Material &material, Material &out)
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
                params.texture = slot(source.texture, resolve_channel(source.texture.channel, Channel::B), false);
                const bool directed = source.texture.channel == scene::Channel::Default;
                params.directed = params.texture.present() && directed ? 1 : 0;
                add_layer(out, Layer::Anisotropy, params);
            }

            void diffuse_roughness(const scene::Material &material, Material &out)
            {
                const float roughness = unit(material.diffuse_roughness, 0.0f, "diffuse roughness");
                if (roughness <= 0.0f)
                {
                    return;
                }
                const scene::TextureRef &texture = material.diffuse_roughness_texture;
                add_layer(
                    out, Layer::DiffuseRoughness,
                    DiffuseRoughnessParams{ slot(texture, resolve_channel(texture.channel, Channel::R), false),
                                            roughness }
                );
            }

            // Whether the material lets the background through.
            bool transmission(const scene::Material &material, Material &out)
            {
                const float factor =
                    material.transmission ? unit(material.transmission->factor, 0.0f, "transmission") : 0.0f;
                if (!material.transmission || factor <= 0.0f)
                {
                    return false;
                }
                if (out.alpha_class == AlphaClass::Blend && out.blend_mode != BlendMode::Blend)
                {
                    note("transmission with additive or multiply blending, transmission ignored");
                    return false;
                }
                out.coverage = out.alpha_class;
                out.alpha_class = AlphaClass::Blend;
                out.blend_mode = BlendMode::Transmission;
                const scene::TextureRef &texture = material.transmission->texture;
                add_layer(
                    out, Layer::Transmission,
                    TransmissionParams{ slot(texture, resolve_channel(texture.channel, Channel::R), false), factor }
                );
                return true;
            }

            float diffuse_transmission_factor(const scene::Material &material)
            {
                return material.diffuse_transmission
                           ? unit(material.diffuse_transmission->factor, 0.0f, "diffuse transmission")
                           : 0.0f;
            }

            void diffuse_transmission(const scene::DiffuseTransmission &source, float factor, Material &out)
            {
                const scene::DiffuseTransmission defaults;
                const vec3 color = unit3(source.color, defaults.color, "diffuse transmission color");
                const scene::TextureRef &factors = source.texture;
                add_layer(
                    out, Layer::DiffuseTransmission,
                    DiffuseTransmissionParams{ slot(source.color_texture, Channel::R, true),
                                               slot(factors, resolve_channel(factors.channel, Channel::A), false),
                                               { color.x, color.y, color.z },
                                               factor }
                );
            }

            // Without a thickness the surface is thin, and its attenuation has nothing to act over.
            void volume(const scene::Volume &volume, Material &out, bool refracts, bool diffuse)
            {
                if (!refracts && !diffuse)
                {
                    note_without_effect("volume needs transmission, ignored");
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
                        note("attenuation distance is not positive, infinity used");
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
                        note_without_effect("attenuation without thickness has no effect");
                    }
                    return;
                }
                const scene::TextureRef &texture = volume.thickness_texture;
                add_layer(
                    out, Layer::Volume,
                    VolumeParams{ slot(texture, resolve_channel(texture.channel, Channel::G), false),
                                  thickness,
                                  distance,
                                  { color.x, color.y, color.z } }
                );
                // A boundary of a closed medium: its back faces are the medium's far side, which the
                // thickness already stands for.
                out.double_sided = false;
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
                    note_without_effect("dispersion needs transmission, thickness and an ior above 1, ignored");
                    return;
                }
                add_layer(out, Layer::Dispersion, DispersionParams{ strength });
            }

            void sheen(const scene::Material &material, Material &out)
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
                    SheenParams{ slot(source.color_texture, Channel::R, true),
                                 slot(roughnesses, resolve_channel(roughnesses.channel, Channel::A), false),
                                 { color.x, color.y, color.z },
                                 unit(source.roughness, defaults.roughness, "sheen roughness") }
                );
            }

            void clearcoat(const scene::Material &material, Material &out)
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
                params.factor_texture = slot(factors, resolve_channel(factors.channel, Channel::R), false);
                params.roughness_texture = slot(roughnesses, resolve_channel(roughnesses.channel, Channel::G), false);
                params.normal_texture = slot(source.normal_texture, Channel::R, false);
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

            void lightmap(const scene::Material &material, Material &out)
            {
                const TextureSlot texture = slot(material.lightmap_texture, Channel::R, true);
                if (texture.present())
                {
                    add_layer(out, Layer::Lightmap, LightmapParams{ texture });
                }
            }

            const scene::Scene *m_scene;
            const scene::Material *m_material;
            SlotSource *m_slots;
            std::vector<uint32_t> *m_layers;
            NoteSink *m_notes;
        };
    } // namespace

    Material convert_material(
        const scene::Scene &scene,
        const scene::Material &material,
        SlotSource &slots,
        std::vector<uint32_t> &layers,
        NoteSink *notes
    )
    {
        return Converter(scene, material, slots, layers, notes).run();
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

    Channel opacity_channel(const Material &material) noexcept
    {
        return material.opacity_source == OpacitySource::ColorAlpha
                   ? Channel::A
                   : static_cast<Channel>(material.opacity_texture.channel);
    }
} // namespace prep

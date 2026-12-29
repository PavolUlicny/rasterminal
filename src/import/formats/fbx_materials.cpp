#include "src/import/formats/fbx_materials.h"

#include "src/import/context.h"
#include "src/import/diagnostics.h"
#include "src/import/formats/fbx_props.h"
#include "src/import/images.h"
#include "src/import/resources.h"
#include "src/math/linalg.h"
#include "src/scene/image.h"
#include "src/scene/material.h"
#include "src/scene/scene.h"
#include "src/scene/types.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <map>
#include <optional>
#include <string>
#include <utility>
#include <vector>

#include "ufbx.h"

// NOLINTBEGIN(cppcoreguidelines-pro-type-union-access) ufbx public structs store fields in anonymous unions

namespace importer::fbx
{
    namespace
    {
        // ufbx leaves a map's value at zero when it has none, so every read goes through one of
        // these. Values are cast to float as stored; the bake clamps.
        float map_value(const ufbx_material_map &map, float fallback) noexcept
        {
            return map.has_value ? static_cast<float>(map.value_real) : fallback;
        }

        // Only glTF can author ior 0; here a non-positive value means unset.
        float ior_value(const ufbx_material_map &map, float fallback) noexcept
        {
            const float ior = map_value(map, fallback);
            return ior > 0.0f ? ior : fallback;
        }

        vec3 map_value(const ufbx_material_map &map, vec3 fallback) noexcept
        {
            if (!map.has_value)
            {
                return fallback;
            }
            return {
                static_cast<float>(map.value_vec3.x),
                static_cast<float>(map.value_vec3.y),
                static_cast<float>(map.value_vec3.z),
            };
        }

        // Maya multiplies TransparencyFactor with TransparentColor, so an opaque material has factor
        // 1 and a black color. Blender writes the diffuse color there and means the factor alone.
        // Both state the result as Opacity, which Blender's old ASCII exporter rounds to one decimal.
        std::optional<float> stated_opacity(const ufbx_material &m) noexcept
        {
            if (m.element.scene->metadata.exporter == UFBX_EXPORTER_BLENDER_ASCII)
            {
                return std::nullopt;
            }
            // The file's defaults can state one too, which would hide a TransparencyFactor of the
            // material's own.
            ufbx_props own = m.props;
            own.defaults = nullptr;
            const ufbx_prop *prop = ufbx_find_prop(&own, "Opacity");
            return prop != nullptr ? std::optional<float>(static_cast<float>(prop->value_real)) : std::nullopt;
        }

        bool connected(const ufbx_material_map &map) noexcept
        {
            return map.texture != nullptr && map.texture_enabled;
        }

        // Whether TextureRefs::read binds the map: a layered or procedural texture needs a file
        // texture under it.
        bool binds(const ufbx_material_map &map) noexcept
        {
            return connected(map) && (map.texture->type == UFBX_TEXTURE_FILE || map.texture->file_textures.count > 0);
        }

        // The factor a texture multiplies, for a map whose texture the scene does not keep. A
        // bound FBX texture replaces its property's value, so the factor is then neutral;
        // exporters leave stale values beside the map (Blender a black emission color, 3ds Max a
        // zero emission weight). A map that does not bind leaves the authored value.
        // TextureRefs::factor does the same for a map whose texture the scene keeps.
        float factor(const ufbx_material_map &map, float fallback) noexcept
        {
            return binds(map) ? 1.0f : map_value(map, fallback);
        }

        vec3 factor(const ufbx_material_map &map, vec3 fallback) noexcept
        {
            return binds(map) ? vec3{ 1.0f, 1.0f, 1.0f } : map_value(map, fallback);
        }

        // 3ds Max stores glossiness in a roughness parameter when its roughness_inv (Physical)
        // or useGlossiness (PBR) toggle is on; ufbx then moves the value and map to the
        // glossiness slot. A glossiness map would need inverting, which a TextureRef cannot
        // state, so it is dropped and the authored value stays.
        float roughness_value(
            const ufbx_material_map &roughness, const ufbx_material_map &glossiness, bool inverted, float fallback
        ) noexcept
        {
            return inverted ? 1.0f - map_value(glossiness, 1.0f - fallback) : map_value(roughness, fallback);
        }

        float neutral(float /*value*/) noexcept
        {
            return 1.0f;
        }

        vec3 neutral(vec3 /*value*/) noexcept
        {
            return { 1.0f, 1.0f, 1.0f };
        }

        // The Standard Surface materials, whose parameters ufbx lists under two names.
        bool standard_surface(const ufbx_material &m) noexcept
        {
            return m.shader_type == UFBX_SHADER_OSL_STANDARD_SURFACE ||
                   m.shader_type == UFBX_SHADER_ARNOLD_STANDARD_SURFACE;
        }

        // A feature weight is in use when it is positive or a map drives it.
        bool used(const ufbx_material_map &map) noexcept
        {
            return map_value(map, 0.0f) > 0.0f || connected(map);
        }

        const char *texture_kind(ufbx_texture_type type) noexcept
        {
            switch (type)
            {
            case UFBX_TEXTURE_LAYERED:
                return "layered";
            case UFBX_TEXTURE_PROCEDURAL:
                return "procedural";
            case UFBX_TEXTURE_SHADER:
                return "shader";
            default:
                return "file";
            }
        }

        scene::Wrap wrap_mode(ufbx_wrap_mode mode) noexcept
        {
            return mode == UFBX_WRAP_CLAMP ? scene::Wrap::ClampToEdge : scene::Wrap::Repeat;
        }

        // Reads the material maps' texture references, reporting each note once per texture.
        class TextureRefs
        {
          public:
            TextureRefs(const ufbx_scene &fbx, ImportContext &ctx)
                : ctx_(&ctx), substituted_(fbx.textures.count, false), sheared_(fbx.textures.count, false),
                  nonfinite_(fbx.textures.count, false)
            {
            }

            // The material the factors below belong to.
            void start_material(uint32_t material) noexcept { material_ = material; }

            // Registers `restore` to run if the image of `texture`, a bound map, does not
            // decode.
            void replaced(const scene::TextureRef &texture, std::function<void(scene::Material &)> restore)
            {
                ctx_->replaced_factors.push_back({ material_, texture.texture, std::move(restore) });
            }

            // The factor beside `texture`, times `weight`. A bound FBX texture replaces its
            // property's value, so the factor is neutral beside it, and `set(material, value)`
            // puts the authored value back if the texture's image does not decode.
            template <class T, class Set>
            [[nodiscard]] T factor(const scene::TextureRef &texture, T authored, Set set, float weight = 1.0f)
            {
                const T value = authored * weight;
                if (!texture.valid())
                {
                    return value;
                }
                replaced(texture, [value, set](scene::Material &material) { set(material, value); });
                return neutral(authored) * weight;
            }

            [[nodiscard]] scene::TextureRef read(const ufbx_material_map &map)
            {
                scene::TextureRef result;
                const ufbx_texture *texture = map.texture;
                if (texture == nullptr || !map.texture_enabled)
                {
                    return result;
                }

                const ufbx_texture *file = texture;
                if (texture->type != UFBX_TEXTURE_FILE)
                {
                    if (texture->file_textures.count == 0)
                    {
                        note_once(
                            substituted_, *texture,
                            "texture '" + text(texture->name) + "': " + texture_kind(texture->type) +
                                " texture without a file texture, skipped"
                        );
                        return result;
                    }
                    file = texture->file_textures.data[0];
                    note_once(
                        substituted_, *texture,
                        "texture '" + text(texture->name) + "': " + texture_kind(texture->type) +
                            " texture, using its first file texture '" + text(file->name) + "'"
                    );
                }

                result.texture = file->typed_id;
                result.uv_set = 0;
                result.uv_set_name = text(file->uv_set);
                if (file->has_uv_transform)
                {
                    result.transform = uv_transform(*file);
                }
                return result;
            }

            // A map on a scalar property. FBX states no source channel for it, so the slot reads
            // luminance, which a grayscale map gives whatever channel the slot documents.
            [[nodiscard]] scene::TextureRef read_scalar(const ufbx_material_map &map)
            {
                scene::TextureRef result = read(map);
                if (result.valid())
                {
                    result.channel = scene::Channel::Luminance;
                }
                return result;
            }

          private:
            // Scene validation rejects a non-finite transform, which would fail the whole
            // import, so the transform is dropped with a note naming the texture instead.
            [[nodiscard]] std::optional<scene::UvTransform> uv_transform(const ufbx_texture &file)
            {
                const ufbx_matrix &m = file.uv_to_texture;
                const double a = m.m00;
                const double b = -m.m01;
                const double c = -m.m10;
                const double d = m.m11;
                // [[a, b], [c, d]], the ufbx matrix with the v axis flipped on both sides (the
                // scene's UVs are v-up, KHR_texture_transform's coordinates are top-left), is
                // KHR_texture_transform's linear part [[cos r, sin r], [-sin r, cos r]] *
                // diag(sx, sy): column 0 gives sx and r, column 1 projected onto (sin r, cos r)
                // gives sy.
                const double rotation = std::atan2(-c, a);
                const double scale_y = (b * std::sin(rotation)) + (d * std::cos(rotation));
                scene::UvTransform result;
                result.offset = { static_cast<float>(m.m01 + m.m03), static_cast<float>(1.0 - m.m11 - m.m13) };
                result.rotation = static_cast<float>(rotation);
                result.scale = { static_cast<float>(std::hypot(a, c)), static_cast<float>(scale_y) };
                if (!std::isfinite(result.offset.x) || !std::isfinite(result.offset.y) ||
                    !std::isfinite(result.rotation) || !std::isfinite(result.scale.x) || !std::isfinite(result.scale.y))
                {
                    const char *property = nonfinite_property(file);
                    note_once(
                        nonfinite_, file,
                        "texture '" + text(file.name) + "': " +
                            (property != nullptr ? std::string(property) + " is not finite, UV transform dropped"
                                                 : std::string("UV transform is not finite, dropped"))
                    );
                    return std::nullopt;
                }
                const double residual =
                    std::fabs(b - (scale_y * std::sin(rotation))) + std::fabs(d - (scale_y * std::cos(rotation)));
                if (residual > 1e-6 * std::max(1.0, std::fabs(scale_y)))
                {
                    note_once(sheared_, file, "texture '" + text(file.name) + "': UV transform has shear, dropped");
                }
                return result;
            }

            // The authored property ufbx composed the transform from, or nullptr when only the
            // composition overflowed.
            static const char *nonfinite_property(const ufbx_texture &file)
            {
                static constexpr std::array<const char *, 5> kProperties = { "Translation", "Rotation", "Scaling",
                                                                             "TextureRotationPivot",
                                                                             "TextureScalingPivot" };
                for (const char *name : kProperties)
                {
                    const ufbx_prop *prop = ufbx_find_prop(&file.props, name);
                    if (prop != nullptr && !(std::isfinite(prop->value_vec3.x) && std::isfinite(prop->value_vec3.y) &&
                                             std::isfinite(prop->value_vec3.z)))
                    {
                        return name;
                    }
                }
                return nullptr;
            }

            void note_once(std::vector<bool> &seen, const ufbx_texture &texture, std::string message)
            {
                if (!seen[texture.typed_id])
                {
                    seen[texture.typed_id] = true;
                    ctx_->diagnostics.note(std::move(message));
                }
            }

            ImportContext *ctx_;
            uint32_t material_ = 0;
            std::vector<bool> substituted_;
            std::vector<bool> sheared_;
            std::vector<bool> nonfinite_;
        };

        // One image per texture file, in ufbx order: embedded content when it has any, else the
        // first filename that resolves, else the first filename kept as a missing slot.
        std::vector<uint32_t> read_images(const ufbx_scene &fbx, ImportContext &ctx, scene::Scene &out)
        {
            std::vector<uint32_t> images(fbx.texture_files.count, scene::NONE);
            for (size_t i = 0; i < fbx.texture_files.count; i++)
            {
                const ufbx_texture_file &file = fbx.texture_files.data[i];

                if (file.content.size > 0)
                {
                    const auto *begin = static_cast<const uint8_t *>(file.content.data);
                    std::vector<uint8_t> bytes(begin, begin + file.content.size);
                    std::string uri = text(file.relative_filename);
                    if (uri.empty())
                    {
                        uri = text(file.absolute_filename);
                    }
                    images[i] = add_image_bytes(out, std::move(bytes), std::move(uri), "");
                    continue;
                }

                std::vector<std::string> candidates;
                const std::string relative = text(file.relative_filename);
                const std::string absolute = text(file.absolute_filename);
                if (!relative.empty())
                {
                    candidates.push_back(relative);
                }
                if (!absolute.empty() && absolute != relative)
                {
                    candidates.push_back(absolute);
                }
                if (candidates.empty())
                {
                    continue;
                }

                const std::string *registered = nullptr;
                for (const std::string &candidate : candidates)
                {
                    // The fallback note must come once, from add_image_file, so this probe's
                    // diagnostics are thrown away.
                    Diagnostics scratch;
                    if (!ctx.resources.resolve(candidate, scratch).empty())
                    {
                        registered = &candidate;
                        break;
                    }
                }
                if (registered == nullptr)
                {
                    registered = &candidates.front();
                }
                images[i] = add_image_file(ctx, out, *registered);
            }
            return images;
        }

        void read_textures(const ufbx_scene &fbx, const std::vector<uint32_t> &file_images, scene::Scene &out)
        {
            out.textures.resize(fbx.textures.count);
            std::map<std::pair<scene::Wrap, scene::Wrap>, uint32_t> samplers;
            for (size_t i = 0; i < fbx.textures.count; i++)
            {
                const ufbx_texture &texture = *fbx.textures.data[i];
                scene::Texture &target = out.textures[i];
                target.name = text(texture.name);
                target.extras.properties = properties(texture.props, true);
                if (!texture.has_file)
                {
                    continue;
                }

                target.image = file_images[texture.file_index];
                const std::pair<scene::Wrap, scene::Wrap> wraps{ wrap_mode(texture.wrap_u), wrap_mode(texture.wrap_v) };
                const auto found = samplers.find(wraps);
                if (found != samplers.end())
                {
                    target.sampler = found->second;
                    continue;
                }
                scene::Sampler sampler;
                sampler.wrap_s = wraps.first;
                sampler.wrap_t = wraps.second;
                const auto index = static_cast<uint32_t>(out.samplers.size());
                out.samplers.push_back(std::move(sampler));
                samplers.emplace(wraps, index);
                target.sampler = index;
            }
        }

        void read_phong(const ufbx_material &m, float opacity, TextureRefs &refs, scene::Material &out)
        {
            scene::Phong phong;
            phong.diffuse_texture = refs.read(m.fbx.diffuse_color);
            phong.ambient_texture = refs.read(m.fbx.ambient_color);
            phong.specular_texture = refs.read(m.fbx.specular_color);
            phong.shininess_texture = refs.read_scalar(m.fbx.specular_exponent);
            phong.reflection_texture = refs.read(m.fbx.reflection_color);
            const float diffuse_weight = map_value(m.fbx.diffuse_factor, 1.0f);
            phong.diffuse = refs.factor(
                phong.diffuse_texture, map_value(m.fbx.diffuse_color, { 0.8f, 0.8f, 0.8f }),
                [](scene::Material &material, vec3 value) { material.phong.value().diffuse = value; }, diffuse_weight
            );
            const float ambient_weight = map_value(m.fbx.ambient_factor, 1.0f);
            phong.ambient = refs.factor(
                phong.ambient_texture, map_value(m.fbx.ambient_color, vec3{}),
                [](scene::Material &material, vec3 value) { material.phong.value().ambient = value; }, ambient_weight
            );
            const float specular_weight = map_value(m.fbx.specular_factor, 1.0f);
            phong.specular = refs.factor(
                phong.specular_texture, map_value(m.fbx.specular_color, vec3{}),
                [](scene::Material &material, vec3 value) { material.phong.value().specular = value; }, specular_weight
            );
            phong.shininess = map_value(m.fbx.specular_exponent, 0.0f);
            phong.opacity = opacity;
            phong.reflective = refs.factor(
                phong.reflection_texture, map_value(m.fbx.reflection_color, vec3{}),
                [](scene::Material &material, vec3 value) { material.phong.value().reflective = value; }
            );
            phong.reflectivity = map_value(m.fbx.reflection_factor, 0.0f);
            out.phong = std::move(phong);
        }

        // The extension blocks below exist only when the file used the feature, so their factor
        // conditions are checked here and not at the call site.
        void read_specular(const ufbx_material &m, TextureRefs &refs, scene::Material &out)
        {
            // 3ds Max stores the values of a specular block that is switched off, and of a Physical
            // Material's in Standard mode, which hides them.
            if (m.features.specular.is_explicit && !m.features.specular.enabled)
            {
                return;
            }
            if (!m.pbr.specular_factor.has_value && !m.pbr.specular_color.has_value &&
                !connected(m.pbr.specular_factor) && !connected(m.pbr.specular_color))
            {
                return;
            }
            scene::Specular block;
            block.texture = refs.read_scalar(m.pbr.specular_factor);
            block.factor = refs.factor(
                block.texture, map_value(m.pbr.specular_factor, 1.0f),
                [](scene::Material &material, float value) { material.specular.value().factor = value; }
            );
            block.color_texture = refs.read(m.pbr.specular_color);
            block.color = refs.factor(
                block.color_texture, map_value(m.pbr.specular_color, { 1.0f, 1.0f, 1.0f }),
                [](scene::Material &material, vec3 value) { material.specular.value().color = value; }
            );
            out.specular = std::move(block);
        }

        // The 3ds Max PBR Spec/Gloss material. Its glossiness map, or a roughness map in
        // roughness mode, has no slot: the combined texture reads glossiness from the specular
        // map's alpha, which Max ignores. The specular map still goes there, as only an RGBA
        // map is read wrong, and whether it has alpha is not known before decoding.
        void
        read_specular_glossiness(const ufbx_material &m, TextureRefs &refs, ImportContext &ctx, scene::Material &out)
        {
            scene::SpecularGlossiness block;
            block.diffuse = out.base_color;
            block.diffuse_texture = out.base_color_texture;
            block.specular_glossiness_texture = refs.read(m.pbr.specular_color);
            block.specular = refs.factor(
                block.specular_glossiness_texture, map_value(m.pbr.specular_color, { 1.0f, 1.0f, 1.0f }),
                [](scene::Material &material, vec3 value) { material.specular_glossiness.value().specular = value; }
            );
            if (block.specular_glossiness_texture.valid())
            {
                ctx.diagnostics.note(
                    "material '" + out.name + "': specular texture alpha, if any, is read as glossiness"
                );
            }
            // read_material already notes a dropped glossiness map.
            if (m.features.roughness_as_glossiness.enabled)
            {
                block.glossiness = map_value(m.pbr.glossiness, 0.5f);
            }
            else
            {
                block.glossiness = 1.0f - map_value(m.pbr.roughness, 0.5f);
                if (connected(m.pbr.roughness))
                {
                    ctx.diagnostics.note(
                        "material '" + out.name +
                        "': roughness texture is not supported in specular-glossiness mode, dropped"
                    );
                }
            }
            out.specular_glossiness = std::move(block);
        }

        void read_clearcoat(const ufbx_material &m, TextureRefs &refs, scene::Material &out)
        {
            if (!m.features.coat.enabled || !used(m.pbr.coat_factor))
            {
                return;
            }
            scene::Clearcoat block;
            block.texture = refs.read_scalar(m.pbr.coat_factor);
            block.factor = refs.factor(
                block.texture, map_value(m.pbr.coat_factor, 0.0f),
                [](scene::Material &material, float value) { material.clearcoat.value().factor = value; }
            );
            block.roughness_texture = refs.read_scalar(m.pbr.coat_roughness);
            block.roughness = refs.factor(
                block.roughness_texture,
                roughness_value(
                    m.pbr.coat_roughness, m.pbr.coat_glossiness, m.features.coat_roughness_as_glossiness.enabled, 0.0f
                ),
                [](scene::Material &material, float value) { material.clearcoat.value().roughness = value; }
            );
            block.normal_texture = refs.read(m.pbr.coat_normal);
            block.color = factor(m.pbr.coat_color, { 1.0f, 1.0f, 1.0f });
            block.ior = ior_value(m.pbr.coat_ior, 1.5f);
            out.clearcoat = std::move(block);
        }

        void read_sheen(const ufbx_material &m, TextureRefs &refs, ImportContext &ctx, scene::Material &out)
        {
            // The 3ds Max glTF material has no sheen weight, as glTF has none: enableSheen alone switches it
            // on, at full weight. For the others ufbx has the feature on by default, which says nothing.
            const bool weightless = m.shader_type == UFBX_SHADER_GLTF_MATERIAL && m.features.sheen.enabled;
            if (!weightless && !used(m.pbr.sheen_factor))
            {
                return;
            }
            if (connected(m.pbr.sheen_factor))
            {
                ctx.diagnostics.note("material '" + text(m.name) + "': sheen weight texture is not supported, dropped");
            }
            const float weight = weightless ? 1.0f : map_value(m.pbr.sheen_factor, 0.0f);
            scene::Sheen block;
            block.color_texture = refs.read(m.pbr.sheen_color);
            const vec3 color = map_value(m.pbr.sheen_color, { 1.0f, 1.0f, 1.0f });
            block.color = color * weight;
            if (block.color_texture.valid())
            {
                block.color = vec3{ 1.0f, 1.0f, 1.0f } * weight;
                const vec3 authored = color * weight;
                refs.replaced(
                    block.color_texture,
                    [authored](scene::Material &material) { material.sheen.value().color = authored; }
                );
            }
            if (m.shader_type == UFBX_SHADER_GLTF_MATERIAL)
            {
                block.roughness_texture = refs.read_scalar(m.pbr.sheen_roughness);
                block.roughness = refs.factor(
                    block.roughness_texture, map_value(m.pbr.sheen_roughness, 0.0f),
                    [](scene::Material &material, float value) { material.sheen.value().roughness = value; }
                );
            }
            else
            {
                // Standard Surface and OpenPBR state the lobe's alpha, which glTF squares its roughness
                // for. No TextureRef states a square root, so a map is dropped.
                const float alpha = map_value(m.pbr.sheen_roughness, 0.3f);
                block.roughness = alpha > 0.0f ? std::sqrt(alpha) : alpha;
                if (connected(m.pbr.sheen_roughness))
                {
                    ctx.diagnostics.note(
                        "material '" + text(m.name) + "': sheen roughness texture is not supported, dropped"
                    );
                }
            }
            out.sheen = std::move(block);
        }

        void read_transmission(const ufbx_material &m, TextureRefs &refs, scene::Material &out)
        {
            if (!used(m.pbr.transmission_factor))
            {
                return;
            }
            scene::Transmission block;
            block.texture = refs.read_scalar(m.pbr.transmission_factor);
            block.factor = refs.factor(
                block.texture, map_value(m.pbr.transmission_factor, 0.0f),
                [](scene::Material &material, float value) { material.transmission.value().factor = value; }
            );
            out.transmission = std::move(block);

            if (map_value(m.pbr.transmission_depth, 0.0f) <= 0.0f)
            {
                return;
            }
            scene::Volume volume;
            volume.attenuation_distance = map_value(m.pbr.transmission_depth, 0.0f);
            volume.attenuation_color = map_value(m.pbr.transmission_color, { 1.0f, 1.0f, 1.0f });
            out.volume = std::move(volume);
        }

        void read_subsurface(const ufbx_material &m, TextureRefs &refs, scene::Material &out)
        {
            if (!used(m.pbr.subsurface_factor))
            {
                return;
            }
            scene::Subsurface block;
            block.texture = refs.read_scalar(m.pbr.subsurface_factor);
            block.factor = refs.factor(
                block.texture, map_value(m.pbr.subsurface_factor, 0.0f),
                [](scene::Material &material, float value) { material.subsurface.value().factor = value; }
            );
            block.color_texture = refs.read(m.pbr.subsurface_color);
            block.color = refs.factor(
                block.color_texture, map_value(m.pbr.subsurface_color, { 1.0f, 1.0f, 1.0f }),
                [](scene::Material &material, vec3 value) { material.subsurface.value().color = value; }
            );
            block.radius = map_value(m.pbr.subsurface_radius, { 1.0f, 1.0f, 1.0f });
            block.scale = map_value(m.pbr.subsurface_scale, 1.0f);
            block.anisotropy = map_value(m.pbr.subsurface_anisotropy, 0.0f);
            out.subsurface = std::move(block);
        }

        void read_iridescence(const ufbx_material &m, TextureRefs &refs, ImportContext &ctx, scene::Material &out)
        {
            if (standard_surface(m))
            {
                // Standard Surface has no film weight: the thickness alone, in nanometers, switches the
                // film on. A map replaces it with texels of at most 1 nm, a film too thin to see, so it is
                // dropped.
                if (connected(m.pbr.thin_film_thickness))
                {
                    ctx.diagnostics.note(
                        "material '" + text(m.name) + "': thin film thickness texture is not supported, dropped"
                    );
                }
                const float thickness = map_value(m.pbr.thin_film_thickness, 0.0f);
                if (thickness > 0.0f)
                {
                    scene::Iridescence block;
                    block.factor = 1.0f;
                    block.ior = ior_value(m.pbr.thin_film_ior, 1.5f);
                    block.thickness_min = thickness;
                    block.thickness_max = thickness;
                    out.iridescence = std::move(block);
                }
                return;
            }
            if (!used(m.pbr.thin_film_factor))
            {
                return;
            }
            scene::Iridescence block;
            block.texture = refs.read_scalar(m.pbr.thin_film_factor);
            block.factor = refs.factor(
                block.texture, map_value(m.pbr.thin_film_factor, 0.0f),
                [](scene::Material &material, float value) { material.iridescence.value().factor = value; }
            );
            block.ior = ior_value(m.pbr.thin_film_ior, 1.4f);
            // OpenPBR states one thickness, in micrometers; glTF's min and max, in nanometers, collapse
            // onto it. A map replaces the value, so its texels are the thickness itself, which
            // glTF's mix(min, max, texel) gives with min 0 and max one micrometer.
            constexpr float kMicrometer = 1000.0f;
            block.thickness_texture = refs.read_scalar(m.pbr.thin_film_thickness);
            const float thickness = map_value(m.pbr.thin_film_thickness, 0.5f) * kMicrometer;
            block.thickness_min = block.thickness_texture.valid() ? 0.0f : thickness;
            block.thickness_max = block.thickness_texture.valid() ? kMicrometer : thickness;
            if (block.thickness_texture.valid())
            {
                refs.replaced(
                    block.thickness_texture,
                    [thickness](scene::Material &material)
                    {
                        scene::Iridescence &restored = material.iridescence.value();
                        restored.thickness_min = thickness;
                        restored.thickness_max = thickness;
                    }
                );
            }
            out.iridescence = std::move(block);
        }

        void read_anisotropy(const ufbx_material &m, TextureRefs &refs, ImportContext &ctx, scene::Material &out)
        {
            const ufbx_material_map &map = m.pbr.specular_anisotropy;
            scene::Anisotropy block;
            // Rotations are in turns; the scene wants radians.
            float turns = map_value(m.pbr.specular_rotation, 0.0f);
            if (m.shader_type == UFBX_SHADER_3DS_MAX_PHYSICAL_MATERIAL)
            {
                // The ratio of the roughness along U to the one along V, where 1 is none. The lobe
                // stretches along the rougher axis, so below 1 along V. A map would need inverting.
                if (connected(map))
                {
                    ctx.diagnostics.note(
                        "material '" + text(m.name) + "': anisotropy texture is not supported, dropped"
                    );
                }
                const float ratio = map_value(map, 1.0f);
                if (ratio == 1.0f)
                {
                    return;
                }
                block.strength = ratio < 1.0f ? 1.0f - ratio : 1.0f - (1.0f / ratio);
                turns += ratio < 1.0f ? 0.25f : 0.0f;
            }
            else
            {
                if (!used(map))
                {
                    return;
                }
                block.texture = refs.read_scalar(map);
                block.strength = refs.factor(
                    block.texture, map_value(map, 0.0f),
                    [](scene::Material &material, float value) { material.anisotropy.value().strength = value; }
                );
            }
            if (connected(m.pbr.specular_rotation))
            {
                ctx.diagnostics.note(
                    "material '" + text(m.name) + "': anisotropy rotation texture is not supported, dropped"
                );
            }
            constexpr float kTurnRadians = 6.283185307179586476925286766559f;
            block.rotation = turns * kTurnRadians;
            block.rule = m.shader_type == UFBX_SHADER_OPENPBR_MATERIAL ? scene::AnisotropyRule::OpenPbr
                                                                       : scene::AnisotropyRule::StandardSurface;
            out.anisotropy = std::move(block);
        }

        void read_material(const ufbx_material &m, TextureRefs &refs, ImportContext &ctx, scene::Material &out)
        {
            out.name = text(m.name);
            out.extras.properties = properties(m.props, true);

            if (m.features.unlit.enabled)
            {
                out.model = scene::ShadingModel::Unlit;
            }
            else if (m.shader_type == UFBX_SHADER_3DS_MAX_PBR_SPEC_GLOSS)
            {
                out.model = scene::ShadingModel::SpecularGlossiness;
            }
            else if (m.features.pbr.enabled)
            {
                out.model = scene::ShadingModel::MetallicRoughness;
            }
            else
            {
                out.model = scene::ShadingModel::Phong;
            }
            // Only the 3ds Max glTF material has a sidedness property; ufbx marks it explicit
            // when the file has it.
            if (m.features.double_sided.is_explicit)
            {
                out.sidedness = m.features.double_sided.enabled ? scene::Sidedness::Double : scene::Sidedness::Single;
            }
            out.thin_walled = m.features.thin_walled.enabled;

            // Blender connects its alpha map to TransparencyFactor without inverting it, and
            // Assimp reads maps on both transparency properties as opacity, so they are read as
            // opacity whatever the property's name says. Maya's transparency is the opposite,
            // and the file does not tell the two apart.
            const ufbx_material_map *opacity_map = &m.pbr.opacity;
            out.opacity_texture = refs.read_scalar(m.pbr.opacity);
            if (!out.opacity_texture.valid())
            {
                opacity_map = &m.fbx.transparency_color;
                out.opacity_texture = refs.read_scalar(m.fbx.transparency_color);
            }
            if (!out.opacity_texture.valid())
            {
                opacity_map = &m.fbx.transparency_factor;
                out.opacity_texture = refs.read_scalar(m.fbx.transparency_factor);
            }

            float authored_opacity = 1.0f;
            const ufbx_material_map *authored_map = nullptr;
            if (m.pbr.opacity.has_value)
            {
                authored_opacity = map_value(m.pbr.opacity, 1.0f);
                authored_map = &m.pbr.opacity;
            }
            else if (const std::optional<float> stated = stated_opacity(m))
            {
                authored_opacity = *stated;
                authored_map = &m.fbx.transparency_factor;
            }
            else if (m.fbx.transparency_factor.has_value)
            {
                authored_opacity = 1.0f - map_value(m.fbx.transparency_factor, 0.0f);
                authored_map = &m.fbx.transparency_factor;
            }
            // The map replaces the opacity value, whose factor is then neutral. A map on
            // TransparentColor gives none back, since only some exporters mean opacity by that
            // color. A Phong material with an opacity map cuts out rather than blends, so a
            // restore also blends.
            const float opacity = out.opacity_texture.valid() ? 1.0f : authored_opacity;
            if (out.opacity_texture.valid() && opacity_map == authored_map && authored_opacity < 1.0f)
            {
                refs.replaced(
                    out.opacity_texture,
                    [authored_opacity](scene::Material &material)
                    {
                        material.base_color.w = authored_opacity;
                        if (material.phong.has_value())
                        {
                            material.phong->opacity = authored_opacity;
                        }
                        if (material.specular_glossiness.has_value())
                        {
                            material.specular_glossiness->diffuse.w = authored_opacity;
                        }
                        material.alpha_mode = scene::AlphaMode::Blend;
                    }
                );
            }

            out.emissive_texture = refs.read(m.pbr.emission_color);
            out.emissive = refs.factor(
                out.emissive_texture, map_value(m.pbr.emission_color, vec3{}),
                [](scene::Material &material, vec3 value) { material.emissive = value; }
            );
            out.emissive_strength = factor(m.pbr.emission_factor, 1.0f);
            // The weight's own map never reaches the scene. When it is the emission map, a failed
            // image takes the weight's value back as well.
            if (binds(m.pbr.emission_factor) && m.pbr.emission_factor.texture == m.pbr.emission_color.texture &&
                out.emissive_texture.valid())
            {
                refs.replaced(
                    out.emissive_texture, [strength = map_value(m.pbr.emission_factor, 1.0f)](scene::Material &material)
                    { material.emissive_strength = strength; }
                );
            }

            out.base_color_texture = refs.read(m.pbr.base_color);
            const float base_weight = map_value(m.pbr.base_factor, 1.0f);
            const vec3 base_authored = map_value(m.pbr.base_color, { 1.0f, 1.0f, 1.0f }) * base_weight;
            vec3 base = base_authored;
            if (out.base_color_texture.valid())
            {
                base = vec3{ 1.0f, 1.0f, 1.0f } * base_weight;
                // The specular-glossiness block copies the base color, so the restore sets both.
                refs.replaced(
                    out.base_color_texture,
                    [base_authored](scene::Material &material)
                    {
                        material.base_color = { base_authored.x, base_authored.y, base_authored.z,
                                                material.base_color.w };
                        if (material.specular_glossiness.has_value())
                        {
                            vec4 &diffuse = material.specular_glossiness->diffuse;
                            diffuse = { base_authored.x, base_authored.y, base_authored.z, diffuse.w };
                        }
                    }
                );
            }
            out.base_color = { base.x, base.y, base.z, opacity };
            // FBX states no metallic or roughness defaults: classic materials are dielectric,
            // and 0.5 is the roughness the renderer would fall back to.
            out.metallic_texture = refs.read_scalar(m.pbr.metalness);
            out.metallic = refs.factor(
                out.metallic_texture, map_value(m.pbr.metalness, 0.0f),
                [](scene::Material &material, float value) { material.metallic = value; }
            );
            out.roughness_texture = refs.read_scalar(m.pbr.roughness);
            out.roughness = refs.factor(
                out.roughness_texture,
                roughness_value(m.pbr.roughness, m.pbr.glossiness, m.features.roughness_as_glossiness.enabled, 0.5f),
                [](scene::Material &material, float value) { material.roughness = value; }
            );
            if ((m.features.roughness_as_glossiness.enabled && connected(m.pbr.glossiness)) ||
                (m.features.coat_roughness_as_glossiness.enabled && connected(m.pbr.coat_glossiness)))
            {
                ctx.diagnostics.note("material '" + out.name + "': glossiness texture is not supported, dropped");
            }
            out.normal_texture = refs.read(m.pbr.normal_map);
            if (!out.normal_texture.valid())
            {
                out.normal_texture = refs.read(m.fbx.normal_map);
            }
            out.bump_texture = refs.read_scalar(m.fbx.bump);
            out.bump_texture.scale = map_value(m.fbx.bump_factor, 1.0f);
            out.displacement_texture = refs.read_scalar(m.pbr.displacement_map);
            if (!out.displacement_texture.valid())
            {
                out.displacement_texture = refs.read_scalar(m.fbx.displacement);
                out.displacement_texture.scale = map_value(m.fbx.displacement_factor, 1.0f);
            }
            out.occlusion_texture = refs.read(m.pbr.ambient_occlusion);
            out.ior = ior_value(m.pbr.specular_ior, 1.5f);
            out.diffuse_roughness_texture = refs.read_scalar(m.pbr.diffuse_roughness);
            out.diffuse_roughness = refs.factor(
                out.diffuse_roughness_texture, map_value(m.pbr.diffuse_roughness, 0.0f),
                [](scene::Material &material, float value) { material.diffuse_roughness = value; }
            );

            // The bake reads Phong::opacity, so only the PBR models need an alpha mode.
            if (out.model != scene::ShadingModel::Phong)
            {
                out.alpha_mode = opacity < 1.0f ? scene::AlphaMode::Blend : scene::AlphaMode::Unspecified;
            }

            if (out.model == scene::ShadingModel::Phong)
            {
                read_phong(m, opacity, refs, out);
                return;
            }
            if (out.model == scene::ShadingModel::SpecularGlossiness)
            {
                read_specular_glossiness(m, refs, ctx, out);
                return;
            }
            if (out.model != scene::ShadingModel::MetallicRoughness)
            {
                return;
            }
            read_specular(m, refs, out);
            read_clearcoat(m, refs, out);
            read_sheen(m, refs, ctx, out);
            read_transmission(m, refs, out);
            read_subsurface(m, refs, out);
            read_iridescence(m, refs, ctx, out);
            read_anisotropy(m, refs, ctx, out);
        }
    } // namespace

    void read_materials(const ufbx_scene &fbx, ImportContext &ctx, scene::Scene &out)
    {
        const std::vector<uint32_t> file_images = read_images(fbx, ctx, out);
        read_textures(fbx, file_images, out);

        out.materials.resize(fbx.materials.count);
        TextureRefs refs(fbx, ctx);
        for (size_t i = 0; i < fbx.materials.count; i++)
        {
            refs.start_material(static_cast<uint32_t>(i));
            read_material(*fbx.materials.data[i], refs, ctx, out.materials[i]);
        }
    }
} // namespace importer::fbx

// NOLINTEND(cppcoreguidelines-pro-type-union-access)

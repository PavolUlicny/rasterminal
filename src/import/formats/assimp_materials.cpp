#include "src/import/formats/assimp_materials.h"

#include "src/import/context.h"
#include "src/import/images.h"
#include "src/math/linalg.h"
#include "src/scene/image.h"
#include "src/scene/material.h"
#include "src/scene/scene.h"
#include "src/scene/types.h"

#include <assimp/color4.h>
#include <assimp/defs.h>
#include <assimp/material.h>
#include <assimp/mesh.h>
#include <assimp/scene.h>
#include <assimp/texture.h>
#include <assimp/types.h>

#include <algorithm>
#include <array>
#include <cctype>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <map>
#include <optional>
#include <sstream>
#include <string>
#include <utility>
#include <vector>

namespace importer::assimp
{
    namespace
    {
        bool finite(float value)
        {
            return std::isfinite(value);
        }

        bool finite(const aiColor4D &value)
        {
            return finite(value.r) && finite(value.g) && finite(value.b) && finite(value.a);
        }

        float srgb_to_linear(float encoded)
        {
            const auto value = static_cast<double>(encoded);
            return static_cast<float>(value <= 0.04045 ? value / 12.92 : std::pow((value + 0.055) / 1.055, 2.4));
        }

        vec3 to_vec3(const aiColor3D &value)
        {
            return { value.r, value.g, value.b };
        }

        vec3 to_vec3(const aiColor4D &value)
        {
            return { value.r, value.g, value.b };
        }

        float unit(float value)
        {
            return clamp(value, 0.0f, 1.0f);
        }

        // True for the material Assimp's ScenePreprocessor invents for meshes that have none,
        // recognized by its exact contents so that an authored material of the same name stays.
        bool is_template_material(const aiScene &scene, const aiMaterial &material)
        {
            aiString name;
            aiColor3D color;
            return scene.mNumMaterials == 1 && material.mNumProperties == 2 &&
                   material.Get(AI_MATKEY_NAME, name) == AI_SUCCESS &&
                   std::strcmp(name.C_Str(), AI_DEFAULT_MATERIAL_NAME) == 0 &&
                   material.Get(AI_MATKEY_COLOR_DIFFUSE, color) == AI_SUCCESS && color.r == 0.6f && color.g == 0.6f &&
                   color.b == 0.6f;
        }

        scene::Wrap to_wrap(aiTextureMapMode mode)
        {
            switch (mode)
            {
            case aiTextureMapMode_Clamp:
            case aiTextureMapMode_Decal:
                return scene::Wrap::ClampToEdge;
            case aiTextureMapMode_Mirror:
                return scene::Wrap::MirroredRepeat;
            case aiTextureMapMode_Wrap:
            default:
                return scene::Wrap::Repeat;
            }
        }

        // A scene texture multiplies its factor at full strength and wraps, mirrors or clamps
        // outside 0..1. 3DS, ASE, LWO and Collada state a blend factor, LWO other operations and
        // inversion, and 3DS untiled (decal) maps, which show the factor outside 0..1.
        void note_dropped_texture_state(
            const std::string &texture,
            ai_real blend,
            aiTextureOp operation,
            bool inverted,
            const aiTextureMapMode (&modes)[3],
            ImportContext &ctx
        )
        {
            const std::string prefix = "texture '" + texture + "': ";
            if (blend != 1.0f)
            {
                std::ostringstream text;
                text << blend;
                ctx.diagnostics.note(prefix + "blend factor " + text.str() + " dropped, applied at full strength");
            }
            if (operation != aiTextureOp_Multiply)
            {
                static constexpr std::array<const char *, 5> kOperations = { "add", "subtract", "divide", "smooth add",
                                                                             "signed add" };
                const auto index = static_cast<size_t>(operation) - 1;
                ctx.diagnostics.note(
                    prefix + (index < kOperations.size() ? kOperations.at(index) : "unknown") +
                    " blending read as multiply"
                );
            }
            if (inverted)
            {
                ctx.diagnostics.note(prefix + "inversion dropped");
            }
            if (modes[0] == aiTextureMapMode_Decal || modes[1] == aiTextureMapMode_Decal)
            {
                ctx.diagnostics.note(prefix + "decal mapping read as clamped to the edge");
            }
        }

        struct TextureSource
        {
            const aiTexture *embedded = nullptr;
            std::string authored;
            std::string identity;
            scene::Wrap wrap_s = scene::Wrap::Repeat;
            scene::Wrap wrap_t = scene::Wrap::Repeat;
            ai_real blend = 1.0f; // the texture's weight against the color it lies over
            uint32_t uv_set = 0;
            std::optional<scene::UvTransform> transform;
            bool valid = false;
        };

        // An aiUVTransform applies as T(C) * S * R * T(-C) * T(t) to v-up coordinates, with C at
        // (pivot, pivot). KHR_texture_transform rotates about the origin of its top-left
        // coordinates, so the conversion folds the pivot and translation into one offset.
        // Anisotropic scale with a rotation shears, which the KHR form cannot carry: the rotation
        // and x scale of the first column are kept, the y scale is the second column's projection
        // onto its perpendicular, and a note says so.
        std::optional<scene::UvTransform>
        uv_transform(const aiUVTransform &source, double pivot, const std::string &texture, ImportContext &ctx)
        {
            const auto tx = static_cast<double>(source.mTranslation.x);
            const auto ty = static_cast<double>(source.mTranslation.y);
            const auto scale_x = static_cast<double>(source.mScaling.x);
            const auto scale_y = static_cast<double>(source.mScaling.y);
            const auto rotation = static_cast<double>(source.mRotation);
            if (tx == 0.0 && ty == 0.0 && scale_x == 1.0 && scale_y == 1.0 && rotation == 0.0)
            {
                return std::nullopt;
            }
            if (!std::isfinite(tx) || !std::isfinite(ty) || !std::isfinite(scale_x) || !std::isfinite(scale_y) ||
                !std::isfinite(rotation))
            {
                ctx.diagnostics.note("texture '" + texture + "': non-finite UV transform, skipped");
                return std::nullopt;
            }

            const double cos_a = std::cos(rotation);
            const double sin_a = std::sin(rotation);
            const double l00 = scale_x * cos_a;
            const double l01 = -scale_x * sin_a;
            const double l10 = scale_y * sin_a;
            const double l11 = scale_y * cos_a;
            // tex = L * uv + C + L * t - L * C.
            const double bx = pivot + (l00 * tx) + (l01 * ty) - ((l00 + l01) * pivot);
            const double by = pivot + (l10 * tx) + (l11 * ty) - ((l10 + l11) * pivot);

            const double extracted_rotation = std::atan2(l10, l00);
            const double extracted_x = std::hypot(l00, l10);
            const double extracted_y = (l01 * -std::sin(extracted_rotation)) + (l11 * std::cos(extracted_rotation));
            const double residual_x = l01 + (std::sin(extracted_rotation) * extracted_y);
            const double residual_y = l11 - (std::cos(extracted_rotation) * extracted_y);
            if (std::fabs(residual_x) + std::fabs(residual_y) > 1e-6 * std::max(1.0, std::fabs(extracted_y)))
            {
                ctx.diagnostics.note("texture '" + texture + "': UV transform has shear, approximated");
            }

            const double offset_x = bx - (std::sin(extracted_rotation) * extracted_y);
            const double offset_y = 1.0 - by - (std::cos(extracted_rotation) * extracted_y);
            // The scene stores floats, and narrowing a double past float range is undefined.
            constexpr auto kFloatMax = static_cast<double>(std::numeric_limits<float>::max());
            const auto fits = [](double value) { return std::fabs(value) <= kFloatMax; };
            if (!fits(extracted_x) || !fits(extracted_y) || !fits(offset_x) || !fits(offset_y))
            {
                ctx.diagnostics.note("texture '" + texture + "': UV transform is out of range, skipped");
                return std::nullopt;
            }
            scene::UvTransform out;
            out.rotation = static_cast<float>(extracted_rotation);
            out.scale = { static_cast<float>(extracted_x), static_cast<float>(extracted_y) };
            out.offset = { static_cast<float>(offset_x), static_cast<float>(offset_y) };
            return out;
        }

        // A material's Assimp UV channel numbers translated into scene set indices: entry k is
        // the set channel k maps to, or NONE when the meshes that use the material lack it
        // (the reference then keeps the authored number).
        using ChannelSets = std::array<uint32_t, AI_MAX_NUMBER_OF_TEXTURECOORDS>;

        // The scene compacts absent Assimp UV channels out of VertexData::uvs, so a material's
        // channel number k becomes the count of channels below k that its meshes hold. One
        // pass over the meshes fills every material's map; meshes that disagree follow the
        // first mesh, with one note per material.
        std::vector<ChannelSets> channel_sets(const aiScene &scene, ImportContext &ctx)
        {
            ChannelSets empty;
            empty.fill(scene::NONE);
            std::vector<ChannelSets> sets(scene.mNumMaterials, empty);
            std::vector<uint8_t> seen(scene.mNumMaterials, 0);
            std::vector<uint8_t> noted(scene.mNumMaterials, 0);
            for (unsigned int m = 0; m < scene.mNumMeshes; m++)
            {
                const aiMesh &mesh = *scene.mMeshes[m];
                const unsigned int material = mesh.mMaterialIndex;
                if (material >= scene.mNumMaterials)
                {
                    continue;
                }
                uint32_t below = 0;
                for (unsigned int k = 0; k < AI_MAX_NUMBER_OF_TEXTURECOORDS; k++)
                {
                    if (!mesh.HasTextureCoords(k))
                    {
                        continue;
                    }
                    if (seen[material] == 0)
                    {
                        sets[material][k] = below;
                    }
                    else if (sets[material][k] != scene::NONE && sets[material][k] != below && noted[material] == 0)
                    {
                        aiString name;
                        scene.mMaterials[material]->Get(AI_MATKEY_NAME, name);
                        ctx.diagnostics.note(
                            "material '" + std::string(name.C_Str()) + "': its meshes disagree on UV channel " +
                            std::to_string(k) + ", using the first mesh's set"
                        );
                        noted[material] = 1;
                    }
                    below++;
                }
                seen[material] = 1;
            }
            return sets;
        }

        TextureSource texture_source(
            const aiScene &scene,
            const aiMaterial &material,
            aiTextureType type,
            const std::string &extension,
            const ChannelSets &sets,
            ImportContext &ctx
        )
        {
            aiString raw_path;
            aiTextureMapping mapping = aiTextureMapping_UV;
            unsigned int uv = 0;
            aiTextureMapMode modes[3] = { aiTextureMapMode_Wrap, aiTextureMapMode_Wrap, aiTextureMapMode_Wrap };
            ai_real blend = 1.0f;
            aiTextureOp operation = aiTextureOp_Multiply;
            unsigned int tex_index = 0;
            for (;;)
            {
                if (material.GetTexture(type, tex_index, &raw_path, &mapping, &uv, &blend, &operation, modes) !=
                        AI_SUCCESS ||
                    raw_path.length == 0)
                {
                    return {};
                }
                // GenUVCoords leaves only the projections Assimp has no description for.
                if (mapping != aiTextureMapping_UV)
                {
                    ctx.diagnostics.note(
                        "texture '" + std::string(raw_path.C_Str()) + "': unknown projection, texture dropped"
                    );
                    return {};
                }
                // Blender procedural sentinels can precede a usable image slot.
                if (extension != ".blend" || std::strncmp(raw_path.C_Str(), "Procedural,", 11) != 0)
                {
                    break;
                }
                if (++tex_index > 24)
                {
                    return {};
                }
            }

            TextureSource out;
            std::string authored = raw_path.C_Str();
            // Assimp joins X3D's fallback URL list as first""second. X3D uses the first URL.
            if (extension == ".x3d" || extension == ".x3db")
            {
                const size_t join = authored.find("\"\"");
                if (join != std::string::npos)
                {
                    authored.resize(join);
                }
            }
            // GetEmbeddedTexture parses every leading '*' as a numeric index. 3MF also uses
            // star-prefixed paths, which must instead match by filename.
            const bool numeric_star_ref =
                authored.size() > 1 && authored[0] == '*' &&
                std::all_of(authored.begin() + 1, authored.end(), [](unsigned char c) { return std::isdigit(c) != 0; });
            out.embedded = scene.GetEmbeddedTexture(
                numeric_star_ref ? authored.c_str() : authored.c_str() + (authored[0] == '*' ? 1 : 0)
            );
            // Blender's // prefix is model-relative, not UNC.
            if (extension == ".blend" && authored.starts_with("//"))
            {
                authored.erase(0, 2);
            }
            out.authored = std::move(authored);
            out.identity = (out.embedded != nullptr ? "embedded:" : "file:") + out.authored;
            // X3D stores booleans in an enum where 1 means Clamp, reversing their intent.
            const bool x3d = extension == ".x3d" || extension == ".x3db";
            if (x3d)
            {
                modes[0] = modes[0] == aiTextureMapMode_Clamp ? aiTextureMapMode_Wrap : aiTextureMapMode_Clamp;
                modes[1] = modes[1] == aiTextureMapMode_Clamp ? aiTextureMapMode_Wrap : aiTextureMapMode_Clamp;
            }
            int flags = 0;
            const bool inverted =
                material.Get(AI_MATKEY_TEXFLAGS(type, tex_index), flags) == AI_SUCCESS &&
                (static_cast<unsigned int>(flags) & static_cast<unsigned int>(aiTextureFlags_Invert)) != 0U;
            note_dropped_texture_state(out.authored, blend, operation, inverted, modes, ctx);
            out.blend = blend;
            out.wrap_s = to_wrap(modes[0]);
            out.wrap_t = to_wrap(modes[1]);
            out.uv_set = uv;
            if (uv < sets.size() && sets[uv] != scene::NONE)
            {
                out.uv_set = sets[uv];
            }
            aiUVTransform source_transform;
            if (material.Get(AI_MATKEY_UVTRANSFORM(type, tex_index), source_transform) == AI_SUCCESS)
            {
                // Assimp pivots at the texture center (TextureTransform.cpp), X3D at the origin.
                out.transform = uv_transform(source_transform, x3d ? 0.0 : 0.5, raw_path.C_Str(), ctx);
            }
            out.valid = true;
            return out;
        }

        bool same_transform(const std::optional<scene::UvTransform> &a, const std::optional<scene::UvTransform> &b)
        {
            if (!a || !b)
            {
                return !a && !b;
            }
            return a->offset.x == b->offset.x && a->offset.y == b->offset.y && a->rotation == b->rotation &&
                   a->scale.x == b->scale.x && a->scale.y == b->scale.y;
        }

        bool same_texture_binding(const TextureSource &a, const TextureSource &b)
        {
            return a.valid && b.valid && a.identity == b.identity && a.wrap_s == b.wrap_s && a.wrap_t == b.wrap_t &&
                   a.uv_set == b.uv_set && same_transform(a.transform, b.transform);
        }

        // The values the file states. Absent keys keep the scene's defaults; renderer
        // fallbacks belong to the bake.
        struct Values
        {
            vec3 diffuse = { 0.8f, 0.8f, 0.8f };
            bool diffuse_authored = false;
            vec3 ambient = { 0.0f, 0.0f, 0.0f };
            vec3 specular = { 0.0f, 0.0f, 0.0f };
            float shininess = 0.0f;
            float shininess_strength = 1.0f;
            vec3 transmission_filter = { 1.0f, 1.0f, 1.0f };
            vec3 reflective = { 0.0f, 0.0f, 0.0f };
            float reflectivity = 0.0f;
            std::optional<float> optical_density;
            vec3 emissive = { 0.0f, 0.0f, 0.0f };
            float alpha = 1.0f;
            float metallic = 0.0f;
            float roughness = 1.0f;
            scene::Sidedness sidedness = scene::Sidedness::Unstated;
            bool unlit = false;
            bool blend = false;
            bool additive = false;
            bool metallic_authored = false;
            float emissive_strength = 1.0f;
        };

        // Older Collada exporters write 0 for an opaque material where the format means 1, which
        // would make the whole model invisible. Assimp leaves that to its caller; OpenSceneGraph
        // decides it by what most materials state too.
        bool collada_opacity_is_inverted(const aiScene &scene)
        {
            int balance = 0;
            for (unsigned int i = 0; i < scene.mNumMaterials; i++)
            {
                ai_real opacity = 1.0f;
                scene.mMaterials[i]->Get(AI_MATKEY_OPACITY, opacity);
                balance += opacity < 0.01f ? 1 : -1;
            }
            return balance > 0;
        }

        Values read_values(
            const aiMaterial &source,
            const std::string &extension,
            bool collada,
            bool zero_alpha_opaque,
            bool inverted_opacity,
            ImportContext &ctx
        )
        {
            Values out;
            aiString name;
            source.Get(AI_MATKEY_NAME, name);
            const auto note_skipped = [&](const char *key)
            { ctx.diagnostics.note("material '" + std::string(name.C_Str()) + "': non-finite " + key + ", skipped"); };
            int integer = 0;
            aiColor4D color;
            aiReturn color_result = source.Get(AI_MATKEY_BASE_COLOR, color);
            if (color_result != AI_SUCCESS)
            {
                color_result = source.Get(AI_MATKEY_COLOR_DIFFUSE, color);
            }
            if (color_result == AI_SUCCESS && finite(color))
            {
                out.diffuse = to_vec3(color);
                // Quake models state no colors; Assimp writes a template.
                out.diffuse_authored = extension != ".md2" && extension != ".md3" && extension != ".mdc";
                float alpha = unit(color.a);
                if (zero_alpha_opaque && alpha == 0.0f)
                {
                    alpha = 1.0f;
                }
                out.alpha = alpha;
            }
            aiColor3D color3;
            if (source.Get(AI_MATKEY_COLOR_AMBIENT, color3) == AI_SUCCESS && finite(color3.r) && finite(color3.g) &&
                finite(color3.b))
            {
                out.ambient = to_vec3(color3);
            }
            if (source.Get(AI_MATKEY_COLOR_SPECULAR, color3) == AI_SUCCESS && finite(color3.r) && finite(color3.g) &&
                finite(color3.b))
            {
                out.specular = to_vec3(color3);
            }
            if (source.Get(AI_MATKEY_COLOR_EMISSIVE, color3) == AI_SUCCESS && finite(color3.r) && finite(color3.g) &&
                finite(color3.b))
            {
                out.emissive = to_vec3(color3);
                float emissive_intensity = 0.0f;
                if (source.Get(AI_MATKEY_EMISSIVE_INTENSITY, emissive_intensity) == AI_SUCCESS &&
                    finite(emissive_intensity) && emissive_intensity > 0.0f)
                {
                    out.emissive_strength = emissive_intensity;
                }
            }
            if (source.Get(AI_MATKEY_COLOR_TRANSPARENT, color3) == AI_SUCCESS)
            {
                if (finite(color3.r) && finite(color3.g) && finite(color3.b))
                {
                    out.transmission_filter = to_vec3(color3);
                }
                else
                {
                    note_skipped("transparent color");
                }
            }
            if (source.Get(AI_MATKEY_COLOR_REFLECTIVE, color3) == AI_SUCCESS)
            {
                if (finite(color3.r) && finite(color3.g) && finite(color3.b))
                {
                    out.reflective = to_vec3(color3);
                }
                else
                {
                    note_skipped("reflective color");
                }
            }
            ai_real scalar = 0.0f;
            if (source.Get(AI_MATKEY_REFLECTIVITY, scalar) == AI_SUCCESS)
            {
                if (finite(scalar))
                {
                    out.reflectivity = scalar;
                }
                else
                {
                    note_skipped("reflectivity");
                }
            }
            if (source.Get(AI_MATKEY_REFRACTI, scalar) == AI_SUCCESS)
            {
                if (finite(scalar))
                {
                    out.optical_density = scalar;
                }
                else
                {
                    note_skipped("index of refraction");
                }
            }

            int blend_func = 0;
            const bool has_blend_func = source.Get(AI_MATKEY_BLEND_FUNC, blend_func) == AI_SUCCESS;
            // An additive surface's opacity weighs the color it adds. For LightWave,
            // Assimp writes the ADTR amount to OPACITY: "the color of the surface is added to the
            // color of the scene elements behind it in a proportion controlled by the additive
            // value" (LWO2 file format, ADTR). LightWave also dims what lies behind by the
            // surface's Transparency, which Assimp drops for an additive surface and the additive
            // pass cannot express. Quake 3's `blendFunc add` (Q3A shader manual 6.2) and Half-Life's
            // STUDIO_NF_ADDITIVE textures on an opaque entity draw with GL_ONE GL_ONE and state no
            // amount, so Assimp writes no OPACITY for them and it stays 1.
            out.additive = has_blend_func && blend_func == aiBlendMode_Additive;
            if (source.Get(AI_MATKEY_OPACITY, scalar) == AI_SUCCESS && finite(scalar))
            {
                out.alpha *= unit(inverted_opacity ? 1.0f - scalar : scalar);
            }
            // Blender before 2.80 has its own transparency settings, which Assimp passes on raw.
            if (extension == ".blend" && source.Get("$mat.blend.transparency.use", 0, 0, integer) == AI_SUCCESS &&
                integer != 0 && source.Get("$mat.blend.transparency.alpha", 0, 0, scalar) == AI_SUCCESS &&
                finite(scalar) && scalar > 0.0f)
            {
                out.alpha *= unit(scalar);
            }
            // Assimp's Collada default means unstated.
            if (source.Get(AI_MATKEY_SHININESS, scalar) == AI_SUCCESS && finite(scalar) && scalar >= 0.0f &&
                (!collada || scalar != 10.0f))
            {
                // X3D's shininess is 0..1 and its lighting equation raises the specular dot product
                // to shininess * 128; Phong::shininess is that exponent.
                out.shininess = extension == ".x3d" || extension == ".x3db" ? unit(scalar) * 128.0f : scalar;
            }
            if (source.Get(AI_MATKEY_SHININESS_STRENGTH, scalar) == AI_SUCCESS && finite(scalar))
            {
                out.shininess_strength = scalar;
            }
            if ((extension == ".irr" || extension == ".irrmesh" || extension == ".nff" || extension == ".enff" ||
                 collada) &&
                source.Get(AI_MATKEY_SHADING_MODEL, integer) == AI_SUCCESS && integer == aiShadingMode_NoShading)
            {
                // These importers write NoShading only when the file requests it: Collada for a
                // <constant> effect.
                out.unlit = true;
            }
            if (source.Get(AI_MATKEY_METALLIC_FACTOR, scalar) == AI_SUCCESS && finite(scalar))
            {
                out.metallic_authored = true;
                out.metallic = unit(scalar);
            }
            if (source.Get(AI_MATKEY_ROUGHNESS_FACTOR, scalar) == AI_SUCCESS && finite(scalar))
            {
                out.roughness = unit(scalar);
            }
            if (source.Get(AI_MATKEY_TWOSIDED, integer) == AI_SUCCESS)
            {
                out.sidedness = integer != 0 ? scene::Sidedness::Double : scene::Sidedness::Single;
            }
            // Texture alpha alone does not select the transparent pass.
            out.blend = !out.additive && out.alpha < 1.0f;
            // MD3 uses BLEND_FUNC without OPACITY. LWO stamps the same key on every surface,
            // so it cannot enable blending globally.
            if (extension == ".md3" && has_blend_func && blend_func == aiBlendMode_Default)
            {
                out.blend = true;
            }
            return out;
        }

        // Scene images, samplers and textures shared by every material slot that names the same
        // source and wrap pair.
        struct TextureStore
        {
            ImportContext *ctx = nullptr;
            scene::Scene *scene = nullptr;
            bool any_uv_channel = false;
            bool amf = false;
            std::map<std::string, uint32_t> images;
            std::map<std::pair<scene::Wrap, scene::Wrap>, uint32_t> samplers;
            std::map<std::pair<uint32_t, uint32_t>, uint32_t> textures;

            uint32_t sampler_index(scene::Wrap wrap_s, scene::Wrap wrap_t)
            {
                const std::pair<scene::Wrap, scene::Wrap> key{ wrap_s, wrap_t };
                const auto found = samplers.find(key);
                if (found != samplers.end())
                {
                    return found->second;
                }
                const auto index = static_cast<uint32_t>(scene->samplers.size());
                scene::Sampler entry;
                entry.wrap_s = wrap_s;
                entry.wrap_t = wrap_t;
                scene->samplers.push_back(std::move(entry));
                samplers.emplace(key, index);
                return index;
            }

            uint32_t texture_index(uint32_t image, uint32_t sampler)
            {
                const std::pair<uint32_t, uint32_t> key{ image, sampler };
                const auto found = textures.find(key);
                if (found != textures.end())
                {
                    return found->second;
                }
                const auto index = static_cast<uint32_t>(scene->textures.size());
                scene::Texture entry;
                entry.image = image;
                entry.sampler = sampler;
                scene->textures.push_back(std::move(entry));
                textures.emplace(key, index);
                return index;
            }

            [[nodiscard]] uint32_t embedded_image(const aiTexture &embedded, const std::string &uri) const
            {
                if (embedded.pcData == nullptr)
                {
                    return scene::NONE;
                }
                // Assimp's AMF reader stores packed bytes where aiTexture promises four per texel,
                // so reading it as texels would run past its end.
                if (amf)
                {
                    ctx->diagnostics.note("AMF texture " + uri + " is not supported, dropped");
                    return scene::NONE;
                }
                if (embedded.mHeight == 0)
                {
                    if (embedded.mWidth == 0)
                    {
                        return scene::NONE;
                    }
                    // Compressed aiTexture data is a byte buffer behind an aiTexel pointer.
                    std::vector<uint8_t> bytes(embedded.mWidth);
                    std::memcpy(bytes.data(), embedded.pcData, bytes.size());
                    return add_image_bytes(*scene, std::move(bytes), uri, std::string());
                }

                const uint32_t index = add_image_bytes(*scene, std::vector<uint8_t>(), uri, std::string());
                const size_t width = embedded.mWidth;
                const size_t height = embedded.mHeight;
                if (width == 0 || width > static_cast<size_t>(std::numeric_limits<int>::max()) ||
                    height > static_cast<size_t>(std::numeric_limits<int>::max()) ||
                    width > std::numeric_limits<size_t>::max() / height ||
                    width * height > std::numeric_limits<size_t>::max() / 4)
                {
                    ctx->diagnostics.note("embedded texture " + uri + " has an invalid size");
                    // Kept for inspection, but no texture can reference it.
                    return scene::NONE;
                }

                scene::Image &image = scene->images[index];
                scene::ImageLevel level;
                level.width = static_cast<uint32_t>(width);
                level.height = static_cast<uint32_t>(height);
                level.pixels.resize(width * height * 4);
                image.source_channels = scene::SourceChannels::RGBA;
                for (size_t i = 0; i < width * height; i++)
                {
                    const aiTexel &texel = embedded.pcData[i];
                    level.pixels[(i * 4)] = texel.r;
                    level.pixels[(i * 4) + 1] = texel.g;
                    level.pixels[(i * 4) + 2] = texel.b;
                    level.pixels[(i * 4) + 3] = texel.a;
                }
                image.levels.push_back(std::move(level));
                return index;
            }

            uint32_t image_index(const TextureSource &source)
            {
                const auto found = images.find(source.identity);
                if (found != images.end())
                {
                    return found->second;
                }
                const uint32_t index = source.embedded != nullptr ? embedded_image(*source.embedded, source.authored)
                                                                  : add_image_file(*ctx, *scene, source.authored);
                images.emplace(source.identity, index);
                return index;
            }

            void bind(scene::TextureRef &slot, const TextureSource &source)
            {
                if (!any_uv_channel || !source.valid)
                {
                    return;
                }
                const uint32_t image = image_index(source);
                if (image == scene::NONE)
                {
                    return;
                }
                slot.texture = texture_index(image, sampler_index(source.wrap_s, source.wrap_t));
                slot.uv_set = source.uv_set;
                slot.transform = source.transform;
            }
        };

    } // namespace

    std::vector<uint32_t> read_materials(
        const aiScene &scene,
        const std::string &extension,
        bool collada,
        bool zero_alpha_opaque,
        ImportContext &ctx,
        scene::Scene &out
    )
    {
        std::vector<uint32_t> material_map(scene.mNumMaterials, scene::NONE);
        for (unsigned int i = 0; i < scene.mNumMaterials; i++)
        {
            if (!is_template_material(scene, *scene.mMaterials[i]))
            {
                material_map[i] = static_cast<uint32_t>(out.materials.size());
                out.materials.emplace_back();
            }
        }

        // Drop texture bindings if every mesh lacks UVs. RAW otherwise samples texel 0,0.
        bool any_uv_channel = false;
        for (unsigned int i = 0; i < scene.mNumMeshes; i++)
        {
            const aiMesh *mesh = scene.mMeshes[i];
            for (unsigned int k = 0; k < AI_MAX_NUMBER_OF_TEXTURECOORDS; k++)
            {
                any_uv_channel = any_uv_channel || mesh->HasTextureCoords(k);
            }
        }
        const std::vector<ChannelSets> material_sets = channel_sets(scene, ctx);
        TextureStore store;
        store.ctx = &ctx;
        store.scene = &out;
        store.any_uv_channel = any_uv_channel;
        store.amf = extension == ".amf";

        const bool inverted_opacity = collada && collada_opacity_is_inverted(scene);
        if (inverted_opacity)
        {
            ctx.diagnostics.note("Collada opacity turned around: most materials would be invisible, as older exporters "
                                 "write an opaque one");
        }

        for (unsigned int i = 0; i < scene.mNumMaterials; i++)
        {
            if (material_map[i] == scene::NONE)
            {
                continue;
            }
            const aiMaterial &source = *scene.mMaterials[i];
            scene::Material &material = out.materials[material_map[i]];
            aiString name;
            if (source.Get(AI_MATKEY_NAME, name) == AI_SUCCESS)
            {
                material.name = name.C_Str();
            }
            const ChannelSets &sets = material_sets[i];
            const auto texture = [&](aiTextureType type)
            { return texture_source(scene, source, type, extension, sets, ctx); };
            Values values = read_values(source, extension, collada, zero_alpha_opaque, inverted_opacity, ctx);

            TextureSource diffuse = texture(aiTextureType_BASE_COLOR);
            if (!diffuse.valid)
            {
                diffuse = texture(aiTextureType_DIFFUSE);
            }
            // A scene texture multiplies its factor. The factor beside a diffuse map is neutral
            // where the file states no color, and where the format's map replaces the color
            // at full weight: 3ds Max's map amount (3DS, ASE), Blender's mix, LightWave's
            // normal layer, X3D's RGB textures (its one-channel textures multiply, which the
            // image's channels decide only later). Assimp reports a LightWave Multiply layer
            // with the same operation as a normal one, so it reads as replacing too; telling
            // them apart needs the layer's OPAC chunk. 3MF gives textured materials a black
            // template color, which means the texture alone.
            const bool replacing = extension == ".3ds" || extension == ".prj" || extension == ".ase" ||
                                   extension == ".ask" || extension == ".blend" || extension == ".lwo" ||
                                   extension == ".lxo" || extension == ".lws" || extension == ".x3d" ||
                                   extension == ".x3db";
            const bool three_mf_template =
                extension == ".3mf" && values.diffuse.x == 0.0f && values.diffuse.y == 0.0f && values.diffuse.z == 0.0f;
            // The file's color is set neutral once the map binds, and comes back if its image
            // does not decode.
            const bool replaced = diffuse.valid && values.diffuse_authored && replacing && diffuse.blend == 1.0f;
            if (diffuse.valid && (!values.diffuse_authored || three_mf_template))
            {
                values.diffuse = { 1.0f, 1.0f, 1.0f };
            }
            if (extension == ".3mf")
            {
                // The 3MF core specification states display colors in sRGB; factors are linear.
                values.diffuse = { srgb_to_linear(values.diffuse.x), srgb_to_linear(values.diffuse.y),
                                   srgb_to_linear(values.diffuse.z) };
            }

            TextureSource specular = texture(aiTextureType_SPECULAR);
            const bool ogre = extension == ".mesh" || extension == ".mesh.xml";
            if (!specular.valid && ogre)
            {
                // Ogre's "$specular_map" uses SHININESS. Elsewhere that type means gloss.
                specular = texture(aiTextureType_SHININESS);
            }
            const TextureSource normal = texture(aiTextureType_NORMALS);
            // MD5's Doom 3 materials and X and Blender files can pair a normal map with a
            // height map; the scene keeps both.
            const TextureSource height = texture(aiTextureType_HEIGHT);
            TextureSource emissive = texture(aiTextureType_EMISSIVE);
            if (!emissive.valid)
            {
                emissive = texture(aiTextureType_EMISSION_COLOR);
            }
            // A Collada <constant> effect's color is its emission, unlit; the scene's unlit
            // color is the base color, so the emission moves there.
            if (collada && values.unlit)
            {
                values.diffuse = values.emissive;
                values.diffuse_authored = true;
                values.emissive = { 0.0f, 0.0f, 0.0f };
                diffuse = emissive;
                emissive = {};
            }
            const TextureSource occlusion = texture(aiTextureType_AMBIENT_OCCLUSION);
            const TextureSource metal = texture(aiTextureType_METALNESS);
            const TextureSource rough = texture(aiTextureType_DIFFUSE_ROUGHNESS);

            material.base_color = { values.diffuse.x, values.diffuse.y, values.diffuse.z, values.alpha };
            material.metallic = values.metallic;
            material.roughness = values.roughness;
            material.emissive = values.emissive;
            material.emissive_strength = values.emissive_strength;
            // Only glTF can author ior 0; elsewhere a non-positive value means unset.
            if (values.optical_density && *values.optical_density > 0.0f)
            {
                material.ior = *values.optical_density;
            }
            material.sidedness = values.sidedness;
            material.alpha_mode = values.additive ? scene::AlphaMode::Additive
                                  : values.blend  ? scene::AlphaMode::Blend
                                                  : scene::AlphaMode::Unspecified;

            scene::ShadingModel model = scene::ShadingModel::Phong;
            if (values.unlit)
            {
                model = scene::ShadingModel::Unlit;
            }
            else if (values.metallic_authored)
            {
                model = scene::ShadingModel::MetallicRoughness;
            }
            material.model = model;
            const bool phong_model = model == scene::ShadingModel::Phong || model == scene::ShadingModel::Unlit;

            scene::Phong phong;
            if (phong_model)
            {
                phong.diffuse = values.diffuse;
                phong.specular = values.specular;
                phong.shininess = values.shininess;
                phong.shininess_strength = values.shininess_strength;
                phong.opacity = values.alpha;
                phong.ambient = values.ambient;
                phong.transmission_filter = values.transmission_filter;
                phong.reflective = values.reflective;
                phong.reflectivity = values.reflectivity;
                phong.optical_density = values.optical_density;

                store.bind(phong.diffuse_texture, diffuse);
                store.bind(phong.specular_texture, specular);
                if (!ogre)
                {
                    store.bind(phong.shininess_texture, texture(aiTextureType_SHININESS));
                }
                store.bind(phong.ambient_texture, texture(aiTextureType_AMBIENT));
                store.bind(phong.reflection_texture, texture(aiTextureType_REFLECTION));
            }
            else
            {
                store.bind(material.base_color_texture, diffuse);
                if (specular.valid)
                {
                    scene::Specular entry;
                    store.bind(entry.color_texture, specular);
                    if (entry.color_texture.valid())
                    {
                        material.specular = entry;
                    }
                }
            }

            if (normal.valid)
            {
                if (collada)
                {
                    // Collada's grayscale <bump> maps arrive as NORMALS; the bake converts
                    // only grayscale bump maps.
                    store.bind(material.bump_texture, normal);
                }
                else
                {
                    store.bind(material.normal_texture, normal);
                }
            }
            if (!material.bump_texture.valid())
            {
                store.bind(material.bump_texture, height);
            }
            ai_real bump_scale = 1.0f;
            if (material.bump_texture.valid() && source.Get(AI_MATKEY_BUMPSCALING, bump_scale) == AI_SUCCESS)
            {
                if (finite(bump_scale))
                {
                    material.bump_texture.scale = bump_scale;
                }
                else
                {
                    ctx.diagnostics.note("material '" + material.name + "': non-finite bump scaling, skipped");
                }
            }
            store.bind(material.opacity_texture, texture(aiTextureType_OPACITY));
            store.bind(material.displacement_texture, texture(aiTextureType_DISPLACEMENT));

            if (model == scene::ShadingModel::Unlit)
            {
                // Unlit materials draw their base color only, which renderers read from the core
                // slot; the Phong block keeps the authored diffuse map as well.
                store.bind(material.base_color_texture, diffuse);
            }
            store.bind(material.emissive_texture, emissive);
            store.bind(material.occlusion_texture, occlusion);
            store.bind(material.lightmap_texture, texture(aiTextureType_LIGHTMAP));

            if (same_texture_binding(metal, rough))
            {
                store.bind(material.metallic_roughness_texture, metal);
            }
            else
            {
                store.bind(material.metallic_texture, metal);
                store.bind(material.roughness_texture, rough);
            }

            const scene::TextureRef &diffuse_bound = phong_model ? phong.diffuse_texture : material.base_color_texture;
            if (replaced && diffuse_bound.valid())
            {
                const vec3 authored = values.diffuse;
                material.base_color = { 1.0f, 1.0f, 1.0f, material.base_color.w };
                phong.diffuse = { 1.0f, 1.0f, 1.0f };
                ctx.replaced_factors.push_back({ material_map[i], diffuse_bound.texture,
                                                 [authored](scene::Material &restored)
                                                 {
                                                     restored.base_color = { authored.x, authored.y, authored.z,
                                                                             restored.base_color.w };
                                                     if (restored.phong.has_value())
                                                     {
                                                         restored.phong->diffuse = authored;
                                                     }
                                                 } });
            }
            if (phong_model)
            {
                material.phong = std::move(phong);
            }
        }
        return material_map;
    }
} // namespace importer::assimp

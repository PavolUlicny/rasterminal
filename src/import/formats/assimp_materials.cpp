#include "src/import/formats/assimp_3mf_scan.h"
#include "src/import/formats/assimp_collada_scan.h"
#include "src/import/formats/assimp_geometry.h"
#include "src/import/formats/assimp_materials.h"
#include "src/import/formats/assimp_x3d_scan.h"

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
#include <set>
#include <sstream>
#include <string>
#include <string_view>
#include <tuple>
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

        // The channels a packed "rgba" hint stores; a well-formed hint names at least one.
        scene::SourceChannels packed_channels(std::string_view hint)
        {
            const bool r = hint[4] == '8';
            const bool g = hint[5] == '8';
            const bool b = hint[6] == '8';
            const bool a = hint[7] == '8';
            if (r && g && b)
            {
                return a ? scene::SourceChannels::RGBA : scene::SourceChannels::RGB;
            }
            if (r && g && !b && !a)
            {
                return scene::SourceChannels::RG;
            }
            if (r && !g && !b && !a)
            {
                return scene::SourceChannels::Red;
            }
            if (!r && !g && !b && a)
            {
                return scene::SourceChannels::Alpha;
            }
            return scene::SourceChannels::RGBA;
        }
    } // namespace

    TexelLayout embedded_texel_layout(std::string_view hint, bool amf_origin)
    {
        const std::string_view head = hint.substr(0, 8);
        const bool well_formed_rgba = head.size() == 8 && head.starts_with("rgba") &&
                                      head.find_first_not_of("80", 4) == std::string_view::npos &&
                                      head.find('8', 4) != std::string_view::npos;
        return amf_origin && well_formed_rgba ? TexelLayout::RgbaInterleaved : TexelLayout::ArgbTexels;
    }

    std::string embedded_format_hint(const aiTexture &source)
    {
        const char *const begin = source.achFormatHint;
        constexpr size_t max_length = sizeof(source.achFormatHint) - 1;
        const auto *const end = static_cast<const char *>(std::memchr(begin, '\0', max_length));
        return { begin, end == nullptr ? max_length : static_cast<size_t>(end - begin) };
    }

    bool get_blend_func(const aiMaterial &source, int &out)
    {
        for (unsigned int i = 0; i < source.mNumProperties; ++i)
        {
            const aiMaterialProperty *prop = source.mProperties[i];
            if (prop == nullptr || prop->mSemantic != 0 || prop->mIndex != 0 || prop->mData == nullptr)
            {
                continue;
            }
            if (std::strcmp(prop->mKey.C_Str(), "$mat.blend") != 0)
            {
                continue;
            }
            if ((prop->mType != aiPTI_Integer && prop->mType != aiPTI_Buffer) || prop->mDataLength < sizeof(int32_t))
            {
                return false;
            }
            int32_t value = 0;
            std::memcpy(&value, prop->mData, sizeof value);
            out = static_cast<int>(value);
            return true;
        }
        return false;
    }

    namespace
    {
        bool is_gray_diffuse(const aiMaterial &material, float value)
        {
            aiColor3D color;
            return material.Get(AI_MATKEY_COLOR_DIFFUSE, color) == AI_SUCCESS && color.r == value && color.g == value &&
                   color.b == value;
        }

        // True for the two materials Assimp invents for meshes that have none, recognized by
        // their exact contents so that an authored material of the same name stays: the
        // ScenePreprocessor's only material, "DefaultMaterial" with a 0.6 gray diffuse and
        // nothing else, and the OFF importer's unnamed 0.6 gray, two-sided material.
        bool is_template_material(const aiScene &scene, const aiMaterial &material, const std::string &extension)
        {
            aiString name;
            if (material.Get(AI_MATKEY_NAME, name) != AI_SUCCESS)
            {
                return extension == ".off" && material.mNumProperties == 2 && is_gray_diffuse(material, 0.6f);
            }
            return scene.mNumMaterials == 1 && material.mNumProperties == 2 &&
                   std::strcmp(name.C_Str(), AI_DEFAULT_MATERIAL_NAME) == 0 && is_gray_diffuse(material, 0.6f);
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
            scene::Filter filter = scene::Filter::Unspecified;
            ai_real blend = 1.0f; // the texture's weight against the color it lies over
            uint32_t uv_set = 0;
            std::optional<scene::UvTransform> transform;
            bool valid = false;
        };

        // How a format's aiUVTransform applies: T(C) * S * R * T(-C) * T(t + shift) to v-up
        // coordinates. Assimp pivots C at the texture center (0.5, 0.5) (TextureTransform.cpp).
        // X3D's TextureTransform is T(-c) * S * R * T(c) * T(t), a pivot at -c, and the X3D
        // importer stores t - c as the translation, so the shift adds c back.
        struct UvFrame
        {
            std::array<double, 2> pivot = { 0.5, 0.5 };
            std::array<double, 2> shift = { 0.0, 0.0 };
        };

        // KHR_texture_transform rotates about the origin of its top-left coordinates, so the
        // conversion folds the pivot and translation into one offset. Anisotropic scale with a
        // rotation shears, which the KHR form cannot carry: the rotation and x scale of the first
        // column are kept, the y scale is the second column's projection onto its perpendicular,
        // and a note says so.
        std::optional<scene::UvTransform>
        uv_transform(const aiUVTransform &source, const UvFrame &frame, const std::string &texture, ImportContext &ctx)
        {
            const double tx = static_cast<double>(source.mTranslation.x) + frame.shift[0];
            const double ty = static_cast<double>(source.mTranslation.y) + frame.shift[1];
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
            const auto [cx, cy] = frame.pivot;
            const double bx = cx + (l00 * tx) + (l01 * ty) - ((l00 * cx) + (l01 * cy));
            const double by = cy + (l10 * tx) + (l11 * ty) - ((l10 * cx) + (l11 * cy));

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
        std::vector<ChannelSets> channel_sets(const aiScene &scene, const std::string &extension, ImportContext &ctx)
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
                if (material >= scene.mNumMaterials || is_weapon_placeholder(scene, extension, mesh))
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
            const UvFrame &frame,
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
                // A projected texture reads the set project_uvs generates for its projection,
                // after the sets of the material's first mesh.
                if (mapping != aiTextureMapping_UV)
                {
                    const MaterialProjections projections = material_projections(material);
                    const auto found = std::ranges::find_if(
                        projections.textures, [&](const ProjectedTexture &texture)
                        { return texture.type == static_cast<unsigned int>(type) && texture.index == tex_index; }
                    );
                    if (found == projections.textures.end())
                    {
                        return {};
                    }
                    const auto base = static_cast<uint32_t>(
                        std::count_if(sets.begin(), sets.end(), [](uint32_t set) { return set != scene::NONE; })
                    );
                    uv = base + found->projection;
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
            // X3D and AMF store booleans in an enum where 1 means Clamp, reversing their intent.
            if (extension == ".x3d" || extension == ".x3db" || extension == ".amf")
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
            if (mapping == aiTextureMapping_UV && uv < sets.size() && sets[uv] != scene::NONE)
            {
                out.uv_set = sets[uv];
            }
            aiUVTransform source_transform;
            if (material.Get(AI_MATKEY_UVTRANSFORM(type, tex_index), source_transform) == AI_SUCCESS)
            {
                out.transform = uv_transform(source_transform, frame, raw_path.C_Str(), ctx);
            }
            out.valid = true;
            return out;
        }

        // A 3MF texture's tile styles and filter, which read_declared has checked. "none"
        // leaves coordinates outside 0..1 untextured, a border the scene has no wrap for.
        void apply_three_mf_sampling(const ThreeMfTexture &sampling, TextureSource &texture, ImportContext &ctx)
        {
            const auto wrap = [](const std::string &style)
            {
                if (style == "mirror")
                {
                    return scene::Wrap::MirroredRepeat;
                }
                return style == "clamp" || style == "none" ? scene::Wrap::ClampToEdge : scene::Wrap::Repeat;
            };
            texture.wrap_s = wrap(sampling.tile_u);
            texture.wrap_t = wrap(sampling.tile_v);
            if (sampling.tile_u == "none" || sampling.tile_v == "none")
            {
                ctx.diagnostics.note("texture '" + texture.authored + "': tile style none read as clamped to the edge");
            }
            if (sampling.filter == "linear")
            {
                texture.filter = scene::Filter::Linear;
            }
            else if (sampling.filter == "nearest")
            {
                texture.filter = scene::Filter::Nearest;
            }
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

        bool collada_counts_from_zero(const ColladaEffect &effect)
        {
            return effect.opaque == "RGB_ZERO" || effect.opaque == "A_ZERO";
        }

        // A Collada material's opacity from its effect as written (COLLADA 1.4.1, "Determining
        // Transparency"): A_ONE and A_ZERO weigh <transparency> by the transparent color's
        // alpha, RGB_ONE and RGB_ZERO by its luminance, and the _ZERO modes count from the other
        // end. A file that writes opacity in <transparency> has it turned around first. A
        // <transparent> texture weighs it per texel in the opacity map, so the factor is the
        // weight alone, and 1 for a _ZERO mode, whose map the scene cannot hold. nullopt when the
        // effect states no transparency or a value is not a number.
        std::optional<double> collada_opacity(const ColladaEffect &effect, bool inverted_transparency)
        {
            const bool stated = effect.fields.contains("transparency");
            if ((!stated && !effect.fields.contains("transparent")) || !effect.transparency || !effect.transparent)
            {
                return std::nullopt;
            }
            double weight = *effect.transparency;
            if (stated && inverted_transparency)
            {
                weight = 1.0 - weight;
            }
            if (effect.transparent_texture)
            {
                return collada_counts_from_zero(effect) ? 1.0 : weight;
            }
            const std::array<double, 4> &color = *effect.transparent;
            if (effect.opaque == "RGB_ZERO" || effect.opaque == "RGB_ONE")
            {
                weight *= (0.212671 * color[0]) + (0.715160 * color[1]) + (0.072169 * color[2]);
            }
            else
            {
                weight *= color[3];
            }
            return collada_counts_from_zero(effect) ? 1.0 - weight : weight;
        }

        // `collada_effect` is the material's Collada effect, when the file could be read, and
        // `inverted_transparency` the file's convention (ColladaMaterials).
        Values read_values(
            const aiMaterial &source,
            const std::string &extension,
            bool collada,
            bool zero_alpha_opaque,
            const ColladaEffect *collada_effect,
            bool inverted_transparency,
            ImportContext &ctx
        )
        {
            // Assimp fills a field its Collada effect leaves out with its own default. Without
            // the effect, a value equal to that default is taken as unstated.
            const auto collada_default = [&](const char *field, bool equals_default) {
                return collada &&
                       (collada_effect != nullptr ? !collada_effect->fields.contains(field) : equals_default);
            };
            Values out;
            const auto note_skipped = [&](const char *key)
            {
                aiString material_name;
                source.Get(AI_MATKEY_NAME, material_name);
                ctx.diagnostics.note(
                    "material '" + std::string(material_name.C_Str()) + "': non-finite " + key + ", skipped"
                );
            };
            int integer = 0;
            aiColor4D color;
            aiReturn color_result = source.Get(AI_MATKEY_BASE_COLOR, color);
            if (color_result != AI_SUCCESS)
            {
                color_result = source.Get(AI_MATKEY_COLOR_DIFFUSE, color);
            }
            if (color_result != AI_SUCCESS && extension == ".blend")
            {
                // Legacy Blender omits COLOR_DIFFUSE for black and keeps it in a private key.
                aiColor3D blend_color;
                if (source.Get("$mat.blend.diffuse.color", 0, 0, blend_color) == AI_SUCCESS)
                {
                    color = aiColor4D(blend_color.r, blend_color.g, blend_color.b, 1.0f);
                    color_result = AI_SUCCESS;
                }
            }
            if (color_result == AI_SUCCESS && finite(color) &&
                !collada_default("diffuse", color.r == 0.6f && color.g == 0.6f && color.b == 0.6f && color.a == 1.0f))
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
            // Ignore importer template ambients that make Flat lighting nearly black.
            bool synthetic_ambient =
                extension == ".dxf" || extension == ".md2" || extension == ".md3" || extension == ".mdc";
            if (extension == ".mdl" || extension == ".hmp" || extension == ".ase")
            {
                aiString material_name;
                synthetic_ambient = source.Get(AI_MATKEY_NAME, material_name) != AI_SUCCESS ||
                                    std::strcmp(material_name.C_Str(), "DefaultMaterial") == 0;
            }
            if (!synthetic_ambient && source.Get(AI_MATKEY_COLOR_AMBIENT, color3) == AI_SUCCESS && finite(color3.r) &&
                finite(color3.g) && finite(color3.b))
            {
                // NFF parses scalar Ka into red only.
                if ((extension == ".nff" || extension == ".enff") && color3.g == 0.0f && color3.b == 0.0f &&
                    color3.r > 0.0f)
                {
                    color3.g = color3.b = color3.r;
                }
                // All-zero and known template ambients mean absent.
                const bool collada_default_ambient =
                    collada_default("ambient", color3.r == 0.1f && color3.g == 0.1f && color3.b == 0.1f);
                if (extension == ".x3d" || extension == ".x3db")
                {
                    // X3D's ambient term is ambientIntensity * diffuseColor. Assimp keeps the
                    // intensity alone, in a grey ambient colour, so the diffuse factor is
                    // applied here.
                    const float intensity = unit(color3.r);
                    out.ambient = { out.diffuse.x * intensity, out.diffuse.y * intensity, out.diffuse.z * intensity };
                }
                else
                {
                    const bool ambient_zero = (color3.r == 0.0f && color3.g == 0.0f && color3.b == 0.0f);
                    if (!ambient_zero && !collada_default_ambient)
                    {
                        out.ambient = to_vec3(color3);
                    }
                }
            }
            // Ignore hardcoded specular values from importer template materials.
            bool synthetic_specular =
                extension == ".md2" || extension == ".md3" || extension == ".dxf" || extension == ".mdc";
            if (extension == ".mdl" || extension == ".hmp" || extension == ".ase")
            {
                aiString material_name;
                const bool template_material = source.Get(AI_MATKEY_NAME, material_name) != AI_SUCCESS ||
                                               std::strcmp(material_name.C_Str(), "DefaultMaterial") == 0;
                synthetic_specular = synthetic_specular || template_material;
            }
            if (!synthetic_specular && source.Get(AI_MATKEY_COLOR_SPECULAR, color3) == AI_SUCCESS && finite(color3.r) &&
                finite(color3.g) && finite(color3.b))
            {
                const bool collada_default_specular =
                    collada_default("specular", color3.r == 0.4f && color3.g == 0.4f && color3.b == 0.4f);
                if (!collada_default_specular)
                {
                    out.specular = to_vec3(color3);
                }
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
            const bool has_blend_func = get_blend_func(source, blend_func);
            // An additive surface's opacity weighs the color it adds. For LightWave,
            // Assimp writes the ADTR amount to OPACITY: "the color of the surface is added to the
            // color of the scene elements behind it in a proportion controlled by the additive
            // value" (LWO2 file format, ADTR). LightWave also dims what lies behind by the
            // surface's Transparency, which Assimp drops for an additive surface and the additive
            // pass cannot express. Quake 3's `blendFunc add` (Q3A shader manual 6.2) and Half-Life's
            // STUDIO_NF_ADDITIVE textures on an opaque entity draw with GL_ONE GL_ONE and state no
            // amount, so Assimp writes no OPACITY for them and it stays 1.
            out.additive = has_blend_func && blend_func == aiBlendMode_Additive;
            // HMP/MDL7 write OPACITY from an often-uninitialized ambient alpha.
            const bool synthetic_zero_opacity = extension == ".hmp" || extension == ".mdl";
            // Assimp reads <transparency> literally and drops a decimal comma's fraction.
            const std::optional<double> stated_opacity = collada && collada_effect != nullptr
                                                             ? collada_opacity(*collada_effect, inverted_transparency)
                                                             : std::nullopt;
            if (stated_opacity)
            {
                out.alpha *= unit(static_cast<float>(*stated_opacity));
            }
            else if (source.Get(AI_MATKEY_OPACITY, scalar) == AI_SUCCESS && finite(scalar) &&
                     (scalar > 0.0f || has_blend_func || !synthetic_zero_opacity))
            {
                out.alpha *= unit(scalar);
            }
            bool have_shininess = false;
            if (source.Get(AI_MATKEY_SHININESS, scalar) == AI_SUCCESS && finite(scalar) && scalar >= 0.0f)
            {
                const bool collada_template_shininess = collada_default("shininess", scalar == 10.0f);
                // IFC conflates exponent and roughness; sub-2 values are useful only as
                // roughness, which the scene keeps in its own field.
                const bool ifc_roughness =
                    (extension == ".ifc" || extension == ".ifczip" || extension == ".step" || extension == ".stp") &&
                    scalar < 2.0f;
                if (!collada_template_shininess && ifc_roughness)
                {
                    out.roughness = unit(scalar);
                }
                else if (!collada_template_shininess)
                {
                    // X3D's shininess is 0..1 and its lighting equation raises the specular
                    // dot product to shininess * 128; Phong::shininess is that exponent.
                    out.shininess = extension == ".x3d" || extension == ".x3db" ? unit(scalar) * 128.0f : scalar;
                    have_shininess = true;
                }
            }
            if (source.Get(AI_MATKEY_SHININESS_STRENGTH, scalar) == AI_SUCCESS && finite(scalar))
            {
                // PMX stores an exponent here. Other importers store a strength multiplier.
                if (extension == ".pmx")
                {
                    if (!have_shininess && scalar > 0.0f)
                    {
                        out.shininess = scalar;
                    }
                }
                else
                {
                    out.shininess_strength = scalar;
                }
            }
            // Blender's synthetic DefaultMaterial has uninitialized private fields.
            bool is_blend_default_material = false;
            if (extension == ".blend")
            {
                aiString material_name;
                is_blend_default_material = source.Get(AI_MATKEY_NAME, material_name) == AI_SUCCESS &&
                                            std::strcmp(material_name.C_Str(), "DefaultMaterial") == 0;
            }
            if (extension == ".blend" && !is_blend_default_material)
            {
                // Legacy Blender Internal stores transparency in private keys.
                int transparency_used = 0;
                if (source.Get("$mat.blend.transparency.use", 0, 0, transparency_used) == AI_SUCCESS &&
                    transparency_used != 0 && source.Get("$mat.blend.transparency.alpha", 0, 0, scalar) == AI_SUCCESS &&
                    finite(scalar) && scalar > 0.0f)
                {
                    out.alpha *= unit(scalar);
                }
                if (source.Get("$mat.blend.diffuse.intensity", 0, 0, scalar) == AI_SUCCESS && finite(scalar) &&
                    scalar >= 0.0f)
                {
                    out.diffuse *= scalar;
                }
                if (source.Get("$mat.blend.specular.intensity", 0, 0, scalar) == AI_SUCCESS && finite(scalar) &&
                    scalar >= 0.0f)
                {
                    out.specular *= scalar;
                }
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
            if (extension == ".irr")
            {
                // Irrlicht skybox faces are visible from inside.
                aiString material_name;
                if (source.Get(AI_MATKEY_NAME, material_name) == AI_SUCCESS &&
                    std::strncmp(material_name.C_Str(), "SkyboxSide_", 11) == 0)
                {
                    out.sidedness = scene::Sidedness::Double;
                }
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
            bool amf_origin = false;
            std::map<std::string, uint32_t> images;
            std::map<std::tuple<scene::Wrap, scene::Wrap, scene::Filter>, uint32_t> samplers;
            std::map<std::pair<uint32_t, uint32_t>, uint32_t> textures;

            uint32_t sampler_index(scene::Wrap wrap_s, scene::Wrap wrap_t, scene::Filter filter)
            {
                const std::tuple<scene::Wrap, scene::Wrap, scene::Filter> key{ wrap_s, wrap_t, filter };
                const auto found = samplers.find(key);
                if (found != samplers.end())
                {
                    return found->second;
                }
                const auto index = static_cast<uint32_t>(scene->samplers.size());
                scene::Sampler entry;
                entry.wrap_s = wrap_s;
                entry.wrap_t = wrap_t;
                entry.mag = filter;
                entry.min = filter;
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
                const std::string hint = embedded_format_hint(embedded);
                const TexelLayout layout = embedded_texel_layout(hint, amf_origin);
                image.source_channels =
                    layout == TexelLayout::ArgbTexels ? scene::SourceChannels::RGBA : packed_channels(hint);
                if (layout == TexelLayout::ArgbTexels)
                {
                    for (size_t i = 0; i < width * height; i++)
                    {
                        const aiTexel &texel = embedded.pcData[i];
                        level.pixels[(i * 4)] = texel.r;
                        level.pixels[(i * 4) + 1] = texel.g;
                        level.pixels[(i * 4) + 2] = texel.b;
                        level.pixels[(i * 4) + 3] = texel.a;
                    }
                }
                else
                {
                    // The layout check guarantees eight hint characters. The hint's channel
                    // bitness chooses the stride; the data is one packed channel stream.
                    const auto stride = static_cast<size_t>(std::count(hint.begin() + 4, hint.end(), '8'));
                    std::vector<uint8_t> texels(width * height * stride);
                    std::memcpy(texels.data(), embedded.pcData, texels.size());
                    for (size_t i = 0; i < width * height; i++)
                    {
                        uint8_t *pixel = &level.pixels[(i * 4)];
                        pixel[3] = std::numeric_limits<uint8_t>::max();
                        size_t source_channel = 0;
                        for (size_t c = 0; c < 4; c++)
                        {
                            if (hint[4 + c] == '8')
                            {
                                pixel[c] = texels[(i * stride) + source_channel++];
                            }
                        }
                    }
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
                slot.texture = texture_index(image, sampler_index(source.wrap_s, source.wrap_t, source.filter));
                slot.uv_set = source.uv_set;
                slot.transform = source.transform;
            }
        };

        // Each mesh's scene material. `no_appearance` marks X3D Shapes without Appearance, which
        // share X3D's unlit white instead of Assimp's material 0. A mesh whose sidedness differs
        // from its material's gets a copy that matches, one per material and side, with the
        // material's replaced factors.
        MaterialMap resolve_mesh_materials(
            const aiScene &scene,
            std::vector<uint32_t> by_material,
            const std::vector<scene::Sidedness> &mesh_sidedness,
            const std::vector<char> &no_appearance,
            std::vector<ReplacedFactor> &replaced,
            scene::Scene &out
        )
        {
            MaterialMap map;
            map.by_mesh.resize(scene.mNumMeshes, scene::NONE);
            uint32_t unlit_white = scene::NONE;
            std::map<std::pair<uint32_t, scene::Sidedness>, uint32_t> copies;
            for (unsigned int m = 0; m < scene.mNumMeshes; m++)
            {
                const unsigned int index = scene.mMeshes[m]->mMaterialIndex;
                uint32_t material = index < by_material.size() ? by_material[index] : scene::NONE;
                if (no_appearance[m] != 0)
                {
                    if (unlit_white == scene::NONE)
                    {
                        unlit_white = static_cast<uint32_t>(out.materials.size());
                        scene::Material &white = out.materials.emplace_back();
                        white.model = scene::ShadingModel::Unlit;
                        white.sidedness = mesh_sidedness[m];
                    }
                    material = unlit_white;
                }
                const scene::Sidedness sided = mesh_sidedness[m];
                if (material != scene::NONE && sided != scene::Sidedness::Unstated &&
                    out.materials[material].sidedness != sided)
                {
                    const std::pair<uint32_t, scene::Sidedness> key(material, sided);
                    const auto found = copies.find(key);
                    if (found != copies.end())
                    {
                        material = found->second;
                    }
                    else
                    {
                        scene::Material copy = out.materials[material];
                        copy.sidedness = key.second;
                        const uint32_t original = material;
                        material = static_cast<uint32_t>(out.materials.size());
                        out.materials.push_back(std::move(copy));
                        copies.emplace(key, material);
                        const size_t registered = replaced.size();
                        for (size_t r = 0; r < registered; r++)
                        {
                            if (replaced[r].material == original)
                            {
                                ReplacedFactor entry = replaced[r];
                                entry.material = material;
                                replaced.push_back(std::move(entry));
                            }
                        }
                    }
                }
                map.by_mesh[m] = material;
            }
            map.by_material = std::move(by_material);
            return map;
        }
    } // namespace

    MaterialMap read_materials(
        const aiScene &scene,
        const std::string &extension,
        bool collada,
        ImportContext &ctx,
        scene::Scene &out,
        bool zero_alpha_opaque,
        const std::map<std::string, ThreeMfTexture> &three_mf_textures
    )
    {
        std::vector<uint32_t> material_map(scene.mNumMaterials, scene::NONE);
        for (unsigned int i = 0; i < scene.mNumMaterials; i++)
        {
            if (!is_template_material(scene, *scene.mMaterials[i], extension))
            {
                material_map[i] = static_cast<uint32_t>(out.materials.size());
                out.materials.emplace_back();
            }
        }

        // Sidedness the file states on geometry, by aiMesh. Assimp's X3D importer reads the
        // geometry node's solid field but writes none of it, so it comes from the file.
        const bool x3d = extension == ".x3d" || extension == ".x3db";
        std::vector<scene::Sidedness> mesh_sidedness(scene.mNumMeshes, scene::Sidedness::Unstated);
        std::vector<char> no_appearance(scene.mNumMeshes, 0);
        if (x3d)
        {
            const X3dGeometries geometries = x3d_geometries(ctx.path);
            if (geometries.meshes.size() == scene.mNumMeshes)
            {
                for (size_t m = 0; m < geometries.meshes.size(); m++)
                {
                    mesh_sidedness[m] =
                        geometries.meshes[m].solid ? scene::Sidedness::Single : scene::Sidedness::Double;
                    no_appearance[m] = geometries.meshes[m].appearance ? 0 : 1;
                }
            }
            else if (geometries.scanned && geometries.non_solid_authored)
            {
                ctx.diagnostics.note(
                    "X3D 'solid' fields could not be matched to Assimp's meshes, sidedness left unstated"
                );
            }
            else if (geometries.scanned)
            {
                // Every geometry is solid, the X3D default, so the match does not matter.
                std::ranges::fill(mesh_sidedness, scene::Sidedness::Single);
            }
        }

        // An aiMaterial takes the sidedness of its mesh: Assimp's X3D importer builds one per
        // Shape with an Appearance, and a Shape holds one geometry.
        std::vector<scene::Sidedness> material_sidedness(scene.mNumMaterials, scene::Sidedness::Unstated);
        for (unsigned int m = 0; m < scene.mNumMeshes; m++)
        {
            const unsigned int index = scene.mMeshes[m]->mMaterialIndex;
            if (index < scene.mNumMaterials && no_appearance[m] == 0 &&
                material_sidedness[index] == scene::Sidedness::Unstated)
            {
                material_sidedness[index] = mesh_sidedness[m];
            }
        }

        // Drop texture bindings if every mesh lacks UVs, authored or projected. RAW otherwise
        // samples texel 0,0.
        std::vector<MaterialProjections> projections;
        projections.reserve(scene.mNumMaterials);
        for (unsigned int i = 0; i < scene.mNumMaterials; i++)
        {
            projections.push_back(material_projections(*scene.mMaterials[i]));
        }
        bool any_uv_channel = false;
        for (unsigned int i = 0; i < scene.mNumMeshes; i++)
        {
            const aiMesh *mesh = scene.mMeshes[i];
            if (is_weapon_placeholder(scene, extension, *mesh))
            {
                continue;
            }
            for (unsigned int k = 0; k < AI_MAX_NUMBER_OF_TEXTURECOORDS; k++)
            {
                any_uv_channel = any_uv_channel || mesh->HasTextureCoords(k);
            }
            any_uv_channel = any_uv_channel || (mesh->mMaterialIndex < scene.mNumMaterials &&
                                                !projections[mesh->mMaterialIndex].projections.empty());
        }
        const std::vector<uint32_t> uv_set_counts = material_uv_set_counts(scene, extension);

        const std::vector<ChannelSets> material_sets = channel_sets(scene, extension, ctx);
        TextureStore store;
        store.ctx = &ctx;
        store.scene = &out;
        store.any_uv_channel = any_uv_channel;
        store.amf_origin = extension == ".amf";

        ColladaMaterials collada_scan;
        if (collada)
        {
            collada_scan = collada_materials(ctx.path);
            if (collada_scan.inverted_transparency)
            {
                ctx.diagnostics.note(
                    "Collada <transparency> read as opacity: most effects state it near 0, as older exporters write "
                    "an opaque material"
                );
            }
            if (collada_scan.decimal_comma)
            {
                ctx.diagnostics.note("Collada effect values written with a decimal comma, read as a decimal point");
            }
        }

        UvFrame frame;
        if (x3d)
        {
            // One center for the whole file places every transform. With several, the
            // materials cannot be matched to their nodes and keep Assimp's reading.
            frame.pivot = { 0.0, 0.0 };
            const auto centers = x3d_texture_centers(ctx.path);
            if (centers && centers->size() == 1)
            {
                frame.pivot = { -centers->front()[0], -centers->front()[1] };
                frame.shift = centers->front();
            }
            else if (!centers || centers->size() > 1)
            {
                const bool transformed = std::any_of(
                    scene.mMaterials, scene.mMaterials + scene.mNumMaterials,
                    [](const aiMaterial *material)
                    {
                        aiUVTransform transform;
                        return material->Get(AI_MATKEY_UVTRANSFORM_DIFFUSE(0), transform) == AI_SUCCESS;
                    }
                );
                if (transformed)
                {
                    ctx.diagnostics.note(
                        std::string("X3D TextureTransform centers ") +
                        (centers ? "differ between nodes" : "could not be read") +
                        ", read as Assimp folds them into the translation"
                    );
                }
            }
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
            const auto three_mf = three_mf_textures.find(material.name);
            const auto texture = [&](aiTextureType type)
            {
                TextureSource found = texture_source(scene, source, type, extension, sets, frame, ctx);
                if (found.valid && three_mf != three_mf_textures.end())
                {
                    apply_three_mf_sampling(three_mf->second, found, ctx);
                }
                return found;
            };
            if (store.any_uv_channel)
            {
                static constexpr std::array<const char *, 4> kKinds = { "sphere", "cylinder", "plane", "box" };
                for (size_t j = 0; j < projections[i].projections.size(); j++)
                {
                    // The loader puts X3D's own defaults in place of Assimp's projection.
                    const std::string what =
                        x3d ? std::string("X3D default texture coordinates")
                            : std::string(kKinds.at(static_cast<size_t>(projections[i].projections[j].kind))) +
                                  " texture projection";
                    ctx.diagnostics.note(
                        "material '" + material.name + "': its " + what + " became generated UV set " +
                        std::to_string(uv_set_counts[i] + j)
                    );
                }
            }
            if (projections[i].unsupported > 0)
            {
                ctx.diagnostics.note(
                    "material '" + material.name + "': " + std::to_string(projections[i].unsupported) +
                    " texture(s) with a projection Assimp does not describe dropped"
                );
            }

            const auto effect = collada_scan.materials.find(material.name);
            Values values = read_values(
                source, extension, collada, zero_alpha_opaque,
                effect != collada_scan.materials.end() ? &effect->second : nullptr, collada_scan.inverted_transparency,
                ctx
            );
            if (material_sidedness[i] != scene::Sidedness::Unstated)
            {
                values.sidedness = material_sidedness[i];
            }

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
            TextureSource opacity = texture(aiTextureType_OPACITY);
            scene::Channel opacity_channel = scene::Channel::Default;
            if (collada && effect != collada_scan.materials.end() && effect->second.transparent_texture &&
                opacity.valid)
            {
                if (collada_counts_from_zero(effect->second))
                {
                    // The opacity there is 1 - transparency x texel, and a scene opacity map
                    // only multiplies its factor.
                    ctx.diagnostics.note(
                        "material '" + material.name + "': Collada <transparent opaque=\"" + effect->second.opaque +
                        "\"> texture cannot be stored as an opacity map, dropped"
                    );
                    opacity = {};
                }
                else if (effect->second.opaque != "RGB_ONE")
                {
                    opacity_channel = scene::Channel::A;
                }
            }
            store.bind(material.opacity_texture, opacity);
            material.opacity_texture.channel = opacity_channel;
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
        return resolve_mesh_materials(
            scene, std::move(material_map), mesh_sidedness, no_appearance, ctx.replaced_factors, out
        );
    }
} // namespace importer::assimp

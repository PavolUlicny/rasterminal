#include "src/import/formats/assimp_materials.h"

#include "src/import/context.h"
#include "src/import/images.h"
#include "src/math/linalg.h"
#include "src/math/light.h"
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
#include <cctype>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <map>
#include <string>
#include <string_view>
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
    } // namespace

    TexelLayout embedded_texel_layout(std::string_view hint, bool amf_origin)
    {
        const std::string_view head = hint.substr(0, 8);
        const bool well_formed_rgba = head.size() == 8 && head.compare(0, 4, "rgba") == 0 &&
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
        // Disabling Unreal's flag handling exposes its weapon-attachment placeholder.
        bool is_weapon_placeholder(const aiScene *scene, const std::string &extension, const aiMesh *mesh)
        {
            if ((extension != ".3d" && extension != ".uc") || mesh->mMaterialIndex >= scene->mNumMaterials)
            {
                return false;
            }
            aiString name;
            return scene->mMaterials[mesh->mMaterialIndex]->Get(AI_MATKEY_NAME, name) == AI_SUCCESS &&
                   std::strcmp(name.C_Str(), "$WeaponTag$") == 0;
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

        struct TextureSource
        {
            const aiTexture *embedded = nullptr;
            std::string authored;
            std::string identity;
            scene::Wrap wrap_s = scene::Wrap::Repeat;
            scene::Wrap wrap_t = scene::Wrap::Repeat;
            uint32_t uv_set = 0;
            bool valid = false;
        };

        TextureSource texture_source(
            const aiScene &scene, const aiMaterial &material, aiTextureType type, const std::string &extension
        )
        {
            aiString raw_path;
            aiTextureMapping mapping = aiTextureMapping_UV;
            unsigned int uv = 0;
            aiTextureMapMode modes[3] = { aiTextureMapMode_Wrap, aiTextureMapMode_Wrap, aiTextureMapMode_Wrap };
            unsigned int tex_index = 0;
            for (;;)
            {
                if (material.GetTexture(type, tex_index, &raw_path, &mapping, &uv, nullptr, nullptr, modes) !=
                        AI_SUCCESS ||
                    mapping != aiTextureMapping_UV || raw_path.length == 0)
                {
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
            if (extension == ".blend" && authored.rfind("//", 0) == 0)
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
            out.wrap_s = to_wrap(modes[0]);
            out.wrap_t = to_wrap(modes[1]);
            out.uv_set = uv;
            out.valid = true;
            return out;
        }

        bool same_texture_binding(const TextureSource &a, const TextureSource &b)
        {
            return a.valid && b.valid && a.identity == b.identity && a.wrap_s == b.wrap_s && a.wrap_t == b.wrap_t &&
                   a.uv_set == b.uv_set;
        }

        // The old renderer's material defaults, so every rule below reproduces its result.
        struct Values
        {
            vec3 diffuse = { 1.0f, 1.0f, 1.0f };
            vec3 ambient = { 1.0f, 1.0f, 1.0f };
            vec3 specular = { 0.4f, 0.4f, 0.4f };
            float shininess = 32.0f;
            vec3 emissive = { 0.0f, 0.0f, 0.0f };
            float alpha = 1.0f;
            float metallic = 0.0f;
            float roughness = 1.0f;
            bool double_sided = false;
            bool unlit = false;
            bool blend = false;
            bool ambient_authored = false;
            bool metallic_authored = false;
            float emissive_strength = 1.0f;
        };

        Values read_values(const aiMaterial &source, const std::string &extension)
        {
            Values out;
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
            if (color_result == AI_SUCCESS && finite(color))
            {
                out.diffuse = to_vec3(color);
                // DXF and Irrlicht use synthetic or absent diffuse alpha. Zero means opaque.
                float alpha = unit(color.a);
                const bool synthetic_zero_alpha = extension == ".dxf" || extension == ".irr" || extension == ".irrmesh";
                if (synthetic_zero_alpha && alpha == 0.0f)
                {
                    alpha = 1.0f;
                }
                out.alpha = alpha;
            }
            out.ambient = out.diffuse;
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
                    ((extension == ".dae" && color3.r == 0.1f && color3.g == 0.1f && color3.b == 0.1f) ||
                     // X3D defaults ambientIntensity to 0.2.
                     ((extension == ".x3d" || extension == ".x3db") && color3.r == 0.2f && color3.g == 0.2f &&
                      color3.b == 0.2f));
                const bool ambient_zero = (color3.r == 0.0f && color3.g == 0.0f && color3.b == 0.0f);
                if (!ambient_zero && !collada_default_ambient)
                {
                    out.ambient = to_vec3(color3);
                    out.ambient_authored = true;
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
                    extension == ".dae" && color3.r == 0.4f && color3.g == 0.4f && color3.b == 0.4f;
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

            int blend_func = 0;
            const bool has_blend_func = get_blend_func(source, blend_func);
            ai_real scalar = 0.0f;
            // LWO additive surfaces carry their ADTR glow amount in OPACITY. Treating it
            // as alpha-OVER opacity renders them incorrectly translucent.
            const bool additive_opacity = (extension == ".lwo" || extension == ".lxo" || extension == ".lws") &&
                                          has_blend_func && blend_func == aiBlendMode_Additive;
            // HMP/MDL7 write OPACITY from an often-uninitialized ambient alpha.
            const bool synthetic_zero_opacity = extension == ".hmp" || extension == ".mdl";
            if (!additive_opacity && source.Get(AI_MATKEY_OPACITY, scalar) == AI_SUCCESS && finite(scalar) &&
                (scalar > 0.0f || has_blend_func || !synthetic_zero_opacity))
            {
                out.alpha *= unit(scalar);
            }
            bool have_shininess = false;
            if (source.Get(AI_MATKEY_SHININESS, scalar) == AI_SUCCESS && finite(scalar) && scalar >= 0.0f)
            {
                // Collada's template shininess 10 means absent. Test after reading this key.
                const bool collada_template_shininess = extension == ".dae" && scalar == 10.0f;
                if (!collada_template_shininess)
                {
                    out.shininess = scalar;
                    have_shininess = true;
                }
            }
            if ((extension == ".ifc" || extension == ".ifczip" || extension == ".step" || extension == ".stp") &&
                have_shininess && out.shininess < 2.0f)
            {
                // IFC conflates exponent and roughness; sub-2 values are useful only as roughness.
                out.shininess = roughness_to_shininess(unit(out.shininess));
            }
            if (have_shininess)
            {
                // Collada and X3D write zero for an authored matte material.
                out.shininess = std::max(out.shininess, roughness_to_shininess(1.0f));
            }
            if (source.Get(AI_MATKEY_SHININESS_STRENGTH, scalar) == AI_SUCCESS && finite(scalar))
            {
                // PMX stores an exponent here. Other importers store a strength multiplier.
                if (extension == ".pmx")
                {
                    if (!have_shininess && scalar > 0.0f)
                    {
                        out.shininess = scalar;
                        have_shininess = true;
                    }
                }
                else
                {
                    out.specular *= unit(scalar);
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
            if ((extension == ".irr" || extension == ".irrmesh" || extension == ".nff" || extension == ".enff") &&
                source.Get(AI_MATKEY_SHADING_MODEL, integer) == AI_SUCCESS && integer == aiShadingMode_NoShading)
            {
                // These importers write NoShading only when the file requests it.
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
                // Classic FBX derives roughness from authored shininess. Metallic marks PBR
                // data, where the shininess key is only a template default.
                if (!have_shininess || out.metallic_authored)
                {
                    out.shininess = roughness_to_shininess(out.roughness);
                }
            }
            if (source.Get(AI_MATKEY_TWOSIDED, integer) == AI_SUCCESS)
            {
                out.double_sided = integer != 0;
            }
            if (extension == ".irr")
            {
                // Irrlicht skybox faces are visible from inside.
                aiString material_name;
                if (source.Get(AI_MATKEY_NAME, material_name) == AI_SUCCESS &&
                    std::strncmp(material_name.C_Str(), "SkyboxSide_", 11) == 0)
                {
                    out.double_sided = true;
                }
            }
            // Texture alpha alone does not select the transparent pass.
            out.blend = out.alpha < 1.0f;
            // MD3 uses BLEND_FUNC without OPACITY. LWO stamps the same key on every surface,
            // so it cannot enable blending globally. Additive blending remains unsupported.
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
                image.source_channels = 4;
                scene::ImageLevel level;
                level.width = static_cast<uint32_t>(width);
                level.height = static_cast<uint32_t>(height);
                level.pixels.resize(width * height * 4);
                const std::string hint = embedded_format_hint(embedded);
                if (embedded_texel_layout(hint, amf_origin) == TexelLayout::ArgbTexels)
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
                slot.texture = texture_index(image, sampler_index(source.wrap_s, source.wrap_t));
                slot.uv_set = source.uv_set;
            }
        };
    } // namespace

    void read_materials(const aiScene &scene, const std::string &extension, ImportContext &ctx, scene::Scene &out)
    {
        out.materials.resize(scene.mNumMaterials);

        // Drop texture bindings if every mesh lacks UVs. RAW otherwise samples texel 0,0.
        bool any_uv_channel = false;
        for (unsigned int i = 0; i < scene.mNumMeshes; i++)
        {
            const aiMesh *mesh = scene.mMeshes[i];
            if (is_weapon_placeholder(&scene, extension, mesh))
            {
                continue;
            }
            any_uv_channel = any_uv_channel || mesh->HasTextureCoords(0) || mesh->HasTextureCoords(1);
        }

        TextureStore store;
        store.ctx = &ctx;
        store.scene = &out;
        store.any_uv_channel = any_uv_channel;
        store.amf_origin = extension == ".amf";

        for (unsigned int i = 0; i < scene.mNumMaterials; i++)
        {
            const aiMaterial &source = *scene.mMaterials[i];
            scene::Material &material = out.materials[i];
            aiString name;
            if (source.Get(AI_MATKEY_NAME, name) == AI_SUCCESS)
            {
                material.name = name.C_Str();
            }

            Values values = read_values(source, extension);

            TextureSource diffuse = texture_source(scene, source, aiTextureType_BASE_COLOR, extension);
            if (!diffuse.valid)
            {
                diffuse = texture_source(scene, source, aiTextureType_DIFFUSE, extension);
            }
            if (extension == ".3mf" && diffuse.valid && values.diffuse.x == 0.0f && values.diffuse.y == 0.0f &&
                values.diffuse.z == 0.0f)
            {
                // 3MF supplies black template colors for textured materials.
                const vec3 white = { 1.0f, 1.0f, 1.0f };
                values.diffuse = white;
                values.ambient = white;
                values.ambient_authored = true;
                values.specular = { 0.4f, 0.4f, 0.4f };
            }

            TextureSource specular = texture_source(scene, source, aiTextureType_SPECULAR, extension);
            const bool ogre = extension == ".mesh" || extension == ".mesh.xml";
            if (!specular.valid && ogre)
            {
                // Ogre's "$specular_map" uses SHININESS. Elsewhere that type means gloss.
                specular = texture_source(scene, source, aiTextureType_SHININESS, extension);
            }
            TextureSource normal = texture_source(scene, source, aiTextureType_NORMALS, extension);
            if (!normal.valid)
            {
                // FBX presets bind normal maps to the camera-space slot.
                normal = texture_source(scene, source, aiTextureType_NORMAL_CAMERA, extension);
            }
            TextureSource height;
            if (!normal.valid)
            {
                height = texture_source(scene, source, aiTextureType_HEIGHT, extension);
            }
            TextureSource emissive = texture_source(scene, source, aiTextureType_EMISSIVE, extension);
            if (!emissive.valid)
            {
                emissive = texture_source(scene, source, aiTextureType_EMISSION_COLOR, extension);
            }
            const TextureSource occlusion = texture_source(scene, source, aiTextureType_AMBIENT_OCCLUSION, extension);
            const TextureSource metal = texture_source(scene, source, aiTextureType_METALNESS, extension);
            const TextureSource rough = texture_source(scene, source, aiTextureType_DIFFUSE_ROUGHNESS, extension);

            material.base_color = { values.diffuse.x, values.diffuse.y, values.diffuse.z, values.alpha };
            material.metallic = values.metallic;
            material.roughness = values.roughness;
            material.emissive = values.emissive;
            material.emissive_strength = values.emissive_strength;
            material.double_sided = values.double_sided;
            material.alpha_mode = values.blend ? scene::AlphaMode::Blend : scene::AlphaMode::Unspecified;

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
                // The old loader multiplied the specular color by SHININESS_STRENGTH, so the
                // block keeps the default strength 1.
                phong.specular = values.specular;
                phong.shininess = values.shininess;
                phong.opacity = values.alpha;
                // The bake reads zero ambient as the diffuse color.
                phong.ambient = values.ambient_authored ? values.ambient : vec3{ 0.0f, 0.0f, 0.0f };

                store.bind(phong.diffuse_texture, diffuse);
                store.bind(phong.specular_texture, specular);
                if (!ogre)
                {
                    store.bind(
                        phong.shininess_texture, texture_source(scene, source, aiTextureType_SHININESS, extension)
                    );
                }
                if (normal.valid)
                {
                    if (extension == ".dae")
                    {
                        // Collada's grayscale <bump> maps arrive as NORMALS; the bake converts
                        // only grayscale bump maps.
                        store.bind(phong.bump_texture, normal);
                    }
                    else
                    {
                        store.bind(phong.normal_texture, normal);
                    }
                }
                else
                {
                    store.bind(phong.bump_texture, height);
                }
                store.bind(phong.ambient_texture, texture_source(scene, source, aiTextureType_AMBIENT, extension));
                store.bind(phong.opacity_texture, texture_source(scene, source, aiTextureType_OPACITY, extension));
                store.bind(
                    phong.displacement_texture, texture_source(scene, source, aiTextureType_DISPLACEMENT, extension)
                );
                store.bind(
                    phong.reflection_texture, texture_source(scene, source, aiTextureType_REFLECTION, extension)
                );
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
                store.bind(material.normal_texture, normal);
            }

            if (model == scene::ShadingModel::Unlit)
            {
                // Unlit materials draw their base color only, which renderers read from the core
                // slot; the Phong block keeps the authored diffuse map as well.
                store.bind(material.base_color_texture, diffuse);
            }
            store.bind(material.emissive_texture, emissive);
            store.bind(material.occlusion_texture, occlusion);
            store.bind(material.lightmap_texture, texture_source(scene, source, aiTextureType_LIGHTMAP, extension));

            if (same_texture_binding(metal, rough))
            {
                store.bind(material.metallic_roughness_texture, metal);
            }
            else
            {
                store.bind(material.metallic_texture, metal);
                store.bind(material.roughness_texture, rough);
            }

            if (phong_model)
            {
                material.phong = std::move(phong);
            }
        }
    }
} // namespace importer::assimp

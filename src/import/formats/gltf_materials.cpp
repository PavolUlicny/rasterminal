#include "src/import/formats/gltf_materials.h"

#include "src/import/context.h"
#include "src/import/diagnostics.h"
#include "src/import/formats/gltf_document.h"
#include "src/import/formats/gltf_extensions.h"
#include "src/import/resources.h"
#include "src/scene/image.h"
#include "src/scene/material.h"
#include "src/scene/scene.h"
#include "src/scene/types.h"

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <string>
#include <utility>
#include <vector>

#include "cgltf.h"

namespace importer::gltf
{
    namespace
    {
        std::string indexed_path(const char *kind, size_t index)
        {
            return std::string(kind) + ' ' + std::to_string(index);
        }

        void read_image(
            const cgltf_data &data, const cgltf_image &source, scene::Image &out, size_t index, ImportContext &ctx
        )
        {
            out.name = json_text(source.name);
            read_passthrough(data, source.extras, source.extensions, source.extensions_count, out.extras);
            std::string uri = json_text(source.uri);
            out.mime_type = json_text(source.mime_type);
            const std::string path = indexed_path("image", index);

            if (source.buffer_view != nullptr)
            {
                const uint8_t *bytes = cgltf_buffer_view_data(source.buffer_view);
                if (bytes == nullptr)
                {
                    ctx.diagnostics.note(path + ": its buffer view has no data");
                    return;
                }
                out.bytes.assign(bytes, bytes + source.buffer_view->size);
                return;
            }
            if (uri.empty())
            {
                ctx.diagnostics.note(path + ": no source");
                return;
            }
            if (is_data_uri(uri))
            {
                DataUri decoded;
                if (!decode_data_uri(uri, decoded))
                {
                    ctx.diagnostics.note(path + ": malformed data URI");
                    return;
                }
                if (out.mime_type.empty())
                {
                    out.mime_type = std::move(decoded.mime_type);
                }
                out.bytes = std::move(decoded.bytes);
                return;
            }
            out.path = ctx.resources.resolve(percent_decode(uri), ctx.diagnostics);
            out.uri = std::move(uri);
        }

        scene::Wrap wrap_mode(cgltf_wrap_mode mode) noexcept
        {
            switch (mode)
            {
            case cgltf_wrap_mode_clamp_to_edge:
                return scene::Wrap::ClampToEdge;
            case cgltf_wrap_mode_mirrored_repeat:
                return scene::Wrap::MirroredRepeat;
            case cgltf_wrap_mode_repeat:
            default:
                return scene::Wrap::Repeat;
            }
        }

        scene::Filter mag_filter(cgltf_filter_type filter) noexcept
        {
            switch (filter)
            {
            case cgltf_filter_type_nearest:
                return scene::Filter::Nearest;
            case cgltf_filter_type_linear:
                return scene::Filter::Linear;
            case cgltf_filter_type_undefined:
            default:
                return scene::Filter::Unspecified;
            }
        }

        void minification_filter(cgltf_filter_type filter, scene::Filter &min, scene::MipFilter &mip) noexcept
        {
            switch (filter)
            {
            case cgltf_filter_type_nearest:
                min = scene::Filter::Nearest;
                mip = scene::MipFilter::None;
                return;
            case cgltf_filter_type_linear:
                min = scene::Filter::Linear;
                mip = scene::MipFilter::None;
                return;
            case cgltf_filter_type_nearest_mipmap_nearest:
                min = scene::Filter::Nearest;
                mip = scene::MipFilter::Nearest;
                return;
            case cgltf_filter_type_linear_mipmap_nearest:
                min = scene::Filter::Linear;
                mip = scene::MipFilter::Nearest;
                return;
            case cgltf_filter_type_nearest_mipmap_linear:
                min = scene::Filter::Nearest;
                mip = scene::MipFilter::Linear;
                return;
            case cgltf_filter_type_linear_mipmap_linear:
                min = scene::Filter::Linear;
                mip = scene::MipFilter::Linear;
                return;
            case cgltf_filter_type_undefined:
            default:
                min = scene::Filter::Unspecified;
                mip = scene::MipFilter::Unspecified;
                return;
            }
        }

        void read_sampler(const cgltf_data &data, const cgltf_sampler &source, scene::Sampler &out)
        {
            out.name = json_text(source.name);
            read_passthrough(data, source.extras, source.extensions, source.extensions_count, out.extras);
            out.wrap_s = wrap_mode(source.wrap_s);
            out.wrap_t = wrap_mode(source.wrap_t);
            out.mag = mag_filter(source.mag_filter);
            minification_filter(source.min_filter, out.min, out.mip);
        }

        uint32_t image_index(const cgltf_data &data, const cgltf_image &image)
        {
            return static_cast<uint32_t>(cgltf_image_index(&data, &image));
        }

        bool read_texture(
            const cgltf_data &data, size_t index, const cgltf_texture &source, scene::Texture &out, ImportContext &ctx
        )
        {
            out.name = json_text(source.name);

            const cgltf_image *primary = nullptr;
            if (source.has_basisu != 0 && source.basisu_image != nullptr)
            {
                primary = source.basisu_image;
            }
            else if (source.has_webp != 0 && source.webp_image != nullptr)
            {
                primary = source.webp_image;
            }
            else
            {
                primary = source.image;
            }
            if (primary != nullptr)
            {
                out.image = image_index(data, *primary);
            }
            if (primary != nullptr && primary != source.image && source.image != nullptr)
            {
                out.fallback = image_index(data, *source.image);
            }
            if (source.sampler != nullptr)
            {
                out.sampler = static_cast<uint32_t>(cgltf_sampler_index(&data, source.sampler));
            }
            if (!read_texture_extensions(data, index, source, out, ctx))
            {
                return false;
            }
            if (out.image == scene::NONE && out.fallback == scene::NONE)
            {
                ctx.diagnostics.note(indexed_path("texture", index) + ": no image source this loader reads");
            }
            return true;
        }

        // `scalar` marks the slots whose view carries a single-channel multiplier: glTF's
        // normal scale, clearcoat normal scale and occlusion strength.
        bool read_texture_ref(
            const cgltf_data &data,
            const cgltf_texture_view &view,
            bool scalar,
            const std::string &path,
            scene::TextureRef &out,
            ImportContext &ctx
        )
        {
            if (view.texture == nullptr)
            {
                return true;
            }
            // cgltf reads the transform into floats, so values past float range arrive as
            // infinities. The extension is then ignored, texCoord override included, as a viewer
            // without the extension would read the file.
            bool use_transform = view.has_transform != 0;
            const cgltf_texture_transform &authored = view.transform;
            const char *out_of_range = nullptr;
            if (!std::isfinite(authored.offset[0]) || !std::isfinite(authored.offset[1]))
            {
                out_of_range = "offset";
            }
            else if (!std::isfinite(authored.rotation))
            {
                out_of_range = "rotation";
            }
            else if (!std::isfinite(authored.scale[0]) || !std::isfinite(authored.scale[1]))
            {
                out_of_range = "scale";
            }
            if (use_transform && out_of_range != nullptr)
            {
                std::string message = path + ": KHR_texture_transform " + out_of_range + " is out of range, ignored";
                // A required extension fails the file, and a negative base texCoord fails below.
                if (authored.has_texcoord != 0 && authored.texcoord != view.texcoord && view.texcoord >= 0 &&
                    !extension_required(data, "KHR_texture_transform"))
                {
                    message += ", so texCoord " + std::to_string(view.texcoord) + " is used, not " +
                               std::to_string(authored.texcoord);
                }
                if (!may_degrade(data, "KHR_texture_transform", message, ctx))
                {
                    return false;
                }
                use_transform = false;
            }
            cgltf_int uv_set = view.texcoord;
            if (use_transform && view.transform.has_texcoord != 0)
            {
                uv_set = view.transform.texcoord;
            }
            if (uv_set < 0)
            {
                ctx.fail(path + ": texture texCoord is negative");
                return false;
            }

            out.texture = static_cast<uint32_t>(cgltf_texture_index(&data, view.texture));
            out.uv_set = static_cast<uint32_t>(uv_set);
            if (use_transform)
            {
                scene::UvTransform transform;
                transform.offset = { view.transform.offset[0], view.transform.offset[1] };
                transform.rotation = view.transform.rotation;
                transform.scale = { view.transform.scale[0], view.transform.scale[1] };
                out.transform = transform;
            }
            if (scalar)
            {
                out.scale = view.scale;
            }
            return true;
        }

        bool read_material(
            const cgltf_data &data, size_t index, const cgltf_material &source, scene::Material &out, ImportContext &ctx
        )
        {
            const std::string path = indexed_path("material", index);
            const auto ref = [&](const cgltf_texture_view &view, bool scalar, scene::TextureRef &slot)
            { return read_texture_ref(data, view, scalar, path, slot, ctx); };

            out.name = json_text(source.name);
            switch (source.alpha_mode)
            {
            case cgltf_alpha_mode_opaque:
                out.alpha_mode = scene::AlphaMode::Opaque;
                break;
            case cgltf_alpha_mode_mask:
                out.alpha_mode = scene::AlphaMode::Mask;
                break;
            case cgltf_alpha_mode_blend:
                out.alpha_mode = scene::AlphaMode::Blend;
                break;
            case cgltf_alpha_mode_max_enum:
            default:
                out.alpha_mode = scene::AlphaMode::Opaque;
                break;
            }
            out.alpha_cutoff = source.alpha_cutoff;
            out.sidedness = source.double_sided != 0 ? scene::Sidedness::Double : scene::Sidedness::Single;

            const cgltf_pbr_metallic_roughness &pbr = source.pbr_metallic_roughness;
            out.base_color = { pbr.base_color_factor[0], pbr.base_color_factor[1], pbr.base_color_factor[2],
                               pbr.base_color_factor[3] };
            out.metallic = pbr.metallic_factor;
            out.roughness = pbr.roughness_factor;
            out.emissive = { source.emissive_factor[0], source.emissive_factor[1], source.emissive_factor[2] };
            if (!ref(pbr.base_color_texture, false, out.base_color_texture) ||
                !ref(pbr.metallic_roughness_texture, false, out.metallic_roughness_texture) ||
                !ref(source.normal_texture, true, out.normal_texture) ||
                !ref(source.occlusion_texture, true, out.occlusion_texture) ||
                !ref(source.emissive_texture, false, out.emissive_texture))
            {
                return false;
            }
            if (source.has_emissive_strength != 0)
            {
                out.emissive_strength = source.emissive_strength.emissive_strength;
            }
            if (source.has_ior != 0)
            {
                out.ior = source.ior.ior;
            }
            if (source.has_dispersion != 0)
            {
                out.dispersion = source.dispersion.dispersion;
            }

            if (source.unlit != 0)
            {
                out.model = scene::ShadingModel::Unlit;
            }
            else if (source.has_pbr_specular_glossiness != 0)
            {
                out.model = scene::ShadingModel::SpecularGlossiness;
            }
            else
            {
                out.model = scene::ShadingModel::MetallicRoughness;
            }

            if (source.has_pbr_specular_glossiness != 0)
            {
                const cgltf_pbr_specular_glossiness &block = source.pbr_specular_glossiness;
                scene::SpecularGlossiness specular_glossiness;
                specular_glossiness.diffuse = { block.diffuse_factor[0], block.diffuse_factor[1],
                                                block.diffuse_factor[2], block.diffuse_factor[3] };
                specular_glossiness.specular = { block.specular_factor[0], block.specular_factor[1],
                                                 block.specular_factor[2] };
                specular_glossiness.glossiness = block.glossiness_factor;
                if (!ref(block.diffuse_texture, false, specular_glossiness.diffuse_texture) ||
                    !ref(block.specular_glossiness_texture, false, specular_glossiness.specular_glossiness_texture))
                {
                    return false;
                }
                out.specular_glossiness = std::move(specular_glossiness);
            }

            if (source.has_clearcoat != 0)
            {
                const cgltf_clearcoat &block = source.clearcoat;
                scene::Clearcoat clearcoat;
                clearcoat.factor = block.clearcoat_factor;
                clearcoat.roughness = block.clearcoat_roughness_factor;
                if (!ref(block.clearcoat_texture, false, clearcoat.texture) ||
                    !ref(block.clearcoat_roughness_texture, false, clearcoat.roughness_texture) ||
                    !ref(block.clearcoat_normal_texture, true, clearcoat.normal_texture))
                {
                    return false;
                }
                out.clearcoat = std::move(clearcoat);
            }

            if (source.has_sheen != 0)
            {
                const cgltf_sheen &block = source.sheen;
                scene::Sheen sheen;
                sheen.color = { block.sheen_color_factor[0], block.sheen_color_factor[1], block.sheen_color_factor[2] };
                sheen.roughness = block.sheen_roughness_factor;
                if (!ref(block.sheen_color_texture, false, sheen.color_texture) ||
                    !ref(block.sheen_roughness_texture, false, sheen.roughness_texture))
                {
                    return false;
                }
                out.sheen = std::move(sheen);
            }

            if (source.has_transmission != 0)
            {
                const cgltf_transmission &block = source.transmission;
                scene::Transmission transmission;
                transmission.factor = block.transmission_factor;
                if (!ref(block.transmission_texture, false, transmission.texture))
                {
                    return false;
                }
                out.transmission = std::move(transmission);
            }

            if (source.has_volume != 0)
            {
                const cgltf_volume &block = source.volume;
                scene::Volume volume;
                volume.thickness = block.thickness_factor;
                // cgltf marks an absent attenuationDistance with FLT_MAX; glTF's default is infinity.
                if (block.attenuation_distance != std::numeric_limits<float>::max())
                {
                    volume.attenuation_distance = block.attenuation_distance;
                }
                volume.attenuation_color = { block.attenuation_color[0], block.attenuation_color[1],
                                             block.attenuation_color[2] };
                if (!ref(block.thickness_texture, false, volume.thickness_texture))
                {
                    return false;
                }
                out.volume = std::move(volume);
            }

            if (source.has_specular != 0)
            {
                const cgltf_specular &block = source.specular;
                scene::Specular specular;
                specular.factor = block.specular_factor;
                specular.color = { block.specular_color_factor[0], block.specular_color_factor[1],
                                   block.specular_color_factor[2] };
                if (!ref(block.specular_texture, false, specular.texture) ||
                    !ref(block.specular_color_texture, false, specular.color_texture))
                {
                    return false;
                }
                out.specular = std::move(specular);
            }

            if (source.has_iridescence != 0)
            {
                const cgltf_iridescence &block = source.iridescence;
                scene::Iridescence iridescence;
                iridescence.factor = block.iridescence_factor;
                iridescence.ior = block.iridescence_ior;
                iridescence.thickness_min = block.iridescence_thickness_min;
                iridescence.thickness_max = block.iridescence_thickness_max;
                if (!ref(block.iridescence_texture, false, iridescence.texture) ||
                    !ref(block.iridescence_thickness_texture, false, iridescence.thickness_texture))
                {
                    return false;
                }
                out.iridescence = std::move(iridescence);
            }

            if (source.has_anisotropy != 0)
            {
                const cgltf_anisotropy &block = source.anisotropy;
                scene::Anisotropy anisotropy;
                anisotropy.strength = block.anisotropy_strength;
                anisotropy.rotation = block.anisotropy_rotation;
                if (!ref(block.anisotropy_texture, false, anisotropy.texture))
                {
                    return false;
                }
                out.anisotropy = std::move(anisotropy);
            }

            if (source.has_diffuse_transmission != 0)
            {
                const cgltf_diffuse_transmission &block = source.diffuse_transmission;
                scene::DiffuseTransmission diffuse_transmission;
                diffuse_transmission.factor = block.diffuse_transmission_factor;
                diffuse_transmission.color = { block.diffuse_transmission_color_factor[0],
                                               block.diffuse_transmission_color_factor[1],
                                               block.diffuse_transmission_color_factor[2] };
                if (!ref(block.diffuse_transmission_texture, false, diffuse_transmission.texture) ||
                    !ref(block.diffuse_transmission_color_texture, false, diffuse_transmission.color_texture))
                {
                    return false;
                }
                out.diffuse_transmission = std::move(diffuse_transmission);
            }
            return read_material_extensions(data, index, source, out, ctx);
        }
    } // namespace

    bool read_materials(const cgltf_data &data, scene::Scene &out, ImportContext &ctx)
    {
        out.images.resize(data.images_count);
        for (size_t i = 0; i < data.images_count; ++i)
        {
            read_image(data, data.images[i], out.images[i], i, ctx);
        }

        out.samplers.resize(data.samplers_count);
        for (size_t i = 0; i < data.samplers_count; ++i)
        {
            read_sampler(data, data.samplers[i], out.samplers[i]);
        }

        out.textures.resize(data.textures_count);
        for (size_t i = 0; i < data.textures_count; ++i)
        {
            if (!read_texture(data, i, data.textures[i], out.textures[i], ctx))
            {
                return false;
            }
        }

        out.materials.resize(data.materials_count);
        for (size_t i = 0; i < data.materials_count; ++i)
        {
            if (!read_material(data, i, data.materials[i], out.materials[i], ctx))
            {
                return false;
            }
        }
        note_unread_material_extensions(data, ctx);
        return true;
    }
} // namespace importer::gltf

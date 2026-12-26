#include "src/import/formats/gltf_objects.h"

#include "src/import/context.h"
#include "src/import/formats/gltf_accessors.h"
#include "src/import/formats/gltf_document.h"
#include "src/import/formats/gltf_extensions.h"
#include "src/scene/scene.h"

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <optional>
#include <string>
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

        bool read_skin(
            const cgltf_data &data,
            size_t index,
            const cgltf_skin &source,
            scene::Skin &out,
            ImportContext &ctx,
            ZeroFillBudget &budget
        )
        {
            if (source.joints_count == 0)
            {
                ctx.fail(indexed_path("skin", index) + ": has no joints");
                return false;
            }
            out.name = json_text(source.name);
            read_passthrough(data, source.extras, source.extensions, source.extensions_count, out.extras);
            out.method = scene::SkinningMethod::Linear;
            out.joints.resize(source.joints_count);
            for (size_t i = 0; i < source.joints_count; ++i)
            {
                out.joints[i] = static_cast<uint32_t>(cgltf_node_index(&data, source.joints[i]));
            }
            if (source.skeleton != nullptr)
            {
                out.skeleton = static_cast<uint32_t>(cgltf_node_index(&data, source.skeleton));
            }
            if (source.inverse_bind_matrices == nullptr)
            {
                return true;
            }

            const cgltf_accessor &accessor = *source.inverse_bind_matrices;
            if (accessor.type != cgltf_type_mat4 || accessor.component_type != cgltf_component_type_r_32f)
            {
                ctx.fail(indexed_path("skin", index) + ": inverse bind matrices are not float MAT4");
                return false;
            }
            // glTF allows more matrices than joints; joint i uses matrix i, so the rest are unused.
            if (accessor.count < source.joints_count)
            {
                ctx.fail(
                    indexed_path("skin", index) + ": " + std::to_string(accessor.count) +
                    " inverse bind matrices for " + std::to_string(source.joints_count) + " joints"
                );
                return false;
            }
            std::vector<float> values;
            std::string error;
            if (!read_floats(accessor, values, budget, error))
            {
                ctx.fail(indexed_path("skin", index) + ": inverse bind matrices: " + error);
                return false;
            }

            out.inverse_bind_matrices.resize(source.joints_count);
            for (size_t i = 0; i < out.inverse_bind_matrices.size(); ++i)
            {
                for (size_t c = 0; c < 16; ++c)
                {
                    out.inverse_bind_matrices[i].m[c] = static_cast<double>(values[(i * 16) + c]);
                }
            }
            return true;
        }

        bool read_camera(
            const cgltf_data &data,
            size_t index,
            const cgltf_camera &source,
            const CameraValues *authored,
            scene::Camera &out,
            ImportContext &ctx
        )
        {
            out.name = json_text(source.name);
            read_passthrough(data, source.extras, source.extensions, source.extensions_count, out.extras);
            const auto authored_or = [authored](std::optional<double> CameraValues::*field, float fallback) {
                return authored != nullptr && (authored->*field).has_value() ? *(authored->*field)
                                                                             : static_cast<double>(fallback);
            };
            switch (source.type)
            {
            case cgltf_camera_type_perspective:
            {
                // NOLINTNEXTLINE(cppcoreguidelines-pro-type-union-access) cgltf selects it via the type check
                const cgltf_camera_perspective &block = source.data.perspective;
                out.projection = scene::Projection::Perspective;
                out.yfov = static_cast<double>(block.yfov);
                out.aspect_ratio = block.has_aspect_ratio != 0 ? static_cast<double>(block.aspect_ratio) : 0.0;
                out.znear = authored_or(&CameraValues::znear, block.znear);
                out.zfar = block.has_zfar != 0 ? authored_or(&CameraValues::zfar, block.zfar)
                                               : std::numeric_limits<double>::infinity();
                // cgltf leaves an absent yfov or znear, which glTF requires, at zero.
                if (!(out.yfov > 0.0) || !(out.znear > 0.0) || !(out.zfar > out.znear) || !(out.aspect_ratio >= 0.0))
                {
                    ctx.fail(indexed_path("camera", index) + ": perspective values are missing or out of range");
                    return false;
                }
                return true;
            }
            case cgltf_camera_type_orthographic:
            {
                // NOLINTNEXTLINE(cppcoreguidelines-pro-type-union-access) cgltf selects it via the type check
                const cgltf_camera_orthographic &orthographic = source.data.orthographic;
                out.projection = scene::Projection::Orthographic;
                out.xmag = std::abs(static_cast<double>(orthographic.xmag));
                out.ymag = std::abs(static_cast<double>(orthographic.ymag));
                if (orthographic.xmag < 0.0f || orthographic.ymag < 0.0f)
                {
                    // The specification says they should not be negative, and not what it means if they are.
                    ctx.diagnostics.note(indexed_path("camera", index) + ": negative magnification read as positive");
                }
                out.znear = authored_or(&CameraValues::znear, orthographic.znear);
                out.zfar = authored_or(&CameraValues::zfar, orthographic.zfar);
                // As above, for the four values glTF requires. znear may be 0, so only the JSON
                // tells an absent one apart.
                const bool znear_missing = authored != nullptr && !authored->znear.has_value();
                if (out.xmag == 0.0 || out.ymag == 0.0 || znear_missing || !(out.znear >= 0.0) ||
                    !(out.zfar > out.znear))
                {
                    ctx.fail(indexed_path("camera", index) + ": orthographic values are missing or out of range");
                    return false;
                }
                return true;
            }
            case cgltf_camera_type_invalid:
            case cgltf_camera_type_max_enum:
                break;
            }
            ctx.fail(indexed_path("camera", index) + ": type is invalid");
            return false;
        }

        bool read_light(
            const cgltf_data &data, size_t index, const cgltf_light &source, scene::Light &out, ImportContext &ctx
        )
        {
            out.name = json_text(source.name);
            read_passthrough(data, source.extras, nullptr, 0, out.extras);
            switch (source.type)
            {
            case cgltf_light_type_directional:
                out.type = scene::LightType::Directional;
                break;
            case cgltf_light_type_point:
                out.type = scene::LightType::Point;
                break;
            case cgltf_light_type_spot:
                out.type = scene::LightType::Spot;
                break;
            case cgltf_light_type_invalid:
            case cgltf_light_type_max_enum:
                ctx.fail(indexed_path("light", index) + ": type is invalid");
                return false;
            }

            out.color = { source.color[0], source.color[1], source.color[2] };
            out.intensity = source.intensity;
            out.unit = scene::LightUnit::Photometric;
            // A directional light's illuminance does not change with distance.
            out.decay =
                source.type == cgltf_light_type_directional ? scene::LightDecay::None : scene::LightDecay::Quadratic;
            // cgltf stores 0 for an absent range; glTF means infinity.
            out.range = source.range > 0.0f ? source.range : std::numeric_limits<float>::infinity();
            out.inner_cone = source.spot_inner_cone_angle;
            out.outer_cone = source.spot_outer_cone_angle;
            return true;
        }
    } // namespace

    bool read_objects(
        const cgltf_data &data,
        const std::vector<CameraValues> &cameras,
        scene::Scene &out,
        ImportContext &ctx,
        ZeroFillBudget &budget
    )
    {
        out.skins.resize(data.skins_count);
        for (size_t i = 0; i < data.skins_count; ++i)
        {
            if (!read_skin(data, i, data.skins[i], out.skins[i], ctx, budget))
            {
                return false;
            }
        }

        out.cameras.resize(data.cameras_count);
        for (size_t i = 0; i < data.cameras_count; ++i)
        {
            const CameraValues *authored = i < cameras.size() ? &cameras[i] : nullptr;
            if (!read_camera(data, i, data.cameras[i], authored, out.cameras[i], ctx))
            {
                return false;
            }
        }

        out.lights.resize(data.lights_count);
        for (size_t i = 0; i < data.lights_count; ++i)
        {
            if (!read_light(data, i, data.lights[i], out.lights[i], ctx))
            {
                return false;
            }
        }

        out.variants.resize(data.variants_count);
        for (size_t i = 0; i < data.variants_count; ++i)
        {
            out.variants[i] = json_text(data.variants[i].name);
        }
        return true;
    }
} // namespace importer::gltf

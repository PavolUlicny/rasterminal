#include "src/import/formats/fbx_objects.h"

#include "src/import/blender.h"
#include "src/import/context.h"
#include "src/import/diagnostics.h"
#include "src/import/formats/fbx_props.h"
#include "src/scene/scene.h"
#include "src/scene/types.h"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <numbers>
#include <string>
#include <string_view>
#include <utility>

#include "ufbx.h"

// NOLINTBEGIN(cppcoreguidelines-pro-type-union-access) ufbx public structs store fields in anonymous unions

namespace importer::fbx
{
    namespace
    {
        constexpr double kPi = std::numbers::pi;
        constexpr double kHalfSqrt2 = 0.70710678118654752;

        void read_camera(const ufbx_camera &camera, scene::Camera &out)
        {
            out.name = text(camera.name);
            out.extras.properties = properties(camera.props, true);
            // ufbx reports 0 for NearPlane, FarPlane and the field of view a camera does not
            // author, and the vertical extent can come from any of several properties
            // (FieldOfView, FieldOfViewY, FocalLength with film size), so a property lookup
            // cannot name them all: a non-positive value is read as absent and keeps the
            // scene default.
            if (camera.near_plane > 0.0)
            {
                out.znear = camera.near_plane;
            }
            if (camera.far_plane > out.znear)
            {
                out.zfar = camera.far_plane;
            }
            switch (camera.projection_mode)
            {
            case UFBX_PROJECTION_MODE_ORTHOGRAPHIC:
                out.projection = scene::Projection::Orthographic;
                // ufbx reports the full extent, so the half extents the scene stores are half. It
                // scales the extent by OrthoZoom, which a file can set to 0 or below.
                if (std::isfinite(camera.orthographic_size.x) && camera.orthographic_size.x > 0.0 &&
                    std::isfinite(camera.orthographic_size.y) && camera.orthographic_size.y > 0.0)
                {
                    out.xmag = camera.orthographic_size.x / 2.0;
                    out.ymag = camera.orthographic_size.y / 2.0;
                }
                break;
            case UFBX_PROJECTION_MODE_PERSPECTIVE:
            case UFBX_PROJECTION_MODE_FORCE_32BIT:
                out.projection = scene::Projection::Perspective;
                // ApertureMode 3 without a focal length divides by zero inside ufbx.
                if (std::isfinite(camera.field_of_view_tan.y) && camera.field_of_view_tan.y > 0.0)
                {
                    out.yfov = 2.0 * std::atan(camera.field_of_view_tan.y);
                    // The frustum's own shape, not the render resolution's: ApertureMode 0
                    // states both angles, and gate fit None or Stretch keeps the film's aspect.
                    const double aspect = camera.field_of_view_tan.x / camera.field_of_view_tan.y;
                    out.aspect_ratio = std::isfinite(aspect) && aspect > 0.0 ? aspect : 0.0;
                }
                break;
            }
        }

        void read_light(const ufbx_light &light, bool watts, scene::Light &out, ImportContext &ctx)
        {
            out.name = text(light.name);
            out.extras.properties = properties(light.props, true);
            switch (light.type)
            {
            case UFBX_LIGHT_POINT:
                out.type = scene::LightType::Point;
                break;
            case UFBX_LIGHT_DIRECTIONAL:
                out.type = scene::LightType::Directional;
                break;
            case UFBX_LIGHT_SPOT:
                out.type = scene::LightType::Spot;
                break;
            case UFBX_LIGHT_AREA:
                out.type = scene::LightType::Area;
                break;
            case UFBX_LIGHT_VOLUME:
                out.type = scene::LightType::Point;
                ctx.diagnostics.note("light '" + out.name + "': volume light loaded as a point light");
                break;
            case UFBX_LIGHT_TYPE_FORCE_32BIT:
                out.type = scene::LightType::Point;
                break;
            }

            switch (light.decay)
            {
            case UFBX_LIGHT_DECAY_NONE:
                out.decay = scene::LightDecay::None;
                break;
            case UFBX_LIGHT_DECAY_LINEAR:
                out.decay = scene::LightDecay::Linear;
                break;
            case UFBX_LIGHT_DECAY_QUADRATIC:
                out.decay = scene::LightDecay::Quadratic;
                break;
            case UFBX_LIGHT_DECAY_CUBIC:
                out.decay = scene::LightDecay::Cubic;
                break;
            case UFBX_LIGHT_DECAY_FORCE_32BIT:
                out.decay = scene::LightDecay::Quadratic;
                break;
            }

            out.color = { static_cast<float>(light.color.x), static_cast<float>(light.color.y),
                          static_cast<float>(light.color.z) };
            // ufbx already divides FBX's percent intensity by 100, which leaves Blender's lights
            // in watts.
            out.intensity = static_cast<float>(light.intensity);
            out.unit = watts ? scene::LightUnit::Watts : scene::LightUnit::Relative;
            // FBX states full cone angles in degrees; the scene stores radians from the axis.
            out.inner_cone = static_cast<float>(light.inner_angle * (kPi / 360.0));
            out.outer_cone = static_cast<float>(light.outer_angle * (kPi / 360.0));
            out.casts_shadows = light.cast_shadows;
            // Far attenuation ends the light at FarAttenuationEnd, which is the scene's range.
            // The fade-out from FarAttenuationStart and near attenuation, a fade-in close to the
            // light, have no scene field.
            if (ufbx_find_int(&light.props, "EnableFarAttenuation", 0) != 0)
            {
                const double end = ufbx_find_real(&light.props, "FarAttenuationEnd", 0.0);
                if (std::isfinite(end) && end > 0.0)
                {
                    out.range = static_cast<float>(end);
                }
                if (ufbx_find_real(&light.props, "FarAttenuationStart", 0.0) != 0.0)
                {
                    ctx.diagnostics.note("light '" + out.name + "': far attenuation start is not supported, dropped");
                }
            }
            if (ufbx_find_int(&light.props, "EnableNearAttenuation", 0) != 0)
            {
                ctx.diagnostics.note("light '" + out.name + "': near attenuation is not supported, dropped");
            }
            if (!light.cast_light)
            {
                out.extras.properties.push_back(scene::Property{ "cast_light", "false" });
            }
        }

        void read_lod_group(const ufbx_node &node, const ufbx_lod_group &group, ImportContext &ctx, scene::Scene &out)
        {
            const std::string name = text(node.name);
            const size_t level_count = std::min(node.children.count, group.lod_levels.count);
            if (node.children.count != group.lod_levels.count)
            {
                ctx.diagnostics.note(
                    "LOD group '" + name + "': " + std::to_string(node.children.count) + " children, " +
                    std::to_string(group.lod_levels.count) + " levels"
                );
            }

            scene::LodGroup lod;
            lod.levels.reserve(level_count);
            for (size_t i = 0; i < level_count; i++)
            {
                lod.levels.push_back(node.children.data[i]->typed_id);
            }
            // ufbx gives the first level no authored distance (0, or 100 percent for relative
            // groups): FBX's Thresholds|LevelN is the switch to level N + 1.
            const double scale = group.relative_distances ? 0.01 : 1.0;
            for (size_t i = 1; i < level_count; i++)
            {
                lod.thresholds.push_back(group.lod_levels.data[i].distance * scale);
            }
            lod.metric = group.relative_distances ? scene::LodMetric::ScreenCoverage : scene::LodMetric::Distance;
            // Distances grow and screen percentages shrink from level to level.
            for (size_t i = 0; i < lod.thresholds.size(); i++)
            {
                const double threshold = lod.thresholds[i];
                const bool against = i > 0 && (group.relative_distances ? threshold > lod.thresholds[i - 1]
                                                                        : threshold < lod.thresholds[i - 1]);
                // ufbx counts levels by children as well, and reads a threshold the file lacks as 0.
                const std::string key = "Thresholds|Level" + std::to_string(i);
                const char *problem = ufbx_find_prop(&group.props, key.c_str()) == nullptr ? "is missing"
                                      : !std::isfinite(threshold)                          ? "is not finite"
                                      : threshold < 0.0                                    ? "is negative"
                                      : against                                            ? "is out of order"
                                                                                           : nullptr;
                if (problem != nullptr)
                {
                    std::string note = "LOD group '" + name + "': ";
                    note += key;
                    note += ' ';
                    note += problem;
                    note += ", thresholds are empty";
                    ctx.diagnostics.note(std::move(note));
                    lod.thresholds.clear();
                    break;
                }
            }

            scene::Node &target = out.nodes[node.typed_id];
            // The distance limits are camera distances whatever the level metric, so they become
            // the cull bound only for distance groups and are kept as properties otherwise.
            if (group.use_distance_limit)
            {
                target.extras.properties.push_back(scene::Property{ "lod_distance_min",
                                                                    number_text(group.distance_limit_min) });
                if (group.relative_distances)
                {
                    target.extras.properties.push_back(scene::Property{ "lod_distance_max",
                                                                        number_text(group.distance_limit_max) });
                }
                else if (std::isfinite(group.distance_limit_max))
                {
                    lod.cull = group.distance_limit_max;
                }
                else
                {
                    ctx.diagnostics.note("LOD group '" + name + "': maximum distance is not finite, nothing is culled");
                }
            }
            if (group.ignore_parent_transform)
            {
                target.extras.properties.push_back(scene::Property{ "lod_world_space", "true" });
            }
            target.lod = std::move(lod);
        }

        // Blender's binary exporter writes the creator
        // "Blender (stable FBX IO) - <Blender version> - <exporter version>". Its ASCII exporter
        // is older than 2.80, which made light energy watts.
        bool states_watts(const ufbx_scene &fbx)
        {
            if (fbx.metadata.exporter != UFBX_EXPORTER_BLENDER_BINARY)
            {
                return false;
            }
            const std::string creator = text(fbx.metadata.creator);
            const size_t dash = creator.find(" - ");
            return dash != std::string::npos && blender_lights_are_watts(std::string_view(creator).substr(dash + 3));
        }
    } // namespace

    void read_cameras_and_lights(const ufbx_scene &fbx, ImportContext &ctx, scene::Scene &out)
    {
        out.cameras.resize(fbx.cameras.count);
        for (size_t i = 0; i < fbx.cameras.count; i++)
        {
            const ufbx_camera &camera = *fbx.cameras.data[i];
            read_camera(camera, out.cameras[camera.typed_id]);
        }

        const bool watts = states_watts(fbx);
        out.lights.resize(fbx.lights.count);
        for (size_t i = 0; i < fbx.lights.count; i++)
        {
            const ufbx_light &light = *fbx.lights.data[i];
            read_light(light, watts, out.lights[light.typed_id], ctx);
        }
    }

    void attach_objects(const ufbx_scene &fbx, ImportContext &ctx, scene::Scene &out)
    {
        out.nodes.reserve(out.nodes.size() + fbx.nodes.count);
        for (size_t i = 0; i < fbx.nodes.count; i++)
        {
            const ufbx_node &node = *fbx.nodes.data[i];
            if (node.camera == nullptr && node.light == nullptr)
            {
                continue;
            }

            // A scene camera looks down its node's -Z with +Y up and an FBX camera down +X with
            // +Y up: -90 degrees about Y. A scene light points down -Z and an FBX light down
            // -Y: -90 degrees about X. A helper node carries that rotation, because ufbx's
            // target_camera_axes and target_light_axes turn the camera or light node itself and
            // with it that node's children.
            const auto index = static_cast<uint32_t>(out.nodes.size());
            out.nodes.emplace_back();
            scene::Node &helper = out.nodes.back();
            helper.parent = static_cast<uint32_t>(i);
            if (node.camera != nullptr)
            {
                helper.local.trs.rotation = { 0.0, -kHalfSqrt2, 0.0, kHalfSqrt2 };
                helper.camera = node.camera->typed_id;
            }
            else
            {
                helper.local.trs.rotation = { -kHalfSqrt2, 0.0, 0.0, kHalfSqrt2 };
                helper.light = node.light->typed_id;
            }
            out.nodes[i].children.push_back(index);
        }

        for (size_t i = 0; i < fbx.nodes.count; i++)
        {
            const ufbx_node &node = *fbx.nodes.data[i];
            if (node.attrib_type != UFBX_ELEMENT_LOD_GROUP)
            {
                continue;
            }
            const ufbx_lod_group *group = ufbx_as_lod_group(node.attrib);
            if (group != nullptr)
            {
                read_lod_group(node, *group, ctx, out);
            }
        }
    }
} // namespace importer::fbx

// NOLINTEND(cppcoreguidelines-pro-type-union-access)

#include "src/import/formats/assimp_objects.h"

#include "src/import/blender.h"
#include "src/import/context.h"
#include "src/import/formats/assimp_geometry.h"
#include "src/import/formats/assimp_collada_scan.h"
#include "src/import/formats/assimp_ogex_scan.h"
#include "src/scene/attributes.h"
#include "src/scene/scene.h"
#include "src/scene/types.h"

#include <assimp/camera.h>
#include <assimp/light.h>
#include <assimp/matrix3x3.h>
#include <assimp/matrix4x4.h>
#include <assimp/mesh.h>
#include <assimp/quaternion.h>
#include <assimp/scene.h>
#include <assimp/types.h>
#include <assimp/vector3.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <map>
#include <numbers>
#include <numeric>
#include <optional>
#include <set>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace importer::assimp
{
    namespace
    {
        constexpr double kPi = std::numbers::pi;

        bool finite(float value)
        {
            return std::isfinite(value);
        }

        bool finite(const aiVector3D &value)
        {
            return finite(value.x) && finite(value.y) && finite(value.z);
        }

        // Assimp matrices are row-major with the translation in a4 b4 c4; the scene stores
        // column-major, so elements transpose on the way in.
        scene::dmat4 to_matrix(const aiMatrix4x4 &source)
        {
            scene::dmat4 out;
            for (unsigned int row = 0; row < 4; row++)
            {
                for (unsigned int column = 0; column < 4; column++)
                {
                    out.m[(column * 4) + row] = static_cast<double>(source[row][column]);
                }
            }
            return out;
        }

        bool normalized(float x, float y, float z, float &nx, float &ny, float &nz)
        {
            const float magnitude = std::sqrt((x * x) + (y * y) + (z * z));
            if (!(magnitude > 1e-12f))
            {
                return false;
            }
            nx = x / magnitude;
            ny = y / magnitude;
            nz = z / magnitude;
            return true;
        }

        // Rotation taking the scene's -Z to `forward` and +Y to `up`, both relative to the
        // node the source names: f = normalize(forward), r = normalize(cross(f, up)),
        // u = cross(r, f), rotation matrix columns r, u, -f. False, leaving `out` untouched,
        // when forward is zero, either vector is non-finite, or up is zero or parallel to
        // forward; `any_perpendicular_up` completes the frame with an arbitrary perpendicular
        // up instead, which lights allow because their roll carries no meaning.
        bool
        look_rotation(const aiVector3D &forward, const aiVector3D &up, bool any_perpendicular_up, scene::dquat &out)
        {
            if (!finite(forward) || !finite(up))
            {
                return false;
            }
            float fx = 0.0f;
            float fy = 0.0f;
            float fz = 0.0f;
            if (!normalized(forward.x, forward.y, forward.z, fx, fy, fz))
            {
                return false;
            }

            float ax = 0.0f;
            float ay = 0.0f;
            float az = 0.0f;
            const bool has_up = normalized(up.x, up.y, up.z, ax, ay, az);
            float rx = 0.0f;
            float ry = 0.0f;
            float rz = 0.0f;
            if (!has_up || !normalized((fy * az) - (fz * ay), (fz * ax) - (fx * az), (fx * ay) - (fy * ax), rx, ry, rz))
            {
                if (!any_perpendicular_up)
                {
                    return false;
                }
                ax = 0.0f;
                ay = 1.0f;
                az = 0.0f;
                if (std::fabs(fy) > 0.9f)
                {
                    ax = 1.0f;
                    ay = 0.0f;
                    az = 0.0f;
                }
                if (!normalized((fy * az) - (fz * ay), (fz * ax) - (fx * az), (fx * ay) - (fy * ax), rx, ry, rz))
                {
                    return false;
                }
            }

            const float ux = (ry * fz) - (rz * fy);
            const float uy = (rz * fx) - (rx * fz);
            const float uz = (rx * fy) - (ry * fx);
            const aiQuaternion value(aiMatrix3x3(rx, ux, -fx, ry, uy, -fy, rz, uz, -fz));
            out = { static_cast<double>(value.x), static_cast<double>(value.y), static_cast<double>(value.z),
                    static_cast<double>(value.w) };
            return true;
        }

        // Appends a helper node as the last child of `parent`. False when the node index range
        // is exhausted, which the caller reports as an oversized scene.
        bool append_helper_node(scene::Scene &out, uint32_t parent, const std::string &name, uint32_t &index)
        {
            if (out.nodes.size() >= scene::NONE)
            {
                return false;
            }
            index = static_cast<uint32_t>(out.nodes.size());
            scene::Node &node = out.nodes.emplace_back();
            node.name = name;
            node.parent = parent;
            out.nodes[parent].children.push_back(index);
            return true;
        }

        // A non-finite position would make the helper node's transform fail validation, so it
        // keeps the origin and a note.
        void set_helper_translation(
            const aiVector3D &position,
            const std::string &kind,
            const std::string &name,
            scene::Node &node,
            ImportContext &ctx
        )
        {
            if (finite(position))
            {
                node.local.trs.translation = { static_cast<double>(position.x), static_cast<double>(position.y),
                                               static_cast<double>(position.z) };
                return;
            }
            ctx.diagnostics.note(kind + " '" + name + "': non-finite position");
        }

        // Reads the projection a Collada <optics> states, per the 1.4.1 schema: a perspective
        // angle with an aspect ratio, both angles, or an orthographic magnification, which is
        // a half extent, with an aspect ratio. Nothing when the file leaves the projection
        // underdetermined or states a value it cannot mean, so the caller keeps Assimp's
        // reading.
        std::optional<scene::Camera>
        read_collada_projection(const ColladaCamera &authored, const std::string &name, ImportContext &ctx)
        {
            constexpr double kDegreesToRadians = kPi / 180.0;
            const auto angle_stated = [](const std::optional<double> &value)
            { return !value || (*value > 0.0 && *value < 180.0); };
            const auto size_stated = [](const std::optional<double> &value) { return !value || *value > 0.0; };
            // An orthographic volume may start at or behind the camera; a perspective one cannot.
            const bool clip_planes = authored.znear && authored.zfar && std::isfinite(*authored.znear) &&
                                     *authored.zfar > *authored.znear &&
                                     (authored.orthographic || *authored.znear > 0.0);
            if (!angle_stated(authored.xfov) || !angle_stated(authored.yfov) || !size_stated(authored.xmag) ||
                !size_stated(authored.ymag) || !size_stated(authored.aspect_ratio) || !clip_planes)
            {
                return std::nullopt;
            }
            scene::Camera camera;
            camera.name = name;
            camera.znear = *authored.znear;
            camera.zfar = *authored.zfar;
            const auto degrees = [](double value) { return value * kDegreesToRadians; };
            if (authored.orthographic)
            {
                camera.projection = scene::Projection::Orthographic;
                if (authored.xmag && authored.ymag)
                {
                    camera.xmag = *authored.xmag;
                    camera.ymag = *authored.ymag;
                }
                else if (authored.xmag)
                {
                    // Without an aspect Collada gives the other extent to the viewport, which
                    // the scene has no field for, so the square view's extent stands in.
                    camera.xmag = *authored.xmag;
                    camera.ymag = authored.aspect_ratio ? *authored.xmag / *authored.aspect_ratio : *authored.xmag;
                    if (!authored.aspect_ratio)
                    {
                        ctx.diagnostics.note("camera '" + camera.name + "': only xmag is stated, ymag read as xmag");
                    }
                }
                else if (authored.ymag)
                {
                    camera.ymag = *authored.ymag;
                    camera.xmag = authored.aspect_ratio ? *authored.ymag * *authored.aspect_ratio : *authored.ymag;
                    if (!authored.aspect_ratio)
                    {
                        ctx.diagnostics.note("camera '" + camera.name + "': only ymag is stated, xmag read as ymag");
                    }
                }
                else
                {
                    return std::nullopt;
                }
                return camera;
            }
            camera.projection = scene::Projection::Perspective;
            if (authored.xfov && authored.yfov)
            {
                camera.yfov = degrees(*authored.yfov);
                camera.aspect_ratio = std::tan(degrees(*authored.xfov) / 2.0) / std::tan(camera.yfov / 2.0);
            }
            else if (authored.yfov)
            {
                camera.yfov = degrees(*authored.yfov);
                camera.aspect_ratio = authored.aspect_ratio.value_or(0.0);
            }
            else if (authored.xfov)
            {
                // Without an aspect Collada derives the vertical angle from the viewport,
                // which the scene cannot hold next to a vertical angle; the square view is the
                // one whose horizontal angle is the stated one.
                camera.aspect_ratio = authored.aspect_ratio.value_or(1.0);
                camera.yfov = 2.0 * std::atan(std::tan(degrees(*authored.xfov) / 2.0) / camera.aspect_ratio);
                if (!authored.aspect_ratio)
                {
                    ctx.diagnostics.note(
                        "camera '" + camera.name + "': only a horizontal angle is stated, read as a square view"
                    );
                }
            }
            else
            {
                return std::nullopt;
            }
            return camera;
        }

        // An OpenGEX camera from the parameters its object states; one it leaves out keeps the
        // scene's default, since the spec leaves it to the application. Nothing when an angle
        // is not between 0 and 180 degrees or the clip planes are not ordered, so the caller
        // keeps Assimp's reading.
        std::optional<scene::Camera> read_ogex_camera(
            const OgexCamera &stated, double radians_per_angle_unit, const std::string &name, ImportContext &ctx
        )
        {
            const auto radians = [radians_per_angle_unit](const std::optional<double> &value)
            { return value ? std::optional<double>(*value * radians_per_angle_unit) : std::nullopt; };
            const std::optional<double> fovx = radians(stated.fovx);
            const std::optional<double> fovy = radians(stated.fovy);
            const auto angle = [](const std::optional<double> &value)
            { return !value || (*value > 0.0 && *value < kPi); };
            scene::Camera camera;
            camera.name = name;
            camera.znear = stated.znear.value_or(camera.znear);
            camera.zfar = stated.zfar.value_or(camera.zfar);
            if (!angle(fovx) || !angle(fovy) || !(camera.znear > 0.0) || !(camera.zfar > camera.znear))
            {
                return std::nullopt;
            }
            if (fovy)
            {
                camera.yfov = *fovy;
                camera.aspect_ratio = fovx ? std::tan(*fovx / 2.0) / std::tan(*fovy / 2.0) : 0.0;
            }
            else if (fovx)
            {
                // The square view is the one whose vertical angle is the stated horizontal one.
                camera.yfov = *fovx;
                camera.aspect_ratio = 1.0;
                ctx.diagnostics.note(
                    "camera '" + name + "': the source states one angle and no aspect ratio, read as a square view"
                );
            }
            return camera;
        }

        scene::Camera read_camera(
            const aiCamera &source,
            const std::string &extension,
            double radians_per_angle_unit,
            const ColladaCamera *authored,
            const OgexCamera *ogex,
            ImportContext &ctx
        )
        {
            scene::Camera camera;
            camera.name = source.mName.C_Str();
            if (authored != nullptr)
            {
                if (std::optional<scene::Camera> projected = read_collada_projection(*authored, camera.name, ctx))
                {
                    return *projected;
                }
                ctx.diagnostics.note("camera '" + camera.name + "': its optics state no usable projection");
            }
            if (ogex != nullptr)
            {
                if (std::optional<scene::Camera> stated =
                        read_ogex_camera(*ogex, radians_per_angle_unit, camera.name, ctx))
                {
                    return *stated;
                }
                ctx.diagnostics.note("camera '" + camera.name + "': its parameters state no usable projection");
            }
            camera.znear = static_cast<double>(source.mClipPlaneNear);
            camera.zfar = static_cast<double>(source.mClipPlaneFar);
            if (source.mOrthographicWidth > 0.0f)
            {
                camera.projection = scene::Projection::Orthographic;
                camera.xmag = static_cast<double>(source.mOrthographicWidth);
                camera.ymag = source.mAspect > 0.0f ? camera.xmag / static_cast<double>(source.mAspect) : camera.xmag;
                return camera;
            }
            camera.projection = scene::Projection::Perspective;
            if (extension == ".irr" || extension == ".irrmesh")
            {
                // Irrlicht states the vertical angle (Fovy); Assimp multiplies it by the aspect
                // when there is one and calls the product horizontal.
                const auto aspect = static_cast<double>(source.mAspect);
                camera.aspect_ratio = aspect > 0.0 ? aspect : 0.0;
                camera.yfov = static_cast<double>(source.mHorizontalFOV) / (aspect > 0.0 ? aspect : 1.0);
                return camera;
            }
            const double horizontal_fov = static_cast<double>(source.mHorizontalFOV) * radians_per_angle_unit;
            if (source.mAspect <= 0.0f)
            {
                // The other importers this build enables store a horizontal angle, while a vertical
                // one needs the aspect the file does not state; the scene's yfov is vertical,
                // so the square view's angle is the closest it holds. Assbin copies this field
                // unchanged on both ends, so it is no different.
                camera.yfov = horizontal_fov;
                camera.aspect_ratio = 1.0;
                ctx.diagnostics.note(
                    "camera '" + camera.name +
                    "': the source states one angle and no aspect ratio, read as a square view"
                );
                return camera;
            }
            camera.aspect_ratio = static_cast<double>(source.mAspect);
            // camera.h documents a half angle, but the importers this build enables store the
            // full horizontal angle (only the disabled FBX converter halves it).
            camera.yfov = 2.0 * std::atan(std::tan(horizontal_fov / 2.0) / static_cast<double>(source.mAspect));
            return camera;
        }

        scene::Light read_light(const aiLight &source, const std::string &extension, bool watts, ImportContext &ctx)
        {
            scene::Light light;
            light.name = source.mName.C_Str();
            switch (source.mType)
            {
            case aiLightSource_DIRECTIONAL:
                light.type = scene::LightType::Directional;
                break;
            case aiLightSource_SPOT:
                light.type = scene::LightType::Spot;
                break;
            case aiLightSource_AMBIENT:
                light.type = scene::LightType::Ambient;
                break;
            case aiLightSource_AREA:
                light.type = scene::LightType::Area;
                break;
            case aiLightSource_POINT:
                light.type = scene::LightType::Point;
                break;
            default:
                light.type = scene::LightType::Point;
                ctx.diagnostics.note("light '" + light.name + "': undefined type, loaded as a point light");
                break;
            }
            // Importers fold the intensity into the color, which may exceed 1. Ambient
            // lights carry it in mColorAmbient and zero mColorDiffuse (ColladaLoader).
            const aiColor3D &color =
                source.mType == aiLightSource_AMBIENT ? source.mColorAmbient : source.mColorDiffuse;
            light.color = { color.r, color.g, color.b };
            // Blender's Collada exporter writes the light's power as its color and constant
            // attenuation, but Blender's lights always fall off with the square of distance and
            // its importer ignores the attenuation terms.
            if (watts)
            {
                light.unit = scene::LightUnit::Watts;
            }
            else if (light.type == scene::LightType::Point || light.type == scene::LightType::Spot)
            {
                light.attenuation = { source.mAttenuationConstant, source.mAttenuationLinear,
                                      source.mAttenuationQuadratic };
            }
            if (light.type == scene::LightType::Spot)
            {
                // Assimp's cone angles span the full cone and the scene measures them from the
                // axis, but the X3D reader copies beamWidth and cutOffAngle, which X3D already
                // measures from the axis.
                const bool full_cone = extension != ".x3d" && extension != ".x3db";
                light.inner_cone = full_cone ? source.mAngleInnerCone / 2.0f : source.mAngleInnerCone;
                light.outer_cone = full_cone ? source.mAngleOuterCone / 2.0f : source.mAngleOuterCone;
            }
            if (light.type == scene::LightType::Area)
            {
                light.area_size = { source.mSize.x, source.mSize.y };
            }
            return light;
        }

        void read_cameras(
            const aiScene &source,
            const std::string &extension,
            double radians_per_angle_unit,
            const std::map<std::string, ColladaCamera> &authored_cameras,
            const std::map<std::string, OgexCamera> &ogex_cameras,
            const NodeLookup &nodes,
            ImportContext &ctx,
            scene::Scene &out,
            bool &ok
        )
        {
            for (unsigned int i = 0; i < source.mNumCameras && ok; ++i)
            {
                const aiCamera &camera = *source.mCameras[i];
                const std::string name = camera.mName.C_Str();
                const auto found = nodes.find(name);
                if (found == nodes.end())
                {
                    ctx.diagnostics.note("camera '" + name + "': no node of that name, skipped");
                    continue;
                }
                const auto authored = authored_cameras.find(name);
                const ColladaCamera *const collada = authored != authored_cameras.end() ? &authored->second : nullptr;
                // Assimp names a Collada node without id or sid by this prefix, which the
                // optics reader cannot reproduce.
                if (collada == nullptr && name.starts_with("$ColladaAutoName$"))
                {
                    ctx.diagnostics.note(
                        "camera '" + name + "': its node has no id or sid, so its optics were not read"
                    );
                }
                const auto camera_index = static_cast<uint32_t>(out.cameras.size());
                const auto stated = ogex_cameras.find(name);
                const OgexCamera *const ogex = stated != ogex_cameras.end() ? &stated->second : nullptr;
                out.cameras.push_back(read_camera(camera, extension, radians_per_angle_unit, collada, ogex, ctx));

                uint32_t helper = scene::NONE;
                if (!append_helper_node(out, found->second, name, helper))
                {
                    ctx.fail("Assimp scene is too large");
                    ok = false;
                    return;
                }
                scene::Node &node = out.nodes[helper];
                node.camera = camera_index;
                set_helper_translation(camera.mPosition, "camera", name, node, ctx);
                if (!look_rotation(camera.mLookAt, camera.mUp, false, node.local.trs.rotation))
                {
                    node.local.trs.rotation = {};
                    ctx.diagnostics.note("camera '" + name + "': degenerate orientation");
                }
            }
        }

        void read_lights(
            const aiScene &source,
            const std::string &extension,
            bool collada,
            const std::map<std::string, double> &hard_spots,
            const NodeLookup &nodes,
            ImportContext &ctx,
            scene::Scene &out,
            bool &ok
        )
        {
            constexpr std::string_view blender = "Blender ";
            const bool from_blender =
                collada && out.source.generator.starts_with(blender) &&
                blender_lights_are_watts(std::string_view(out.source.generator).substr(blender.size()));
            for (unsigned int i = 0; i < source.mNumLights && ok; ++i)
            {
                const aiLight &light = *source.mLights[i];
                const std::string name = light.mName.C_Str();
                const auto found = nodes.find(name);
                if (found == nodes.end())
                {
                    ctx.diagnostics.note("light '" + name + "': no node of that name, skipped");
                    continue;
                }
                const auto light_index = static_cast<uint32_t>(out.lights.size());
                out.lights.push_back(read_light(light, extension, from_blender, ctx));
                if (const auto hard = hard_spots.find(name); hard != hard_spots.end())
                {
                    // Blender writes its spot blend as the exponent; its FBX exporter narrows the
                    // inner cone by the same share.
                    scene::Light &spot = out.lights.back();
                    spot.outer_cone = spot.inner_cone;
                    if (from_blender)
                    {
                        spot.inner_cone =
                            spot.outer_cone * static_cast<float>(1.0 - std::clamp(hard->second, 0.0, 1.0));
                    }
                }

                uint32_t helper = scene::NONE;
                if (!append_helper_node(out, found->second, name, helper))
                {
                    ctx.fail("Assimp scene is too large");
                    ok = false;
                    return;
                }
                scene::Node &node = out.nodes[helper];
                node.light = light_index;
                set_helper_translation(light.mPosition, "light", name, node, ctx);
                scene::dquat rotation;
                if (look_rotation(light.mDirection, light.mUp, true, rotation))
                {
                    node.local.trs.rotation = rotation;
                }
                else if (light.mType == aiLightSource_DIRECTIONAL || light.mType == aiLightSource_SPOT ||
                         light.mType == aiLightSource_AREA)
                {
                    // Point and ambient lights have no authored direction to lose.
                    ctx.diagnostics.note("light '" + name + "': degenerate orientation");
                }
            }
        }

        // One joint set group per primitive of a skinned mesh: each vertex's influences sorted
        // by decreasing weight, split into groups of four with joint 0 and weight 0 padding the
        // unused slots. `joint_of_bone` gives the joint index of each of the mesh's bones.
        // Fails on a weight that is not finite, which has no place in that order.
        [[nodiscard]] bool fill_joint_sets(
            const aiMesh &mesh,
            const std::vector<uint16_t> &joint_of_bone,
            const std::string &skin_name,
            std::set<std::string> &range_noted,
            ImportContext &ctx,
            scene::Primitive &out
        )
        {
            std::vector<std::vector<std::pair<uint16_t, float>>> influences(mesh.mNumVertices);
            for (unsigned int b = 0; b < mesh.mNumBones; ++b)
            {
                const aiBone &bone = *mesh.mBones[b];
                const std::string name = bone.mName.C_Str();
                for (unsigned int w = 0; w < bone.mNumWeights; ++w)
                {
                    const aiVertexWeight &weight = bone.mWeights[w];
                    if (weight.mVertexId >= mesh.mNumVertices)
                    {
                        if (range_noted.insert(name).second)
                        {
                            std::string message = "skin '" + skin_name;
                            message += "': bone '" + name + "' weights a vertex out of range, skipped";
                            ctx.diagnostics.note(std::move(message));
                        }
                        continue;
                    }
                    if (!std::isfinite(weight.mWeight))
                    {
                        std::string message = "skin '" + skin_name;
                        message += "': bone '" + name + "' has a weight that is not finite";
                        ctx.fail(message);
                        return false;
                    }
                    influences[weight.mVertexId].emplace_back(joint_of_bone[b], weight.mWeight);
                }
            }

            const std::vector<char> used = referenced_vertices(mesh);
            size_t max_influences = 0;
            for (size_t v = 0; v < influences.size(); ++v)
            {
                std::vector<std::pair<uint16_t, float>> &pairs = influences[v];
                std::ranges::stable_sort(
                    pairs, [](const std::pair<uint16_t, float> &a, const std::pair<uint16_t, float> &b)
                    { return a.second > b.second; }
                );
                if (used[v] != 0)
                {
                    max_influences = std::max(max_influences, pairs.size());
                }
            }
            const size_t set_count = (max_influences + 3) / 4;
            for (size_t s = 0; s < set_count; ++s)
            {
                scene::JointSet set;
                set.joints.resize(mesh.mNumVertices);
                set.weights.resize(mesh.mNumVertices);
                for (size_t v = 0; v < influences.size(); ++v)
                {
                    const std::vector<std::pair<uint16_t, float>> &pairs = influences[v];
                    std::array<uint16_t, 4> joints = {};
                    float weights[4] = { 0.0f, 0.0f, 0.0f, 0.0f };
                    for (size_t c = 0; c < 4; ++c)
                    {
                        const size_t at = (s * 4) + c;
                        if (at < pairs.size())
                        {
                            joints[c] = pairs[at].first;
                            weights[c] = pairs[at].second;
                        }
                    }
                    set.joints[v] = joints;
                    set.weights[v] = vec4(weights[0], weights[1], weights[2], weights[3]);
                }
                out.vertices.joints.push_back(std::move(set));
            }
            return true;
        }

        const char *morph_method_name(aiMorphingMethod method)
        {
            switch (method)
            {
            case aiMorphingMethod_MORPH_NORMALIZED:
                return "normalized";
            case aiMorphingMethod_MORPH_RELATIVE:
                return "relative";
            case aiMorphingMethod_VERTEX_BLEND:
                return "vertex_blend";
            default:
                return "unknown";
            }
        }
    } // namespace

    NodeLookup nodes_by_name(const scene::Scene &scene)
    {
        NodeLookup lookup;
        for (uint32_t i = 0; i < scene.nodes.size(); ++i)
        {
            lookup.emplace(scene.nodes[i].name, i);
        }
        return lookup;
    }

    bool read_skins(
        const aiScene &source,
        const std::vector<std::vector<uint32_t>> &mesh_lists,
        const NodeLookup &nodes,
        ImportContext &ctx,
        scene::Scene &out
    )
    {
        constexpr size_t kMaxJoints = 65535;
        std::vector<uint32_t> skin_of_mesh(mesh_lists.size(), scene::NONE);
        for (size_t mesh_index = 0; mesh_index < mesh_lists.size(); ++mesh_index)
        {
            const std::vector<uint32_t> &list = mesh_lists[mesh_index];
            if (list.empty())
            {
                continue;
            }
            bool any_bones = false;
            for (const uint32_t index : list)
            {
                any_bones = any_bones || source.mMeshes[index]->mNumBones > 0;
            }
            if (!any_bones)
            {
                continue;
            }

            const std::string skin_name = source.mMeshes[list.front()]->mName.C_Str();
            std::vector<uint32_t> joints;
            std::vector<scene::dmat4> offsets;
            // A bone that several of the mesh's aiMeshes list is one joint per distinct offset
            // matrix: the same node may enter the skin twice, each time with its own bind.
            std::map<uint32_t, std::vector<size_t>> joints_of_node;
            std::vector<std::vector<uint16_t>> joint_of_bone(list.size());
            std::set<std::string> missing;
            bool too_many = false;
            for (size_t p = 0; p < list.size(); ++p)
            {
                const aiMesh &mesh = *source.mMeshes[list[p]];
                for (unsigned int b = 0; b < mesh.mNumBones; ++b)
                {
                    const aiBone &bone = *mesh.mBones[b];
                    const std::string name = bone.mName.C_Str();
                    const auto node = nodes.find(name);
                    if (node == nodes.end())
                    {
                        // One missing bone corrupts every weight that references it.
                        if (missing.insert(name).second)
                        {
                            ctx.diagnostics.note("bone '" + name + "': no node of that name, skipped");
                        }
                        joint_of_bone[p].push_back(0);
                        continue;
                    }
                    const scene::dmat4 offset = to_matrix(bone.mOffsetMatrix);
                    std::vector<size_t> &candidates = joints_of_node[node->second];
                    const auto same = std::ranges::find_if(
                        candidates, [&offsets, &offset](size_t joint) { return offsets[joint].m == offset.m; }
                    );
                    size_t joint = joints.size();
                    if (same != candidates.end())
                    {
                        joint = *same;
                    }
                    else
                    {
                        too_many = too_many || joint >= kMaxJoints;
                        candidates.push_back(joint);
                        joints.push_back(node->second);
                        offsets.push_back(offset);
                    }
                    joint_of_bone[p].push_back(static_cast<uint16_t>(joint));
                }
            }
            if (!missing.empty() || too_many)
            {
                if (missing.empty())
                {
                    ctx.diagnostics.note("skin '" + skin_name + "': more than 65535 joints, skipped");
                }
                continue;
            }

            scene::Skin skin;
            skin.name = skin_name;
            skin.method = scene::SkinningMethod::Linear;
            skin.joints = std::move(joints);
            skin.inverse_bind_matrices = std::move(offsets);
            skin_of_mesh[mesh_index] = static_cast<uint32_t>(out.skins.size());
            out.skins.push_back(std::move(skin));

            std::set<std::string> range_noted;
            for (size_t p = 0; p < list.size(); ++p)
            {
                if (!fill_joint_sets(
                        *source.mMeshes[list[p]], joint_of_bone[p], skin_name, range_noted, ctx,
                        out.meshes[mesh_index].primitives[p]
                    ))
                {
                    return false;
                }
            }
        }
        for (scene::Node &node : out.nodes)
        {
            if (node.mesh < skin_of_mesh.size() && skin_of_mesh[node.mesh] != scene::NONE)
            {
                node.skin = skin_of_mesh[node.mesh];
            }
        }
        return true;
    }

    void read_morph_targets(
        const aiScene &source,
        const std::vector<std::vector<uint32_t>> &mesh_lists,
        ImportContext &ctx,
        scene::Scene &out
    )
    {
        for (size_t mesh_index = 0; mesh_index < mesh_lists.size(); ++mesh_index)
        {
            const std::vector<uint32_t> &list = mesh_lists[mesh_index];
            if (list.empty())
            {
                continue;
            }
            const size_t target_count = std::accumulate(
                list.begin(), list.end(), size_t{ 0 }, [&source](size_t largest, uint32_t index)
                { return std::max(largest, static_cast<size_t>(source.mMeshes[index]->mNumAnimMeshes)); }
            );
            if (target_count == 0)
            {
                continue;
            }

            scene::Mesh &mesh = out.meshes[mesh_index];
            std::vector<std::string> names(target_count);
            std::vector<float> weights(target_count, 0.0f);
            for (size_t t = 0; t < target_count; ++t)
            {
                for (const uint32_t index : list)
                {
                    const aiMesh &candidate = *source.mMeshes[index];
                    if (candidate.mNumAnimMeshes > t)
                    {
                        names[t] = candidate.mAnimMeshes[t]->mName.C_Str();
                        weights[t] = candidate.mAnimMeshes[t]->mWeight;
                        break;
                    }
                }
            }

            std::vector<bool> mismatch_noted(target_count, false);
            for (size_t p = 0; p < list.size(); ++p)
            {
                const aiMesh &base = *source.mMeshes[list[p]];
                scene::Primitive &primitive = mesh.primitives[p];
                primitive.targets.resize(target_count);
                for (size_t t = 0; t < target_count; ++t)
                {
                    primitive.targets[t].name = names[t];
                    scene::MorphShape &shape = primitive.targets[t].shapes.emplace_back();
                    if (base.mNumAnimMeshes <= t)
                    {
                        // The empty shape keeps the target counts equal across primitives.
                        continue;
                    }
                    const aiAnimMesh &anim = *base.mAnimMeshes[t];
                    if (anim.mNumVertices != base.mNumVertices)
                    {
                        if (!mismatch_noted[t])
                        {
                            ctx.diagnostics.note(
                                "mesh '" + mesh.name + "': morph target " + std::to_string(t) +
                                " does not match the mesh, skipped"
                            );
                            mismatch_noted[t] = true;
                        }
                        continue;
                    }
                    // Assimp stores replacement values; the shape stores their deltas.
                    if (anim.HasPositions())
                    {
                        shape.positions.resize(base.mNumVertices);
                        for (unsigned int v = 0; v < base.mNumVertices; ++v)
                        {
                            shape.positions[v] = { anim.mVertices[v].x - base.mVertices[v].x,
                                                   anim.mVertices[v].y - base.mVertices[v].y,
                                                   anim.mVertices[v].z - base.mVertices[v].z };
                        }
                    }
                    if (anim.HasNormals() && base.HasNormals())
                    {
                        shape.normals.resize(base.mNumVertices);
                        for (unsigned int v = 0; v < base.mNumVertices; ++v)
                        {
                            shape.normals[v] = { anim.mNormals[v].x - base.mNormals[v].x,
                                                 anim.mNormals[v].y - base.mNormals[v].y,
                                                 anim.mNormals[v].z - base.mNormals[v].z };
                        }
                    }
                }
            }
            mesh.morph_weights = weights;
            mesh.extras.properties.push_back({ "assimp_morph_method",
                                               morph_method_name(source.mMeshes[list.front()]->mMethod) });
        }
    }

    bool read_cameras_and_lights(
        const aiScene &source,
        const std::string &extension,
        bool collada,
        double radians_per_angle_unit,
        const ColladaNodes &collada_nodes,
        const std::map<std::string, OgexCamera> &ogex_cameras,
        const NodeLookup &nodes,
        ImportContext &ctx,
        scene::Scene &out
    )
    {
        bool ok = true;
        read_cameras(
            source, extension, radians_per_angle_unit, collada_nodes.cameras, ogex_cameras, nodes, ctx, out, ok
        );
        if (ok)
        {
            read_lights(source, extension, collada, collada_nodes.hard_spots, nodes, ctx, out, ok);
        }
        return ok;
    }
} // namespace importer::assimp

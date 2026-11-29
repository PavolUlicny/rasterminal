#include "src/import/formats/assimp_objects.h"

#include "src/import/context.h"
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
#include <numeric>
#include <set>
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

        bool same_offset(const scene::dmat4 &first, const scene::dmat4 &again)
        {
            const auto largest_of = [](const std::array<double, 16> &matrix)
            {
                return std::accumulate(
                    matrix.begin(), matrix.end(), 0.0,
                    [](double largest, double value) { return std::max(largest, std::fabs(value)); }
                );
            };
            const double tolerance = 1e-5 * std::max(largest_of(first.m), largest_of(again.m));
            for (size_t i = 0; i < first.m.size(); ++i)
            {
                if (!(std::fabs(first.m[i] - again.m[i]) <= tolerance))
                {
                    return false;
                }
            }
            return true;
        }

        bool normalized(float x, float y, float z, float &nx, float &ny, float &nz)
        {
            const float length = std::sqrt((x * x) + (y * y) + (z * z));
            if (!(length > 1e-12f))
            {
                return false;
            }
            nx = x / length;
            ny = y / length;
            nz = z / length;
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

        scene::Camera read_camera(const aiCamera &source)
        {
            scene::Camera camera;
            camera.name = source.mName.C_Str();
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
            if (source.mAspect <= 0.0f)
            {
                camera.yfov = static_cast<double>(source.mHorizontalFOV);
                return camera;
            }
            camera.aspect_ratio = static_cast<double>(source.mAspect);
            // camera.h documents a half angle, but every importer this build enables stores
            // the full horizontal angle (only the disabled FBX converter halves it).
            camera.yfov = 2.0 * std::atan(
                                    std::tan(static_cast<double>(source.mHorizontalFOV) / 2.0) /
                                    static_cast<double>(source.mAspect)
                                );
            return camera;
        }

        scene::Light read_light(const aiLight &source, ImportContext &ctx)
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
            if (light.type == scene::LightType::Point || light.type == scene::LightType::Spot)
            {
                light.attenuation = { source.mAttenuationConstant, source.mAttenuationLinear,
                                      source.mAttenuationQuadratic };
            }
            if (light.type == scene::LightType::Spot)
            {
                // Assimp's cone angles span the full cone; the scene measures them from the axis.
                light.inner_cone = source.mAngleInnerCone / 2.0f;
                light.outer_cone = source.mAngleOuterCone / 2.0f;
            }
            if (light.type == scene::LightType::Area)
            {
                light.area_size = { source.mSize.x, source.mSize.y };
            }
            return light;
        }

        void
        read_cameras(const aiScene &source, const NodeLookup &nodes, ImportContext &ctx, scene::Scene &out, bool &ok)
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
                const auto camera_index = static_cast<uint32_t>(out.cameras.size());
                out.cameras.push_back(read_camera(camera));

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

        void
        read_lights(const aiScene &source, const NodeLookup &nodes, ImportContext &ctx, scene::Scene &out, bool &ok)
        {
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
                out.lights.push_back(read_light(light, ctx));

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
        // unused slots. `joint_of_name` maps every bone name of the skin to its joint index.
        void fill_joint_sets(
            const aiMesh &mesh,
            const std::map<std::string, size_t> &joint_of_name,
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
                const auto joint = joint_of_name.find(name);
                if (joint == joint_of_name.end() || joint->second == static_cast<size_t>(-1))
                {
                    continue;
                }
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
                    influences[weight.mVertexId].emplace_back(static_cast<uint16_t>(joint->second), weight.mWeight);
                }
            }

            size_t max_influences = 0;
            for (std::vector<std::pair<uint16_t, float>> &pairs : influences)
            {
                std::stable_sort(
                    pairs.begin(), pairs.end(),
                    [](const std::pair<uint16_t, float> &a, const std::pair<uint16_t, float> &b)
                    { return a.second > b.second; }
                );
                max_influences = std::max(max_influences, pairs.size());
            }
            size_t set_count = (max_influences + 3) / 4;
            if (mesh.mNumBones == 0)
            {
                // A boneless primitive of a skinned mesh still binds, with zero weights.
                set_count = 1;
            }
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

    void read_skins(
        const aiScene &source,
        const std::vector<std::vector<uint32_t>> &mesh_lists,
        const NodeLookup &nodes,
        ImportContext &ctx,
        scene::Scene &out
    )
    {
        constexpr auto kNoJoint = static_cast<size_t>(-1);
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
            std::map<std::string, size_t> joint_of_name;
            std::map<std::string, scene::dmat4> offset_of_name;
            std::vector<uint32_t> joints;
            std::vector<scene::dmat4> offsets;
            bool dead = false;
            for (const uint32_t index : list)
            {
                const aiMesh &mesh = *source.mMeshes[index];
                for (unsigned int b = 0; b < mesh.mNumBones; ++b)
                {
                    const aiBone &bone = *mesh.mBones[b];
                    const std::string name = bone.mName.C_Str();
                    const scene::dmat4 offset = to_matrix(bone.mOffsetMatrix);
                    if (joint_of_name.find(name) != joint_of_name.end())
                    {
                        if (!same_offset(offset_of_name[name], offset))
                        {
                            std::string message = "skin '" + skin_name;
                            message += "': bone '" + name + "' has different offset matrices, using the first";
                            ctx.diagnostics.note(std::move(message));
                        }
                        continue;
                    }
                    const auto node = nodes.find(name);
                    joint_of_name.emplace(name, kNoJoint);
                    offset_of_name.emplace(name, offset);
                    if (node == nodes.end())
                    {
                        // One missing bone corrupts every weight that references it.
                        ctx.diagnostics.note("bone '" + name + "': no node of that name, skipped");
                        dead = true;
                        continue;
                    }
                    joint_of_name[name] = joints.size();
                    joints.push_back(node->second);
                    offsets.push_back(offset);
                }
            }
            if (dead || joints.size() > 65535)
            {
                if (!dead)
                {
                    ctx.diagnostics.note("skin '" + skin_name + "': more than 65535 bones, skipped");
                }
                continue;
            }

            scene::Skin skin;
            skin.name = skin_name;
            skin.method = scene::SkinningMethod::Linear;
            skin.joints = std::move(joints);
            skin.inverse_bind_matrices = std::move(offsets);
            const auto skin_index = static_cast<uint32_t>(out.skins.size());
            out.skins.push_back(std::move(skin));

            std::set<std::string> range_noted;
            for (size_t p = 0; p < list.size(); ++p)
            {
                fill_joint_sets(
                    *source.mMeshes[list[p]], joint_of_name, skin_name, range_noted, ctx,
                    out.meshes[mesh_index].primitives[p]
                );
            }
            for (scene::Node &node : out.nodes)
            {
                if (node.mesh == mesh_index)
                {
                    node.skin = skin_index;
                }
            }
        }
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

    bool read_cameras_and_lights(const aiScene &source, const NodeLookup &nodes, ImportContext &ctx, scene::Scene &out)
    {
        bool ok = true;
        read_cameras(source, nodes, ctx, out, ok);
        if (ok)
        {
            read_lights(source, nodes, ctx, out, ok);
        }
        return ok;
    }
} // namespace importer::assimp

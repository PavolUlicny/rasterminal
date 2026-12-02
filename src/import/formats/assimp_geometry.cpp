#include "src/import/formats/assimp_geometry.h"

#include "src/import/byte_reader.h"
#include "src/import/context.h"
#include "src/import/formats/assimp_off_scan.h"
#include "src/math/linalg.h"
#include "src/scene/attributes.h"
#include "src/scene/scene.h"
#include "src/scene/types.h"

#include <assimp/color4.h>
#include <assimp/defs.h>
#include <assimp/material.h>
#include <assimp/mesh.h>
#include <assimp/scene.h>
#include <assimp/types.h>
#include <assimp/vector3.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <string>
#include <type_traits>
#include <unordered_map>
#include <utility>
#include <vector>

namespace importer::assimp
{
    namespace
    {
        bool finite(ai_real value)
        {
            return std::isfinite(value);
        }

        bool finite(const aiVector3D &value)
        {
            return finite(value.x) && finite(value.y) && finite(value.z);
        }

        bool finite(const aiColor4D &value)
        {
            return finite(value.r) && finite(value.g) && finite(value.b) && finite(value.a);
        }

        // Whether a vertex alpha is authored rather than an importer's fill value. OFF reaches
        // this only when the reader could not recover its vertex lines, where the alpha is
        // tested on the value before 0..255 channels are scaled.
        bool alpha_authored(const std::string &extension, double alpha)
        {
            if (extension == ".off")
            {
                return alpha != 1.0 && alpha != 255.0;
            }
            return alpha < 1.0;
        }

        bool read_indices(
            const aiMesh &mesh, size_t corners, bool reverse_winding, ImportContext &ctx, scene::Primitive &out
        )
        {
            size_t index_count = 0;
            if (!checked_mul(static_cast<size_t>(mesh.mNumFaces), corners, index_count))
            {
                ctx.fail("Assimp scene is too large");
                return false;
            }
            out.indices.reserve(index_count);
            for (unsigned int f = 0; f < mesh.mNumFaces; f++)
            {
                const aiFace &face = mesh.mFaces[f];
                if (face.mIndices == nullptr || face.mNumIndices != corners)
                {
                    ctx.fail("Assimp mesh '" + std::string(mesh.mName.C_Str()) + "' has a malformed face");
                    return false;
                }
                for (unsigned int corner = 0; corner < face.mNumIndices; corner++)
                {
                    if (face.mIndices[corner] >= mesh.mNumVertices)
                    {
                        ctx.fail("Assimp mesh '" + std::string(mesh.mName.C_Str()) + "' has a malformed face");
                        return false;
                    }
                }
                out.indices.push_back(face.mIndices[0]);
                if (corners == 3 && reverse_winding)
                {
                    out.indices.push_back(face.mIndices[2]);
                    out.indices.push_back(face.mIndices[1]);
                }
                else
                {
                    for (unsigned int corner = 1; corner < face.mNumIndices; corner++)
                    {
                        out.indices.push_back(face.mIndices[corner]);
                    }
                }
            }
            return true;
        }

        void append_words(std::vector<uint32_t> &out, float value)
        {
            uint32_t word = 0;
            std::memcpy(&word, &value, sizeof(word));
            out.push_back(word);
        }

        void append_words(std::vector<uint32_t> &out, uint32_t value)
        {
            out.push_back(value);
        }

        void append_words(std::vector<uint32_t> &out, const vec2 &value)
        {
            append_words(out, value.x);
            append_words(out, value.y);
        }

        void append_words(std::vector<uint32_t> &out, const vec3 &value)
        {
            append_words(out, value.x);
            append_words(out, value.y);
            append_words(out, value.z);
        }

        void append_words(std::vector<uint32_t> &out, const vec4 &value)
        {
            append_words(out, value.x);
            append_words(out, value.y);
            append_words(out, value.z);
            append_words(out, value.w);
        }

        void append_words(std::vector<uint32_t> &out, const std::array<uint16_t, 4> &value)
        {
            out.insert(out.end(), value.begin(), value.end());
        }

        // Calls visit(values, per_vertex) for every per-vertex array of the primitive, where one
        // vertex owns per_vertex consecutive elements. The morph shapes must be dense.
        template <typename PrimitiveT, typename Visit> void for_each_vertex_stream(PrimitiveT &primitive, Visit &visit)
        {
            auto &vertices = primitive.vertices;
            visit(vertices.positions, 1);
            visit(vertices.normals, 1);
            visit(vertices.tangents, 1);
            for (auto &set : vertices.uvs)
            {
                visit(set.values, 1);
            }
            for (auto &set : vertices.colors)
            {
                visit(set.values, 1);
            }
            for (auto &set : vertices.joints)
            {
                visit(set.joints, 1);
                visit(set.weights, 1);
            }
            visit(vertices.source_position, 1);
            for (auto &attribute : vertices.custom)
            {
                visit(attribute.values, attribute.components);
            }
            for (auto &target : primitive.targets)
            {
                for (auto &shape : target.shapes)
                {
                    visit(shape.positions, 1);
                    visit(shape.normals, 1);
                    visit(shape.tangents, 1);
                    for (auto &set : shape.uvs)
                    {
                        visit(set, 1);
                    }
                    for (auto &set : shape.colors)
                    {
                        visit(set, 1);
                    }
                }
            }
        }

        // A vertex's key is the bit pattern of all its values, `width` words per vertex.
        struct KeyHash
        {
            const std::vector<uint32_t> *keys = nullptr;
            size_t width = 0;

            size_t operator()(uint32_t vertex) const
            {
                uint64_t hash = 14695981039346656037ULL;
                const size_t begin = static_cast<size_t>(vertex) * width;
                for (size_t i = begin; i < begin + width; i++)
                {
                    hash = (hash ^ (*keys)[i]) * 1099511628211ULL;
                }
                return static_cast<size_t>(hash);
            }
        };

        struct KeyEqual
        {
            const std::vector<uint32_t> *keys = nullptr;
            size_t width = 0;

            bool operator()(uint32_t a, uint32_t b) const
            {
                const auto first = keys->begin() + static_cast<std::ptrdiff_t>(static_cast<size_t>(a) * width);
                const auto second = keys->begin() + static_cast<std::ptrdiff_t>(static_cast<size_t>(b) * width);
                return std::equal(first, first + static_cast<std::ptrdiff_t>(width), second);
            }
        };

        double dot3(const scene::dvec3 &a, const scene::dvec3 &b)
        {
            return (a.x * b.x) + (a.y * b.y) + (a.z * b.z);
        }

        scene::dvec3 cross3(const scene::dvec3 &a, const scene::dvec3 &b)
        {
            return { (a.y * b.z) - (a.z * b.y), (a.z * b.x) - (a.x * b.z), (a.x * b.y) - (a.y * b.x) };
        }

        scene::dvec3 normalized(const scene::dvec3 &v)
        {
            const double length = std::sqrt(dot3(v, v));
            if (!(length > 0.0) || !std::isfinite(length))
            {
                return {};
            }
            return { v.x / length, v.y / length, v.z / length };
        }

        scene::dvec3 to_dvec3(const vec3 &v)
        {
            return { static_cast<double>(v.x), static_cast<double>(v.y), static_cast<double>(v.z) };
        }

        // The frame a projection reads positions in: b, c and the axis a, right-handed.
        // Assimp's branches for the coordinate axes keep its coordinate order: X reads
        // (y, z, x), Y (z, x, y), Z (x, y, z).
        struct ProjectionFrame
        {
            std::array<scene::dvec3, 3> axes;
            int aligned = -1; // 0, 1 or 2 for the X, Y or Z branch
        };

        ProjectionFrame aligned_frame(int axis)
        {
            constexpr scene::dvec3 x = { 1.0, 0.0, 0.0 };
            constexpr scene::dvec3 y = { 0.0, 1.0, 0.0 };
            constexpr scene::dvec3 z = { 0.0, 0.0, 1.0 };
            if (axis == 0)
            {
                return { { y, z, x }, 0 };
            }
            if (axis == 1)
            {
                return { { z, x, y }, 1 };
            }
            return { { x, y, z }, 2 };
        }

        // Assimp takes a branch when the axis, unnormalized, has a component of at least 0.95.
        // Its code for other axes contradicts itself, and nothing fixes the rotation about the
        // axis, so b is any unit vector perpendicular to it.
        ProjectionFrame projection_frame(const scene::dvec3 &axis)
        {
            if (axis.x >= 0.95)
            {
                return aligned_frame(0);
            }
            if (axis.y >= 0.95)
            {
                return aligned_frame(1);
            }
            if (axis.z >= 0.95)
            {
                return aligned_frame(2);
            }
            const scene::dvec3 a = normalized(axis);
            if (dot3(a, a) == 0.0)
            {
                return aligned_frame(1);
            }
            const double ax = std::fabs(a.x);
            const double ay = std::fabs(a.y);
            const double az = std::fabs(a.z);
            const scene::dvec3 reference = ax <= ay && ax <= az ? scene::dvec3{ 1.0, 0.0, 0.0 }
                                           : ay <= az           ? scene::dvec3{ 0.0, 1.0, 0.0 }
                                                                : scene::dvec3{ 0.0, 0.0, 1.0 };
            const scene::dvec3 b = normalized(cross3(reference, a));
            return { { b, cross3(a, b), a }, -1 };
        }

        // The range of the positions a primitive uses along each axis of a frame.
        struct FrameBounds
        {
            std::array<double, 3> low{};
            std::array<double, 3> high{};
        };

        FrameBounds
        frame_bounds(const ProjectionFrame &frame, const std::vector<vec3> &positions, const std::vector<char> &used)
        {
            FrameBounds bounds;
            bounds.low.fill(std::numeric_limits<double>::infinity());
            bounds.high.fill(-std::numeric_limits<double>::infinity());
            for (size_t v = 0; v < positions.size(); v++)
            {
                if (used[v] == 0)
                {
                    continue;
                }
                for (size_t i = 0; i < 3; i++)
                {
                    const double value = dot3(to_dvec3(positions[v]), frame.axes[i]);
                    bounds.low[i] = std::min(bounds.low[i], value);
                    bounds.high[i] = std::max(bounds.high[i], value);
                }
            }
            return bounds;
        }

        // Assimp's formulas (ComputeUVMappingProcess): longitude and latitude about the center
        // of the bounds for a sphere, longitude and height for a cylinder, two coordinates
        // across the bounds for a plane. A flat extent maps to 0 where Assimp divides by zero.
        vec2 project(ProjectionKind kind, const ProjectionFrame &frame, const FrameBounds &bounds, const vec3 &position)
        {
            constexpr double pi = 3.14159265358979323846;
            std::array<double, 3> p{};
            std::array<double, 3> d{};
            for (size_t i = 0; i < 3; i++)
            {
                p[i] = dot3(to_dvec3(position), frame.axes[i]);
                d[i] = p[i] - ((bounds.low[i] + bounds.high[i]) / 2.0);
            }
            const auto across = [&](size_t i)
            {
                const double extent = bounds.high[i] - bounds.low[i];
                return extent > 0.0 ? (p[i] - bounds.low[i]) / extent : 0.0;
            };
            const double longitude = (std::atan2(d[1], d[0]) + pi) / (2.0 * pi);
            if (kind == ProjectionKind::Sphere)
            {
                const double length = std::sqrt((d[0] * d[0]) + (d[1] * d[1]) + (d[2] * d[2]));
                const double latitude = length > 0.0 ? std::asin(std::clamp(d[2] / length, -1.0, 1.0)) : 0.0;
                return { static_cast<float>(longitude), static_cast<float>((latitude + (pi / 2.0)) / pi) };
            }
            if (kind == ProjectionKind::Cylinder)
            {
                return { static_cast<float>(longitude), static_cast<float>(across(2)) };
            }
            // Assimp's Z branch reads (b, c), its others (c, b).
            if (frame.aligned == 2)
            {
                return { static_cast<float>(across(0)), static_cast<float>(across(1)) };
            }
            return { static_cast<float>(across(1)), static_cast<float>(across(0)) };
        }

        // The coordinate axis a direction lies closest to; X for a zero direction.
        int dominant_axis(const scene::dvec3 &direction)
        {
            const double x = std::fabs(direction.x);
            const double y = std::fabs(direction.y);
            const double z = std::fabs(direction.z);
            if (x >= y && x >= z)
            {
                return 0;
            }
            return y >= z ? 1 : 2;
        }

        bool x3d_kind(ProjectionKind kind)
        {
            return kind == ProjectionKind::X3dBox || kind == ProjectionKind::X3dCylinder ||
                   kind == ProjectionKind::X3dSphere || kind == ProjectionKind::X3dBounds;
        }

        // The part of an X3D primitive a face or vertex lies on: for a Box the outward axis
        // (0 +X, 1 -X, 2 +Y, 3 -Y, 4 +Z, 5 -Z), for a Cylinder or Cone 0 the side, 1 the top
        // cap, 2 the bottom cap. A box face's axis comes from its normal and its side from
        // where it lies, so the winding does not matter.
        int x3d_box_part(const scene::dvec3 &normal, const vec3 &position, const FrameBounds &bounds)
        {
            const auto axis = static_cast<size_t>(dominant_axis(normal));
            const double center = (bounds.low.at(axis) + bounds.high.at(axis)) / 2.0;
            const std::array<double, 3> p = { static_cast<double>(position.x), static_cast<double>(position.y),
                                              static_cast<double>(position.z) };
            return static_cast<int>(axis * 2) + (p.at(axis) < center ? 1 : 0);
        }

        // X3D's default texture coordinates, v up, over the mesh's axis-aligned `bounds`.
        // Longitude runs counterclockwise seen from +Y, from 0 at the back (-Z) through 0.5 at
        // the front. A Box face shows the image upright from outside with +Y up, the top with
        // -Z up and the bottom with +Z up. A cap shows it upright when the top (for the bottom
        // cap, the bottom) is tilted toward the viewer at +Z. Composed geometry takes S along
        // the longest extent and T along the next at the same scale, ties going X, Y, Z.
        vec2 x3d_project(ProjectionKind kind, int part, const FrameBounds &bounds, const vec3 &position)
        {
            constexpr double pi = 3.14159265358979323846;
            const std::array<double, 3> p = { static_cast<double>(position.x), static_cast<double>(position.y),
                                              static_cast<double>(position.z) };
            std::array<double, 3> extent{};
            std::array<double, 3> center{};
            for (size_t i = 0; i < 3; i++)
            {
                extent.at(i) = bounds.high.at(i) - bounds.low.at(i);
                center.at(i) = (bounds.low.at(i) + bounds.high.at(i)) / 2.0;
            }
            const auto across = [&](size_t i)
            { return extent.at(i) > 0.0 ? (p.at(i) - bounds.low.at(i)) / extent.at(i) : 0.0; };
            const auto uv = [](double u, double v) { return vec2(static_cast<float>(u), static_cast<float>(v)); };
            const double dx = p[0] - center[0];
            const double dy = p[1] - center[1];
            const double dz = p[2] - center[2];
            // Adding 0 turns the seam's -0 into 0, which the bitwise vertex join compares.
            double longitude = std::atan2(-dx, -dz) / (2.0 * pi);
            longitude += longitude < 0.0 ? 1.0 : 0.0;
            switch (kind)
            {
            case ProjectionKind::X3dSphere:
            {
                const double length = std::sqrt((dx * dx) + (dy * dy) + (dz * dz));
                const double latitude = length > 0.0 ? std::asin(std::clamp(dy / length, -1.0, 1.0)) : 0.0;
                return uv(longitude, 0.5 + (latitude / pi));
            }
            case ProjectionKind::X3dCylinder:
            {
                if (part == 0)
                {
                    return uv(longitude, across(1));
                }
                const double diameter = extent[0] > 0.0 ? extent[0] : 1.0;
                return uv(0.5 + (dx / diameter), part == 1 ? 0.5 - (dz / diameter) : 0.5 + (dz / diameter));
            }
            case ProjectionKind::X3dBox:
                switch (part)
                {
                case 0:
                    return uv(1.0 - across(2), across(1));
                case 1:
                    return uv(across(2), across(1));
                case 2:
                    return uv(across(0), 1.0 - across(2));
                case 3:
                    return uv(across(0), across(2));
                case 5:
                    return uv(1.0 - across(0), across(1));
                default:
                    return uv(across(0), across(1));
                }
            default:
            {
                std::array<size_t, 3> order = { 0, 1, 2 };
                std::stable_sort(
                    order.begin(), order.end(), [&extent](size_t a, size_t b) { return extent.at(a) > extent.at(b); }
                );
                const double scale = extent.at(order[0]);
                if (scale <= 0.0)
                {
                    return uv(0.0, 0.0);
                }
                return uv(
                    (p.at(order[0]) - bounds.low.at(order[0])) / scale,
                    (p.at(order[1]) - bounds.low.at(order[1])) / scale
                );
            }
            }
        }

        // True where a sphere's or cylinder's longitude is undefined: on its axis through the
        // center of the bounds, within a millionth of the largest extent.
        bool on_projection_axis(const ProjectionFrame &frame, const FrameBounds &bounds, const vec3 &position)
        {
            double extent = 0.0;
            std::array<double, 2> d{};
            for (size_t i = 0; i < 3; i++)
            {
                extent = std::max(extent, bounds.high[i] - bounds.low[i]);
            }
            for (size_t i = 0; i < 2; i++)
            {
                d[i] = dot3(to_dvec3(position), frame.axes[i]) - ((bounds.low[i] + bounds.high[i]) / 2.0);
            }
            return std::hypot(d[0], d[1]) <= 1e-6 * extent;
        }

        // Appends a copy of vertex `v` to every stream; the streams must be dense.
        uint32_t copy_vertex(scene::Primitive &primitive, uint32_t v)
        {
            auto copy = [v](auto &values, size_t per_vertex)
            {
                for (size_t k = 0; k < per_vertex && !values.empty(); k++)
                {
                    auto value = values[(static_cast<size_t>(v) * per_vertex) + k];
                    values.push_back(std::move(value));
                }
            };
            const auto copied = static_cast<uint32_t>(primitive.vertices.count());
            for_each_vertex_stream(primitive, copy);
            return copied;
        }
    } // namespace

    void join_identical_vertices(scene::Primitive &primitive)
    {
        const size_t count = primitive.vertices.count();
        const auto sparse = [](const scene::MorphTarget &target)
        {
            return std::any_of(
                target.shapes.begin(), target.shapes.end(),
                [](const scene::MorphShape &shape) { return !shape.vertices.empty(); }
            );
        };
        if (count == 0 || primitive.indices.empty() ||
            std::any_of(primitive.targets.begin(), primitive.targets.end(), sparse))
        {
            return;
        }

        bool dense = true;
        auto check = [&](const auto &values, size_t per_vertex)
        { dense = dense && (values.empty() || values.size() == count * per_vertex); };
        for_each_vertex_stream(std::as_const(primitive), check);
        if (!dense)
        {
            return;
        }

        std::vector<uint32_t> keys;
        size_t vertex = 0;
        auto append = [&](const auto &values, size_t per_vertex)
        {
            for (size_t k = 0; k < per_vertex && !values.empty(); k++)
            {
                append_words(keys, values[(vertex * per_vertex) + k]);
            }
        };
        for_each_vertex_stream(std::as_const(primitive), append);
        const size_t width = keys.size();
        keys.reserve(width * count);
        for (vertex = 1; vertex < count; vertex++)
        {
            for_each_vertex_stream(std::as_const(primitive), append);
        }

        std::vector<char> used(count, 0);
        for (const uint32_t index : primitive.indices)
        {
            used[index] = 1;
        }
        std::unordered_map<uint32_t, uint32_t, KeyHash, KeyEqual> first_of(
            count, KeyHash{ &keys, width }, KeyEqual{ &keys, width }
        );
        std::vector<uint32_t> remap(count, scene::NONE);
        std::vector<uint32_t> kept;
        for (uint32_t v = 0; v < count; v++)
        {
            if (used[v] == 0)
            {
                continue;
            }
            const auto [found, inserted] = first_of.emplace(v, static_cast<uint32_t>(kept.size()));
            if (inserted)
            {
                kept.push_back(v);
            }
            remap[v] = found->second;
        }
        if (kept.size() == count)
        {
            return;
        }

        std::transform(
            primitive.indices.begin(), primitive.indices.end(), primitive.indices.begin(),
            [&remap](uint32_t index) { return remap[index]; }
        );
        auto gather = [&](auto &values, size_t per_vertex)
        {
            if (values.empty())
            {
                return;
            }
            std::remove_reference_t<decltype(values)> joined;
            joined.reserve(kept.size() * per_vertex);
            for (const uint32_t v : kept)
            {
                for (size_t k = 0; k < per_vertex; k++)
                {
                    joined.push_back(values[(static_cast<size_t>(v) * per_vertex) + k]);
                }
            }
            values = std::move(joined);
        };
        for_each_vertex_stream(primitive, gather);
    }

    std::vector<char> referenced_vertices(const aiMesh &mesh)
    {
        std::vector<char> used(mesh.mNumVertices, 0);
        for (unsigned int f = 0; f < mesh.mNumFaces; f++)
        {
            const aiFace &face = mesh.mFaces[f];
            for (unsigned int corner = 0; face.mIndices != nullptr && corner < face.mNumIndices; corner++)
            {
                if (face.mIndices[corner] < mesh.mNumVertices)
                {
                    used[face.mIndices[corner]] = 1;
                }
            }
        }
        return used;
    }

    // Disabling Unreal's flag handling exposes the weapon-attachment placeholder.
    bool is_weapon_placeholder(const aiScene &scene, const std::string &extension, const aiMesh &mesh)
    {
        if ((extension != ".3d" && extension != ".uc") || mesh.mMaterialIndex >= scene.mNumMaterials)
        {
            return false;
        }
        aiString name;
        return scene.mMaterials[mesh.mMaterialIndex]->Get(AI_MATKEY_NAME, name) == AI_SUCCESS &&
               std::strcmp(name.C_Str(), "$WeaponTag$") == 0;
    }

    std::vector<uint32_t> material_uv_set_counts(const aiScene &scene, const std::string &extension)
    {
        std::vector<uint32_t> counts(scene.mNumMaterials, scene::NONE);
        for (unsigned int m = 0; m < scene.mNumMeshes; m++)
        {
            const aiMesh &mesh = *scene.mMeshes[m];
            const unsigned int material = mesh.mMaterialIndex;
            if (material >= scene.mNumMaterials || counts[material] != scene::NONE ||
                is_weapon_placeholder(scene, extension, mesh))
            {
                continue;
            }
            counts[material] = 0;
            for (unsigned int k = 0; k < AI_MAX_NUMBER_OF_TEXTURECOORDS; k++)
            {
                counts[material] += mesh.HasTextureCoords(k) ? 1U : 0U;
            }
        }
        std::replace(counts.begin(), counts.end(), scene::NONE, uint32_t{ 0 });
        return counts;
    }

    MaterialProjections material_projections(const aiMaterial &material)
    {
        MaterialProjections out;
        for (unsigned int i = 0; i < material.mNumProperties; i++)
        {
            const aiMaterialProperty &property = *material.mProperties[i];
            int mapping = aiTextureMapping_UV;
            if (std::strcmp(property.mKey.C_Str(), _AI_MATKEY_MAPPING_BASE) != 0 ||
                material.Get(AI_MATKEY_MAPPING(property.mSemantic, property.mIndex), mapping) != AI_SUCCESS ||
                mapping == aiTextureMapping_UV)
            {
                continue;
            }
            UvProjection projection;
            switch (mapping)
            {
            case aiTextureMapping_SPHERE:
                projection.kind = ProjectionKind::Sphere;
                break;
            case aiTextureMapping_CYLINDER:
                projection.kind = ProjectionKind::Cylinder;
                break;
            case aiTextureMapping_PLANE:
                projection.kind = ProjectionKind::Plane;
                break;
            case aiTextureMapping_BOX:
                projection.kind = ProjectionKind::Box;
                break;
            default:
                out.unsupported++;
                continue;
            }
            std::array<ai_real, 3> axis{};
            unsigned int components = 3;
            if (material.Get(AI_MATKEY_TEXMAP_AXIS(property.mSemantic, property.mIndex), axis.data(), &components) ==
                    AI_SUCCESS &&
                components == 3)
            {
                projection.axis = { static_cast<double>(axis[0]), static_cast<double>(axis[1]),
                                    static_cast<double>(axis[2]) };
            }
            const auto same = [&projection](const UvProjection &other)
            {
                return other.kind == projection.kind && other.axis.x == projection.axis.x &&
                       other.axis.y == projection.axis.y && other.axis.z == projection.axis.z;
            };
            auto found = std::find_if(out.projections.begin(), out.projections.end(), same);
            if (found == out.projections.end())
            {
                out.projections.push_back(projection);
                found = out.projections.end() - 1;
            }
            out.textures.push_back({ property.mSemantic, property.mIndex,
                                     static_cast<uint32_t>(found - out.projections.begin()) });
        }
        return out;
    }

    void project_uvs(scene::Primitive &primitive, const std::vector<UvProjection> &projections)
    {
        const size_t width = projections.size();
        const size_t count = primitive.vertices.count();
        if (width == 0)
        {
            return;
        }
        std::vector<char> used(count, primitive.indices.empty() ? 1 : 0);
        for (const uint32_t index : primitive.indices)
        {
            used[index] = 1;
        }
        std::vector<ProjectionFrame> frames;
        std::vector<FrameBounds> bounds;
        for (const UvProjection &projection : projections)
        {
            frames.push_back(projection_frame(projection.axis));
            bounds.push_back(frame_bounds(frames.back(), primitive.vertices.positions, used));
        }
        const std::array<ProjectionFrame, 3> box_frames = { aligned_frame(0), aligned_frame(1), aligned_frame(2) };
        const std::array<FrameBounds, 3> box_bounds = {
            frame_bounds(box_frames[0], primitive.vertices.positions, used),
            frame_bounds(box_frames[1], primitive.vertices.positions, used),
            frame_bounds(box_frames[2], primitive.vertices.positions, used),
        };
        const auto box = [&](const scene::dvec3 &direction, const vec3 &position)
        {
            const auto axis = static_cast<size_t>(dominant_axis(direction));
            return project(ProjectionKind::Plane, box_frames[axis], box_bounds[axis], position);
        };

        // Each vertex on its own: a box side from its normal, or from its offset when it has
        // none. Faces below override these per corner.
        std::vector<vec2> uvs(count * width);
        for (size_t v = 0; v < count; v++)
        {
            const vec3 &position = primitive.vertices.positions[v];
            for (size_t j = 0; j < width; j++)
            {
                const ProjectionKind kind = projections[j].kind;
                if (kind != ProjectionKind::Box && kind != ProjectionKind::X3dBox)
                {
                    uvs[(v * width) + j] = x3d_kind(kind) ? x3d_project(kind, 0, box_bounds[2], position)
                                                          : project(kind, frames[j], bounds[j], position);
                    continue;
                }
                scene::dvec3 direction;
                if (!primitive.vertices.normals.empty())
                {
                    direction = to_dvec3(primitive.vertices.normals[v]);
                }
                else
                {
                    const FrameBounds &all = box_bounds[2];
                    direction = { static_cast<double>(position.x) - ((all.low[0] + all.high[0]) / 2.0),
                                  static_cast<double>(position.y) - ((all.low[1] + all.high[1]) / 2.0),
                                  static_cast<double>(position.z) - ((all.low[2] + all.high[2]) / 2.0) };
                }
                uvs[(v * width) + j] =
                    kind == ProjectionKind::Box
                        ? box(direction, position)
                        : x3d_project(kind, x3d_box_part(direction, position, box_bounds[2]), box_bounds[2], position);
            }
        }

        if (primitive.topology == scene::Topology::Triangles && !primitive.indices.empty())
        {
            bool dense = std::all_of(
                primitive.targets.begin(), primitive.targets.end(),
                [](const scene::MorphTarget &target)
                {
                    return std::all_of(
                        target.shapes.begin(), target.shapes.end(),
                        [](const scene::MorphShape &shape) { return shape.vertices.empty(); }
                    );
                }
            );
            auto check = [&](const auto &values, size_t per_vertex)
            { dense = dense && (values.empty() || values.size() == count * per_vertex); };
            for_each_vertex_stream(std::as_const(primitive), check);

            std::vector<char> assigned(count, 0);
            std::unordered_map<uint32_t, std::vector<uint32_t>> copies;
            std::vector<vec2> corners(3 * width);
            const auto same = [width](const vec2 *a, const vec2 *b) {
                return std::equal(
                    a, a + width, b, [](const vec2 &p, const vec2 &q) { return p.x == q.x && p.y == q.y; }
                );
            };
            for (size_t t = 0; t + 2 < primitive.indices.size(); t += 3)
            {
                std::array<uint32_t, 3> corner_vertices = { primitive.indices[t], primitive.indices[t + 1],
                                                            primitive.indices[t + 2] };
                std::array<vec3, 3> corner_positions{};
                for (size_t c = 0; c < 3; c++)
                {
                    corner_positions[c] = primitive.vertices.positions[corner_vertices[c]];
                }
                const scene::dvec3 normal = cross3(
                    to_dvec3(corner_positions[1] - corner_positions[0]),
                    to_dvec3(corner_positions[2] - corner_positions[0])
                );
                for (size_t j = 0; j < width; j++)
                {
                    const ProjectionKind kind = projections[j].kind;
                    int part = 0;
                    if (kind == ProjectionKind::X3dBox)
                    {
                        const vec3 centroid = (corner_positions[0] + corner_positions[1] + corner_positions[2]) / 3.0F;
                        part = x3d_box_part(normal, centroid, box_bounds[2]);
                    }
                    else if (kind == ProjectionKind::X3dCylinder)
                    {
                        // A cap face lies in the top or bottom plane of the bounds.
                        const auto in_plane = [&corner_positions](double y)
                        {
                            return std::all_of(
                                corner_positions.begin(), corner_positions.end(),
                                [y](const vec3 &position) { return static_cast<double>(position.y) == y; }
                            );
                        };
                        part = in_plane(box_bounds[2].high[1]) ? 1 : in_plane(box_bounds[2].low[1]) ? 2 : 0;
                    }
                    const bool wraps = kind == ProjectionKind::Sphere || kind == ProjectionKind::Cylinder ||
                                       kind == ProjectionKind::X3dSphere ||
                                       (kind == ProjectionKind::X3dCylinder && part == 0);
                    std::array<bool, 3> on_axis{};
                    float low = 1.0F;
                    float high = 0.0F;
                    for (size_t c = 0; c < 3; c++)
                    {
                        vec2 &uv = corners[(c * width) + j];
                        if (kind == ProjectionKind::Box)
                        {
                            uv = box(normal, corner_positions[c]);
                        }
                        else if (x3d_kind(kind))
                        {
                            uv = x3d_project(kind, part, box_bounds[2], corner_positions[c]);
                        }
                        else
                        {
                            uv = project(kind, frames[j], bounds[j], corner_positions[c]);
                        }
                        on_axis[c] = wraps && on_projection_axis(frames[j], bounds[j], corner_positions[c]);
                        if (!on_axis[c])
                        {
                            low = std::min(low, uv.x);
                            high = std::max(high, uv.x);
                        }
                    }
                    if (!wraps)
                    {
                        continue;
                    }
                    // A face across the seam takes the long way round unless its low
                    // longitudes continue past 1. A corner on the axis, a pole or a cap
                    // center, has no longitude of its own and takes the others' mean.
                    float sum = 0.0F;
                    float around = 0.0F;
                    for (size_t c = 0; c < 3; c++)
                    {
                        if (!on_axis[c])
                        {
                            vec2 &uv = corners[(c * width) + j];
                            uv.x += high - low > 0.5F && uv.x < 0.5F ? 1.0F : 0.0F;
                            sum += uv.x;
                            around += 1.0F;
                        }
                    }
                    for (size_t c = 0; c < 3 && around > 0.0F; c++)
                    {
                        if (on_axis[c])
                        {
                            corners[(c * width) + j].x = sum / around;
                        }
                    }
                }
                for (size_t c = 0; c < 3; c++)
                {
                    const uint32_t v = corner_vertices[c];
                    const vec2 *wanted = &corners[c * width];
                    if (assigned[v] == 0)
                    {
                        std::copy(wanted, wanted + width, uvs.begin() + static_cast<std::ptrdiff_t>(v * width));
                        assigned[v] = 1;
                        continue;
                    }
                    if (same(&uvs[v * width], wanted) || !dense)
                    {
                        continue;
                    }
                    std::vector<uint32_t> &own = copies[v];
                    const auto found = std::find_if(
                        own.begin(), own.end(), [&](uint32_t copy) { return same(&uvs[copy * width], wanted); }
                    );
                    if (found != own.end())
                    {
                        primitive.indices[t + c] = *found;
                        continue;
                    }
                    const uint32_t copy = copy_vertex(primitive, v);
                    uvs.insert(uvs.end(), wanted, wanted + width);
                    own.push_back(copy);
                    primitive.indices[t + c] = copy;
                }
            }
        }

        const size_t total = primitive.vertices.count();
        for (size_t j = 0; j < width; j++)
        {
            scene::UvSet set;
            set.values.resize(total);
            for (size_t v = 0; v < total; v++)
            {
                set.values[v] = uvs[(v * width) + j];
            }
            primitive.vertices.uvs.push_back(std::move(set));
        }
    }

    bool read_primitive(
        const aiMesh &mesh,
        const std::vector<uint32_t> &material_map,
        const GeometryFixes &fixes,
        ImportContext &ctx,
        scene::Primitive &out
    )
    {
        size_t corners = 0;
        if ((mesh.mPrimitiveTypes & aiPrimitiveType_TRIANGLE) != 0)
        {
            out.topology = scene::Topology::Triangles;
            corners = 3;
        }
        else if ((mesh.mPrimitiveTypes & aiPrimitiveType_LINE) != 0)
        {
            out.topology = scene::Topology::Lines;
            corners = 2;
        }
        else if ((mesh.mPrimitiveTypes & aiPrimitiveType_POINT) != 0)
        {
            out.topology = scene::Topology::Points;
            corners = 1;
        }
        else
        {
            return true;
        }

        out.name = mesh.mName.C_Str();
        out.material = mesh.mMaterialIndex < material_map.size() ? material_map[mesh.mMaterialIndex] : scene::NONE;

        if (!read_indices(mesh, corners, fixes.reverse_winding, ctx, out))
        {
            return false;
        }

        out.vertices.positions.reserve(mesh.mNumVertices);
        for (unsigned int v = 0; v < mesh.mNumVertices; v++)
        {
            const aiVector3D &position = mesh.mVertices[v];
            out.vertices.positions.emplace_back(position.x, position.y, position.z);
        }

        const std::vector<char> used = referenced_vertices(mesh);
        bool keep_normals = mesh.HasNormals();
        if (keep_normals)
        {
            for (unsigned int v = 0; v < mesh.mNumVertices; v++)
            {
                const aiVector3D &normal = mesh.mNormals[v];
                if (used[v] != 0 && (!finite(normal) || (normal.x == 0.0f && normal.y == 0.0f && normal.z == 0.0f)))
                {
                    keep_normals = false;
                    break;
                }
            }
        }
        if (keep_normals)
        {
            out.vertices.normals.reserve(mesh.mNumVertices);
            for (unsigned int v = 0; v < mesh.mNumVertices; v++)
            {
                const aiVector3D &normal = mesh.mNormals[v];
                out.vertices.normals.emplace_back(normal.x, normal.y, normal.z);
            }
            if (mesh.mTangents != nullptr && mesh.mBitangents != nullptr)
            {
                out.vertices.tangents.reserve(mesh.mNumVertices);
                for (unsigned int v = 0; v < mesh.mNumVertices; v++)
                {
                    const aiVector3D &normal = mesh.mNormals[v];
                    const aiVector3D &tangent = mesh.mTangents[v];
                    const aiVector3D &bitangent = mesh.mBitangents[v];
                    const aiVector3D cross_product(
                        (normal.y * tangent.z) - (normal.z * tangent.y),
                        (normal.z * tangent.x) - (normal.x * tangent.z), (normal.x * tangent.y) - (normal.y * tangent.x)
                    );
                    const float alignment = (cross_product.x * bitangent.x) + (cross_product.y * bitangent.y) +
                                            (cross_product.z * bitangent.z);
                    const float handedness = alignment < 0.0f ? -1.0f : 1.0f;
                    out.vertices.tangents.emplace_back(tangent.x, tangent.y, tangent.z, handedness);
                }
            }
        }

        for (unsigned int k = 0; k < AI_MAX_NUMBER_OF_TEXTURECOORDS; k++)
        {
            if (!mesh.HasTextureCoords(k))
            {
                continue;
            }
            scene::UvSet set;
            if (mesh.mTextureCoordsNames != nullptr && mesh.mTextureCoordsNames[k] != nullptr)
            {
                set.name = mesh.mTextureCoordsNames[k]->C_Str();
            }
            set.values.reserve(mesh.mNumVertices);
            const bool one_component = mesh.mNumUVComponents[k] == 1;
            for (unsigned int v = 0; v < mesh.mNumVertices; v++)
            {
                const aiVector3D &uv = mesh.mTextureCoords[k][v];
                float y = one_component ? 0.0f : uv.y;
                if (fixes.flip_v)
                {
                    y = 1.0f - y;
                }
                set.values.emplace_back(uv.x, y);
            }
            out.vertices.uvs.push_back(std::move(set));
        }

        // OFF colours come from the file's vertex lines, which state their form, where Assimp
        // drops it and shifts the colours by one component after normals.
        if (!fixes.off_colors.empty())
        {
            scene::ColorSet set;
            set.values.reserve(mesh.mNumVertices);
            for (unsigned int v = 0; v < mesh.mNumVertices; v++)
            {
                const OffColors::Line &line = fixes.off_colors[v];
                if (used[v] != 0 && line.form == OffColors::Form::Malformed)
                {
                    ctx.fail(
                        "OFF vertex " + std::to_string(v) + ": a colour is 3 or 4 integers 0..255 or 3 or 4 floats 0..1"
                    );
                    return false;
                }
                if (used[v] != 0 && line.form != OffColors::Form::Rgba)
                {
                    ctx.diagnostics.note("OFF: colormap-indexed or missing vertex colours dropped");
                    return true;
                }
                set.has_alpha = set.has_alpha || line.translucent;
                set.values.emplace_back(line.rgba[0], line.rgba[1], line.rgba[2], line.rgba[3]);
            }
            out.vertices.colors.push_back(std::move(set));
        }
        else if (!fixes.drop_colors)
        {
            for (unsigned int k = 0; k < AI_MAX_NUMBER_OF_COLOR_SETS; k++)
            {
                if (!mesh.HasVertexColors(k))
                {
                    continue;
                }
                scene::ColorSet set;
                // The 3MF core specification states its colors in sRGB.
                if (fixes.extension == ".3mf")
                {
                    set.space = scene::ColorSpace::SRGB;
                }
                set.values.reserve(mesh.mNumVertices);
                for (unsigned int v = 0; v < mesh.mNumVertices; v++)
                {
                    if (used[v] == 0)
                    {
                        set.values.emplace_back();
                        continue;
                    }
                    const aiColor4D &color = mesh.mColors[k][v];
                    if (!finite(color))
                    {
                        ctx.fail("Assimp mesh '" + std::string(mesh.mName.C_Str()) + "' has a non-finite vertex color");
                        return false;
                    }
                    auto r = static_cast<double>(color.r);
                    auto g = static_cast<double>(color.g);
                    auto b = static_cast<double>(color.b);
                    auto a = static_cast<double>(color.a);
                    if (fixes.amf_default_white && r == 0.0 && g == 0.0 && b == 0.0 && a == 0.0)
                    {
                        r = g = b = a = 1.0;
                    }
                    else if (fixes.zero_alpha_opaque && a == 0.0)
                    {
                        a = 1.0;
                    }
                    if (!fixes.synthetic_alpha && alpha_authored(fixes.extension, a))
                    {
                        set.has_alpha = true;
                    }
                    const double scale = fixes.off_byte_colors ? 1.0 / 255.0 : 1.0;
                    set.values.emplace_back(
                        static_cast<float>(r * scale), static_cast<float>(g * scale), static_cast<float>(b * scale),
                        static_cast<float>(a * scale)
                    );
                }
                out.vertices.colors.push_back(std::move(set));
            }
        }

        return true;
    }
} // namespace importer::assimp

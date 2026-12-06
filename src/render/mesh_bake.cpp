#include "src/render/mesh_bake.h"

#include "src/math/light.h"
#include "src/math/linalg.h"
#include "src/render/mesh.h"
#include "src/render/mesh_bake_materials.h"
#include "src/render/mesh_prep.h"
#include "src/scene/attributes.h"
#include "src/scene/material.h"
#include "src/scene/scene.h"
#include "src/scene/types.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <iterator>
#include <limits>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

namespace
{
    using Mat4 = std::array<double, 16>;
    using Mat3 = std::array<double, 9>;

    struct Vec3d
    {
        double x;
        double y;
        double z;
    };

    struct VertexRange
    {
        const scene::Primitive *primitive;
        size_t base;
    };

    // One scratch mesh per smoothing kind, so each compute_normals call sees one group rule.
    struct Batch
    {
        Mesh mesh;
        std::vector<VertexRange> ranges;
        bool has_colors = false;
        bool has_alpha = false;
        bool has_uv1 = false;
    };

    struct PositionKey
    {
        uint32_t x;
        uint32_t y;
        uint32_t z;

        bool operator==(const PositionKey &other) const noexcept
        {
            return x == other.x && y == other.y && z == other.z;
        }
    };

    struct PositionKeyHash
    {
        size_t operator()(const PositionKey &key) const noexcept
        {
            uint64_t hash = key.x;
            hash = (hash * 0x9e3779b97f4a7c15ULL) ^ key.y;
            hash = (hash * 0x9e3779b97f4a7c15ULL) ^ key.z;
            hash ^= hash >> 32u;
            return static_cast<size_t>(hash);
        }
    };

    Mat4 multiply(const Mat4 &a, const Mat4 &b)
    {
        Mat4 result{};
        for (size_t column = 0; column < 4; column++)
        {
            for (size_t row = 0; row < 4; row++)
            {
                double sum = 0.0;
                for (size_t k = 0; k < 4; k++)
                {
                    sum += a[(k * 4) + row] * b[(column * 4) + k];
                }
                result[(column * 4) + row] = sum;
            }
        }
        return result;
    }

    Mat4 trs_matrix(const scene::Trs &trs)
    {
        double x = trs.rotation.x;
        double y = trs.rotation.y;
        double z = trs.rotation.z;
        double w = trs.rotation.w;
        const double length = std::sqrt((x * x) + (y * y) + (z * z) + (w * w));
        if (length > 0.0)
        {
            x /= length;
            y /= length;
            z /= length;
            w /= length;
        }
        else
        {
            x = 0.0;
            y = 0.0;
            z = 0.0;
            w = 1.0;
        }

        Mat4 matrix{};
        matrix[0] = (1.0 - (2.0 * ((y * y) + (z * z)))) * trs.scale.x;
        matrix[1] = (2.0 * ((x * y) + (z * w))) * trs.scale.x;
        matrix[2] = (2.0 * ((x * z) - (y * w))) * trs.scale.x;
        matrix[4] = (2.0 * ((x * y) - (z * w))) * trs.scale.y;
        matrix[5] = (1.0 - (2.0 * ((x * x) + (z * z)))) * trs.scale.y;
        matrix[6] = (2.0 * ((y * z) + (x * w))) * trs.scale.y;
        matrix[8] = (2.0 * ((x * z) + (y * w))) * trs.scale.z;
        matrix[9] = (2.0 * ((y * z) - (x * w))) * trs.scale.z;
        matrix[10] = (1.0 - (2.0 * ((x * x) + (y * y)))) * trs.scale.z;
        matrix[12] = trs.translation.x;
        matrix[13] = trs.translation.y;
        matrix[14] = trs.translation.z;
        matrix[15] = 1.0;
        return matrix;
    }

    Mat4 local_matrix(const scene::Transform &transform)
    {
        if (transform.matrix)
        {
            return (*transform.matrix).m;
        }
        return trs_matrix(transform.trs);
    }

    Vec3d transform_point(const Mat4 &matrix, double x, double y, double z)
    {
        Vec3d result{};
        result.x = (matrix[0] * x) + (matrix[4] * y) + (matrix[8] * z) + matrix[12];
        result.y = (matrix[1] * x) + (matrix[5] * y) + (matrix[9] * z) + matrix[13];
        result.z = (matrix[2] * x) + (matrix[6] * y) + (matrix[10] * z) + matrix[14];
        const double w = (matrix[3] * x) + (matrix[7] * y) + (matrix[11] * z) + matrix[15];
        if (w != 0.0 && w != 1.0)
        {
            result.x /= w;
            result.y /= w;
            result.z /= w;
        }
        return result;
    }

    Mat3 upper_three_by_three(const Mat4 &matrix)
    {
        return { matrix[0], matrix[4], matrix[8], matrix[1], matrix[5], matrix[9], matrix[2], matrix[6], matrix[10] };
    }

    double determinant(const Mat3 &matrix)
    {
        return (matrix[0] * ((matrix[4] * matrix[8]) - (matrix[5] * matrix[7]))) -
               (matrix[1] * ((matrix[3] * matrix[8]) - (matrix[5] * matrix[6]))) +
               (matrix[2] * ((matrix[3] * matrix[7]) - (matrix[4] * matrix[6])));
    }

    // The cofactor matrix (the adjugate as used for normals), so dividing it by the
    // determinant gives the inverse transpose. A zero determinant keeps the cofactors alone,
    // which preserves direction.
    Mat3 adjugate(const Mat3 &matrix)
    {
        Mat3 result{};
        result[0] = (matrix[4] * matrix[8]) - (matrix[5] * matrix[7]);
        result[1] = (matrix[5] * matrix[6]) - (matrix[3] * matrix[8]);
        result[2] = (matrix[3] * matrix[7]) - (matrix[4] * matrix[6]);
        result[3] = (matrix[2] * matrix[7]) - (matrix[1] * matrix[8]);
        result[4] = (matrix[0] * matrix[8]) - (matrix[2] * matrix[6]);
        result[5] = (matrix[1] * matrix[6]) - (matrix[0] * matrix[7]);
        result[6] = (matrix[1] * matrix[5]) - (matrix[2] * matrix[4]);
        result[7] = (matrix[2] * matrix[3]) - (matrix[0] * matrix[5]);
        result[8] = (matrix[0] * matrix[4]) - (matrix[1] * matrix[3]);
        return result;
    }

    Mat3 normal_matrix(const Mat3 &linear)
    {
        const double det = determinant(linear);
        Mat3 result = adjugate(linear);
        if (det != 0.0)
        {
            std::transform(result.begin(), result.end(), result.begin(), [det](double value) { return value / det; });
        }
        return result;
    }

    Vec3d transform_direction(const Mat3 &matrix, const Vec3d &direction)
    {
        return { (matrix[0] * direction.x) + (matrix[1] * direction.y) + (matrix[2] * direction.z),
                 (matrix[3] * direction.x) + (matrix[4] * direction.y) + (matrix[5] * direction.z),
                 (matrix[6] * direction.x) + (matrix[7] * direction.y) + (matrix[8] * direction.z) };
    }

    vec3 to_vec3(const Vec3d &value)
    {
        return { static_cast<float>(value.x), static_cast<float>(value.y), static_cast<float>(value.z) };
    }

    enum class Placement : uint8_t
    {
        Placed,
        TooManyVertices,
        // A finite scene position whose world transform leaves float range, which the
        // renderer's vertices hold.
        PastFloatRange,
        // An authored normal or tangent the world transform overflows in double.
        DirectionNotFinite,
        // Triangles so large that the float cross products of compute_normals overflow.
        GeneratedNormalNotFinite,
    };

    bool is_finite(const vec3 &value)
    {
        return std::isfinite(value.x) && std::isfinite(value.y) && std::isfinite(value.z);
    }

    // Checked in double, since narrowing a double past float range is undefined.
    bool fits_float(const Vec3d &value)
    {
        constexpr auto kMax = static_cast<double>(std::numeric_limits<float>::max());
        return std::isfinite(value.x) && std::isfinite(value.y) && std::isfinite(value.z) &&
               std::fabs(value.x) <= kMax && std::fabs(value.y) <= kMax && std::fabs(value.z) <= kMax;
    }

    // Normalizes in float, as the renderer does, while the squared length fits; past that, as
    // under a one-axis scale below about 1e-19, float would give NaN or zero, so this divides
    // by the largest component in double first. Non-finite only for a non-finite direction.
    vec3 unit_direction(const Vec3d &direction)
    {
        if (fits_float(direction))
        {
            const vec3 narrowed = to_vec3(direction);
            if (std::isfinite(narrowed.length_sq()))
            {
                return normalize(narrowed);
            }
        }
        const double largest = std::max({ std::fabs(direction.x), std::fabs(direction.y), std::fabs(direction.z) });
        const Vec3d scaled = { direction.x / largest, direction.y / largest, direction.z / largest };
        const double length = std::sqrt((scaled.x * scaled.x) + (scaled.y * scaled.y) + (scaled.z * scaled.z));
        return to_vec3({ scaled.x / length, scaled.y / length, scaled.z / length });
    }

    bool vertex_count_fits(size_t current, size_t additional)
    {
        return static_cast<uint64_t>(current) + static_cast<uint64_t>(additional) < static_cast<uint64_t>(UINT32_MAX);
    }

    // False when the placed position leaves float range.
    bool world_position(const scene::Primitive &primitive, size_t index, const Mat4 &world, vec3 &out)
    {
        const vec3 &position = primitive.vertices.positions[index];
        const Vec3d placed = transform_point(
            world, static_cast<double>(position.x), static_cast<double>(position.y), static_cast<double>(position.z)
        );
        if (!fits_float(placed))
        {
            return false;
        }
        out = to_vec3(placed);
        return true;
    }

    vec2 uv_at(const scene::Primitive &primitive, size_t index)
    {
        if (primitive.vertices.uvs.empty())
        {
            return {};
        }
        return primitive.vertices.uvs[0].values[index];
    }

    vec3 world_normal(const scene::Primitive &primitive, size_t index, const Mat3 &normal)
    {
        const vec3 &authored = primitive.vertices.normals[index];
        const Vec3d transformed = transform_direction(
            normal,
            Vec3d{ static_cast<double>(authored.x), static_cast<double>(authored.y), static_cast<double>(authored.z) }
        );
        return unit_direction(transformed);
    }

    vec3 world_tangent(const scene::Primitive &primitive, size_t index, const Mat3 &linear)
    {
        const vec4 &authored = primitive.vertices.tangents[index];
        const Vec3d transformed = transform_direction(
            linear,
            Vec3d{ static_cast<double>(authored.x), static_cast<double>(authored.y), static_cast<double>(authored.z) }
        );
        return unit_direction(transformed);
    }

    bool wants_vertex_alpha(const scene::Scene &scene, const scene::Primitive &primitive)
    {
        if (primitive.vertices.colors.empty() || !primitive.vertices.colors[0].has_alpha)
        {
            return false;
        }
        if (primitive.material == scene::NONE)
        {
            return true;
        }
        const scene::AlphaMode mode = scene.materials[primitive.material].alpha_mode;
        return mode == scene::AlphaMode::Unspecified || mode == scene::AlphaMode::Blend;
    }

    // Keeps the color arrays parallel to the vertices: the first colored primitive fills the
    // vertices already written with white.
    void attach_colors(Mesh &mesh, bool &has_colors, size_t start, size_t count, const scene::ColorSet *colors)
    {
        if (colors == nullptr && !has_colors)
        {
            return;
        }
        if (!has_colors)
        {
            mesh.vertex_colors.assign(start, vec3{ 1.0f, 1.0f, 1.0f });
            has_colors = true;
        }
        mesh.vertex_colors.resize(start + count, vec3{ 1.0f, 1.0f, 1.0f });
        if (colors != nullptr)
        {
            for (size_t i = 0; i < count; i++)
            {
                const vec4 &color = colors->values[i];
                mesh.vertex_colors[start + i] = { color.x, color.y, color.z };
            }
        }
    }

    void attach_alpha(Mesh &mesh, bool &has_alpha, size_t start, size_t count, const scene::ColorSet *colors)
    {
        if (colors == nullptr && !has_alpha)
        {
            return;
        }
        if (!has_alpha)
        {
            mesh.vertex_alpha.assign(start, 1.0f);
            has_alpha = true;
        }
        mesh.vertex_alpha.resize(start + count, 1.0f);
        if (colors != nullptr)
        {
            for (size_t i = 0; i < count; i++)
            {
                mesh.vertex_alpha[start + i] = colors->values[i].w;
            }
        }
    }

    // uv1 stays parallel to vertices: vertices written before the first set-1 use copy their
    // first set.
    void begin_uv1(Mesh &mesh, bool &has_uv1, size_t start)
    {
        if (has_uv1)
        {
            return;
        }
        mesh.uv1.resize(start);
        for (size_t i = 0; i < start; i++)
        {
            mesh.uv1[i] = mesh.vertices[i].uv;
        }
        has_uv1 = true;
    }

    void attach_uv1(
        Mesh &mesh, bool &has_uv1, size_t start, size_t count, const scene::Primitive &primitive, bool use_second
    )
    {
        if (!has_uv1 && !use_second)
        {
            return;
        }
        begin_uv1(mesh, has_uv1, start);
        mesh.uv1.resize(start + count);
        const bool second = use_second && primitive.vertices.uvs.size() >= 2;
        for (size_t i = 0; i < count; i++)
        {
            mesh.uv1[start + i] = second ? primitive.vertices.uvs[1].values[i] : mesh.vertices[start + i].uv;
        }
    }

    void append_triangles(
        std::vector<Triangle> &triangles, const scene::Primitive &primitive, uint32_t base, uint32_t material, bool flip
    )
    {
        const size_t count = primitive.vertices.positions.size();
        const size_t index_count = primitive.indices.empty() ? count : primitive.indices.size();
        for (size_t k = 0; k + 2 < index_count; k += 3)
        {
            uint32_t i0 = 0;
            uint32_t i1 = 0;
            uint32_t i2 = 0;
            if (primitive.indices.empty())
            {
                i0 = static_cast<uint32_t>(k);
                i1 = static_cast<uint32_t>(k + 1);
                i2 = static_cast<uint32_t>(k + 2);
            }
            else
            {
                i0 = primitive.indices[k];
                i1 = primitive.indices[k + 1];
                i2 = primitive.indices[k + 2];
            }
            Triangle triangle;
            triangle.v[0] = base + i0;
            triangle.v[1] = base + (flip ? i2 : i1);
            triangle.v[2] = base + (flip ? i1 : i2);
            triangle.material_idx = material;
            triangles.push_back(triangle);
        }
    }

    bool has_only_face_colors(const scene::Primitive &primitive)
    {
        return primitive.vertices.colors.empty() && !primitive.faces.colors.empty();
    }

    // The renderer's color stream is per vertex, so a face-colored triangle becomes one vertex
    // per corner, each carrying its triangle's color. Faces stay per source polygon.
    scene::Primitive split_face_colors(const scene::Primitive &primitive)
    {
        scene::Primitive result = primitive;
        const scene::VertexData &source = primitive.vertices;
        const std::vector<vec4> &face_colors = primitive.faces.colors;
        const size_t index_count = primitive.indices.empty() ? source.positions.size() : primitive.indices.size();
        const size_t corners = (index_count / 3) * 3;

        std::vector<uint32_t> face_of_triangle;
        if (!primitive.polygon_sizes.empty())
        {
            face_of_triangle.reserve(corners / 3);
            for (size_t k = 0; k < primitive.polygon_sizes.size(); k++)
            {
                face_of_triangle.insert(
                    face_of_triangle.end(), primitive.polygon_sizes[k] - 2, static_cast<uint32_t>(k)
                );
            }
        }

        scene::VertexData &vertices = result.vertices;
        vertices.positions.resize(corners);
        vertices.normals.resize(source.normals.empty() ? 0 : corners);
        vertices.tangents.resize(source.tangents.empty() ? 0 : corners);
        vertices.source_position.resize(source.source_position.empty() ? 0 : corners);
        for (scene::UvSet &set : vertices.uvs)
        {
            set.values.resize(corners);
        }
        for (scene::CustomAttribute &attribute : vertices.custom)
        {
            attribute.values.resize(corners * attribute.components);
        }
        for (scene::JointSet &set : vertices.joints)
        {
            set.joints.resize(corners);
            set.weights.resize(corners);
        }
        vertices.colors.clear();
        vertices.colors.emplace_back();
        scene::ColorSet &colors = vertices.colors.front();
        colors.space = primitive.faces.color_space;
        colors.has_alpha = true;
        colors.values.resize(corners);

        for (size_t corner = 0; corner < corners; corner++)
        {
            const size_t source_index = primitive.indices.empty() ? corner : primitive.indices[corner];
            const size_t face = primitive.polygon_sizes.empty() ? corner / 3 : face_of_triangle[corner / 3];
            colors.values[corner] = face_colors[face];
            vertices.positions[corner] = source.positions[source_index];
            if (!vertices.normals.empty())
            {
                vertices.normals[corner] = source.normals[source_index];
            }
            if (!vertices.tangents.empty())
            {
                vertices.tangents[corner] = source.tangents[source_index];
            }
            if (!vertices.source_position.empty())
            {
                vertices.source_position[corner] = source.source_position[source_index];
            }
            for (size_t set = 0; set < vertices.uvs.size(); set++)
            {
                vertices.uvs[set].values[corner] = source.uvs[set].values[source_index];
            }
            for (size_t attribute = 0; attribute < vertices.custom.size(); attribute++)
            {
                const size_t components = vertices.custom[attribute].components;
                for (size_t component = 0; component < components; component++)
                {
                    vertices.custom[attribute].values[(corner * components) + component] =
                        source.custom[attribute].values[(source_index * components) + component];
                }
            }
            for (size_t set = 0; set < vertices.joints.size(); set++)
            {
                vertices.joints[set].joints[corner] = source.joints[set].joints[source_index];
                vertices.joints[set].weights[corner] = source.joints[set].weights[source_index];
            }
        }
        result.indices.clear();
        return result;
    }

    Placement append_primitive(
        const scene::Primitive &primitive,
        const PrimitiveMaterial &material,
        bool wants_alpha,
        const Mat4 &world,
        const Mat3 &normal,
        const Mat3 &linear,
        bool flip,
        Mesh &mesh,
        std::vector<vec3> &authored_tangents,
        bool &has_colors,
        bool &has_alpha,
        bool &has_uv1
    )
    {
        const size_t count = primitive.vertices.positions.size();
        const size_t base = mesh.vertices.size();
        if (!vertex_count_fits(base, count))
        {
            return Placement::TooManyVertices;
        }
        mesh.vertices.resize(base + count);
        authored_tangents.resize(base + count, vec3{});
        const bool has_normals = !primitive.vertices.normals.empty();
        const bool has_tangents = has_normals && !primitive.vertices.tangents.empty();

        for (size_t i = 0; i < count; i++)
        {
            Vertex &vertex = mesh.vertices[base + i];
            if (!world_position(primitive, i, world, vertex.pos))
            {
                return Placement::PastFloatRange;
            }
            vertex.normal = has_normals ? world_normal(primitive, i, normal) : vec3{};
            vertex.uv = uv_at(primitive, i);
            vertex.ao = 1.0f;
            if (has_tangents)
            {
                authored_tangents[base + i] = world_tangent(primitive, i, linear);
            }
            if (!is_finite(vertex.normal) || !is_finite(authored_tangents[base + i]))
            {
                return Placement::DirectionNotFinite;
            }
        }

        const scene::ColorSet *colors =
            primitive.vertices.colors.empty() ? nullptr : &primitive.vertices.colors.front();
        attach_colors(mesh, has_colors, base, count, colors);
        attach_alpha(mesh, has_alpha, base, count, wants_alpha ? colors : nullptr);
        attach_uv1(mesh, has_uv1, base, count, primitive, material.uses_uv1);
        append_triangles(mesh.triangles, primitive, static_cast<uint32_t>(base), material.index, flip);
        return Placement::Placed;
    }

    Placement append_to_batch(
        const scene::Scene &scene,
        Batch &batch,
        const scene::Primitive &primitive,
        const PrimitiveMaterial &material,
        const Mat4 &world,
        bool flip
    )
    {
        const size_t count = primitive.vertices.positions.size();
        const size_t base = batch.mesh.vertices.size();
        // The batch indexes in 32 bits before append_scratch checks the whole mesh.
        if (!vertex_count_fits(base, count))
        {
            return Placement::TooManyVertices;
        }
        batch.mesh.vertices.resize(base + count);
        for (size_t i = 0; i < count; i++)
        {
            Vertex &vertex = batch.mesh.vertices[base + i];
            if (!world_position(primitive, i, world, vertex.pos))
            {
                return Placement::PastFloatRange;
            }
            vertex.uv = uv_at(primitive, i);
            vertex.ao = 1.0f;
        }

        const scene::ColorSet *colors =
            primitive.vertices.colors.empty() ? nullptr : &primitive.vertices.colors.front();
        attach_colors(batch.mesh, batch.has_colors, base, count, colors);
        attach_alpha(batch.mesh, batch.has_alpha, base, count, wants_vertex_alpha(scene, primitive) ? colors : nullptr);
        attach_uv1(batch.mesh, batch.has_uv1, base, count, primitive, material.uses_uv1);
        append_triangles(batch.mesh.triangles, primitive, static_cast<uint32_t>(base), material.index, flip);
        batch.ranges.push_back({ &primitive, base });
        return Placement::Placed;
    }

    uint32_t float_bits(float value)
    {
        if (value == 0.0f)
        {
            return 0;
        }
        uint32_t bits = 0;
        std::memcpy(&bits, &value, sizeof(bits));
        return bits;
    }

    // Ids for source points come first, then ids for exact world positions, so one weld array
    // serves every primitive of the batch.
    void build_weld(const Batch &batch, std::vector<uint32_t> &weld, size_t &n_groups)
    {
        weld.assign(batch.mesh.vertices.size(), 0);
        std::unordered_map<uint32_t, uint32_t> source_ids;
        for (const VertexRange &range : batch.ranges)
        {
            const std::vector<uint32_t> &source = range.primitive->vertices.source_position;
            if (source.empty())
            {
                continue;
            }
            for (size_t i = 0; i < source.size(); i++)
            {
                const auto inserted = source_ids.emplace(source[i], static_cast<uint32_t>(source_ids.size()));
                weld[range.base + i] = inserted.first->second;
            }
        }

        const auto first_position_id = static_cast<uint32_t>(source_ids.size());
        std::unordered_map<PositionKey, uint32_t, PositionKeyHash> position_ids;
        for (const VertexRange &range : batch.ranges)
        {
            if (!range.primitive->vertices.source_position.empty())
            {
                continue;
            }
            for (size_t i = 0; i < range.primitive->vertices.positions.size(); i++)
            {
                const vec3 &position = batch.mesh.vertices[range.base + i].pos;
                const PositionKey key{ float_bits(position.x), float_bits(position.y), float_bits(position.z) };
                const auto inserted =
                    position_ids.emplace(key, first_position_id + static_cast<uint32_t>(position_ids.size()));
                weld[range.base + i] = inserted.first->second;
            }
        }
        n_groups = source_ids.size() + position_ids.size();
    }

    std::vector<uint32_t> expand_groups(const Batch &batch)
    {
        std::vector<uint32_t> groups;
        for (const VertexRange &range : batch.ranges)
        {
            const scene::Primitive &primitive = *range.primitive;
            if (primitive.polygon_sizes.empty())
            {
                groups.insert(
                    groups.end(), primitive.faces.smoothing_groups.begin(), primitive.faces.smoothing_groups.end()
                );
                continue;
            }
            for (size_t k = 0; k < primitive.polygon_sizes.size(); k++)
            {
                const size_t corners = primitive.polygon_sizes[k];
                for (size_t j = 0; j + 2 < corners; j++)
                {
                    groups.push_back(primitive.faces.smoothing_groups[k]);
                }
            }
        }
        return groups;
    }

    bool append_scratch(
        Mesh &mesh,
        std::vector<vec3> &authored_tangents,
        bool &has_colors,
        bool &has_alpha,
        bool &has_uv1,
        const Mesh &scratch
    )
    {
        const size_t count = scratch.vertices.size();
        const size_t base = mesh.vertices.size();
        if (!vertex_count_fits(base, count))
        {
            return false;
        }
        mesh.vertices.insert(mesh.vertices.end(), scratch.vertices.begin(), scratch.vertices.end());
        authored_tangents.resize(base + count, vec3{});

        const size_t triangle_base = mesh.triangles.size();
        mesh.triangles.resize(triangle_base + scratch.triangles.size());
        for (size_t i = 0; i < scratch.triangles.size(); i++)
        {
            Triangle triangle = scratch.triangles[i];
            std::transform(
                std::begin(triangle.v), std::end(triangle.v), std::begin(triangle.v),
                [base](uint32_t vertex) { return vertex + static_cast<uint32_t>(base); }
            );
            mesh.triangles[triangle_base + i] = triangle;
        }

        if (!scratch.vertex_colors.empty() || has_colors)
        {
            if (!has_colors)
            {
                mesh.vertex_colors.assign(base, vec3{ 1.0f, 1.0f, 1.0f });
                has_colors = true;
            }
            mesh.vertex_colors.resize(base + count, vec3{ 1.0f, 1.0f, 1.0f });
            for (size_t i = 0; i < scratch.vertex_colors.size(); i++)
            {
                mesh.vertex_colors[base + i] = scratch.vertex_colors[i];
            }
        }
        if (!scratch.vertex_alpha.empty() || has_alpha)
        {
            if (!has_alpha)
            {
                mesh.vertex_alpha.assign(base, 1.0f);
                has_alpha = true;
            }
            mesh.vertex_alpha.resize(base + count, 1.0f);
            for (size_t i = 0; i < scratch.vertex_alpha.size(); i++)
            {
                mesh.vertex_alpha[base + i] = scratch.vertex_alpha[i];
            }
        }
        if (!scratch.uv1.empty() || has_uv1)
        {
            begin_uv1(mesh, has_uv1, base);
            mesh.uv1.resize(base + count);
            const bool parallel = scratch.uv1.size() == count;
            for (size_t i = 0; i < count; i++)
            {
                mesh.uv1[base + i] = parallel ? scratch.uv1[i] : scratch.vertices[i].uv;
            }
        }
        return true;
    }

    Placement bake_mesh_instance(
        const scene::Scene &scene,
        const scene::Mesh &source,
        const Mat4 &node_world,
        float crease_cos,
        MaterialBaker &material_baker,
        Mesh &mesh,
        std::vector<vec3> &authored_tangents,
        bool &has_colors,
        bool &has_alpha,
        bool &has_uv1
    )
    {
        scene::Trs placement;
        placement.translation = source.origin;
        const Mat4 world = multiply(node_world, trs_matrix(placement));
        const Mat3 linear = upper_three_by_three(world);
        const bool flip = determinant(linear) < 0.0;
        const Mat3 normal = normal_matrix(linear);

        std::array<Batch, 3> batches;
        // Copies live until the batches below stop pointing at them.
        std::vector<scene::Primitive> split;
        split.reserve(source.primitives.size());
        for (const scene::Primitive &authored : source.primitives)
        {
            if (authored.topology != scene::Topology::Triangles)
            {
                continue;
            }
            const scene::Primitive &primitive =
                has_only_face_colors(authored) ? split.emplace_back(split_face_colors(authored)) : authored;
            const PrimitiveMaterial material = material_baker.material_for(primitive);
            if (!primitive.vertices.normals.empty())
            {
                const Placement placed = append_primitive(
                    primitive, material, wants_vertex_alpha(scene, primitive), world, normal, linear, flip, mesh,
                    authored_tangents, has_colors, has_alpha, has_uv1
                );
                if (placed != Placement::Placed)
                {
                    return placed;
                }
                continue;
            }

            size_t batch_index = 2;
            if (!primitive.faces.smoothing_groups.empty())
            {
                batch_index = primitive.faces.smoothing_kind == scene::SmoothingKind::Masks ? 1 : 0;
            }
            const Placement placed = append_to_batch(scene, batches[batch_index], primitive, material, world, flip);
            if (placed != Placement::Placed)
            {
                return placed;
            }
        }

        for (size_t batch_index = 0; batch_index < batches.size(); batch_index++)
        {
            Batch &batch = batches[batch_index];
            if (batch.mesh.triangles.empty())
            {
                continue;
            }
            std::vector<uint32_t> weld;
            size_t n_groups = 0;
            build_weld(batch, weld, n_groups);
            std::vector<uint32_t> groups;
            if (batch_index < 2)
            {
                groups = expand_groups(batch);
            }
            compute_normals(
                batch.mesh, crease_cos, &weld, n_groups, groups.empty() ? nullptr : &groups, batch_index == 1
            );
            if (!std::all_of(
                    batch.mesh.vertices.begin(), batch.mesh.vertices.end(),
                    [](const Vertex &vertex) { return is_finite(vertex.normal); }
                ))
            {
                return Placement::GeneratedNormalNotFinite;
            }
            if (!append_scratch(mesh, authored_tangents, has_colors, has_alpha, has_uv1, batch.mesh))
            {
                return Placement::TooManyVertices;
            }
        }
        return Placement::Placed;
    }
} // namespace

bool bake_legacy_mesh(
    scene::Scene &scene,
    const BakeOptions &options,
    Mesh &mesh,
    std::vector<vec3> &authored_tangents,
    std::string *error
)
{
    mesh.clear();
    authored_tangents.clear();
    mesh.materials = { Material{} };
    MaterialBaker material_baker(scene, mesh);

    const auto fail = [&mesh, &authored_tangents, error](std::string reason)
    {
        mesh.clear();
        authored_tangents.clear();
        if (error != nullptr)
        {
            *error = std::move(reason);
        }
        return false;
    };

    std::vector<uint32_t> roots;
    if (scene.default_scene != scene::NONE)
    {
        if (scene.default_scene >= scene.scenes.size())
        {
            return fail("the default scene does not exist");
        }
        roots = scene.scenes[scene.default_scene].nodes;
    }
    else
    {
        for (size_t i = 0; i < scene.nodes.size(); i++)
        {
            if (scene.nodes[i].parent == scene::NONE)
            {
                roots.push_back(static_cast<uint32_t>(i));
            }
        }
    }

    std::vector<uint8_t> lod_hidden(scene.nodes.size(), 0);
    for (const scene::Node &node : scene.nodes)
    {
        if (!node.lod)
        {
            continue;
        }
        const std::vector<uint32_t> &levels = node.lod->levels;
        for (size_t i = 1; i < levels.size(); i++)
        {
            if (levels[i] < lod_hidden.size())
            {
                lod_hidden[levels[i]] = 1;
            }
        }
    }

    struct Entry
    {
        uint32_t node;
        Mat4 world;
    };
    std::vector<Entry> stack;
    for (auto it = roots.rbegin(); it != roots.rend(); ++it)
    {
        if (*it < scene.nodes.size())
        {
            stack.push_back({ *it, local_matrix(scene.nodes[*it].local) });
        }
    }

    const float crease_cos = std::cos(to_radians(options.crease_angle_deg));
    bool has_colors = false;
    bool has_alpha = false;
    bool has_uv1 = false;

    while (!stack.empty())
    {
        const Entry entry = stack.back();
        stack.pop_back();
        if (entry.node >= scene.nodes.size())
        {
            continue;
        }
        const scene::Node &node = scene.nodes[entry.node];
        if (!node.visible || lod_hidden[entry.node] != 0)
        {
            continue;
        }

        if (node.mesh != scene::NONE && node.mesh < scene.meshes.size())
        {
            const scene::Mesh &source = scene.meshes[node.mesh];
            const auto place = [&](const Mat4 &world)
            {
                return bake_mesh_instance(
                    scene, source, world, crease_cos, material_baker, mesh, authored_tangents, has_colors, has_alpha,
                    has_uv1
                );
            };
            Placement placed = Placement::Placed;
            if (node.instances.empty())
            {
                placed = place(entry.world);
            }
            for (size_t i = 0; i < node.instances.size() && placed == Placement::Placed; i++)
            {
                placed = place(multiply(entry.world, trs_matrix(node.instances[i])));
            }
            const auto mesh_on_node = [&] { return "mesh '" + source.name + "' on node '" + node.name + "' "; };
            switch (placed)
            {
            case Placement::Placed:
                break;
            case Placement::TooManyVertices:
                return fail("the scene has more vertices than the renderer can index");
            case Placement::PastFloatRange:
                return fail(mesh_on_node() + "has world coordinates past float range");
            case Placement::DirectionNotFinite:
                return fail(mesh_on_node() + "has a normal or tangent its world transform makes not finite");
            case Placement::GeneratedNormalNotFinite:
                return fail(mesh_on_node() + "has triangles too large to generate normals for");
            }
        }

        for (auto it = node.children.rbegin(); it != node.children.rend(); ++it)
        {
            if (*it < scene.nodes.size())
            {
                stack.push_back({ *it, multiply(entry.world, local_matrix(scene.nodes[*it].local)) });
            }
        }
    }

    if (mesh.triangles.empty())
    {
        return fail("no triangles to draw");
    }

    mesh.has_vertex_colors = has_colors;
    mesh.has_vertex_alpha = has_alpha;
    mesh.has_uv1 = has_uv1;
    return true;
}

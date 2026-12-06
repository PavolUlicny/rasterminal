#include "src/import/formats/fbx_geometry.h"

#include "src/import/bounds.h"
#include "src/import/context.h"
#include "src/import/formats/fbx_props.h"
#include "src/import/triangulate.h"
#include "src/math/linalg.h"
#include "src/scene/attributes.h"
#include "src/scene/scene.h"
#include "src/scene/types.h"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <numeric>
#include <string>
#include <utility>
#include <vector>

#include "ufbx.h"

// NOLINTBEGIN(cppcoreguidelines-pro-type-union-access) ufbx public structs store fields in anonymous unions

namespace importer::fbx
{
    namespace
    {
        // The bounds of the points `used` marks (every point when null).
        BoundsCenter points_bounds(const ufbx_vec3 *points, size_t count, const std::vector<char> *used = nullptr)
        {
            BoundsCenter bounds;
            for (size_t i = 0; i < count; i++)
            {
                if (used != nullptr && (*used)[i] == 0)
                {
                    continue;
                }
                const ufbx_vec3 &p = points[i];
                bounds.add(static_cast<double>(p.x), static_cast<double>(p.y), static_cast<double>(p.z));
            }
            return bounds;
        }

        // The control points the emitted faces reach, and the hole faces' too when `holes`. The
        // origin bounds only emitted ones: a point no face uses, which files keep, would pull it
        // off the geometry and cost float precision.
        std::vector<char> used_points(const ufbx_mesh &mesh, bool holes)
        {
            const size_t count = mesh.vertex_position.values.count;
            std::vector<char> used(count, 0);
            for (size_t f = 0; f < mesh.faces.count; f++)
            {
                if (!holes && f < mesh.face_hole.count && mesh.face_hole.data[f])
                {
                    continue;
                }
                const ufbx_face &face = mesh.faces.data[f];
                for (uint32_t k = 0; k < face.num_indices; k++)
                {
                    const uint32_t point = mesh.vertex_position.indices.data[face.index_begin + k];
                    if (point < count)
                    {
                        used[point] = 1;
                    }
                }
            }
            return used;
        }

        // The first point `used` marks (every point when null) with a coordinate that is not
        // finite, or SIZE_MAX. ufbx derives normals from the points before the loader runs, so
        // a later check would report a neighbour's normal instead.
        size_t first_not_finite(const ufbx_vec3 *points, size_t count, const std::vector<char> *used = nullptr)
        {
            for (size_t i = 0; i < count; i++)
            {
                if ((used == nullptr || (*used)[i] != 0) &&
                    (!std::isfinite(points[i].x) || !std::isfinite(points[i].y) || !std::isfinite(points[i].z)))
                {
                    return i;
                }
            }
            return SIZE_MAX;
        }

        // Only the bitangent gives a tangent's handedness. TangentsW is not one: the FBX SDK
        // writes 1 there even on corners whose bitangent says -1.
        bool has_tangent_frame(const ufbx_mesh &mesh) noexcept
        {
            return mesh.vertex_tangent.exists && mesh.vertex_bitangent.exists && mesh.vertex_normal.exists;
        }

        // Splits corners into scene vertices by their full attribute tuple: position, the
        // per-corner normal, tangent and bitangent indices, and one index per UV and color set.
        // An open-addressing table maps a tuple's hash to the vertex that first carried it, and a
        // candidate is confirmed by comparing that vertex's first corner, so a lookup costs the
        // same however many tuples share a position and no key is stored per vertex. Vertices
        // are numbered in order of first use.
        class PrimitiveVertices
        {
          public:
            PrimitiveVertices(
                const ufbx_mesh &mesh, const std::string &label, scene::Primitive &primitive, ImportContext &ctx
            )
                : mesh_(&mesh), label_(&label), primitive_(&primitive), ctx_(&ctx)
            {
                // A set ufbx lists without data has no values to index.
                for (size_t i = 0; i < mesh.uv_sets.count; i++)
                {
                    if (mesh.uv_sets.data[i].vertex_uv.exists)
                    {
                        uv_sets_.push_back(i);
                        primitive_->vertices.uvs.emplace_back();
                        primitive_->vertices.uvs.back().name = text(mesh.uv_sets.data[i].name);
                    }
                }
                for (size_t i = 0; i < mesh.color_sets.count; i++)
                {
                    if (mesh.color_sets.data[i].vertex_color.exists)
                    {
                        color_sets_.push_back(i);
                        primitive_->vertices.colors.emplace_back();
                        primitive_->vertices.colors.back().name = text(mesh.color_sets.data[i].name);
                        primitive_->vertices.colors.back().has_alpha = true;
                    }
                }
            }

            [[nodiscard]] bool vertex(size_t corner, const scene::dvec3 &origin, uint32_t &result)
            {
                const uint32_t position = mesh_->vertex_position.indices.data[corner];
                if (position >= mesh_->vertex_position.values.count)
                {
                    ctx_->fail("FBX mesh " + *label_ + " has a position index out of range");
                    return false;
                }
                // Half full at most, so probes stay short.
                if ((first_corner_.size() + 1) * 2 > table_.size())
                {
                    grow();
                }
                const uint32_t hash = corner_hash(corner);
                const size_t mask = table_.size() - 1;
                for (size_t slot = hash & mask;; slot = (slot + 1) & mask)
                {
                    const uint32_t candidate = table_[slot];
                    if (candidate == scene::NONE)
                    {
                        if (primitive_->vertices.positions.size() >= std::numeric_limits<uint32_t>::max())
                        {
                            ctx_->fail("FBX mesh " + *label_ + " has too many vertices in one primitive");
                            return false;
                        }
                        result = static_cast<uint32_t>(primitive_->vertices.positions.size());
                        append(corner, origin);
                        first_corner_.push_back(corner);
                        hashes_.push_back(hash);
                        table_[slot] = result;
                        return true;
                    }
                    if (hashes_[candidate] == hash && same_corner(first_corner_[candidate], corner))
                    {
                        result = candidate;
                        return true;
                    }
                }
            }

          private:
            [[nodiscard]] static uint32_t mix(uint64_t hash, uint32_t value) noexcept
            {
                hash = (hash ^ value) * UINT64_C(0x9E3779B97F4A7C15);
                return static_cast<uint32_t>(hash ^ (hash >> 32U));
            }

            [[nodiscard]] uint32_t corner_hash(size_t corner) const noexcept
            {
                uint32_t hash = mix(0, mesh_->vertex_position.indices.data[corner]);
                if (mesh_->vertex_normal.exists)
                {
                    hash = mix(hash, mesh_->vertex_normal.indices.data[corner]);
                }
                if (mesh_->vertex_tangent.exists)
                {
                    hash = mix(hash, mesh_->vertex_tangent.indices.data[corner]);
                }
                if (mesh_->vertex_bitangent.exists)
                {
                    hash = mix(hash, mesh_->vertex_bitangent.indices.data[corner]);
                }
                hash = std::accumulate(
                    uv_sets_.begin(), uv_sets_.end(), hash, [&](uint32_t value, size_t set)
                    { return mix(value, mesh_->uv_sets.data[set].vertex_uv.indices.data[corner]); }
                );
                return std::accumulate(
                    color_sets_.begin(), color_sets_.end(), hash, [&](uint32_t value, size_t set)
                    { return mix(value, mesh_->color_sets.data[set].vertex_color.indices.data[corner]); }
                );
            }

            [[nodiscard]] bool same_corner(size_t a, size_t b) const noexcept
            {
                const auto same = [a, b](const auto &attribute)
                { return !attribute.exists || attribute.indices.data[a] == attribute.indices.data[b]; };
                if (!same(mesh_->vertex_position) || !same(mesh_->vertex_normal) || !same(mesh_->vertex_tangent) ||
                    !same(mesh_->vertex_bitangent))
                {
                    return false;
                }
                return std::all_of(
                           uv_sets_.begin(), uv_sets_.end(),
                           [&](size_t set) { return same(mesh_->uv_sets.data[set].vertex_uv); }
                       ) &&
                       std::all_of(
                           color_sets_.begin(), color_sets_.end(),
                           [&](size_t set) { return same(mesh_->color_sets.data[set].vertex_color); }
                       );
            }

            void grow()
            {
                const size_t size = std::max<size_t>(64, table_.size() * 2);
                table_.assign(size, scene::NONE);
                const size_t mask = size - 1;
                for (size_t v = 0; v < hashes_.size(); v++)
                {
                    size_t slot = hashes_[v] & mask;
                    while (table_[slot] != scene::NONE)
                    {
                        slot = (slot + 1) & mask;
                    }
                    table_[slot] = static_cast<uint32_t>(v);
                }
            }

            void append(size_t corner, const scene::dvec3 &origin)
            {
                scene::VertexData &vertices = primitive_->vertices;
                const uint32_t position = mesh_->vertex_position.indices.data[corner];
                const ufbx_vec3 &point = mesh_->vertex_position.values.data[position];
                vertices.positions.emplace_back(
                    static_cast<float>(point.x - origin.x), static_cast<float>(point.y - origin.y),
                    static_cast<float>(point.z - origin.z)
                );
                vertices.source_position.push_back(position);

                if (mesh_->vertex_normal.exists)
                {
                    const ufbx_vec3 &normal =
                        mesh_->vertex_normal.values.data[mesh_->vertex_normal.indices.data[corner]];
                    vertices.normals.emplace_back(
                        static_cast<float>(normal.x), static_cast<float>(normal.y), static_cast<float>(normal.z)
                    );
                }

                // ufbx's mesh-level tangents and bitangents belong to its first UV set, the
                // scene's set 0. The bitangent alone gives the handedness.
                if (has_tangent_frame(*mesh_))
                {
                    const ufbx_vec3 &tangent =
                        mesh_->vertex_tangent.values.data[mesh_->vertex_tangent.indices.data[corner]];
                    const ufbx_vec3 &normal =
                        mesh_->vertex_normal.values.data[mesh_->vertex_normal.indices.data[corner]];
                    const ufbx_vec3 &bitangent =
                        mesh_->vertex_bitangent.values.data[mesh_->vertex_bitangent.indices.data[corner]];
                    const double x = (normal.y * tangent.z) - (normal.z * tangent.y);
                    const double y = (normal.z * tangent.x) - (normal.x * tangent.z);
                    const double z = (normal.x * tangent.y) - (normal.y * tangent.x);
                    const float handedness =
                        (x * bitangent.x) + (y * bitangent.y) + (z * bitangent.z) < 0.0 ? -1.0f : 1.0f;
                    vertices.tangents.emplace_back(
                        static_cast<float>(tangent.x), static_cast<float>(tangent.y), static_cast<float>(tangent.z),
                        handedness
                    );
                }

                for (size_t slot = 0; slot < uv_sets_.size(); slot++)
                {
                    const ufbx_vertex_vec2 &uvs = mesh_->uv_sets.data[uv_sets_[slot]].vertex_uv;
                    const ufbx_vec2 &uv = uvs.values.data[uvs.indices.data[corner]];
                    vertices.uvs[slot].values.emplace_back(static_cast<float>(uv.x), static_cast<float>(uv.y));
                }

                for (size_t slot = 0; slot < color_sets_.size(); slot++)
                {
                    const ufbx_vertex_vec4 &colors = mesh_->color_sets.data[color_sets_[slot]].vertex_color;
                    const ufbx_vec4 &color = colors.values.data[colors.indices.data[corner]];
                    vertices.colors[slot].values.emplace_back(
                        static_cast<float>(color.x), static_cast<float>(color.y), static_cast<float>(color.z),
                        static_cast<float>(color.w)
                    );
                }
            }

            const ufbx_mesh *mesh_;
            const std::string *label_;
            scene::Primitive *primitive_;
            ImportContext *ctx_;
            std::vector<size_t> uv_sets_;      // mesh set index per primitive set
            std::vector<size_t> color_sets_;   // mesh set index per primitive set
            std::vector<uint32_t> table_;      // vertex per slot, NONE when empty; a power of two
            std::vector<uint32_t> hashes_;     // per vertex
            std::vector<size_t> first_corner_; // per vertex
        };

        uint32_t corners_per_face(scene::Topology topology) noexcept
        {
            switch (topology)
            {
            case scene::Topology::Points:
                return 1;
            case scene::Topology::Lines:
                return 2;
            case scene::Topology::Triangles:
                return 3;
            }
            return 0;
        }

        bool read_faces(
            const ufbx_mesh &mesh,
            const std::string &label,
            const std::vector<uint32_t> &faces,
            scene::Topology topology,
            uint32_t material,
            const scene::dvec3 &origin,
            ImportContext &ctx,
            scene::Primitive &out
        )
        {
            out.topology = topology;
            out.material = material;

            PrimitiveVertices vertices(mesh, label, out, ctx);
            std::vector<uint32_t> corner_vertices;
            for (const uint32_t face_index : faces)
            {
                const ufbx_face &face = mesh.faces.data[face_index];
                for (uint32_t k = 0; k < face.num_indices; k++)
                {
                    uint32_t vertex = 0;
                    if (!vertices.vertex(face.index_begin + k, origin, vertex))
                    {
                        return false;
                    }
                    corner_vertices.push_back(vertex);
                }
            }

            if (topology != scene::Topology::Triangles)
            {
                out.indices = std::move(corner_vertices);
                return true;
            }

            // Quads go through ufbx, which splits a non-planar quad along the diagonal Maya
            // picks. Larger faces go through the shared triangulator: once a walk around the
            // face finds no ear, ufbx clips the remaining corners in ring order, which can cover
            // area outside a concave face.
            PolygonTriangulator triangulator;
            std::vector<vec3> polygon;
            std::vector<uint32_t> triangles;
            size_t corner = 0;
            for (const uint32_t face_index : faces)
            {
                const ufbx_face &face = mesh.faces.data[face_index];
                triangles.clear();
                // ufbx returns mesh-wide indices; the triangulator numbers corners from 0.
                uint32_t first = 0;
                if (face.num_indices <= 4)
                {
                    triangles.resize((static_cast<size_t>(face.num_indices) - 2) * 3);
                    const uint32_t count = ufbx_triangulate_face(triangles.data(), triangles.size(), &mesh, face);
                    if (count != face.num_indices - 2)
                    {
                        ctx.fail("FBX mesh " + label + " has a face ufbx could not triangulate");
                        return false;
                    }
                    first = face.index_begin;
                }
                else
                {
                    polygon.resize(face.num_indices);
                    for (uint32_t k = 0; k < face.num_indices; k++)
                    {
                        polygon[k] = out.vertices.positions[corner_vertices[corner + k]];
                    }
                    triangulator.triangulate(polygon.data(), polygon.size(), triangles);
                }
                for (const uint32_t index : triangles)
                {
                    out.indices.push_back(corner_vertices[corner + (index - first)]);
                }
                out.polygon_sizes.push_back(face.num_indices);
                // ufbx fills face_smoothing from a by-polygon Smoothing layer, one flag per face,
                // so all smooth faces share one group. Per-edge smoothing has no face form and
                // lives only in the normals ufbx generates from it.
                if (mesh.face_smoothing.count == mesh.num_faces)
                {
                    out.faces.smoothing_kind = scene::SmoothingKind::Masks;
                    out.faces.smoothing_groups.push_back(mesh.face_smoothing.data[face_index] ? 1 : 0);
                }
                corner += face.num_indices;
            }
            return true;
        }
    } // namespace

    const ufbx_node &authored_node(const ufbx_node &node)
    {
        const ufbx_node *authored = &node;
        while ((authored->is_geometry_transform_helper || authored->is_scale_helper) && authored->parent != nullptr)
        {
            authored = authored->parent;
        }
        return *authored;
    }

    GeometryName geometry_name(const ufbx_string &name, const ufbx_node &node)
    {
        GeometryName result;
        result.name = text(name);
        result.label =
            result.name.empty() ? "on node '" + text(authored_node(node).name) + "'" : "'" + result.name + "'";
        return result;
    }

    bool read_mesh(
        const ufbx_mesh &mesh,
        const GeometryName &names,
        const MaterialSlots &materials,
        ImportContext &ctx,
        scene::Mesh &out
    )
    {
        const std::string &label = names.label;
        out.name = names.name;
        out.extras.properties = properties(mesh.props, true);
        const std::vector<char> used = used_points(mesh, false);
        // ufbx generates normals from every face, holes included, so a hole's points reach the
        // kept faces' normals; only the emitted points place the origin.
        const bool holes_shade = mesh.generated_normals && mesh.face_hole.count > 0;
        const std::vector<char> shading = holes_shade ? used_points(mesh, true) : std::vector<char>{};
        const size_t count = mesh.vertex_position.values.count;
        if (const size_t bad =
                first_not_finite(mesh.vertex_position.values.data, count, holes_shade ? &shading : &used);
            bad != SIZE_MAX)
        {
            ctx.fail("FBX mesh " + label + " point " + std::to_string(bad) + " is not finite");
            return false;
        }
        const BoundsCenter bounds = points_bounds(mesh.vertex_position.values.data, count, &used);
        if (!bounds.fits_float())
        {
            ctx.fail("FBX mesh " + label + " spans more than float range");
            return false;
        }
        out.origin = bounds.center();
        if (mesh.vertex_tangent.exists && !has_tangent_frame(mesh))
        {
            ctx.diagnostics.note("mesh " + label + ": tangents without bitangents have no handedness, dropped");
        }

        constexpr scene::Topology kTopologies[] = {
            scene::Topology::Triangles,
            scene::Topology::Lines,
            scene::Topology::Points,
        };

        for (size_t part_index = 0; part_index < mesh.material_parts.count; part_index++)
        {
            const ufbx_mesh_part &part = mesh.material_parts.data[part_index];
            uint32_t material = scene::NONE;
            if (part.index < materials.size())
            {
                material = materials[part.index];
            }
            else if (!materials.empty())
            {
                ctx.diagnostics.note(
                    "mesh " + label + ": faces use material slot " + std::to_string(part.index) +
                    ", the instance has " + std::to_string(materials.size())
                );
            }

            std::vector<uint32_t> faces;
            faces.reserve(part.face_indices.count);
            for (size_t i = 0; i < part.face_indices.count; i++)
            {
                const uint32_t face_index = part.face_indices.data[i];
                if (face_index < mesh.face_hole.count && mesh.face_hole.data[face_index])
                {
                    continue;
                }
                if (mesh.faces.data[face_index].num_indices == 0)
                {
                    continue;
                }
                faces.push_back(face_index);
            }

            for (const scene::Topology topology : kTopologies)
            {
                std::vector<uint32_t> selected;
                for (const uint32_t face_index : faces)
                {
                    const uint32_t corners = mesh.faces.data[face_index].num_indices;
                    const bool matches =
                        topology == scene::Topology::Triangles ? corners >= 3 : corners == corners_per_face(topology);
                    if (matches)
                    {
                        selected.push_back(face_index);
                    }
                }
                if (selected.empty())
                {
                    continue;
                }
                scene::Primitive primitive;
                if (!read_faces(mesh, label, selected, topology, material, out.origin, ctx, primitive))
                {
                    return false;
                }
                out.primitives.push_back(std::move(primitive));
            }
        }
        return true;
    }

    bool read_line_curve(const ufbx_line_curve &curve, const GeometryName &names, ImportContext &ctx, scene::Mesh &out)
    {
        const std::string &label = names.label;
        out.name = names.name;

        const size_t point_count = curve.control_points.count;
        if (point_count >= std::numeric_limits<uint32_t>::max())
        {
            ctx.fail("FBX mesh " + label + " has too many vertices in one primitive");
            return false;
        }

        scene::Primitive primitive;
        primitive.topology = scene::Topology::Lines;
        primitive.material = scene::NONE;
        if (const size_t bad = first_not_finite(curve.control_points.data, point_count); bad != SIZE_MAX)
        {
            ctx.fail("FBX mesh " + label + " point " + std::to_string(bad) + " is not finite");
            return false;
        }
        const BoundsCenter bounds = points_bounds(curve.control_points.data, point_count);
        if (!bounds.fits_float())
        {
            ctx.fail("FBX mesh " + label + " spans more than float range");
            return false;
        }
        out.origin = bounds.center();
        primitive.vertices.positions.resize(point_count);
        primitive.vertices.source_position.resize(point_count);
        for (size_t i = 0; i < point_count; i++)
        {
            const ufbx_vec3 &point = curve.control_points.data[i];
            primitive.vertices.positions[i] = {
                static_cast<float>(point.x - out.origin.x),
                static_cast<float>(point.y - out.origin.y),
                static_cast<float>(point.z - out.origin.z),
            };
            primitive.vertices.source_position[i] = static_cast<uint32_t>(i);
        }

        for (size_t segment_index = 0; segment_index < curve.segments.count; segment_index++)
        {
            const ufbx_line_segment &segment = curve.segments.data[segment_index];
            if (segment.index_begin > curve.point_indices.count ||
                segment.num_indices > curve.point_indices.count - segment.index_begin)
            {
                ctx.fail("FBX line " + label + " has an index out of range");
                return false;
            }
            for (uint32_t k = 0; k + 1 < segment.num_indices; k++)
            {
                const uint32_t a = curve.point_indices.data[segment.index_begin + k];
                const uint32_t b = curve.point_indices.data[segment.index_begin + k + 1];
                if (a >= point_count || b >= point_count)
                {
                    ctx.fail("FBX line " + label + " has an index out of range");
                    return false;
                }
                primitive.indices.push_back(a);
                primitive.indices.push_back(b);
            }
        }

        if (!primitive.indices.empty())
        {
            out.primitives.push_back(std::move(primitive));
        }
        return true;
    }
} // namespace importer::fbx

// NOLINTEND(cppcoreguidelines-pro-type-union-access)

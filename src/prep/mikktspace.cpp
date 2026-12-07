#include "src/prep/geometry.h"

#include "src/math/linalg.h"

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <span>

// Blender's port expects the includer to define these (DECISIONS 1, MikkTSpace port). This is the
// only translation unit that includes it, so the names stay here.
using uint = unsigned int;
// NOLINTBEGIN(cppcoreguidelines-macro-usage): the port's headers use them as macros.
#define LIKELY(x) (x)
#define UNLIKELY(x) (x)
// NOLINTEND(cppcoreguidelines-macro-usage)
#include <mikk_float3.hh>
#include <mikktspace.hh>
#undef LIKELY
#undef UNLIKELY

namespace prep::detail
{
    namespace
    {
        // The port's mesh interface over a triangle list: face f is triangle f.
        class MikkMesh
        {
          public:
            MikkMesh(
                std::span<const uint32_t> indices,
                std::span<const vec3> positions,
                std::span<const vec3> normals,
                std::span<const vec2> uvs,
                std::span<vec4> out
            )
                : m_indices(indices), m_positions(positions), m_normals(normals), m_uvs(uvs), m_out(out)
            {
            }

            [[nodiscard]] uint GetNumFaces() const { return static_cast<uint>(m_indices.size() / 3); }
            [[nodiscard]] static uint GetNumVerticesOfFace(uint /*face*/) { return 3; }
            [[nodiscard]] static bool has_uv() { return true; }

            [[nodiscard]] mikk::float3 GetPosition(uint face, uint corner) const
            {
                const vec3 &p = m_positions[vertex(face, corner)];
                return { p.x, p.y, p.z };
            }

            [[nodiscard]] mikk::float3 GetNormal(uint face, uint corner) const
            {
                const vec3 &n = m_normals[vertex(face, corner)];
                return { n.x, n.y, n.z };
            }

            [[nodiscard]] mikk::float3 GetTexCoord(uint face, uint corner) const
            {
                const vec2 &t = m_uvs[vertex(face, corner)];
                return { t.x, t.y, 1.0f };
            }

            void SetTangentSpace(uint face, uint corner, mikk::float3 tangent, bool orientation_preserving)
            {
                vec4 out(tangent.x, tangent.y, tangent.z, orientation_preserving ? 1.0f : -1.0f);
                // The port returns a unit vector for every triangle it can measure; the check keeps a
                // NaN from an input it cannot out of the vertex streams.
                if (!std::isfinite(out.x) || !std::isfinite(out.y) || !std::isfinite(out.z))
                {
                    out = { 1.0f, 0.0f, 0.0f, 1.0f };
                }
                m_out[(size_t{ face } * 3) + corner] = out;
            }

          private:
            [[nodiscard]] uint32_t vertex(uint face, uint corner) const
            {
                return m_indices[(size_t{ face } * 3) + corner];
            }

            std::span<const uint32_t> m_indices;
            std::span<const vec3> m_positions;
            std::span<const vec3> m_normals;
            std::span<const vec2> m_uvs;
            std::span<vec4> m_out;
        };
    } // namespace

    void mikktspace_tangents(
        std::span<const uint32_t> indices,
        std::span<const vec3> positions,
        std::span<const vec3> normals,
        std::span<const vec2> uvs,
        std::span<vec4> corner_tangents
    )
    {
        MikkMesh mesh(indices, positions, normals, uvs, corner_tangents);
        mikk::Mikktspace<MikkMesh> generator(mesh);
        generator.genTangSpace();
    }
} // namespace prep::detail

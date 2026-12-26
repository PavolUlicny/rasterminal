#include "src/frame/shadows.h"

#include "src/frame/frame_desc.h"
#include "src/math/dlinalg.h"
#include "src/math/linalg.h"
#include "src/prep/prepared_scene.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <numbers>
#include <numeric>
#include <span>

namespace frame
{
    namespace
    {
        // Light space axes: the camera convention of the main view, looking down -Z with +Y up.
        struct Basis
        {
            dvec3 right;
            dvec3 up;
            dvec3 back;
        };

        // Vulkan's cube map face selection table: for major axis m, face coordinates
        // sc / |m| and tc / |m| map to s and t, with texel row 0 at t = 0. A face renders with
        // NDC x = sc / |m| and NDC y = -tc / |m| (row 0 at NDC y = +1, as projection.h has it),
        // so `right` gives sc, `up` gives -tc and `back` is -m. Every face is mirrored.
        constexpr std::array<Basis, 6> CUBE_FACES = { {
            { { 0.0, 0.0, -1.0 }, { 0.0, 1.0, 0.0 }, { -1.0, 0.0, 0.0 } }, // +X: sc = -z, tc = -y
            { { 0.0, 0.0, 1.0 }, { 0.0, 1.0, 0.0 }, { 1.0, 0.0, 0.0 } },   // -X: sc = +z, tc = -y
            { { 1.0, 0.0, 0.0 }, { 0.0, 0.0, -1.0 }, { 0.0, -1.0, 0.0 } }, // +Y: sc = +x, tc = +z
            { { 1.0, 0.0, 0.0 }, { 0.0, 0.0, 1.0 }, { 0.0, 1.0, 0.0 } },   // -Y: sc = +x, tc = -z
            { { 1.0, 0.0, 0.0 }, { 0.0, 1.0, 0.0 }, { 0.0, 0.0, -1.0 } },  // +Z: sc = +x, tc = -y
            { { -1.0, 0.0, 0.0 }, { 0.0, 1.0, 0.0 }, { 0.0, 0.0, 1.0 } },  // -Z: sc = -x, tc = -y
        } };

        // Perspective and cube maps put the near plane at far / NEAR_RATIO.
        constexpr double NEAR_RATIO = 4096.0;

        // Texels a map shows beyond the light's cone or beyond a cube face, so that lookups at the
        // edge read depths there and not the cleared border. The filter reaches two texels. The
        // normal offset of 1.5 texels moves a receiver at the rim of a 60 degree cone by up to
        // 1.5 / cos(60 degrees) = 3 more, while past a cube face's edge it takes the next face.
        constexpr uint32_t PERSPECTIVE_BORDER = 5;
        constexpr uint32_t CUBE_BORDER = 2;

        double luminance(const vec3 &c) noexcept
        {
            return (0.2126 * static_cast<double>(c.x)) + (0.7152 * static_cast<double>(c.y)) +
                   (0.0722 * static_cast<double>(c.z));
        }

        // The basis looking along `direction` with world +Y up, or +Z when the direction is
        // within one degree of the Y axis either way, where +Y would leave the basis undefined.
        Basis basis_along(const dvec3 &direction) noexcept
        {
            const double one_degree = std::cos(std::numbers::pi / 180.0);
            const dvec3 world_up =
                std::abs(direction.y) >= one_degree ? dvec3{ 0.0, 0.0, 1.0 } : dvec3{ 0.0, 1.0, 0.0 };
            Basis b;
            b.back = -direction;
            b.right = normalize(cross(world_up, b.back));
            b.up = cross(b.back, b.right);
            return b;
        }

        dmat4 view_matrix(const Basis &b, const dvec3 &eye) noexcept
        {
            dmat4 m;
            m.m = { b.right.x, b.up.x, b.back.x, 0.0, b.right.y,          b.up.y,          b.back.y,          0.0,
                    b.right.z, b.up.z, b.back.z, 0.0, -dot(b.right, eye), -dot(b.up, eye), -dot(b.back, eye), 1.0 };
            return m;
        }

        // projection.h's perspective_reverse_z with a far plane, in double, and x scaled up by a hair
        // against y: in an exactly square map, a triangle edge that runs along the diagonal and on past the
        // light leaves AMD GPUs' clip volume at its very corner, and they drop the triangle, so a
        // light in the middle of a box would leak through its edges.
        dmat4 perspective(double yfov, double znear, double zfar) noexcept
        {
            const double f = 1.0 / std::tan(yfov * 0.5);
            const double range = zfar - znear;
            dmat4 m;
            m.m = {
                f, 0.0, 0.0, 0.0, 0.0, f, 0.0, 0.0, 0.0, 0.0, znear / range, -1.0, 0.0, 0.0, (znear * zfar) / range, 0.0
            };
            m.m[0] *= 1.0001;
            return m;
        }

        // Light space x in [left, right] and y in [bottom, top] to [-1, 1], and z from z_far (depth
        // 0) to z_near (depth 1), both negative in front of the light.
        dmat4 orthographic(double left, double right, double bottom, double top, double z_far, double z_near) noexcept
        {
            dmat4 m;
            m.m = { 2.0 / (right - left),
                    0.0,
                    0.0,
                    0.0,
                    0.0,
                    2.0 / (top - bottom),
                    0.0,
                    0.0,
                    0.0,
                    0.0,
                    1.0 / (z_near - z_far),
                    0.0,
                    -(right + left) / (right - left),
                    -(top + bottom) / (top - bottom),
                    -z_far / (z_near - z_far),
                    1.0 };
            return m;
        }

        // The field of view that puts the edge of `yfov` `border` texels inside a `size` texel map.
        double with_border(double yfov, uint32_t size, uint32_t border) noexcept
        {
            const double inner = static_cast<double>(size - (2 * border)) / static_cast<double>(size);
            return 2.0 * std::atan(std::tan(yfov * 0.5) / inner);
        }

        std::array<dvec3, 8> corners(const prep::WorldBounds &bounds) noexcept
        {
            std::array<dvec3, 8> out;
            for (size_t i = 0; i < out.size(); ++i)
            {
                const dvec3 corner{ (i & 1u) != 0 ? bounds.max.x : bounds.min.x,
                                    (i & 2u) != 0 ? bounds.max.y : bounds.min.y,
                                    (i & 4u) != 0 ? bounds.max.z : bounds.min.z };
                out[i] = corner - bounds.center;
            }
            return out;
        }

        // The smallest extent a map covers, so an empty or flat scene still gets an invertible
        // matrix.
        double smallest_extent(const prep::WorldBounds &bounds) noexcept
        {
            return std::max(bounds.radius, 1.0) * 1e-6;
        }

        // [lo, hi] grown to at least `least` about its middle, then by one texel of a `size`
        // texel map on each side: the texel of the grown range is (hi - lo) / (size - 2).
        void widen(double &lo, double &hi, double least, uint32_t size) noexcept
        {
            if (hi - lo < least)
            {
                const double middle = (lo + hi) * 0.5;
                lo = middle - (least * 0.5);
                hi = middle + (least * 0.5);
            }
            const double texel = (hi - lo) / static_cast<double>(size - 2);
            lo -= texel;
            hi += texel;
        }

        ShadowMap orthographic_map(const dvec3 &direction, const prep::WorldBounds &bounds, bool lifted)
        {
            const Basis basis = basis_along(direction);
            const dmat4 view = view_matrix(basis, {});
            constexpr double inf = std::numeric_limits<double>::infinity();
            dvec3 lo{ inf, inf, inf };
            dvec3 hi{ -inf, -inf, -inf };
            for (const dvec3 &corner : corners(bounds))
            {
                const dvec3 p = transform_point(view, corner);
                lo = { std::min(lo.x, p.x), std::min(lo.y, p.y), std::min(lo.z, p.z) };
                hi = { std::max(hi.x, p.x), std::max(hi.y, p.y), std::max(hi.z, p.z) };
            }
            const double least = smallest_extent(bounds);
            widen(lo.x, hi.x, least, ORTHOGRAPHIC_MAP_SIZE);
            widen(lo.y, hi.y, least, ORTHOGRAPHIC_MAP_SIZE);
            // Depth grows by a texel too: a vertex on the nearest or farthest corner would
            // otherwise land on depth 1 or 0 exactly, where float rounding of the matrix can push
            // it out of the depth range and clip it.
            widen(lo.z, hi.z, least, ORTHOGRAPHIC_MAP_SIZE);
            ShadowMap map;
            map.kind = ShadowMapKind::Orthographic;
            map.size = ORTHOGRAPHIC_MAP_SIZE;
            const double texel = std::max(hi.x - lo.x, hi.y - lo.y) / ORTHOGRAPHIC_MAP_SIZE;
            map.texel = static_cast<float>(texel);
            if (lifted)
            {
                hi.z += SHADOW_LIFT * texel;
                map.lift = static_cast<float>(SHADOW_LIFT * texel / (hi.z - lo.z));
            }
            map.view_projection[0] = to_mat4(orthographic(lo.x, hi.x, lo.y, hi.y, lo.z, hi.z) * view);
            return map;
        }

        // ShadowMap::texel of a perspective map or a cube face.
        float perspective_texel(double yfov, uint32_t size) noexcept
        {
            return static_cast<float>(2.0 * std::tan(yfov * 0.5) / size);
        }

        // ShadowMap::lift of a perspective map or a cube face. Depth is a constant over w plus another one, so
        // adding to the first scales every distance from the light alike, as a texel grows with it.
        float perspective_lift(double yfov, uint32_t size, double z_far) noexcept
        {
            const double z_near = z_far / NEAR_RATIO;
            const double kept = 1.0 - (SHADOW_LIFT * 2.0 * std::tan(yfov * 0.5) / size);
            return static_cast<float>(z_near * z_far / (z_far - z_near) * ((1.0 / kept) - 1.0));
        }

        // The distance from `position` to the farthest bounds corner, at least the smallest extent.
        double far_plane(const dvec3 &position, const prep::WorldBounds &bounds) noexcept
        {
            const std::array<dvec3, 8> all = corners(bounds);
            return std::accumulate(
                all.begin(), all.end(), smallest_extent(bounds),
                [&](double reach, const dvec3 &corner) { return std::max(reach, length(corner - position)); }
            );
        }

        ShadowMap perspective_map(const ShadowLight &light, const prep::WorldBounds &bounds)
        {
            const double z_far = far_plane(light.position, bounds);
            // A zero cone lights nothing, but its matrix must stay finite.
            const double yfov =
                with_border(2.0 * std::max(light.outer_cone, 1e-3), PERSPECTIVE_MAP_SIZE, PERSPECTIVE_BORDER);
            ShadowMap map;
            map.kind = ShadowMapKind::Perspective;
            map.size = PERSPECTIVE_MAP_SIZE;
            map.texel = perspective_texel(yfov, map.size);
            map.lift = perspective_lift(yfov, map.size, z_far);
            map.view_projection[0] = to_mat4(
                perspective(yfov, z_far / NEAR_RATIO, z_far) * view_matrix(basis_along(light.direction), light.position)
            );
            return map;
        }

        ShadowMap cube_map(const ShadowLight &light, const prep::WorldBounds &bounds)
        {
            const double z_far = far_plane(light.position, bounds);
            const double yfov = with_border(std::numbers::pi / 2.0, CUBE_FACE_SIZE, CUBE_BORDER);
            const dmat4 projection = perspective(yfov, z_far / NEAR_RATIO, z_far);
            ShadowMap map;
            map.kind = ShadowMapKind::Cube;
            map.size = CUBE_FACE_SIZE;
            map.texel = perspective_texel(yfov, map.size);
            map.lift = perspective_lift(yfov, map.size, z_far);
            for (size_t f = 0; f < CUBE_FACES.size(); ++f)
            {
                map.view_projection[f] = to_mat4(projection * view_matrix(CUBE_FACES[f], light.position));
            }
            return map;
        }
    } // namespace

    double caster_contribution(const Light &light, const ShadowLight &placed)
    {
        const double brightness = luminance(light.radiance);
        if (light.type == LightType::Directional || light.type == LightType::Ambient)
        {
            return brightness;
        }
        const dvec3 to_anchor = -placed.position;
        const double distance = length(to_anchor);
        double falloff = 0.0;
        if (light.has_attenuation)
        {
            const vec3 &f = light.attenuation;
            const dvec3 a{ static_cast<double>(f.x), static_cast<double>(f.y), static_cast<double>(f.z) };
            falloff = 1.0 / std::max(a.x + (a.y * distance) + (a.z * distance * distance), 1e-4);
        }
        else
        {
            // Indexed by scene::LightDecay: none, linear, quadratic, cubic.
            const double d = std::max(distance, 1e-4);
            const std::array<double, 4> powers = { 1.0, d, d * d, d * d * d };
            falloff = 1.0 / powers.at(static_cast<size_t>(light.decay));
        }
        if (light.range > 0.0f)
        {
            const double t = std::min(distance / static_cast<double>(light.range), 1.0);
            falloff *= std::clamp(1.0 - (t * t * t * t), 0.0, 1.0);
        }
        if (light.type == LightType::Spot)
        {
            const double cos_angle = distance > 0.0 ? dot(placed.direction, to_anchor) / distance : 1.0;
            const double cos_outer = std::cos(static_cast<double>(light.outer_cone));
            const double width = std::cos(static_cast<double>(light.inner_cone)) - cos_outer;
            double cone = cos_angle > cos_outer ? 1.0 : 0.0;
            if (width > 0.0)
            {
                const double t = std::clamp((cos_angle - cos_outer) / width, 0.0, 1.0);
                cone = t * t;
            }
            falloff *= cone;
        }
        const double contribution = brightness * falloff;
        // Light colors and intensities are not validated as finite; NaN would break the sort.
        return std::isnan(contribution) ? 0.0 : contribution;
    }

    void
    rank_casters(std::span<const Light> lights, std::span<const ShadowLight> placed, std::span<uint32_t> candidates)
    {
        std::ranges::sort(
            candidates,
            [&](uint32_t a, uint32_t b)
            {
                const double ca = caster_contribution(lights[a], placed[a]);
                const double cb = caster_contribution(lights[b], placed[b]);
                return ca != cb ? ca > cb : a < b;
            }
        );
    }

    ShadowMap fit_shadow_map(const ShadowLight &light, const prep::WorldBounds &bounds, bool lifted)
    {
        switch (light.type)
        {
        case LightType::Directional:
        case LightType::Ambient:
            return orthographic_map(light.direction, bounds, lifted);
        case LightType::Spot:
            // Compared in float, as Light stores the cone: a 60 degree cone in float is just
            // above pi / 3 in double.
            if (static_cast<float>(light.outer_cone) <= static_cast<float>(MAX_PERSPECTIVE_CONE))
            {
                return perspective_map(light, bounds);
            }
            return cube_map(light, bounds);
        case LightType::Point:
            break;
        }
        return cube_map(light, bounds);
    }

    bool same_shadow_map(const ShadowMap &a, const ShadowMap &b)
    {
        const size_t used = a.kind == ShadowMapKind::Cube ? a.view_projection.size() : 1;
        return a.kind == b.kind && a.size == b.size &&
               std::memcmp(a.view_projection.data(), b.view_projection.data(), used * sizeof(mat4)) == 0;
    }
} // namespace frame

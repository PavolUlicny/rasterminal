#include "src/frame/deform.h"

#include "src/frame/frame_desc.h"
#include "src/frame/hierarchy.h"
#include "src/math/dlinalg.h"
#include "src/math/linalg.h"
#include "src/platform/thread_pool.h"
#include "src/prep/prepared_scene.h"
#include "src/scene/attributes.h"
#include "src/scene/scene.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <span>
#include <vector>

namespace frame::detail
{
    namespace
    {
        // Vertices per parallel range: enough work per range to cover the hand-off.
        constexpr size_t GRAIN = 4096;

        // A 3x4 affine transform, column-major: three axis columns, then the translation.
        using Affine = std::array<double, 12>;

        Affine affine_of(const dmat4 &m) noexcept
        {
            Affine a{};
            for (size_t c = 0; c < 4; ++c)
            {
                for (size_t r = 0; r < 3; ++r)
                {
                    a[(c * 3) + r] = m.m[(c * 4) + r];
                }
            }
            return a;
        }

        dvec3 column(std::span<const double> m, size_t c) noexcept
        {
            return { m[c * 3], m[(c * 3) + 1], m[(c * 3) + 2] };
        }

        dvec3 widen(const vec3 &v) noexcept
        {
            return { static_cast<double>(v.x), static_cast<double>(v.y), static_cast<double>(v.z) };
        }

        dvec3 linear_part(std::span<const double> m, const dvec3 &v) noexcept
        {
            return (column(m, 0) * v.x) + (column(m, 1) * v.y) + (column(m, 2) * v.z);
        }

        // The inverse transpose of the 3x3 `m` applied to a normal, up to a positive factor: the
        // cofactor matrix, negated when the determinant is negative.
        dvec3 normal_part(std::span<const double> m, const dvec3 &n) noexcept
        {
            const dvec3 a = column(m, 0);
            const dvec3 b = column(m, 1);
            const dvec3 c = column(m, 2);
            const dvec3 bc = cross(b, c);
            const dvec3 r = (bc * n.x) + (cross(c, a) * n.y) + (cross(a, b) * n.z);
            return dot(a, bc) < 0.0 ? -r : r;
        }

        double determinant3(const dmat4 &m) noexcept
        {
            const std::array<double, 16> &a = m.m;
            return (a[0] * ((a[5] * a[10]) - (a[9] * a[6]))) - (a[4] * ((a[1] * a[10]) - (a[9] * a[2]))) +
                   (a[8] * ((a[1] * a[6]) - (a[5] * a[2])));
        }

        double dot4(const dquat &a, const dquat &b) noexcept
        {
            return (a.x * b.x) + (a.y * b.y) + (a.z * b.z) + (a.w * b.w);
        }

        dquat scaled(const dquat &q, double s) noexcept
        {
            return { q.x * s, q.y * s, q.z * s, q.w * s };
        }

        dquat added(const dquat &a, const dquat &b) noexcept
        {
            return { a.x + b.x, a.y + b.y, a.z + b.z, a.w + b.w };
        }

        JointDualQuat dual_quat_of(const dmat4 &m) noexcept
        {
            const dvec3 c0{ m.m[0], m.m[1], m.m[2] };
            const dvec3 c1{ m.m[4], m.m[5], m.m[6] };
            const dvec3 c2{ m.m[8], m.m[9], m.m[10] };
            // Gram-Schmidt keeps the rotation proper; a mirror stays in the stretch.
            dvec3 x = normalize(c0);
            dvec3 y = normalize(c1 - (x * dot(x, c1)));
            if (dot(x, x) == 0.0 || dot(y, y) == 0.0)
            {
                x = { 1.0, 0.0, 0.0 };
                y = { 0.0, 1.0, 0.0 };
            }
            const dvec3 z = cross(x, y);
            JointDualQuat j;
            j.real = rotation_quat(x, y, z);
            const std::array<dvec3, 3> axes = { x, y, z };
            const std::array<dvec3, 3> columns = { c0, c1, c2 };
            for (size_t c = 0; c < 3; ++c)
            {
                for (size_t r = 0; r < 3; ++r)
                {
                    j.stretch[(c * 3) + r] = dot(axes[r], columns[c]);
                }
            }
            const dquat t{ m.m[12], m.m[13], m.m[14], 0.0 };
            j.dual = scaled(t * j.real, 0.5);
            return j;
        }

        struct Skinned
        {
            dvec3 position;
            dvec3 normal;
            dvec3 tangent;
        };

        // Applies a vertex's own blend of the joint matrices, or of their dual quaternions, to
        // its morphed position, normal and tangent.
        class Skinner
        {
          public:
            Skinner(const SkinPose &pose, const prep::PreparedPrimitive &primitive)
                : m_pose(&pose), m_sets(&primitive.joints), m_rest(affine_of(pose.rest))
            {
            }

            // Weights divided by their sum over every set; false when they sum to zero.
            bool linear(size_t v, Affine &m) const noexcept
            {
                m.fill(0.0);
                const double sum = weight_sum(v);
                if (sum == 0.0)
                {
                    return false;
                }
                for_each_influence(
                    v,
                    [&](uint32_t joint, double w)
                    {
                        const std::array<double, 16> &j = m_pose->joints[joint].m;
                        const double share = w / sum;
                        for (size_t c = 0; c < 4; ++c)
                        {
                            for (size_t r = 0; r < 3; ++r)
                            {
                                m[(c * 3) + r] += j[(c * 4) + r] * share;
                            }
                        }
                    }
                );
                return true;
            }

            [[nodiscard]] Skinned skin_linear(size_t v, const dvec3 &p, const dvec3 &n, const dvec3 &t) const noexcept
            {
                Affine m{};
                if (!linear(v, m))
                {
                    m = m_rest;
                }
                return { linear_part(m, p) + column(m, 3), normal_part(m, n), linear_part(m, t) };
            }

            [[nodiscard]] Skinned skin_dual(size_t v, const dvec3 &p, const dvec3 &n, const dvec3 &t) const noexcept
            {
                const double sum = weight_sum(v);
                if (sum == 0.0)
                {
                    return skin_linear(v, p, n, t);
                }
                dquat real{ 0.0, 0.0, 0.0, 0.0 };
                dquat dual{ 0.0, 0.0, 0.0, 0.0 };
                std::array<double, 9> stretch{};
                bool first = true;
                dquat pivot;
                for_each_influence(
                    v,
                    [&](uint32_t joint, double w)
                    {
                        const JointDualQuat &j = m_pose->dual[joint];
                        if (first)
                        {
                            pivot = j.real;
                            first = false;
                        }
                        // q and -q are the same rotation; blend every joint on the pivot's side.
                        const double s = (dot4(j.real, pivot) < 0.0 ? -w : w) / sum;
                        real = added(real, scaled(j.real, s));
                        dual = added(dual, scaled(j.dual, s));
                        for (size_t i = 0; i < stretch.size(); ++i)
                        {
                            stretch[i] += j.stretch[i] * (w / sum);
                        }
                    }
                );
                const double norm = std::sqrt(dot4(real, real));
                if (norm == 0.0)
                {
                    return skin_linear(v, p, n, t);
                }
                real = scaled(real, 1.0 / norm);
                dual = scaled(dual, 1.0 / norm);
                const std::span<const double> s(stretch);
                const dvec3 rv{ real.x, real.y, real.z };
                const dvec3 dv{ dual.x, dual.y, dual.z };
                const dvec3 translation = ((dv * real.w) - (rv * dual.w) + cross(rv, dv)) * 2.0;
                const dvec3 stretched{ (s[0] * p.x) + (s[3] * p.y) + (s[6] * p.z),
                                       (s[1] * p.x) + (s[4] * p.y) + (s[7] * p.z),
                                       (s[2] * p.x) + (s[5] * p.y) + (s[8] * p.z) };
                const auto apply3 = [&](const dvec3 &d)
                {
                    return dvec3{ (s[0] * d.x) + (s[3] * d.y) + (s[6] * d.z),
                                  (s[1] * d.x) + (s[4] * d.y) + (s[7] * d.z),
                                  (s[2] * d.x) + (s[5] * d.y) + (s[8] * d.z) };
                };
                const dvec3 sn = normal_part3(s, n);
                return { rotate(real, stretched) + translation, rotate(real, sn), rotate(real, apply3(t)) };
            }

          private:
            // normal_part for a 3x3 column-major matrix.
            static dvec3 normal_part3(std::span<const double> s, const dvec3 &n) noexcept
            {
                const Affine m = { s[0], s[1], s[2], s[3], s[4], s[5], s[6], s[7], s[8], 0.0, 0.0, 0.0 };
                return normal_part(m, n);
            }

            [[nodiscard]] double weight_sum(size_t v) const noexcept
            {
                double sum = 0.0;
                for_each_influence(v, [&](uint32_t /*joint*/, double w) { sum += w; });
                return sum;
            }

            template <class Visit> void for_each_influence(size_t v, const Visit &visit) const
            {
                const size_t joint_count = m_pose->joints.size();
                for (const scene::JointSet &set : *m_sets)
                {
                    const std::array<uint16_t, 4> &joints = set.joints[v];
                    const vec4 &weights = set.weights[v];
                    const std::array<float, 4> w = { weights.x, weights.y, weights.z, weights.w };
                    for (size_t k = 0; k < 4; ++k)
                    {
                        if (w[k] != 0.0f && joints[k] < joint_count)
                        {
                            visit(uint32_t{ joints[k] }, static_cast<double>(w[k]));
                        }
                    }
                }
            }

            const SkinPose *m_pose;
            const std::vector<scene::JointSet> *m_sets;
            Affine m_rest;
        };
    } // namespace

    void add_morph_terms(const scene::MorphTarget &target, float weight, std::vector<MorphTerm> &terms)
    {
        const std::vector<scene::MorphShape> &shapes = target.shapes;
        if (weight == 0.0f || shapes.empty())
        {
            return;
        }
        // The knots in ascending weight: the shapes, with the rest pose at weight 0 among them.
        const auto zero = static_cast<size_t>(
            std::ranges::count_if(shapes, [](const scene::MorphShape &shape) { return shape.weight < 0.0f; })
        );
        const size_t knots = shapes.size() + 1;
        const auto knot_shape = [&](size_t i) -> const scene::MorphShape * {
            return i < zero ? &shapes[i] : i == zero ? nullptr : &shapes[i - 1];
        };
        const auto knot_weight = [&](size_t i)
        {
            const scene::MorphShape *shape = knot_shape(i);
            return shape == nullptr ? 0.0 : static_cast<double>(shape->weight);
        };
        // Past either end the outermost segment continues.
        size_t a = 0;
        while (a + 2 < knots && knot_weight(a + 1) <= static_cast<double>(weight))
        {
            ++a;
        }
        const double u = (static_cast<double>(weight) - knot_weight(a)) / (knot_weight(a + 1) - knot_weight(a));
        const auto add = [&](const scene::MorphShape *shape, double coefficient)
        {
            if (shape != nullptr && coefficient != 0.0)
            {
                terms.push_back({ shape, static_cast<float>(coefficient) });
            }
        };
        add(knot_shape(a), 1.0 - u);
        add(knot_shape(a + 1), u);
    }

    bool pose_skin(
        const scene::Skin &skin,
        std::span<const dmat4> world,
        uint32_t node,
        scene::SkinningMethod method,
        SkinPose &pose
    )
    {
        const dmat4 &node_world = world[node];
        const dvec3 anchor{ node_world.m[12], node_world.m[13], node_world.m[14] };
        const size_t count = skin.joints.size();
        bool changed = anchor.x != pose.anchor.x || anchor.y != pose.anchor.y || anchor.z != pose.anchor.z ||
                       method != pose.method || pose.joints.size() != count;
        pose.method = method;
        pose.anchor = anchor;
        pose.joints.resize(count);
        size_t mirrored = 0;
        for (size_t j = 0; j < count; ++j)
        {
            dmat4 m = world[skin.joints[j]];
            if (!skin.inverse_bind_matrices.empty())
            {
                m = m * skin.inverse_bind_matrices[j];
            }
            m.m[12] -= anchor.x;
            m.m[13] -= anchor.y;
            m.m[14] -= anchor.z;
            changed = changed || m.m != pose.joints[j].m;
            pose.joints[j] = m;
            mirrored += determinant3(m) < 0.0 ? size_t{ 1 } : size_t{ 0 };
        }
        pose.rest = node_world;
        pose.rest.m[12] = 0.0;
        pose.rest.m[13] = 0.0;
        pose.rest.m[14] = 0.0;
        pose.flip = 2 * mirrored > count;
        if (method == scene::SkinningMethod::Linear)
        {
            pose.dual.clear();
        }
        else if (changed || pose.dual.size() != count)
        {
            pose.dual.resize(count);
            for (size_t j = 0; j < count; ++j)
            {
                pose.dual[j] = dual_quat_of(pose.joints[j]);
            }
        }
        return changed;
    }

    void deform(const DeformSource &source, Deformed &out, platform::ThreadPool *pool)
    {
        const prep::PreparedPrimitive &primitive = *source.primitive;
        const size_t count = primitive.positions.size();
        out.positions.resize(count);
        out.normals.resize(primitive.normals.size());
        out.tangents.resize(primitive.tangents.size());
        bool morph_normals = false;
        bool morph_tangents = false;
        for (const MorphTerm &term : source.terms)
        {
            morph_normals = morph_normals || (!term.shape->normals.empty() && !out.normals.empty());
            morph_tangents = morph_tangents || (!term.shape->tangents.empty() && !out.tangents.empty());
        }
        const SkinPose *skin = source.skin;
        const bool blended = skin != nullptr && skin->method == scene::SkinningMethod::Blended &&
                             source.dual_share.size() == count && skin->dual.size() == skin->joints.size();
        const bool dual = skin != nullptr && skin->method == scene::SkinningMethod::DualQuaternion &&
                          skin->dual.size() == skin->joints.size();

        const auto run = [&](size_t begin, size_t end)
        {
            for (size_t v = begin; v < end; ++v)
            {
                out.positions[v] = primitive.positions[v];
                if (!out.normals.empty())
                {
                    out.normals[v] = primitive.normals[v];
                }
                if (!out.tangents.empty())
                {
                    out.tangents[v] = primitive.tangents[v];
                }
            }

            // UV and color deltas (MorphShape::uvs, colors) would apply here; they are not
            // applied yet, so morphed UVs and colors stay at the rest pose.
            for (const MorphTerm &term : source.terms)
            {
                const scene::MorphShape &shape = *term.shape;
                const float c = term.coefficient;
                const auto add = [&](size_t v, size_t from)
                {
                    if (!shape.positions.empty())
                    {
                        out.positions[v] += shape.positions[from] * c;
                    }
                    if (!shape.normals.empty() && !out.normals.empty())
                    {
                        out.normals[v] += shape.normals[from] * c;
                    }
                    if (!shape.tangents.empty() && !out.tangents.empty())
                    {
                        const vec3 d = shape.tangents[from] * c;
                        out.tangents[v] = { out.tangents[v].x + d.x, out.tangents[v].y + d.y, out.tangents[v].z + d.z,
                                            out.tangents[v].w };
                    }
                };
                if (shape.vertices.empty())
                {
                    for (size_t v = begin; v < end; ++v)
                    {
                        add(v, v);
                    }
                    continue;
                }
                const std::span<const uint32_t> listed(shape.vertices);
                for (auto i = static_cast<size_t>(std::ranges::lower_bound(listed, begin) - listed.begin());
                     i < listed.size() && listed[i] < end; ++i)
                {
                    add(listed[i], i);
                }
            }
            for (size_t v = begin; v < end; ++v)
            {
                if (morph_normals)
                {
                    out.normals[v] = normalize(out.normals[v]);
                }
                if (morph_tangents)
                {
                    const vec4 &t = out.tangents[v];
                    out.tangents[v] = vec4(normalize(vec3{ t.x, t.y, t.z }), t.w);
                }
            }
            if (skin == nullptr)
            {
                return;
            }

            const Skinner skinner(*skin, primitive);
            for (size_t v = begin; v < end; ++v)
            {
                const dvec3 p = widen(out.positions[v]) + source.origin;
                const dvec3 n = out.normals.empty() ? dvec3{} : widen(out.normals[v]);
                const vec4 t4 = out.tangents.empty() ? vec4{} : out.tangents[v];
                const dvec3 t = widen(vec3{ t4.x, t4.y, t4.z });
                Skinned r = dual ? skinner.skin_dual(v, p, n, t) : skinner.skin_linear(v, p, n, t);
                if (blended)
                {
                    const auto share = static_cast<double>(source.dual_share[v]);
                    const Skinned d = skinner.skin_dual(v, p, n, t);
                    r.position = r.position + ((d.position - r.position) * share);
                    r.normal = normalize(r.normal) + ((normalize(d.normal) - normalize(r.normal)) * share);
                    r.tangent = normalize(r.tangent) + ((normalize(d.tangent) - normalize(r.tangent)) * share);
                }
                out.positions[v] = to_vec3(r.position);
                if (!out.normals.empty())
                {
                    out.normals[v] = to_vec3(normalize(r.normal));
                }
                if (!out.tangents.empty())
                {
                    out.tangents[v] = vec4(to_vec3(normalize(r.tangent)), t4.w);
                }
            }
        };
        if (pool != nullptr)
        {
            pool->parallel_for(count, GRAIN, [&](size_t begin, size_t end, size_t /*slot*/) { run(begin, end); });
        }
        else
        {
            run(0, count);
        }
    }
} // namespace frame::detail

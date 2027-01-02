#include "src/prep/geometry.h"

#include "src/math/bounds.h"
#include "src/math/dlinalg.h"
#include "src/math/linalg.h"
#include "src/platform/progress.h"
#include "src/platform/thread_pool.h"
#include "src/prep/closure.h"
#include "src/prep/material.h"
#include "src/prep/materials.h"
#include "src/prep/prepared_scene.h"
#include "src/prep/texture_mips.h"
#include "src/scene/attributes.h"
#include "src/scene/scene.h"
#include "src/scene/types.h"

#include "meshoptimizer.h"

#include <algorithm>
#include <array>
#include <bit>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <numbers>
#include <numeric>
#include <span>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace prep
{
    namespace
    {
        using scene::NONE;
        using Clock = std::chrono::steady_clock;

        // Items per range when a stage of one primitive runs on the pool.
        constexpr size_t GRAIN = 16384;

        // MikkTSpace packs a face index into 30 bits.
        constexpr size_t MIKK_MAX_TRIANGLES = (size_t{ 1 } << 30u) - 1;

        double seconds_since(Clock::time_point start)
        {
            return std::chrono::duration<double>(Clock::now() - start).count();
        }

        template <class Body> void for_ranges(platform::ThreadPool *pool, size_t count, const Body &body)
        {
            if (count == 0)
            {
                return;
            }
            if (pool == nullptr)
            {
                body(size_t{ 0 }, count, size_t{ 0 });
                return;
            }
            pool->parallel_for(count, GRAIN, body);
        }

        size_t slot_count(const platform::ThreadPool *pool)
        {
            return pool == nullptr ? 1 : pool->concurrency();
        }

        // Load notes, one bit per kind, in the order they are printed.
        constexpr uint8_t NOTE_UV_MISSING = 1;
        constexpr uint8_t NOTE_TANGENT_UV = 2;
        constexpr uint8_t NOTE_TANGENT_NO_UV = 4;
        constexpr uint8_t NOTE_MORPH_UV_COLOR = 8;

        constexpr std::array<const char *, 4> NOTE_TEXT = {
            "a material reads a UV set the mesh does not have",
            "normal maps and anisotropies need different UV sets, tangents follow the first",
            "a normal map or an anisotropy needs a UV set the mesh does not have, no tangents",
            "morph targets move UVs or colors, which are not animated",
        };

        // The unit vector along v; zero when v is zero, subnormal or not finite. Dividing by the
        // largest component first keeps the area normals of tiny faces from underflowing, but the
        // reciprocal of a subnormal is infinite.
        vec3 unit(const vec3 &v)
        {
            if (!std::isfinite(v.x) || !std::isfinite(v.y) || !std::isfinite(v.z))
            {
                return {};
            }
            const float largest = std::max({ std::fabs(v.x), std::fabs(v.y), std::fabs(v.z) });
            if (largest < std::numeric_limits<float>::min())
            {
                return {};
            }
            const vec3 scaled = v / largest;
            return scaled / scaled.length();
        }

        bool is_zero(const vec3 &v)
        {
            return v.x == 0.0f && v.y == 0.0f && v.z == 0.0f;
        }

        uint16_t unorm16(float v)
        {
            if (!std::isfinite(v) || v <= 0.0f)
            {
                return 0;
            }
            if (v >= 1.0f)
            {
                return UINT16_MAX;
            }
            return static_cast<uint16_t>(std::lround(v * 65535.0f));
        }

        // Unknown spaces decode as sRGB (scene/attributes.h); alpha is always linear.
        Color16 color16(const vec4 &c, scene::ColorSpace space)
        {
            const bool srgb = space != scene::ColorSpace::Linear;
            const auto channel = [srgb](float v) { return unorm16(srgb ? srgb_to_linear(v) : v); };
            return { channel(c.x), channel(c.y), channel(c.z), unorm16(c.w) };
        }

        template <class T> std::vector<T> gather(const std::vector<T> &in, std::span<const uint32_t> from)
        {
            std::vector<T> out;
            if (in.empty())
            {
                return out;
            }
            out.resize(from.size());
            std::ranges::transform(from, out.begin(), [&in](uint32_t i) { return in[i]; });
            return out;
        }

        // The scene UV set a material's entry names on this primitive: a name wins when the
        // primitive has a set of that name, else the index. NONE when the primitive has neither.
        uint32_t resolve_uv_set(const scene::Primitive &primitive, const UvSet &wanted)
        {
            const std::vector<scene::UvSet> &sets = primitive.vertices.uvs;
            if (!wanted.name.empty())
            {
                for (size_t i = 0; i < sets.size(); ++i)
                {
                    if (sets[i].name == wanted.name)
                    {
                        return static_cast<uint32_t>(i);
                    }
                }
            }
            return wanted.index < sets.size() ? wanted.index : NONE;
        }

        struct UvPlan
        {
            std::vector<uint32_t> sources; // per prepared UV index, the scene set; NONE leaves it empty
            uint32_t checker_uv = 0;       // the prepared UV index with the lowest scene set
            uint32_t tangent_set = NONE;   // the scene set MikkTSpace follows
            bool needs_tangents = false;
            uint8_t notes = 0;
        };

        UvPlan plan_uvs(
            const scene::Primitive &primitive, std::span<const uint32_t> reachable, const MaterialResult &materials
        )
        {
            UvPlan plan;
            std::vector<const UvSet *> wanted;
            for (const uint32_t material : reachable)
            {
                for (const UvRead &read : materials.uv_reads[material])
                {
                    if (read.entry >= plan.sources.size())
                    {
                        plan.sources.resize(size_t{ read.entry } + 1, NONE);
                        wanted.resize(size_t{ read.entry } + 1, nullptr);
                    }
                    if (wanted[read.entry] != nullptr)
                    {
                        if (*wanted[read.entry] != read.set)
                        {
                            throw std::logic_error("materials of one primitive number their UV sets apart");
                        }
                        continue;
                    }
                    wanted[read.entry] = &read.set;
                    plan.sources[read.entry] = resolve_uv_set(primitive, read.set);
                    if (plan.sources[read.entry] == NONE)
                    {
                        plan.notes |= NOTE_UV_MISSING;
                    }
                }
            }
            // NONE is the largest value, so an empty entry never wins over a filled one.
            if (!plan.sources.empty())
            {
                plan.checker_uv = static_cast<uint32_t>(std::ranges::min_element(plan.sources) - plan.sources.begin());
            }

            const bool builds_tangents =
                primitive.topology == scene::Topology::Triangles && primitive.vertices.tangents.empty();
            const auto follow = [&](const UvSet &set)
            {
                const uint32_t source = resolve_uv_set(primitive, set);
                plan.needs_tangents = true;
                if (plan.tangent_set == NONE)
                {
                    plan.tangent_set = source;
                }
                else if (source != NONE && source != plan.tangent_set && builds_tangents)
                {
                    plan.notes |= NOTE_TANGENT_UV;
                }
            };
            for (const uint32_t material : reachable)
            {
                std::ranges::for_each(materials.normal_uvs[material], follow);
            }
            for (const uint32_t material : reachable)
            {
                if (const auto &uvs = materials.anisotropy_uvs[material])
                {
                    follow(*uvs);
                }
            }
            if (plan.needs_tangents && plan.tangent_set == NONE && builds_tangents)
            {
                plan.notes |= NOTE_TANGENT_NO_UV;
            }
            return plan;
        }

        // Faces as source polygons over elements: face f covers elements first[f] to
        // first[f + 1], and element_face maps back.
        struct FaceLayout
        {
            std::vector<uint32_t> first;
            std::vector<uint32_t> element_face;

            [[nodiscard]] size_t count() const noexcept { return first.size() - 1; }
        };

        FaceLayout face_layout(const scene::Primitive &primitive, size_t elements)
        {
            FaceLayout layout;
            layout.element_face.resize(elements);
            if (primitive.polygon_sizes.empty())
            {
                layout.first.resize(elements + 1);
                std::iota(layout.first.begin(), layout.first.end(), uint32_t{ 0 });
                std::iota(layout.element_face.begin(), layout.element_face.end(), uint32_t{ 0 });
                return layout;
            }
            layout.first.reserve(primitive.polygon_sizes.size() + 1);
            uint32_t element = 0;
            for (size_t f = 0; f < primitive.polygon_sizes.size(); ++f)
            {
                layout.first.push_back(element);
                const uint32_t triangles = primitive.polygon_sizes[f] - 2;
                std::fill_n(
                    layout.element_face.begin() + static_cast<ptrdiff_t>(element), triangles, static_cast<uint32_t>(f)
                );
                element += triangles;
            }
            layout.first.push_back(element);
            return layout;
        }

        // Bit i of a triangle's mask is set when its edge from corner i to corner (i + 1) % 3 lies
        // on its polygon's outline. The triangulators (src/import/triangulate.cpp, ufbx for FBX
        // quads) clip ears in no fixed order and the corner numbers are gone by now, but their
        // triangles cover the polygon exactly: each diagonal is shared by two of the polygon's
        // triangles and each outline edge belongs to one. A bridge into a hole is shared too, so it
        // counts as a diagonal.
        std::vector<uint8_t>
        edge_masks(std::span<const uint32_t> corners, const FaceLayout &faces, platform::ThreadPool *pool)
        {
            std::vector<uint8_t> masks(corners.size() / 3, 7);
            struct Edge
            {
                uint32_t lo;
                uint32_t hi;
                uint32_t corner; // the edge's first corner
            };
            std::vector<std::vector<Edge>> scratch(slot_count(pool));
            for_ranges(
                pool, faces.count(),
                [&](size_t begin, size_t end, size_t slot)
                {
                    std::vector<Edge> &edges = scratch[slot];
                    for (size_t f = begin; f < end; ++f)
                    {
                        const uint32_t first = faces.first[f];
                        const uint32_t last = faces.first[f + 1];
                        if (last - first < 2)
                        {
                            continue;
                        }
                        edges.clear();
                        for (size_t c = size_t{ first } * 3; c < size_t{ last } * 3; ++c)
                        {
                            const size_t next = c % 3 == 2 ? c - 2 : c + 1;
                            const uint32_t a = corners[c];
                            const uint32_t b = corners[next];
                            edges.push_back({ std::min(a, b), std::max(a, b), static_cast<uint32_t>(c) });
                        }
                        std::ranges::sort(
                            edges, [](const Edge &x, const Edge &y)
                            { return x.lo != y.lo ? x.lo < y.lo : (x.hi != y.hi ? x.hi < y.hi : x.corner < y.corner); }
                        );
                        for (size_t e = first; e < last; ++e)
                        {
                            masks[e] = 0;
                        }
                        for (size_t i = 0; i < edges.size();)
                        {
                            size_t j = i + 1;
                            while (j < edges.size() && edges[j].lo == edges[i].lo && edges[j].hi == edges[i].hi)
                            {
                                ++j;
                            }
                            if (j - i == 1)
                            {
                                const uint32_t c = edges[i].corner;
                                masks[c / 3] = static_cast<uint8_t>(masks[c / 3] | (1u << (c % 3)));
                            }
                            i = j;
                        }
                    }
                }
            );
            return masks;
        }

        std::array<uint32_t, 3> position_bits(const vec3 &p)
        {
            // +0 and -0 are one point.
            const auto bits = [](float v) { return std::bit_cast<uint32_t>(v == 0.0f ? 0.0f : v); };
            return { bits(p.x), bits(p.y), bits(p.z) };
        }

        // Per vertex, the first vertex at the same point: the same source_position when the
        // primitive has it, else the same position bits. Smoothing and the edge list both use it.
        std::vector<uint32_t> weld(const scene::VertexData &vertices)
        {
            const size_t n = vertices.count();
            std::vector<uint32_t> out(n);
            const bool by_source = !vertices.source_position.empty();
            const auto key = [&](size_t v) -> std::array<uint32_t, 3>
            {
                if (by_source)
                {
                    return { vertices.source_position[v], 0, 0 };
                }
                return position_bits(vertices.positions[v]);
            };
            const size_t capacity = std::bit_ceil(std::max<size_t>(16, n * 2));
            std::vector<uint32_t> table(capacity, NONE);
            for (size_t v = 0; v < n; ++v)
            {
                const std::array<uint32_t, 3> k = key(v);
                uint64_t hash = (uint64_t{ k[0] } * 0x9E3779B97F4A7C15ull) ^
                                (uint64_t{ k[1] } * 0xC2B2AE3D27D4EB4Full) ^ (uint64_t{ k[2] } * 0x165667B19E3779F9ull);
                hash ^= hash >> 29u;
                size_t at = static_cast<size_t>(hash) & (capacity - 1);
                while (true)
                {
                    const uint32_t held = table[at];
                    if (held == NONE)
                    {
                        table[at] = static_cast<uint32_t>(v);
                        out[v] = static_cast<uint32_t>(v);
                        break;
                    }
                    if (key(held) == k)
                    {
                        out[v] = held;
                        break;
                    }
                    at = (at + 1) & (capacity - 1);
                }
            }
            return out;
        }

        // Buckets of corners by a key below key_count, each in increasing corner order. A key of
        // NONE leaves the corner out.
        struct Buckets
        {
            std::vector<uint32_t> offsets; // key_count + 1
            std::vector<uint32_t> corners;
        };

        template <class Key> Buckets bucket(size_t corner_count, size_t key_count, const Key &key)
        {
            Buckets b;
            b.offsets.assign(key_count + 1, 0);
            for (size_t c = 0; c < corner_count; ++c)
            {
                const uint32_t k = key(c);
                if (k != NONE)
                {
                    ++b.offsets[k + 1];
                }
            }
            for (size_t k = 0; k < key_count; ++k)
            {
                b.offsets[k + 1] += b.offsets[k];
            }
            b.corners.resize(b.offsets[key_count]);
            // Each offset serves as its bucket's cursor, which leaves it at the next bucket's
            // start; shifting them back restores the starts.
            for (size_t c = 0; c < corner_count; ++c)
            {
                const uint32_t k = key(c);
                if (k != NONE)
                {
                    b.corners[b.offsets[k]++] = static_cast<uint32_t>(c);
                }
            }
            for (size_t k = key_count; k > 0; --k)
            {
                b.offsets[k] = b.offsets[k - 1];
            }
            b.offsets[0] = 0;
            return b;
        }

        struct NormalInput
        {
            std::span<const uint32_t> corners; // source vertex per corner
            std::span<const uint32_t> welded;  // per source vertex
            const FaceLayout *faces = nullptr;
            const scene::FaceData *face_data = nullptr;
            std::span<const vec3> positions;
            float smooth_angle_degrees = 60.0f;
        };

        struct CornerNormals
        {
            std::vector<vec3> normals;   // per corner
            std::vector<uint8_t> joined; // per corner: its face smooths with another face of nonzero area there
        };

        // Groups of one face, or of faces that smooth together whatever else is around: the same
        // nonzero group (or no groups) and the same unit normal.
        struct FaceClass
        {
            uint64_t group = 0; // 0 without groups; a group-0 face gets bit 32 and its own index
            vec3 unit_normal;
            vec3 area_sum;
            uint32_t nonzero = 0; // members with nonzero area
        };

        bool groups_join(uint64_t a, uint64_t b, scene::SmoothingKind kind)
        {
            if (((a | b) >> 32u) != 0)
            {
                return false;
            }
            return kind == scene::SmoothingKind::Ids ? a == b : (a & b) != 0;
        }

        // Area-weighted normals per corner. A face's normal at a point is the sum of the area
        // normals of the faces around that point it is not separated from, so faces that see the
        // same neighbours get bit-identical sums.
        CornerNormals smooth_normals(
            const NormalInput &in, std::span<const vec3> area, std::span<const vec3> units, platform::ThreadPool *pool
        )
        {
            const size_t corner_count = in.corners.size();
            const size_t vertex_count = in.welded.size();
            const Buckets around =
                bucket(corner_count, vertex_count, [&](size_t c) { return in.welded[in.corners[c]]; });

            const std::vector<uint32_t> &groups = in.face_data->smoothing_groups;
            const bool has_groups = !groups.empty();
            const scene::SmoothingKind kind = in.face_data->smoothing_kind;
            const bool angle_joins_all = in.smooth_angle_degrees >= 180.0f;
            // cos is -1 at 180 degrees, where rounding could still fail a pair; that case never
            // reaches the comparison.
            const float cos_limit = std::cos(in.smooth_angle_degrees * (std::numbers::pi_v<float> / 180.0f));

            CornerNormals out;
            out.normals.resize(corner_count);
            out.joined.assign(corner_count, 0);

            struct Scratch
            {
                std::vector<uint32_t> faces;
                std::vector<uint32_t> order;
                std::vector<uint32_t> face_class;
                std::vector<FaceClass> classes;
                std::vector<vec3> sums;
                std::vector<uint32_t> partners;
            };
            std::vector<Scratch> scratch(slot_count(pool));

            for_ranges(
                pool, vertex_count,
                [&](size_t begin, size_t end, size_t slot)
                {
                    Scratch &s = scratch[slot];
                    for (size_t key = begin; key < end; ++key)
                    {
                        const uint32_t first = around.offsets[key];
                        const uint32_t last = around.offsets[key + 1];
                        if (first == last)
                        {
                            continue;
                        }
                        // Corners ascend, so their faces do too.
                        s.faces.clear();
                        for (uint32_t i = first; i < last; ++i)
                        {
                            const uint32_t face = in.faces->element_face[around.corners[i] / 3];
                            if (s.faces.empty() || s.faces.back() != face)
                            {
                                s.faces.push_back(face);
                            }
                        }
                        const size_t count = s.faces.size();

                        s.order.resize(count);
                        std::iota(s.order.begin(), s.order.end(), uint32_t{ 0 });
                        const auto class_key = [&](uint32_t i)
                        {
                            const uint32_t face = s.faces[i];
                            uint64_t group = 0;
                            if (has_groups)
                            {
                                group = groups[face] != 0 ? groups[face] : ((uint64_t{ 1 } << 32u) | face);
                            }
                            const vec3 &u = units[face];
                            return std::array<uint64_t, 4>{ group, std::bit_cast<uint32_t>(u.x),
                                                            std::bit_cast<uint32_t>(u.y),
                                                            std::bit_cast<uint32_t>(u.z) };
                        };
                        std::ranges::sort(
                            s.order,
                            [&](uint32_t a, uint32_t b)
                            {
                                const auto ka = class_key(a);
                                const auto kb = class_key(b);
                                return ka != kb ? ka < kb : a < b;
                            }
                        );
                        s.classes.clear();
                        s.face_class.resize(count);
                        for (size_t k = 0; k < count; ++k)
                        {
                            const uint32_t i = s.order[k];
                            const auto ck = class_key(i);
                            if (k == 0 || ck != class_key(s.order[k - 1]))
                            {
                                FaceClass c;
                                c.group = ck[0];
                                c.unit_normal = units[s.faces[i]];
                                s.classes.push_back(c);
                            }
                            FaceClass &c = s.classes.back();
                            c.area_sum += area[s.faces[i]];
                            c.nonzero += is_zero(units[s.faces[i]]) ? 0u : 1u;
                            s.face_class[i] = static_cast<uint32_t>(s.classes.size() - 1);
                        }

                        const size_t class_count = s.classes.size();
                        s.sums.assign(class_count, vec3{});
                        s.partners.assign(class_count, 0);
                        if (angle_joins_all && !has_groups)
                        {
                            vec3 total;
                            uint32_t nonzero = 0;
                            for (const FaceClass &c : s.classes)
                            {
                                total += c.area_sum;
                                nonzero += c.nonzero;
                            }
                            std::ranges::fill(s.sums, total);
                            std::ranges::fill(s.partners, nonzero);
                        }
                        else
                        {
                            // Quadratic in the directions of the faces at one point: a cone of 40000
                            // sides takes seconds at its tip, and ordinary meshes have a few.
                            for (size_t a = 0; a < class_count; ++a)
                            {
                                const FaceClass &ca = s.classes[a];
                                for (size_t b = 0; b < class_count; ++b)
                                {
                                    const FaceClass &cb = s.classes[b];
                                    bool joins = a == b;
                                    if (!joins)
                                    {
                                        // A face without area has no direction; only groups
                                        // separate it.
                                        const bool angle_ok = angle_joins_all || is_zero(ca.unit_normal) ||
                                                              is_zero(cb.unit_normal) ||
                                                              dot(ca.unit_normal, cb.unit_normal) >= cos_limit;
                                        joins = angle_ok && (!has_groups || groups_join(ca.group, cb.group, kind));
                                    }
                                    if (joins)
                                    {
                                        s.sums[a] += cb.area_sum;
                                        s.partners[a] += cb.nonzero;
                                    }
                                }
                            }
                        }

                        size_t i = 0;
                        for (uint32_t k = first; k < last; ++k)
                        {
                            const uint32_t corner = around.corners[k];
                            const uint32_t face = in.faces->element_face[corner / 3];
                            while (s.faces[i] != face)
                            {
                                ++i;
                            }
                            const uint32_t c = s.face_class[i];
                            const bool own_nonzero = !is_zero(units[face]);
                            vec3 normal = unit(s.sums[c]);
                            if (is_zero(normal))
                            {
                                normal = own_nonzero ? units[face] : vec3(0.0f, 1.0f, 0.0f);
                            }
                            out.normals[corner] = normal;
                            out.joined[corner] = s.partners[c] > (own_nonzero ? 1u : 0u) ? 1 : 0;
                        }
                    }
                }
            );
            return out;
        }

        // Generated normals per corner: area-weighted smoothing, then STL and PLY face normals on
        // faces that smooth with nothing.
        std::vector<vec3> generate_normals(const NormalInput &in, platform::ThreadPool *pool)
        {
            const FaceLayout &faces = *in.faces;
            std::vector<vec3> area(faces.count());
            std::vector<vec3> units(faces.count());
            for_ranges(
                pool, faces.count(),
                [&](size_t begin, size_t end, size_t)
                {
                    for (size_t f = begin; f < end; ++f)
                    {
                        vec3 sum;
                        for (size_t e = faces.first[f]; e < faces.first[f + 1]; ++e)
                        {
                            const vec3 &p0 = in.positions[in.corners[e * 3]];
                            const vec3 &p1 = in.positions[in.corners[(e * 3) + 1]];
                            const vec3 &p2 = in.positions[in.corners[(e * 3) + 2]];
                            sum += cross(p1 - p0, p2 - p0);
                        }
                        area[f] = sum;
                        units[f] = unit(sum);
                    }
                }
            );

            CornerNormals smoothed = smooth_normals(in, area, units, pool);

            const std::vector<vec3> &file = in.face_data->normals;
            if (!file.empty())
            {
                for_ranges(
                    pool, faces.count(),
                    [&](size_t begin, size_t end, size_t)
                    {
                        for (size_t f = begin; f < end; ++f)
                        {
                            const vec3 normal = unit(file[f]);
                            const size_t first = size_t{ faces.first[f] } * 3;
                            const size_t last = size_t{ faces.first[f + 1] } * 3;
                            if (is_zero(normal) || std::any_of(
                                                       smoothed.joined.begin() + static_cast<ptrdiff_t>(first),
                                                       smoothed.joined.begin() + static_cast<ptrdiff_t>(last),
                                                       [](uint8_t j) { return j != 0; }
                                                   ))
                            {
                                continue;
                            }
                            std::fill(
                                smoothed.normals.begin() + static_cast<ptrdiff_t>(first),
                                smoothed.normals.begin() + static_cast<ptrdiff_t>(last), normal
                            );
                        }
                    }
                );
            }
            return std::move(smoothed.normals);
        }

        // Gives each distinct (vertex, key) pair among the corners its own output vertex, numbered
        // by vertex and then by first corner, so the source order survives where nothing splits.
        // Rewrites `corners` from input to output vertices and returns the first corner of each
        // output vertex; vertices no corner uses are dropped. Without `keyed` every used vertex
        // stays one.
        template <class KeyOf>
        std::vector<uint32_t> split_corners(
            std::vector<uint32_t> &corners,
            size_t vertex_count,
            bool keyed,
            const KeyOf &key_of,
            platform::ThreadPool *pool
        )
        {
            using Key = decltype(key_of(size_t{ 0 }));
            const Buckets at = bucket(corners.size(), vertex_count, [&](size_t c) { return corners[c]; });
            std::vector<uint32_t> outputs(vertex_count + 1, 0);
            std::vector<std::vector<std::pair<Key, uint32_t>>> scratch(slot_count(pool));
            std::vector<std::vector<uint32_t>> run_scratch(slot_count(pool));

            // Each corner's local output number replaces its vertex for now; the bucket still knows
            // the vertex.
            for_ranges(
                pool, vertex_count,
                [&](size_t begin, size_t end, size_t slot)
                {
                    std::vector<std::pair<Key, uint32_t>> &sorted = scratch[slot];
                    std::vector<uint32_t> &runs = run_scratch[slot];
                    for (size_t v = begin; v < end; ++v)
                    {
                        const uint32_t first = at.offsets[v];
                        const uint32_t last = at.offsets[v + 1];
                        if (first == last)
                        {
                            continue;
                        }
                        if (!keyed || last - first == 1)
                        {
                            for (uint32_t i = first; i < last; ++i)
                            {
                                corners[at.corners[i]] = 0;
                            }
                            outputs[v + 1] = 1;
                            continue;
                        }
                        sorted.clear();
                        for (uint32_t i = first; i < last; ++i)
                        {
                            sorted.emplace_back(key_of(at.corners[i]), at.corners[i]);
                        }
                        std::ranges::sort(sorted);
                        // Runs of equal keys, by their first corner.
                        runs.clear();
                        for (size_t k = 0; k < sorted.size(); ++k)
                        {
                            if (k == 0 || sorted[k].first != sorted[k - 1].first)
                            {
                                runs.push_back(sorted[k].second);
                            }
                        }
                        std::ranges::sort(runs);
                        size_t run = 0;
                        for (size_t k = 0; k < sorted.size(); ++k)
                        {
                            if (k == 0 || sorted[k].first != sorted[k - 1].first)
                            {
                                run = static_cast<size_t>(
                                    std::ranges::lower_bound(runs, sorted[k].second) - runs.begin()
                                );
                            }
                            corners[sorted[k].second] = static_cast<uint32_t>(run);
                        }
                        outputs[v + 1] = static_cast<uint32_t>(runs.size());
                    }
                }
            );
            for (size_t v = 0; v < vertex_count; ++v)
            {
                outputs[v + 1] += outputs[v];
            }
            std::vector<uint32_t> first_corner(outputs[vertex_count], NONE);
            for_ranges(
                pool, vertex_count,
                [&](size_t begin, size_t end, size_t)
                {
                    for (size_t v = begin; v < end; ++v)
                    {
                        for (uint32_t i = at.offsets[v]; i < at.offsets[v + 1]; ++i)
                        {
                            const uint32_t c = at.corners[i];
                            corners[c] += outputs[v];
                            if (first_corner[corners[c]] == NONE)
                            {
                                first_corner[corners[c]] = c;
                            }
                        }
                    }
                }
            );
            return first_corner;
        }

        // Reorders triangles for the vertex cache and returns, per output triangle, the input
        // triangle it was. meshoptimizer keeps each triangle's corner order and reports no
        // permutation, so triangles are matched back by their corners; equal triangles match in
        // input order.
        std::vector<uint32_t> cache_order(std::vector<uint32_t> &indices, size_t vertex_count)
        {
            const size_t triangles = indices.size() / 3;
            std::vector<uint32_t> optimized(indices.size());
            // The better order costs up to the square of a vertex's triangle count, which takes
            // seconds where a cap's center has hundreds of thousands; the other one is linear.
            constexpr uint64_t VISITS_PER_TRIANGLE = 1000;
            constexpr unsigned int FIFO_SIZE = 16;
            std::vector<uint32_t> uses(vertex_count, 0);
            for (const uint32_t v : indices)
            {
                ++uses[v];
            }
            const uint64_t visits = std::accumulate(
                uses.begin(), uses.end(), uint64_t{ 0 },
                [](uint64_t sum, uint32_t count) { return sum + (uint64_t{ count } * count); }
            );
            if (visits / triangles > VISITS_PER_TRIANGLE)
            {
                meshopt_optimizeVertexCacheFifo(
                    optimized.data(), indices.data(), indices.size(), vertex_count, FIFO_SIZE
                );
            }
            else
            {
                meshopt_optimizeVertexCache(optimized.data(), indices.data(), indices.size(), vertex_count);
            }

            std::vector<uint32_t> start(vertex_count + 1, 0);
            for (size_t t = 0; t < triangles; ++t)
            {
                ++start[indices[t * 3] + 1];
            }
            for (size_t v = 0; v < vertex_count; ++v)
            {
                start[v + 1] += start[v];
            }
            std::vector<uint32_t> by_first(triangles);
            {
                std::vector<uint32_t> cursor(start.begin(), start.end() - 1);
                for (size_t t = 0; t < triangles; ++t)
                {
                    by_first[cursor[indices[t * 3]]++] = static_cast<uint32_t>(t);
                }
            }
            const auto rest = [&](uint32_t t)
            { return std::pair{ indices[(size_t{ t } * 3) + 1], indices[(size_t{ t } * 3) + 2] }; };
            for (size_t v = 0; v < vertex_count; ++v)
            {
                const auto from = by_first.begin() + static_cast<ptrdiff_t>(start[v]);
                const auto to = by_first.begin() + static_cast<ptrdiff_t>(start[v + 1]);
                if (to - from > 1)
                {
                    std::stable_sort(from, to, [&](uint32_t a, uint32_t b) { return rest(a) < rest(b); });
                }
            }

            std::vector<uint32_t> source(triangles);
            std::vector<uint32_t> taken(triangles, 0); // by the first of equal triangles, how many are matched
            for (size_t t = 0; t < triangles; ++t)
            {
                const uint32_t a = optimized[t * 3];
                const std::pair want{ optimized[(t * 3) + 1], optimized[(t * 3) + 2] };
                const auto it = std::lower_bound(
                    by_first.begin() + static_cast<ptrdiff_t>(start[a]),
                    by_first.begin() + static_cast<ptrdiff_t>(start[a + 1]), want,
                    [&](uint32_t candidate, const std::pair<uint32_t, uint32_t> &w) { return rest(candidate) < w; }
                );
                source[t] = it[static_cast<ptrdiff_t>(taken[*it]++)];
            }
            indices = std::move(optimized);
            return source;
        }

        // Renumbers the vertices in the order the corners first use them, so that triangles near
        // each other in the cache order read vertices near each other in memory. Every vertex has
        // a corner (split_corners drops the others), so the renumbering is a permutation.
        void fetch_order(std::vector<uint32_t> &indices, std::vector<uint32_t> &first_corner)
        {
            std::vector<uint32_t> remap(first_corner.size());
            meshopt_optimizeVertexFetchRemap(remap.data(), indices.data(), indices.size(), first_corner.size());
            std::vector<uint32_t> moved(first_corner.size());
            for (size_t v = 0; v < remap.size(); ++v)
            {
                moved[remap[v]] = first_corner[v];
            }
            first_corner = std::move(moved);
            meshopt_remapIndexBuffer(indices.data(), indices.data(), indices.size(), remap.data());
        }

        // Marks the corner that draws each outline edge in the wireframe style: bit i + 3 of a
        // triangle's mask for the edge from corner i. Two edges are the same when their ends weld
        // to the same points in either order, so a UV seam draws once, and the first corner of each
        // such edge owns it; an edge whose ends weld to one point has no length and is left out.
        void mark_wire_edges(
            std::span<const uint32_t> indices,
            std::span<uint8_t> masks,
            std::span<const uint32_t> point, // per vertex, below point_count
            size_t point_count,
            platform::ThreadPool *pool
        )
        {
            const auto ends = [&](size_t c)
            {
                const size_t next = c % 3 == 2 ? c - 2 : c + 1;
                return std::pair{ point[indices[c]], point[indices[next]] };
            };
            const Buckets by_lo = bucket(
                indices.size(), point_count,
                [&](size_t c)
                {
                    const auto [a, b] = ends(c);
                    return (masks[c / 3] & (1u << (c % 3))) != 0 && a != b ? std::min(a, b) : NONE;
                }
            );
            // Owners go to a byte per corner first: buckets on different threads own corners of
            // one triangle.
            std::vector<uint8_t> owner(indices.size(), 0);
            std::vector<std::vector<std::pair<uint32_t, uint32_t>>> scratch(slot_count(pool));
            for_ranges(
                pool, point_count,
                [&](size_t begin, size_t end, size_t slot)
                {
                    std::vector<std::pair<uint32_t, uint32_t>> &list = scratch[slot];
                    for (size_t k = begin; k < end; ++k)
                    {
                        list.clear();
                        for (uint32_t i = by_lo.offsets[k]; i < by_lo.offsets[k + 1]; ++i)
                        {
                            const uint32_t c = by_lo.corners[i];
                            const auto [a, b] = ends(c);
                            list.emplace_back(std::max(a, b), c);
                        }
                        std::ranges::sort(list);
                        for (size_t i = 0; i < list.size(); ++i)
                        {
                            if (i == 0 || list[i].first != list[i - 1].first)
                            {
                                owner[list[i].second] = 1;
                            }
                        }
                    }
                }
            );
            for (size_t c = 0; c < indices.size(); ++c)
            {
                masks[c / 3] = static_cast<uint8_t>(masks[c / 3] | (static_cast<unsigned>(owner[c]) << ((c % 3) + 3)));
            }
        }

        // A triangle or line with all corners in one point draws nothing in any style, so its
        // vertices do not count: some exporters leave such triangles far from the model, where the
        // camera would frame them instead. A deformed one can open, so there every vertex counts.
        dbox bounds_of(const PreparedPrimitive &p, bool deforms, platform::ThreadPool *pool)
        {
            const size_t corners = deforms || p.topology == scene::Topology::Points ? 1
                                   : p.topology == scene::Topology::Lines           ? 2
                                                                                    : 3;
            std::vector<dbox> boxes(slot_count(pool));
            for_ranges(
                pool, corners == 1 ? p.positions.size() : p.indices.size() / corners,
                [&](size_t begin, size_t end, size_t slot)
                {
                    dbox box;
                    for (size_t i = begin; i < end; ++i)
                    {
                        if (corners == 1)
                        {
                            box.extend(to_dvec3(p.positions[i]));
                            continue;
                        }
                        const vec3 &a = p.positions[p.indices[i * corners]];
                        const vec3 &b = p.positions[p.indices[(i * corners) + 1]];
                        const vec3 &c = p.positions[p.indices[(i * corners) + corners - 1]];
                        if (a == b && b == c)
                        {
                            continue;
                        }
                        box.extend(to_dvec3(a));
                        box.extend(to_dvec3(b));
                        box.extend(to_dvec3(c));
                    }
                    boxes[slot].merge(box);
                }
            );
            dbox out;
            for (const dbox &box : boxes)
            {
                out.merge(box);
            }
            return out;
        }

        // Morph shapes follow the output vertices, without the UV and color deltas the frame
        // does not apply.
        std::vector<scene::MorphTarget> remap_targets(
            const std::vector<scene::MorphTarget> &targets,
            std::span<const uint32_t> source, // per output vertex
            size_t source_count
        )
        {
            std::vector<scene::MorphTarget> out;
            out.reserve(targets.size());
            std::vector<uint32_t> slot;
            for (const scene::MorphTarget &target : targets)
            {
                scene::MorphTarget t;
                t.name = target.name;
                for (const scene::MorphShape &shape : target.shapes)
                {
                    scene::MorphShape s;
                    s.weight = shape.weight;
                    std::vector<uint32_t> from;
                    if (shape.vertices.empty())
                    {
                        from.assign(source.begin(), source.end());
                    }
                    else
                    {
                        slot.assign(source_count, NONE);
                        for (size_t i = 0; i < shape.vertices.size(); ++i)
                        {
                            slot[shape.vertices[i]] = static_cast<uint32_t>(i);
                        }
                        for (size_t o = 0; o < source.size(); ++o)
                        {
                            if (slot[source[o]] != NONE)
                            {
                                s.vertices.push_back(static_cast<uint32_t>(o));
                                from.push_back(slot[source[o]]);
                            }
                        }
                    }
                    s.positions = gather(shape.positions, from);
                    s.normals = gather(shape.normals, from);
                    s.tangents = gather(shape.tangents, from);
                    t.shapes.push_back(std::move(s));
                }
                out.push_back(std::move(t));
            }
            return out;
        }

        struct PrimitiveOut
        {
            std::vector<PreparedPrimitive> parts;
            uint8_t notes = 0;
            GeometryTimes times;
        };

        // What a part's streams are built from. Output vertex o reads source vertex source[o]
        // and, for per-corner data, corner first_corner[o].
        struct Streams
        {
            const scene::Primitive *primitive = nullptr;
            const UvPlan *plan = nullptr;
            const FaceLayout *faces = nullptr;
            size_t corners_per_element = 3;
            std::span<const vec3> corner_normals;  // empty: the file's normals, if any
            std::span<const vec4> corner_tangents; // empty: the file's tangents, where shading needs them
            std::span<const Color16> face_colors;  // empty: vertex colors, if any
        };

        // A normal map tilts by the lengths of the normal and the tangent, and files can store them at
        // any. Zero vectors stay zero. `scales`, where given, gets what each vector was multiplied by.
        template <class V>
        void make_unit(std::vector<V> &directions, platform::ThreadPool *pool, std::vector<float> *scales = nullptr)
        {
            if (scales != nullptr)
            {
                scales->assign(directions.size(), 1.0f);
            }
            for_ranges(
                pool, directions.size(),
                [&](size_t begin, size_t end, size_t)
                {
                    for (size_t i = begin; i < end; ++i)
                    {
                        V &d = directions[i];
                        const vec3 v{ d.x, d.y, d.z };
                        const vec3 u = unit(v);
                        if (scales != nullptr && !is_zero(u))
                        {
                            // The bound keeps the factor and what it multiplies finite.
                            (*scales)[i] = 1.0f / std::max(dot(u, v), 1e-12f);
                        }
                        d.x = u.x;
                        d.y = u.y;
                        d.z = u.z;
                    }
                }
            );
        }

        // Morph targets add to the base vector, so their offsets take its scale. No scales, no change.
        void scale_offsets(
            std::vector<scene::MorphTarget> &targets,
            std::vector<vec3> scene::MorphShape::*offsets,
            std::span<const float> scales
        )
        {
            if (scales.empty())
            {
                return;
            }
            for (scene::MorphTarget &target : targets)
            {
                for (scene::MorphShape &shape : target.shapes)
                {
                    std::vector<vec3> &moved = shape.*offsets;
                    for (size_t i = 0; i < moved.size(); ++i)
                    {
                        moved[i] = moved[i] * scales[shape.vertices.empty() ? i : shape.vertices[i]];
                    }
                }
            }
        }

        void fill_streams(
            PreparedPrimitive &out,
            const Streams &in,
            std::span<const uint32_t> source,
            std::span<const uint32_t> first_corner,
            platform::ThreadPool *pool
        )
        {
            const scene::VertexData &v = in.primitive->vertices;
            const size_t n = source.size();
            const bool mapped = in.plan->needs_tangents && in.primitive->topology == scene::Topology::Triangles;
            const bool morphs = !in.primitive->targets.empty();
            std::vector<float> normal_scales;
            std::vector<float> tangent_scales;
            out.positions = gather(v.positions, source);
            out.vertex_count = n;
            if (!in.corner_normals.empty())
            {
                out.normals.resize(n);
                for_ranges(
                    pool, n,
                    [&](size_t begin, size_t end, size_t)
                    {
                        for (size_t o = begin; o < end; ++o)
                        {
                            out.normals[o] = in.corner_normals[first_corner[o]];
                        }
                    }
                );
            }
            else
            {
                out.normals = gather(v.normals, source);
                if (mapped)
                {
                    make_unit(out.normals, pool, morphs ? &normal_scales : nullptr);
                }
            }
            if (!in.corner_tangents.empty())
            {
                out.tangents.resize(n);
                for (size_t o = 0; o < n; ++o)
                {
                    out.tangents[o] = in.corner_tangents[first_corner[o]];
                }
            }
            else if (mapped)
            {
                out.tangents = gather(v.tangents, source);
                make_unit(out.tangents, pool, morphs ? &tangent_scales : nullptr);
            }
            out.uvs.resize(in.plan->sources.size());
            for (size_t i = 0; i < in.plan->sources.size(); ++i)
            {
                if (in.plan->sources[i] != NONE)
                {
                    out.uvs[i] = gather(v.uvs[in.plan->sources[i]].values, source);
                }
            }
            if (!in.face_colors.empty())
            {
                out.colors.resize(n);
                for (size_t o = 0; o < n; ++o)
                {
                    out.colors[o] = in.face_colors[in.faces->element_face[first_corner[o] / in.corners_per_element]];
                }
            }
            else if (!v.colors.empty())
            {
                const scene::ColorSet &set = v.colors.front();
                out.colors.resize(n);
                for_ranges(
                    pool, n,
                    [&](size_t begin, size_t end, size_t)
                    {
                        for (size_t o = begin; o < end; ++o)
                        {
                            out.colors[o] = color16(set.values[source[o]], set.space);
                        }
                    }
                );
            }
            out.bounds = bounds_of(out, morphs || !v.joints.empty(), pool);
            out.targets = remap_targets(in.primitive->targets, source, v.count());
            scale_offsets(out.targets, &scene::MorphShape::normals, normal_scales);
            scale_offsets(out.targets, &scene::MorphShape::tangents, tangent_scales);
            out.joints.reserve(v.joints.size());
            for (const scene::JointSet &set : v.joints)
            {
                out.joints.push_back({ gather(set.joints, source), gather(set.weights, source) });
            }
        }

        PrimitiveOut prepare_primitive(
            const scene::Scene &scene,
            const scene::Primitive &primitive,
            uint32_t source_index,
            const MaterialResult &materials,
            const GeometryOptions &options,
            platform::ThreadPool *pool,
            uint32_t max_elements
        )
        {
            const Clock::time_point start = Clock::now();
            PrimitiveOut result;
            const scene::VertexData &vertices = primitive.vertices;

            PreparedPrimitive common;
            common.topology = primitive.topology;
            common.source_primitive = source_index;
            common.material = prepared_material(primitive.material);
            common.variant_materials.assign(scene.variants.size(), NONE);
            for (const scene::VariantMapping &mapping : primitive.variants)
            {
                const uint32_t material = prepared_material(mapping.material);
                for (const uint32_t variant : mapping.variants)
                {
                    if (common.variant_materials[variant] == NONE)
                    {
                        common.variant_materials[variant] = material;
                    }
                }
            }
            const std::vector<uint32_t> reachable = reachable_materials(primitive);
            const UvPlan plan = plan_uvs(primitive, reachable, materials);
            common.checker_uv = plan.checker_uv;
            result.notes = plan.notes;
            const auto moves_uvs_or_colors = [](const scene::MorphShape &shape)
            {
                return !shape.colors.empty() ||
                       std::ranges::any_of(shape.uvs, [](const std::vector<vec2> &set) { return !set.empty(); });
            };
            for (const scene::MorphTarget &target : primitive.targets)
            {
                if (std::ranges::any_of(target.shapes, moves_uvs_or_colors))
                {
                    result.notes |= NOTE_MORPH_UV_COLOR;
                }
            }

            const size_t per_element = primitive.topology == scene::Topology::Points  ? 1
                                       : primitive.topology == scene::Topology::Lines ? 2
                                                                                      : 3;
            const size_t corner_count = primitive.indices.empty() ? vertices.count() : primitive.indices.size();
            if (corner_count >= NONE)
            {
                throw std::length_error("a primitive has too many corners for 32-bit indices");
            }
            std::vector<uint32_t> source_corners = primitive.indices;
            if (source_corners.empty())
            {
                source_corners.resize(corner_count);
                std::iota(source_corners.begin(), source_corners.end(), uint32_t{ 0 });
            }
            const size_t elements = corner_count / per_element;
            const bool triangles = primitive.topology == scene::Topology::Triangles;
            const bool use_face_colors = vertices.colors.empty() && !primitive.faces.colors.empty();
            const bool generate = triangles && vertices.normals.empty();

            FaceLayout faces;
            if (use_face_colors || triangles)
            {
                faces = face_layout(primitive, elements);
            }
            std::vector<Color16> face_colors;
            if (use_face_colors)
            {
                const scene::ColorSpace space = primitive.faces.color_space;
                face_colors.resize(primitive.faces.colors.size());
                std::ranges::transform(
                    primitive.faces.colors, face_colors.begin(), [space](const vec4 &c) { return color16(c, space); }
                );
            }

            Streams streams;
            streams.primitive = &primitive;
            streams.plan = &plan;
            streams.faces = &faces;
            streams.corners_per_element = per_element;
            streams.face_colors = face_colors;

            if (primitive.topology == scene::Topology::Points)
            {
                // Every point is drawn, in order, without indices.
                const size_t part_count = std::max<size_t>(1, (elements + max_elements - 1) / max_elements);
                for (size_t part = 0; part < part_count; ++part)
                {
                    const size_t first = part * max_elements;
                    const size_t last = std::min(elements, first + max_elements);
                    PreparedPrimitive out = common;
                    std::vector<uint32_t> local(last - first);
                    std::iota(local.begin(), local.end(), static_cast<uint32_t>(first));
                    fill_streams(out, streams, std::span(source_corners).subspan(first, last - first), local, pool);
                    result.parts.push_back(std::move(out));
                }
                result.times.total = seconds_since(start);
                return result;
            }

            std::vector<uint8_t> masks;
            std::vector<uint32_t> welded;
            std::vector<vec3> corner_normals;
            if (triangles)
            {
                masks = edge_masks(source_corners, faces, pool);
                const Clock::time_point normals_start = Clock::now();
                welded = weld(vertices);
                if (std::ranges::any_of(
                        reachable,
                        [&](uint32_t m) { return has_layer(materials.materials[m], Layer::DiffuseTransmission); }
                    ))
                {
                    common.closure = closure_of(vertices.positions, welded, source_corners);
                }
                if (generate)
                {
                    NormalInput in;
                    in.corners = source_corners;
                    in.welded = welded;
                    in.faces = &faces;
                    in.face_data = &primitive.faces;
                    in.positions = vertices.positions;
                    in.smooth_angle_degrees = options.smooth_angle_degrees;
                    corner_normals = generate_normals(in, pool);
                }
                result.times.normals = seconds_since(normals_start);
            }
            streams.corner_normals = corner_normals;

            std::vector<uint32_t> indices = source_corners;
            std::vector<uint32_t> first_corner = split_corners(
                indices, vertices.count(), generate || use_face_colors,
                [&](size_t c)
                {
                    std::array<uint32_t, 5> key{};
                    if (generate)
                    {
                        const vec3 &n = corner_normals[c];
                        key[0] = std::bit_cast<uint32_t>(n.x);
                        key[1] = std::bit_cast<uint32_t>(n.y);
                        key[2] = std::bit_cast<uint32_t>(n.z);
                    }
                    if (use_face_colors)
                    {
                        const Color16 &color = face_colors[faces.element_face[c / per_element]];
                        key[3] = (uint32_t{ color.r } << 16u) | uint32_t{ color.g };
                        key[4] = (uint32_t{ color.b } << 16u) | uint32_t{ color.a };
                    }
                    return key;
                },
                pool
            );

            std::vector<vec4> corner_tangents;
            if (triangles && plan.needs_tangents && vertices.tangents.empty() && plan.tangent_set != NONE)
            {
                const Clock::time_point tangents_start = Clock::now();
                std::vector<uint32_t> source(first_corner.size());
                for (size_t o = 0; o < source.size(); ++o)
                {
                    source[o] = source_corners[first_corner[o]];
                }
                const std::vector<vec3> positions = gather(vertices.positions, source);
                std::vector<vec3> normals =
                    generate ? gather(corner_normals, first_corner) : gather(vertices.normals, source);
                if (!generate)
                {
                    make_unit(normals, pool);
                }
                const std::vector<vec2> uvs = gather(vertices.uvs[plan.tangent_set].values, source);
                corner_tangents.resize(indices.size());
                for (size_t first = 0; first < indices.size(); first += MIKK_MAX_TRIANGLES * 3)
                {
                    const size_t count = std::min(indices.size() - first, MIKK_MAX_TRIANGLES * 3);
                    detail::mikktspace_tangents(
                        std::span(indices).subspan(first, count), positions, normals, uvs,
                        std::span(corner_tangents).subspan(first, count)
                    );
                }
                const std::vector<uint32_t> second = split_corners(
                    indices, first_corner.size(), true,
                    [&](size_t c)
                    {
                        const vec4 &t = corner_tangents[c];
                        return std::array<uint32_t, 4>{ std::bit_cast<uint32_t>(t.x), std::bit_cast<uint32_t>(t.y),
                                                        std::bit_cast<uint32_t>(t.z), std::bit_cast<uint32_t>(t.w) };
                    },
                    pool
                );
                first_corner = second;
                result.times.tangents = seconds_since(tangents_start);
            }
            streams.corner_tangents = corner_tangents;

            const size_t vertex_count = first_corner.size();
            if (triangles && elements > 0)
            {
                const Clock::time_point cache_start = Clock::now();
                const std::vector<uint32_t> from = cache_order(indices, vertex_count);
                std::vector<uint8_t> reordered(masks.size());
                for (size_t t = 0; t < from.size(); ++t)
                {
                    reordered[t] = masks[from[t]];
                }
                masks = std::move(reordered);
                fetch_order(indices, first_corner);
                result.times.cache_order = seconds_since(cache_start);
            }

            std::vector<uint32_t> source(vertex_count);
            for (size_t o = 0; o < vertex_count; ++o)
            {
                source[o] = source_corners[first_corner[o]];
            }

            const auto finish = [&](PreparedPrimitive &out, size_t first, size_t last,
                                    std::span<const uint32_t> part_source, std::span<const uint32_t> part_first)
            {
                fill_streams(out, streams, part_source, part_first, pool);
                if (triangles)
                {
                    out.edge_masks.assign(
                        masks.begin() + static_cast<ptrdiff_t>(first), masks.begin() + static_cast<ptrdiff_t>(last)
                    );
                    std::vector<uint32_t> point(part_source.size());
                    for (size_t o = 0; o < point.size(); ++o)
                    {
                        point[o] = welded[part_source[o]];
                    }
                    mark_wire_edges(out.indices, out.edge_masks, point, vertices.count(), pool);
                }
                result.parts.push_back(std::move(out));
            };

            const size_t part_count = std::max<size_t>(1, (elements + max_elements - 1) / max_elements);
            if (part_count == 1)
            {
                PreparedPrimitive out = common;
                out.indices = std::move(indices);
                finish(out, 0, elements, source, first_corner);
                result.times.total = seconds_since(start);
                return result;
            }
            std::vector<uint32_t> local_of(vertex_count, NONE);
            for (size_t part = 0; part < part_count; ++part)
            {
                const size_t first = part * max_elements;
                const size_t last = std::min(elements, first + max_elements);
                const std::span<const uint32_t> part_indices =
                    std::span(indices).subspan(first * per_element, (last - first) * per_element);
                // The part numbers its vertices in first-use order, as fetch_order numbers a whole
                // primitive.
                std::vector<uint32_t> part_source;
                std::vector<uint32_t> part_first;
                std::vector<uint32_t> used;
                PreparedPrimitive out = common;
                out.indices.reserve(part_indices.size());
                for (const uint32_t i : part_indices)
                {
                    if (local_of[i] == NONE)
                    {
                        local_of[i] = static_cast<uint32_t>(used.size());
                        used.push_back(i);
                        part_source.push_back(source[i]);
                        part_first.push_back(first_corner[i]);
                    }
                    out.indices.push_back(local_of[i]);
                }
                for (const uint32_t i : used)
                {
                    local_of[i] = NONE;
                }
                finish(out, first, last, part_source, part_first);
            }
            result.times.total = seconds_since(start);
            return result;
        }

        std::string note_line(const scene::Scene &scene, const std::vector<uint32_t> &meshes, const char *text)
        {
            std::string line = meshes.size() == 1 ? "mesh " : "meshes ";
            for (size_t i = 0; i < meshes.size(); ++i)
            {
                if (i > 0)
                {
                    line += ", ";
                }
                const std::string &name = scene.meshes[meshes[i]].name;
                line += name.empty() ? "#" + std::to_string(meshes[i]) : "'" + name + "'";
            }
            return line + ": " + text;
        }
    } // namespace

    GeometryResult detail::prepare_geometry(
        const scene::Scene &scene,
        const MaterialResult &materials,
        const GeometryOptions &options,
        platform::ThreadPool *pool,
        platform::Progress *progress,
        uint32_t max_elements
    )
    {
        max_elements = std::max<uint32_t>(max_elements, 1);
        struct Item
        {
            uint32_t mesh;
            uint32_t primitive;
        };
        std::vector<Item> items;
        for (size_t m = 0; m < scene.meshes.size(); ++m)
        {
            for (size_t p = 0; p < scene.meshes[m].primitives.size(); ++p)
            {
                items.push_back({ static_cast<uint32_t>(m), static_cast<uint32_t>(p) });
            }
        }
        if (progress != nullptr)
        {
            progress->begin("geometry", items.size());
        }
        const auto cancelled = [progress] { return progress != nullptr && progress->cancelled(); };

        std::vector<PrimitiveOut> outs(items.size());
        const auto body = [&](size_t begin, size_t end, size_t)
        {
            for (size_t i = begin; i < end; ++i)
            {
                if (cancelled())
                {
                    return;
                }
                const Item item = items[i];
                outs[i] = prepare_primitive(
                    scene, scene.meshes[item.mesh].primitives[item.primitive], item.primitive, materials, options, pool,
                    max_elements
                );
                if (progress != nullptr)
                {
                    progress->advance();
                }
            }
        };
        if (pool == nullptr)
        {
            body(size_t{ 0 }, items.size(), size_t{ 0 });
        }
        else
        {
            pool->parallel_for(items.size(), 1, body);
        }
        if (cancelled())
        {
            return {};
        }

        GeometryResult result;
        result.meshes.resize(scene.meshes.size());
        for (size_t m = 0; m < scene.meshes.size(); ++m)
        {
            result.meshes[m].origin = scene.meshes[m].origin;
            result.meshes[m].morph_weights = scene.meshes[m].morph_weights;
        }
        std::array<std::vector<uint32_t>, NOTE_TEXT.size()> noted;
        for (size_t i = 0; i < items.size(); ++i)
        {
            PrimitiveOut &out = outs[i];
            const uint32_t mesh = items[i].mesh;
            for (PreparedPrimitive &part : out.parts)
            {
                result.meshes[mesh].primitives.push_back(std::move(part));
            }
            for (size_t k = 0; k < NOTE_TEXT.size(); ++k)
            {
                if ((out.notes & (1u << k)) != 0 && (noted[k].empty() || noted[k].back() != mesh))
                {
                    noted[k].push_back(mesh);
                }
            }
            result.times.normals += out.times.normals;
            result.times.tangents += out.times.tangents;
            result.times.cache_order += out.times.cache_order;
            result.times.total += out.times.total;
        }
        for (size_t k = 0; k < NOTE_TEXT.size(); ++k)
        {
            if (!noted[k].empty())
            {
                result.notes.push_back(note_line(scene, noted[k], NOTE_TEXT[k]));
            }
        }
        return result;
    }

    GeometryResult prepare_geometry(
        const scene::Scene &scene,
        const MaterialResult &materials,
        const GeometryOptions &options,
        platform::ThreadPool *pool,
        platform::Progress *progress
    )
    {
        return detail::prepare_geometry(scene, materials, options, pool, progress, MAX_PRIMITIVE_ELEMENTS);
    }
} // namespace prep

#include "src/scene/validate.h"

#include "src/math/linalg.h"
#include "src/scene/attributes.h"
#include "src/scene/image.h"
#include "src/scene/material.h"
#include "src/scene/scene.h"
#include "src/scene/types.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <numbers>
#include <numeric>
#include <optional>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace scene
{
    namespace
    {
        std::string at(const std::string &path, size_t index)
        {
            return path + "[" + std::to_string(index) + "]";
        }

        std::string range_message(uint32_t index, size_t count, const char *what)
        {
            return std::to_string(index) + " out of range, " + std::to_string(count) + " " + what;
        }

        bool is_finite(const dvec3 &v)
        {
            return std::isfinite(v.x) && std::isfinite(v.y) && std::isfinite(v.z);
        }

        bool is_finite(float v)
        {
            return std::isfinite(v);
        }

        bool is_finite(const vec2 &v)
        {
            return std::isfinite(v.x) && std::isfinite(v.y);
        }

        bool is_finite(const vec3 &v)
        {
            return std::isfinite(v.x) && std::isfinite(v.y) && std::isfinite(v.z);
        }

        bool is_finite(const vec4 &v)
        {
            return std::isfinite(v.x) && std::isfinite(v.y) && std::isfinite(v.z) && std::isfinite(v.w);
        }

        bool is_finite(const dquat &q)
        {
            return std::isfinite(q.x) && std::isfinite(q.y) && std::isfinite(q.z) && std::isfinite(q.w);
        }

        bool is_finite(const dmat4 &m)
        {
            return std::ranges::all_of(m.m, [](double v) { return std::isfinite(v); });
        }

        bool is_finite(const Trs &trs)
        {
            return is_finite(trs.translation) && is_finite(trs.rotation) && is_finite(trs.scale);
        }

        // One more than the highest joint that moves the vertex. Files leave joints the skin does
        // not have where the weight is zero.
        uint32_t joint_extent(const JointSet &set, size_t vertex)
        {
            const vec4 &w = set.weights[vertex];
            const std::array<float, 4> weights = { w.x, w.y, w.z, w.w };
            uint32_t extent = 0;
            for (size_t c = 0; c < weights.size(); ++c)
            {
                if (weights[c] != 0.0f)
                {
                    extent = std::max(extent, uint32_t{ set.joints[vertex][c] } + 1);
                }
            }
            return extent;
        }

        struct TexelLayout
        {
            uint64_t bytes;
            const char *name;
        };

        TexelLayout texel_layout(PixelFormat format)
        {
            switch (format)
            {
            case PixelFormat::RGBA8:
                return { 4, "RGBA8" };
            case PixelFormat::RGBA16:
                return { 8, "RGBA16" };
            case PixelFormat::RGBA32F:
                return { 16, "RGBA32F" };
            }
            // Out-of-range enum values only; every enumerator returns above.
            return { 4, "unknown format" };
        }

        // The slot inside an optional extension block, or nullptr when the block is absent.
        template <class Block> const TextureRef *slot(const std::optional<Block> &block, TextureRef Block::*member)
        {
            return block ? &(*block.*member) : nullptr;
        }

        class Checker
        {
          public:
            explicit Checker(const Scene &scene) : s_(scene) {}

            std::string run()
            {
                (void)(check_scenes() && check_nodes() && check_hierarchy() && check_lod_levels() && check_meshes() &&
                       check_materials() && check_textures() && check_images() && check_skins() && check_bindings() &&
                       check_animations() && check_cameras() && check_image_based_lights());
                return error_;
            }

          private:
            // A view for the length of run(); the checker is never copied or stored.
            // NOLINTNEXTLINE(cppcoreguidelines-avoid-const-or-ref-data-members)
            const Scene &s_;
            std::string error_;
            // Per mesh, filled by check_meshes: the target count every primitive shares, one
            // past the largest joint index any joint set uses (0 without joint sets), and the
            // first primitive with joint sets but no skin:dq_weight (SIZE_MAX if none).
            std::vector<size_t> mesh_targets_;
            std::vector<uint32_t> mesh_joint_extent_;
            std::vector<size_t> mesh_unshared_;

            bool fail(const std::string &path, const std::string &message)
            {
                if (error_.empty())
                {
                    error_ = path + ": " + message;
                }
                return false;
            }

            // `path` builds the field's path and runs only on failure, so checks over large
            // arrays allocate nothing.
            template <class Path> bool ref(uint32_t index, size_t count, const char *what, const Path &path)
            {
                if (index == NONE || index < count)
                {
                    return true;
                }
                return fail(path(), range_message(index, count, what));
            }

            template <class Path> bool required_ref(uint32_t index, size_t count, const char *what, const Path &path)
            {
                return index == NONE ? fail(path(), "required") : ref(index, count, what, path);
            }

            // A per-element array with exactly `expected` entries, or, when `optional`, none.
            template <class T, class Path>
            bool sized(const std::vector<T> &values, size_t expected, bool optional, const char *unit, const Path &path)
            {
                if (values.size() == expected || (optional && values.empty()))
                {
                    return true;
                }
                return fail(
                    path(), std::to_string(values.size()) + " entries for " + std::to_string(expected) + " " + unit
                );
            }

            template <class T, class Path> bool finite(const std::vector<T> &values, const Path &path)
            {
                const auto bad = std::find_if(values.begin(), values.end(), [](const T &v) { return !is_finite(v); });
                if (bad == values.end())
                {
                    return true;
                }
                return fail(at(path(), static_cast<size_t>(bad - values.begin())), "not finite");
            }

            bool check_scenes();
            bool check_nodes();
            bool check_hierarchy();
            bool check_lod_levels();
            bool check_meshes();
            bool check_primitive(size_t mesh, size_t primitive);
            bool check_splat_attribute(const CustomAttribute &attribute, const std::string &path);
            bool check_morph_targets(size_t mesh, size_t primitive);
            bool check_materials();
            bool check_textures();
            bool check_images();
            bool check_skins();
            bool check_bindings();
            bool check_animations();
            bool check_cameras();
            bool check_image_based_lights();
        };

        bool Checker::check_scenes()
        {
            if (s_.scenes.empty())
            {
                if (s_.default_scene != NONE)
                {
                    return fail("default_scene", std::to_string(s_.default_scene) + " but there are no scenes");
                }
            }
            else if (s_.default_scene == NONE)
            {
                return fail("default_scene", "NONE but there are " + std::to_string(s_.scenes.size()) + " scenes");
            }
            else if (s_.default_scene >= s_.scenes.size())
            {
                return fail("default_scene", range_message(s_.default_scene, s_.scenes.size(), "scenes"));
            }

            // The index of the last scene that listed each node, plus one. One array for all
            // scenes keeps the duplicate scan linear.
            std::vector<uint32_t> listed(s_.nodes.size(), 0);
            for (size_t i = 0; i < s_.scenes.size(); ++i)
            {
                const SceneRoot &root = s_.scenes[i];
                const auto marker = static_cast<uint32_t>(i) + 1;
                for (size_t j = 0; j < root.nodes.size(); ++j)
                {
                    const uint32_t node = root.nodes[j];
                    const auto path = [&] { return at(at("scenes", i) + ".nodes", j); };
                    if (!required_ref(node, s_.nodes.size(), "nodes", path))
                    {
                        return false;
                    }
                    if (s_.nodes[node].parent != NONE)
                    {
                        return fail(
                            path(),
                            "root node " + std::to_string(node) + " has parent " + std::to_string(s_.nodes[node].parent)
                        );
                    }
                    if (listed[node] == marker)
                    {
                        return fail(path(), "node " + std::to_string(node) + " already listed");
                    }
                    listed[node] = marker;
                }
                if (!ref(
                        root.image_based_light, s_.image_based_lights.size(), "image_based_lights",
                        [&] { return at("scenes", i) + ".image_based_light"; }
                    ))
                {
                    return false;
                }
            }
            return true;
        }

        bool Checker::check_nodes()
        {
            const size_t node_count = s_.nodes.size();
            for (size_t i = 0; i < node_count; ++i)
            {
                const Node &node = s_.nodes[i];
                const auto field = [&](const char *name) { return at("nodes", i) + name; };

                if (!ref(node.parent, node_count, "nodes", [&] { return field(".parent"); }))
                {
                    return false;
                }
                for (size_t j = 0; j < node.children.size(); ++j)
                {
                    if (!required_ref(node.children[j], node_count, "nodes", [&] { return at(field(".children"), j); }))
                    {
                        return false;
                    }
                }
                if (!ref(node.mesh, s_.meshes.size(), "meshes", [&] { return field(".mesh"); }) ||
                    !ref(node.camera, s_.cameras.size(), "cameras", [&] { return field(".camera"); }) ||
                    !ref(node.light, s_.lights.size(), "lights", [&] { return field(".light"); }) ||
                    !ref(node.skin, s_.skins.size(), "skins", [&] { return field(".skin"); }))
                {
                    return false;
                }

                if (!is_finite(node.local.trs.translation))
                {
                    return fail(field(".local.trs.translation"), "not finite");
                }
                if (!is_finite(node.local.trs.rotation))
                {
                    return fail(field(".local.trs.rotation"), "not finite");
                }
                if (!is_finite(node.local.trs.scale))
                {
                    return fail(field(".local.trs.scale"), "not finite");
                }
                if (node.local.matrix && !is_finite(*node.local.matrix))
                {
                    return fail(field(".local.matrix"), "not finite");
                }
                for (size_t j = 0; j < node.instances.size(); ++j)
                {
                    if (!is_finite(node.instances[j]))
                    {
                        return fail(at(field(".instances"), j), "not finite");
                    }
                }

                if (!node.lod)
                {
                    continue;
                }
                const LodGroup &lod = *node.lod;
                std::vector<std::pair<uint32_t, size_t>> sorted_levels(lod.levels.size());
                for (size_t j = 0; j < lod.levels.size(); ++j)
                {
                    if (!required_ref(lod.levels[j], node_count, "nodes", [&] { return at(field(".lod.levels"), j); }))
                    {
                        return false;
                    }
                    sorted_levels[j] = { lod.levels[j], j };
                }
                // Sorting keeps a group of many levels from costing a search per level. Equal
                // nodes sort by position, so the earliest repeat is the one a scan would meet.
                std::ranges::sort(sorted_levels);
                size_t repeat = lod.levels.size();
                for (size_t j = 1; j < sorted_levels.size(); ++j)
                {
                    if (sorted_levels[j].first == sorted_levels[j - 1].first)
                    {
                        repeat = std::min(repeat, sorted_levels[j].second);
                    }
                }
                if (repeat < lod.levels.size())
                {
                    return fail(
                        at(field(".lod.levels"), repeat),
                        "node " + std::to_string(lod.levels[repeat]) + " is already a level"
                    );
                }
                if (!lod.thresholds.empty() && lod.thresholds.size() + 1 != lod.levels.size())
                {
                    return fail(
                        field(".lod.thresholds"), std::to_string(lod.thresholds.size()) + " thresholds for " +
                                                      std::to_string(lod.levels.size()) + " levels"
                    );
                }
                // Distances grow and screen coverage shrinks from level to level; an unstated
                // metric still runs one way.
                bool rises = false;
                bool falls = false;
                for (size_t j = 0; j < lod.thresholds.size(); ++j)
                {
                    const double threshold = lod.thresholds[j];
                    if (!std::isfinite(threshold))
                    {
                        return fail(at(field(".lod.thresholds"), j), "not finite");
                    }
                    if (threshold < 0.0)
                    {
                        return fail(at(field(".lod.thresholds"), j), "negative");
                    }
                    if (j > 0)
                    {
                        rises = rises || threshold > lod.thresholds[j - 1];
                        falls = falls || threshold < lod.thresholds[j - 1];
                    }
                    const bool against = lod.metric == LodMetric::Distance         ? falls
                                         : lod.metric == LodMetric::ScreenCoverage ? rises
                                                                                   : rises && falls;
                    if (against)
                    {
                        return fail(at(field(".lod.thresholds"), j), "out of order");
                    }
                }
                if (std::isinf(lod.cull))
                {
                    return fail(field(".lod.cull"), "infinite");
                }
            }
            return true;
        }

        // Runs after check_hierarchy, so the parent links form a forest.
        bool Checker::check_lod_levels()
        {
            const size_t node_count = s_.nodes.size();
            if (std::ranges::none_of(s_.nodes, [](const Node &node) { return node.lod.has_value(); }))
            {
                return true;
            }

            // Drawing follows child edges and, through a group, edges from the owner to each
            // level other than itself. The hierarchy is acyclic, so a cycle in these edges runs
            // through a LOD edge and drawing through the group would reach the group again.
            // Iterative depth-first search; each frame remembers the LOD edge that entered it.
            struct Frame
            {
                uint32_t node;
                size_t next;
                uint32_t owner; // NONE when a child edge entered the node
                size_t level;
            };
            enum class Visit : uint8_t
            {
                Unseen,
                Open,
                Done,
            };
            std::vector<Visit> state(node_count, Visit::Unseen);
            std::vector<Frame> stack;
            // A level belongs to its group and is not drawn as a child as well (frame::detail::walk).
            std::vector<uint8_t> is_level(node_count, 0);
            for (size_t i = 0; i < node_count; ++i)
            {
                if (!s_.nodes[i].lod)
                {
                    continue;
                }
                for (const uint32_t level : s_.nodes[i].lod->levels)
                {
                    is_level[level] = level != i ? uint8_t{ 1 } : is_level[level];
                }
            }
            // The most nodes that drawing each node can draw, once it is Done.
            std::vector<double> drawn(node_count, 0.0);
            const auto cycle = [&](uint32_t owner, size_t level)
            {
                return fail(
                    at(at("nodes", owner) + ".lod.levels", level),
                    "node " + std::to_string(s_.nodes[owner].lod->levels[level]) + " leads back to the group"
                );
            };
            for (size_t start = 0; start < node_count; ++start)
            {
                if (state[start] != Visit::Unseen)
                {
                    continue;
                }
                state[start] = Visit::Open;
                stack.push_back({ static_cast<uint32_t>(start), 0, NONE, 0 });
                while (!stack.empty())
                {
                    Frame &top = stack.back();
                    const Node &node = s_.nodes[top.node];
                    const size_t child_count = node.children.size();
                    const std::vector<uint32_t> *levels = node.lod ? &node.lod->levels : nullptr;
                    const size_t level_count = levels != nullptr ? levels->size() : 0;
                    if (top.next == child_count + level_count)
                    {
                        double total = 1.0;
                        for (const uint32_t child : node.children)
                        {
                            total += is_level[child] == 0 ? drawn[child] : 0.0;
                        }
                        double largest = 0.0;
                        for (size_t j = 0; j < level_count; ++j)
                        {
                            largest = std::max(largest, drawn[(*levels)[j]]);
                        }
                        drawn[top.node] = total + largest;
                        state[top.node] = Visit::Done;
                        stack.pop_back();
                        continue;
                    }
                    const size_t edge = top.next++;
                    const bool lod_edge = edge >= child_count;
                    const uint32_t target = lod_edge ? (*levels)[edge - child_count] : node.children[edge];
                    if (lod_edge && target == top.node)
                    {
                        continue;
                    }
                    if (state[target] == Visit::Open)
                    {
                        if (lod_edge)
                        {
                            return cycle(top.node, edge - child_count);
                        }
                        for (auto frame = stack.rbegin(); frame->node != target; ++frame)
                        {
                            if (frame->owner != NONE)
                            {
                                return cycle(frame->owner, frame->level);
                            }
                        }
                    }
                    if (state[target] == Visit::Unseen)
                    {
                        state[target] = Visit::Open;
                        const uint32_t owner = lod_edge ? top.node : NONE;
                        stack.push_back({ target, 0, owner, lod_edge ? edge - child_count : 0 });
                    }
                }
            }

            // Groups may share a level, which then draws once for each. Chained sharing multiplies.
            constexpr double SHARED_DRAWS = 65536.0;
            double total = 0.0;
            for (size_t i = 0; i < node_count; ++i)
            {
                total += s_.nodes[i].parent == NONE && is_level[i] == 0 ? drawn[i] : 0.0;
            }
            if (total > SHARED_DRAWS + (16.0 * static_cast<double>(node_count)))
            {
                return fail("nodes", "LOD levels that groups share would draw far more nodes than the scene has");
            }
            return true;
        }

        bool Checker::check_hierarchy()
        {
            const size_t node_count = s_.nodes.size();

            // A node may appear in one children list only, which catches a node listed twice by
            // one parent and a node listed by two parents alike.
            std::vector<uint8_t> listed(node_count, 0);
            for (size_t parent = 0; parent < node_count; ++parent)
            {
                const std::vector<uint32_t> &children = s_.nodes[parent].children;
                for (size_t j = 0; j < children.size(); ++j)
                {
                    const uint32_t child = children[j];
                    if (listed[child] != 0)
                    {
                        return fail(
                            at(at("nodes", parent) + ".children", j),
                            "node " + std::to_string(child) + " is already a child"
                        );
                    }
                    listed[child] = 1;
                }
            }

            for (size_t parent = 0; parent < node_count; ++parent)
            {
                const std::vector<uint32_t> &children = s_.nodes[parent].children;
                for (size_t j = 0; j < children.size(); ++j)
                {
                    const uint32_t actual = s_.nodes[children[j]].parent;
                    if (actual != parent)
                    {
                        return fail(
                            at(at("nodes", parent) + ".children", j),
                            "listed by nodes[" + std::to_string(parent) + "] but its parent is " +
                                (actual == NONE ? std::string("NONE") : std::to_string(actual))
                        );
                    }
                }
            }

            // Every listing is unique and agrees with its child's parent, so an unlisted node
            // with a parent is the only disagreement left.
            for (size_t child = 0; child < node_count; ++child)
            {
                const uint32_t parent = s_.nodes[child].parent;
                if (parent != NONE && listed[child] == 0)
                {
                    return fail(
                        at("nodes", child) + ".parent", std::to_string(parent) + " does not list it as a child"
                    );
                }
            }

            // Children lists and parent pointers agree here, so a cycle is a loop of parent
            // pointers. An explicit walk keeps deep chains off the call stack.
            std::vector<uint8_t> state(node_count, 0); // 0 unvisited, 1 on the current walk, 2 done
            std::vector<uint32_t> walk;
            for (size_t start = 0; start < node_count; ++start)
            {
                walk.clear();
                auto node = static_cast<uint32_t>(start);
                while (node != NONE && state[node] == 0)
                {
                    state[node] = 1;
                    walk.push_back(node);
                    node = s_.nodes[node].parent;
                }
                if (node != NONE && state[node] == 1)
                {
                    return fail(at("nodes", node) + ".parent", "cycle through node " + std::to_string(node));
                }
                for (const uint32_t visited : walk)
                {
                    state[visited] = 2;
                }
            }
            return true;
        }

        bool Checker::check_meshes()
        {
            mesh_targets_.resize(s_.meshes.size());
            mesh_joint_extent_.assign(s_.meshes.size(), 0);
            mesh_unshared_.assign(s_.meshes.size(), SIZE_MAX);
            for (size_t m = 0; m < s_.meshes.size(); ++m)
            {
                const Mesh &mesh = s_.meshes[m];
                if (!is_finite(mesh.origin))
                {
                    return fail(at("meshes", m) + ".origin", "not finite");
                }
                if (!finite(mesh.morph_weights, [&] { return at("meshes", m) + ".morph_weights"; }))
                {
                    return false;
                }
                for (size_t p = 0; p < mesh.primitives.size(); ++p)
                {
                    const Primitive &primitive = mesh.primitives[p];
                    const auto field = [&](const char *name) { return at(at("meshes", m) + ".primitives", p) + name; };
                    if (!ref(primitive.material, s_.materials.size(), "materials", [&] { return field(".material"); }))
                    {
                        return false;
                    }
                    for (size_t k = 0; k < primitive.variants.size(); ++k)
                    {
                        const VariantMapping &mapping = primitive.variants[k];
                        const auto mapping_field = [&](const char *name) { return at(field(".variants"), k) + name; };
                        if (!required_ref(
                                mapping.material, s_.materials.size(), "materials",
                                [&] { return mapping_field(".material"); }
                            ))
                        {
                            return false;
                        }
                        for (size_t l = 0; l < mapping.variants.size(); ++l)
                        {
                            if (!required_ref(
                                    mapping.variants[l], s_.variants.size(), "variants",
                                    [&] { return at(mapping_field(".variants"), l); }
                                ))
                            {
                                return false;
                            }
                        }
                    }
                    if (!check_primitive(m, p) || !check_morph_targets(m, p))
                    {
                        return false;
                    }
                    const VertexData &vertices = primitive.vertices;
                    if (mesh_unshared_[m] == SIZE_MAX && !vertices.joints.empty() &&
                        std::ranges::none_of(
                            vertices.custom, [](const CustomAttribute &attribute)
                            { return attribute.name == "skin:dq_weight" && attribute.components == 1; }
                        ))
                    {
                        mesh_unshared_[m] = p;
                    }
                }

                const size_t targets = mesh.primitives.empty() ? 0 : mesh.primitives[0].targets.size();
                mesh_targets_[m] = targets;
                if (!mesh.morph_weights.empty() && mesh.morph_weights.size() != targets)
                {
                    return fail(
                        at("meshes", m) + ".morph_weights", std::to_string(mesh.morph_weights.size()) +
                                                                " weights for " + std::to_string(targets) +
                                                                " morph targets"
                    );
                }
            }
            return true;
        }

        bool Checker::check_primitive(size_t mesh, size_t primitive_index)
        {
            const Primitive &primitive = s_.meshes[mesh].primitives[primitive_index];
            const VertexData &vertices = primitive.vertices;
            const size_t n = vertices.positions.size();
            const auto field = [&](const char *name)
            { return at(at("meshes", mesh) + ".primitives", primitive_index) + name; };
            const auto path = [&](const char *name) { return [&field, name] { return field(name); }; };

            if (n > UINT32_MAX)
            {
                return fail(field(".vertices.positions"), std::to_string(n) + " vertices exceed 32-bit indices");
            }
            if (!finite(vertices.positions, path(".vertices.positions")) ||
                !sized(vertices.normals, n, true, "vertices", path(".vertices.normals")) ||
                !finite(vertices.normals, path(".vertices.normals")) ||
                !sized(vertices.tangents, n, true, "vertices", path(".vertices.tangents")) ||
                !finite(vertices.tangents, path(".vertices.tangents")) ||
                !sized(vertices.source_position, n, true, "vertices", path(".vertices.source_position")))
            {
                return false;
            }
            for (size_t v = 0; v < vertices.tangents.size(); ++v)
            {
                if (vertices.tangents[v].w != 1.0f && vertices.tangents[v].w != -1.0f)
                {
                    return fail(at(field(".vertices.tangents"), v) + ".w", "neither +1 nor -1");
                }
            }

            // Tangents without UV sets were authored without texture coordinates; set 0 names none.
            if (!vertices.tangents.empty() && vertices.tangent_uv_set != 0 &&
                vertices.tangent_uv_set >= vertices.uvs.size())
            {
                return fail(
                    field(".vertices.tangent_uv_set"),
                    range_message(vertices.tangent_uv_set, vertices.uvs.size(), "UV sets")
                );
            }
            for (size_t k = 0; k < vertices.uvs.size(); ++k)
            {
                const auto set_path = [&] { return at(field(".vertices.uvs"), k) + ".values"; };
                if (!sized(vertices.uvs[k].values, n, false, "vertices", set_path) ||
                    !finite(vertices.uvs[k].values, set_path))
                {
                    return false;
                }
            }
            for (size_t k = 0; k < vertices.colors.size(); ++k)
            {
                if (!sized(
                        vertices.colors[k].values, n, false, "vertices",
                        [&] { return at(field(".vertices.colors"), k) + ".values"; }
                    ))
                {
                    return false;
                }
            }
            for (size_t k = 0; k < vertices.joints.size(); ++k)
            {
                const JointSet &set = vertices.joints[k];
                const auto set_field = [&](const char *name) { return at(field(".vertices.joints"), k) + name; };
                if (!sized(set.joints, n, false, "vertices", [&] { return set_field(".joints"); }) ||
                    !sized(set.weights, n, false, "vertices", [&] { return set_field(".weights"); }) ||
                    !finite(set.weights, [&] { return set_field(".weights"); }))
                {
                    return false;
                }
                for (size_t v = 0; v < n; ++v)
                {
                    mesh_joint_extent_[mesh] = std::max(mesh_joint_extent_[mesh], joint_extent(set, v));
                }
            }
            for (size_t k = 0; k < vertices.custom.size(); ++k)
            {
                const CustomAttribute &attribute = vertices.custom[k];
                const auto custom_field = [&](const char *name) { return at(field(".vertices.custom"), k) + name; };
                if (attribute.components == 0)
                {
                    return fail(custom_field(".components"), "0 components");
                }
                const size_t values = attribute.values.size();
                if (values % attribute.components != 0 || values / attribute.components != n)
                {
                    return fail(
                        custom_field(".values"), std::to_string(values) + " values for " + std::to_string(n) +
                                                     " vertices of " + std::to_string(attribute.components) +
                                                     " components"
                    );
                }
                if (!check_splat_attribute(attribute, at(field(".vertices.custom"), k)))
                {
                    return false;
                }
            }

            size_t corners = 3;
            const char *corner_name = "triangles";
            switch (primitive.topology)
            {
            case Topology::Points:
                corners = 1;
                corner_name = "points";
                break;
            case Topology::Lines:
                corners = 2;
                corner_name = "lines";
                break;
            case Topology::Triangles:
                break;
            }

            const std::vector<uint32_t> &indices = primitive.indices;
            if (indices.empty() && n % corners != 0)
            {
                return fail(
                    field(".indices"),
                    "no indices and " + std::to_string(n) + " vertices do not form whole " + corner_name
                );
            }
            if (indices.size() % corners != 0)
            {
                return fail(
                    field(".indices"), std::to_string(indices.size()) + " indices do not form whole " + corner_name
                );
            }
            const auto bad_index = std::ranges::find_if(indices, [n](uint32_t index) { return index >= n; });
            if (bad_index != indices.end())
            {
                return fail(
                    at(field(".indices"), static_cast<size_t>(bad_index - indices.begin())),
                    range_message(*bad_index, n, "vertices")
                );
            }
            const size_t elements = (indices.empty() ? n : indices.size()) / corners;

            if (!primitive.polygon_sizes.empty())
            {
                if (primitive.topology != Topology::Triangles)
                {
                    return fail(
                        field(".polygon_sizes"), std::string("polygon sizes on a ") + corner_name + " primitive"
                    );
                }
                uint64_t triangles = 0;
                for (size_t k = 0; k < primitive.polygon_sizes.size(); ++k)
                {
                    const uint32_t size = primitive.polygon_sizes[k];
                    if (size < 3)
                    {
                        return fail(at(field(".polygon_sizes"), k), std::to_string(size) + " corners");
                    }
                    triangles += size - 2;
                }
                if (triangles != elements)
                {
                    return fail(
                        field(".polygon_sizes"), "polygons make " + std::to_string(triangles) +
                                                     " triangles, the primitive has " + std::to_string(elements)
                    );
                }
            }

            const size_t faces = primitive.polygon_sizes.empty() ? elements : primitive.polygon_sizes.size();
            return sized(primitive.faces.smoothing_groups, faces, true, "faces", path(".faces.smoothing_groups")) &&
                   sized(primitive.faces.colors, faces, true, "faces", path(".faces.colors")) &&
                   sized(primitive.faces.normals, faces, true, "faces", path(".faces.normals"));
        }

        bool Checker::check_splat_attribute(const CustomAttribute &attribute, const std::string &path)
        {
            const std::string_view name = attribute.name;
            if (name != "splat:scale" && name != "splat:rotation" && name != "splat:opacity" && name != "splat:sh")
            {
                return true;
            }
            const uint32_t components = attribute.components;
            const bool counted = name == "splat:scale"      ? components == 3
                                 : name == "splat:rotation" ? components == 4
                                 : name == "splat:opacity"  ? components == 1
                                                            : components == 9 || components == 24 || components == 45;
            if (!counted)
            {
                return fail(path + ".components", std::to_string(components) + " components for " + attribute.name);
            }
            const std::vector<float> &values = attribute.values;
            for (size_t i = 0; i < values.size(); ++i)
            {
                const float value = values[i];
                if (!std::isfinite(value))
                {
                    return fail(at(path + ".values", i), "not finite");
                }
                if (name == "splat:scale" && value < 0.0f)
                {
                    return fail(at(path + ".values", i), "negative scale");
                }
                if (name == "splat:opacity" && (value < 0.0f || value > 1.0f))
                {
                    return fail(at(path + ".values", i), "opacity outside [0, 1]");
                }
            }
            if (name == "splat:rotation")
            {
                // Loaders normalize in float or double, which leaves the length within a few
                // float ulps of 1; the tolerance admits that and nothing a renderer would notice.
                constexpr double kTolerance = 1e-4;
                for (size_t i = 0; i < values.size(); i += 4)
                {
                    double squared = 0.0;
                    for (size_t c = 0; c < 4; ++c)
                    {
                        const auto component = static_cast<double>(values[i + c]);
                        squared += component * component;
                    }
                    const double magnitude = std::sqrt(squared);
                    if (std::fabs(magnitude - 1.0) > kTolerance)
                    {
                        return fail(
                            at(path + ".values", i),
                            "magnitude " + std::to_string(magnitude) + ", not a unit quaternion"
                        );
                    }
                }
            }
            return true;
        }

        bool Checker::check_morph_targets(size_t mesh, size_t primitive_index)
        {
            const Primitive &primitive = s_.meshes[mesh].primitives[primitive_index];
            const VertexData &vertices = primitive.vertices;
            const size_t n = vertices.positions.size();
            const auto field = [&](const char *name)
            { return at(at("meshes", mesh) + ".primitives", primitive_index) + name; };

            const size_t first = s_.meshes[mesh].primitives[0].targets.size();
            if (primitive.targets.size() != first)
            {
                return fail(
                    field(".targets"),
                    std::to_string(primitive.targets.size()) + " targets, primitive 0 has " + std::to_string(first)
                );
            }

            for (size_t t = 0; t < primitive.targets.size(); ++t)
            {
                const MorphTarget &target = primitive.targets[t];
                const auto target_field = [&](const char *name) { return at(field(".targets"), t) + name; };
                if (target.shapes.empty())
                {
                    return fail(target_field(".shapes"), "no shapes");
                }
                for (size_t s = 0; s < target.shapes.size(); ++s)
                {
                    const MorphShape &shape = target.shapes[s];
                    const auto shape_field = [&](const char *name) { return at(target_field(".shapes"), s) + name; };
                    const auto shape_path = [&](const char *name)
                    { return [&shape_field, name] { return shape_field(name); }; };

                    if (!std::isfinite(shape.weight))
                    {
                        return fail(shape_field(".weight"), "not finite");
                    }
                    if (shape.weight == 0.0f)
                    {
                        return fail(shape_field(".weight"), "zero, where the base shape sits");
                    }
                    if (s > 0 && !(shape.weight > target.shapes[s - 1].weight))
                    {
                        return fail(
                            shape_field(".weight"), "weight " + std::to_string(shape.weight) + " does not follow " +
                                                        std::to_string(target.shapes[s - 1].weight)
                        );
                    }

                    for (size_t k = 0; k < shape.vertices.size(); ++k)
                    {
                        const uint32_t vertex = shape.vertices[k];
                        if (vertex >= n)
                        {
                            return fail(at(shape_field(".vertices"), k), range_message(vertex, n, "vertices"));
                        }
                        // A vertex listed twice would take both deltas.
                        if (k > 0 && vertex <= shape.vertices[k - 1])
                        {
                            return fail(
                                at(shape_field(".vertices"), k), "vertex " + std::to_string(vertex) +
                                                                     " does not follow " +
                                                                     std::to_string(shape.vertices[k - 1])
                            );
                        }
                    }

                    const size_t len = shape.vertices.empty() ? n : shape.vertices.size();
                    if (!sized(shape.positions, len, true, "morphed vertices", shape_path(".positions")) ||
                        !finite(shape.positions, shape_path(".positions")) ||
                        !sized(shape.normals, len, true, "morphed vertices", shape_path(".normals")) ||
                        !finite(shape.normals, shape_path(".normals")) ||
                        !sized(shape.tangents, len, true, "morphed vertices", shape_path(".tangents")) ||
                        !finite(shape.tangents, shape_path(".tangents")))
                    {
                        return false;
                    }

                    if (shape.uvs.size() > vertices.uvs.size())
                    {
                        return fail(
                            shape_field(".uvs"), std::to_string(shape.uvs.size()) + " UV sets, the primitive has " +
                                                     std::to_string(vertices.uvs.size())
                        );
                    }
                    for (size_t k = 0; k < shape.uvs.size(); ++k)
                    {
                        const auto set_path = [&] { return at(shape_field(".uvs"), k); };
                        if (!sized(shape.uvs[k], len, true, "morphed vertices", set_path) ||
                            !finite(shape.uvs[k], set_path))
                        {
                            return false;
                        }
                    }

                    if (shape.colors.size() > vertices.colors.size())
                    {
                        return fail(
                            shape_field(".colors"), std::to_string(shape.colors.size()) +
                                                        " color sets, the primitive has " +
                                                        std::to_string(vertices.colors.size())
                        );
                    }
                    for (size_t k = 0; k < shape.colors.size(); ++k)
                    {
                        if (!sized(
                                shape.colors[k], len, true, "morphed vertices",
                                [&] { return at(shape_field(".colors"), k); }
                            ))
                        {
                            return false;
                        }
                    }
                }
            }
            return true;
        }

        bool Checker::check_materials()
        {
            for (size_t i = 0; i < s_.materials.size(); ++i)
            {
                const Material &m = s_.materials[i];
                if ((m.model == ShadingModel::Phong && !m.phong) ||
                    (m.model == ShadingModel::SpecularGlossiness && !m.specular_glossiness))
                {
                    return fail(at("materials", i) + ".model", "its block is absent");
                }
                const std::pair<const char *, const TextureRef *> slots[] = {
                    { "base_color_texture", &m.base_color_texture },
                    { "metallic_roughness_texture", &m.metallic_roughness_texture },
                    { "roughness_texture", &m.roughness_texture },
                    { "metallic_texture", &m.metallic_texture },
                    { "normal_texture", &m.normal_texture },
                    { "opacity_texture", &m.opacity_texture },
                    { "bump_texture", &m.bump_texture },
                    { "displacement_texture", &m.displacement_texture },
                    { "occlusion_texture", &m.occlusion_texture },
                    { "emissive_texture", &m.emissive_texture },
                    { "lightmap_texture", &m.lightmap_texture },
                    { "diffuse_roughness_texture", &m.diffuse_roughness_texture },
                    { "clearcoat.texture", slot(m.clearcoat, &Clearcoat::texture) },
                    { "clearcoat.roughness_texture", slot(m.clearcoat, &Clearcoat::roughness_texture) },
                    { "clearcoat.normal_texture", slot(m.clearcoat, &Clearcoat::normal_texture) },
                    { "sheen.color_texture", slot(m.sheen, &Sheen::color_texture) },
                    { "sheen.roughness_texture", slot(m.sheen, &Sheen::roughness_texture) },
                    { "transmission.texture", slot(m.transmission, &Transmission::texture) },
                    { "volume.thickness_texture", slot(m.volume, &Volume::thickness_texture) },
                    { "specular.texture", slot(m.specular, &Specular::texture) },
                    { "specular.color_texture", slot(m.specular, &Specular::color_texture) },
                    { "iridescence.texture", slot(m.iridescence, &Iridescence::texture) },
                    { "iridescence.thickness_texture", slot(m.iridescence, &Iridescence::thickness_texture) },
                    { "anisotropy.texture", slot(m.anisotropy, &Anisotropy::texture) },
                    { "diffuse_transmission.texture", slot(m.diffuse_transmission, &DiffuseTransmission::texture) },
                    { "diffuse_transmission.color_texture",
                      slot(m.diffuse_transmission, &DiffuseTransmission::color_texture) },
                    { "subsurface.texture", slot(m.subsurface, &Subsurface::texture) },
                    { "subsurface.color_texture", slot(m.subsurface, &Subsurface::color_texture) },
                    { "specular_glossiness.diffuse_texture",
                      slot(m.specular_glossiness, &SpecularGlossiness::diffuse_texture) },
                    { "specular_glossiness.specular_glossiness_texture",
                      slot(m.specular_glossiness, &SpecularGlossiness::specular_glossiness_texture) },
                    { "phong.ambient_texture", slot(m.phong, &Phong::ambient_texture) },
                    { "phong.diffuse_texture", slot(m.phong, &Phong::diffuse_texture) },
                    { "phong.specular_texture", slot(m.phong, &Phong::specular_texture) },
                    { "phong.shininess_texture", slot(m.phong, &Phong::shininess_texture) },
                    { "phong.reflection_texture", slot(m.phong, &Phong::reflection_texture) },
                };
                for (const auto &entry : slots)
                {
                    const TextureRef *texture = entry.second;
                    if (texture == nullptr)
                    {
                        continue;
                    }
                    const auto slot_path = [&](const char *name)
                    { return at("materials", i) + "." + entry.first + name; };
                    if (!ref(texture->texture, s_.textures.size(), "textures", [&] { return slot_path(".texture"); }))
                    {
                        return false;
                    }
                    const std::optional<UvTransform> &transform = texture->transform;
                    if (transform && (!is_finite(transform->offset) || !std::isfinite(transform->rotation) ||
                                      !is_finite(transform->scale)))
                    {
                        return fail(slot_path(".transform"), "not finite");
                    }
                }
            }
            return true;
        }

        bool Checker::check_textures()
        {
            for (size_t i = 0; i < s_.textures.size(); ++i)
            {
                const Texture &texture = s_.textures[i];
                const auto field = [&](const char *name) { return at("textures", i) + name; };
                if (!ref(texture.image, s_.images.size(), "images", [&] { return field(".image"); }) ||
                    !ref(texture.fallback, s_.images.size(), "images", [&] { return field(".fallback"); }) ||
                    !ref(texture.sampler, s_.samplers.size(), "samplers", [&] { return field(".sampler"); }))
                {
                    return false;
                }
            }
            return true;
        }

        bool Checker::check_images()
        {
            for (size_t i = 0; i < s_.images.size(); ++i)
            {
                const Image &image = s_.images[i];
                const TexelLayout layout = texel_layout(image.format);
                if (!image.levels.empty() && image.source_channels == SourceChannels::Unknown)
                {
                    return fail(at("images", i) + ".source_channels", "unknown for a decoded image");
                }
                for (size_t j = 0; j < image.levels.size(); ++j)
                {
                    const ImageLevel &level = image.levels[j];
                    const std::string size = std::to_string(level.width) + "x" + std::to_string(level.height);
                    if (level.width == 0 || level.height == 0)
                    {
                        return fail(at(at("images", i) + ".levels", j), "zero size " + size);
                    }
                    // Dividing keeps width * height * texel, which can exceed 64 bits, uncomputed.
                    const uint64_t bytes = level.pixels.size();
                    const uint64_t texels = bytes / layout.bytes;
                    if (bytes % layout.bytes != 0 || texels % level.width != 0 || texels / level.width != level.height)
                    {
                        return fail(
                            at(at("images", i) + ".levels", j),
                            std::to_string(bytes) + " bytes for " + size + " " + layout.name
                        );
                    }
                }
            }
            return true;
        }

        bool Checker::check_skins()
        {
            for (size_t i = 0; i < s_.skins.size(); ++i)
            {
                const Skin &skin = s_.skins[i];
                const auto field = [&](const char *name) { return at("skins", i) + name; };
                for (size_t j = 0; j < skin.joints.size(); ++j)
                {
                    if (!required_ref(
                            skin.joints[j], s_.nodes.size(), "nodes", [&] { return at(field(".joints"), j); }
                        ))
                    {
                        return false;
                    }
                }
                if (!skin.inverse_bind_matrices.empty() && skin.inverse_bind_matrices.size() != skin.joints.size())
                {
                    return fail(
                        field(".inverse_bind_matrices"), std::to_string(skin.inverse_bind_matrices.size()) +
                                                             " matrices for " + std::to_string(skin.joints.size()) +
                                                             " joints"
                    );
                }
                for (size_t j = 0; j < skin.inverse_bind_matrices.size(); ++j)
                {
                    if (!is_finite(skin.inverse_bind_matrices[j]))
                    {
                        return fail(at(field(".inverse_bind_matrices"), j), "not finite");
                    }
                }
                if (!ref(skin.skeleton, s_.nodes.size(), "nodes", [&] { return field(".skeleton"); }))
                {
                    return false;
                }
            }
            return true;
        }

        bool Checker::check_bindings()
        {
            for (size_t i = 0; i < s_.nodes.size(); ++i)
            {
                const Node &node = s_.nodes[i];
                const auto field = [&](const char *name) { return at("nodes", i) + name; };

                if (!node.morph_weights.empty())
                {
                    if (node.mesh == NONE)
                    {
                        return fail(field(".morph_weights"), "morph weights without a mesh");
                    }
                    const size_t targets = mesh_targets_[node.mesh];
                    if (node.morph_weights.size() != targets)
                    {
                        return fail(
                            field(".morph_weights"), std::to_string(node.morph_weights.size()) + " weights for " +
                                                         std::to_string(targets) + " morph targets"
                        );
                    }
                    if (!finite(node.morph_weights, [&] { return field(".morph_weights"); }))
                    {
                        return false;
                    }
                }

                if (node.skin == NONE || node.mesh == NONE)
                {
                    continue;
                }
                // Blended skinning mixes the two results per vertex by this share.
                if (s_.skins[node.skin].method == SkinningMethod::Blended && mesh_unshared_[node.mesh] != SIZE_MAX)
                {
                    return fail(
                        at(at("meshes", node.mesh) + ".primitives", mesh_unshared_[node.mesh]) + ".vertices.custom",
                        "no skin:dq_weight for blended skins[" + std::to_string(node.skin) + "] (bound by nodes[" +
                            std::to_string(i) + "])"
                    );
                }
                const size_t joint_count = s_.skins[node.skin].joints.size();
                if (mesh_joint_extent_[node.mesh] <= joint_count)
                {
                    continue;
                }

                // Only the failing node pays for locating the joint that set the extent.
                const Mesh &mesh = s_.meshes[node.mesh];
                for (size_t p = 0; p < mesh.primitives.size(); ++p)
                {
                    const std::vector<JointSet> &sets = mesh.primitives[p].vertices.joints;
                    const std::string sets_path = at(at("meshes", node.mesh) + ".primitives", p) + ".vertices.joints";
                    for (size_t k = 0; k < sets.size(); ++k)
                    {
                        for (size_t v = 0; v < sets[k].joints.size(); ++v)
                        {
                            const uint32_t extent = joint_extent(sets[k], v);
                            if (extent > joint_count)
                            {
                                return fail(
                                    at(at(sets_path, k) + ".joints", v),
                                    "joint " + std::to_string(extent - 1) + " out of range, skins[" +
                                        std::to_string(node.skin) + "] has " + std::to_string(joint_count) +
                                        " joints (bound by nodes[" + std::to_string(i) + "])"
                                );
                            }
                        }
                    }
                }
            }
            return true;
        }

        bool Checker::check_animations()
        {
            for (size_t a = 0; a < s_.animations.size(); ++a)
            {
                const Animation &animation = s_.animations[a];
                if (std::isnan(animation.start) != std::isnan(animation.end))
                {
                    return fail(at("animations", a), "a playback start without an end, or an end without a start");
                }
                if (!std::isnan(animation.start))
                {
                    if (!std::isfinite(animation.start) || !std::isfinite(animation.end))
                    {
                        return fail(at("animations", a), "playback range not finite");
                    }
                    if (animation.start > animation.end)
                    {
                        return fail(
                            at("animations", a) + ".end", "playback ends at " + std::to_string(animation.end) +
                                                              ", before its start at " + std::to_string(animation.start)
                        );
                    }
                }
                for (size_t k = 0; k < animation.samplers.size(); ++k)
                {
                    const AnimationSampler &sampler = animation.samplers[k];
                    const auto field = [&](const char *name)
                    { return at(at("animations", a) + ".samplers", k) + name; };
                    if (sampler.components == 0)
                    {
                        return fail(field(".components"), "0 components");
                    }
                    for (size_t t = 0; t < sampler.times.size(); ++t)
                    {
                        if (!std::isfinite(sampler.times[t]))
                        {
                            return fail(at(field(".times"), t), "not finite");
                        }
                        if (t > 0 && !(sampler.times[t] > sampler.times[t - 1]))
                        {
                            return fail(
                                at(field(".times"), t), "time " + std::to_string(sampler.times[t]) +
                                                            " does not follow " + std::to_string(sampler.times[t - 1])
                            );
                        }
                    }
                    const uint64_t per_key = sampler.interpolation == Interpolation::CubicSpline
                                                 ? uint64_t{ sampler.components } * 3
                                                 : uint64_t{ sampler.components };
                    const uint64_t values = sampler.values.size();
                    if (values % per_key != 0 || values / per_key != sampler.times.size())
                    {
                        return fail(
                            field(".values"), std::to_string(values) + " values, expected " +
                                                  std::to_string(sampler.times.size()) + " keys of " +
                                                  std::to_string(per_key)
                        );
                    }
                    for (size_t v = 0; v < sampler.values.size(); ++v)
                    {
                        if (!std::isfinite(sampler.values[v]))
                        {
                            return fail(at(field(".values"), v), "not finite");
                        }
                    }
                }

                for (size_t c = 0; c < animation.channels.size(); ++c)
                {
                    const AnimationChannel &channel = animation.channels[c];
                    const auto field = [&](const char *name)
                    { return at(at("animations", a) + ".channels", c) + name; };
                    if (!required_ref(
                            channel.sampler, animation.samplers.size(), "animation samplers",
                            [&] { return field(".sampler"); }
                        ))
                    {
                        return false;
                    }

                    // A pointer naming a node's translation, rotation, scale or weights drives the
                    // same property a node path would, and meets the same rules.
                    uint32_t node = channel.node;
                    AnimationPath path = channel.path;
                    const auto node_path = [&] { return field(".node"); };
                    if (channel.path == AnimationPath::Pointer)
                    {
                        if (channel.pointer.empty())
                        {
                            return fail(field(".pointer"), "empty pointer");
                        }
                        if (!ref(channel.node, s_.nodes.size(), "nodes", node_path))
                        {
                            return false;
                        }
                        if (node_pointer(channel.pointer, node, path) &&
                            !required_ref(node, s_.nodes.size(), "nodes", [&] { return field(".pointer"); }))
                        {
                            return false;
                        }
                    }
                    else if (!required_ref(channel.node, s_.nodes.size(), "nodes", node_path))
                    {
                        return false;
                    }

                    uint32_t needed = 0;
                    const char *target = "";
                    switch (path)
                    {
                    case AnimationPath::Translation:
                        needed = 3;
                        target = "translation";
                        break;
                    case AnimationPath::Rotation:
                        needed = 4;
                        target = "rotation";
                        break;
                    case AnimationPath::Scale:
                        needed = 3;
                        target = "scale";
                        break;
                    case AnimationPath::Weights:
                    case AnimationPath::Pointer:
                        break;
                    }

                    if (needed != 0 && s_.nodes[node].local.matrix)
                    {
                        return fail(
                            field(channel.path == AnimationPath::Pointer ? ".pointer" : ".path"),
                            std::string(target) + " of nodes[" + std::to_string(node) + "], whose transform is a matrix"
                        );
                    }

                    const uint32_t components = animation.samplers[channel.sampler].components;
                    if (path == AnimationPath::Weights)
                    {
                        const uint32_t mesh = s_.nodes[node].mesh;
                        const size_t targets = mesh == NONE ? 0 : mesh_targets_[mesh];
                        if (components != targets)
                        {
                            return fail(
                                field(".sampler"), "weights needs " + std::to_string(targets) +
                                                       " components, the morph target count of nodes[" +
                                                       std::to_string(node) + "]'s mesh, sampler has " +
                                                       std::to_string(components)
                            );
                        }
                    }
                    if (needed != 0 && components != needed)
                    {
                        return fail(
                            field(".sampler"), std::string(target) + " needs " + std::to_string(needed) +
                                                   " components, sampler has " + std::to_string(components)
                        );
                    }
                }
            }
            return true;
        }

        bool Checker::check_cameras()
        {
            for (size_t i = 0; i < s_.cameras.size(); ++i)
            {
                const Camera &camera = s_.cameras[i];
                const std::string path = at("cameras", i);
                if (camera.projection == Projection::Perspective)
                {
                    if (!std::isfinite(camera.yfov) || camera.yfov <= 0.0 || camera.yfov >= std::numbers::pi)
                    {
                        return fail(path + ".yfov", "outside (0, pi)");
                    }
                    if (!std::isfinite(camera.aspect_ratio) || camera.aspect_ratio < 0.0)
                    {
                        return fail(path + ".aspect_ratio", "negative or not finite");
                    }
                }
                else if (!std::isfinite(camera.xmag) || !std::isfinite(camera.ymag) || camera.xmag <= 0.0 ||
                         camera.ymag <= 0.0)
                {
                    return fail(path, "orthographic magnification not positive or not finite");
                }
                // zfar may be infinite, but not NaN.
                if (!std::isfinite(camera.znear) || camera.znear < 0.0 || std::isnan(camera.zfar) ||
                    camera.zfar <= camera.znear)
                {
                    return fail(path, "clip planes out of order");
                }
            }
            return true;
        }

        bool Checker::check_image_based_lights()
        {
            for (size_t i = 0; i < s_.image_based_lights.size(); ++i)
            {
                const ImageBasedLight &light = s_.image_based_lights[i];
                if (!std::isfinite(light.intensity) || light.intensity < 0.0f)
                {
                    return fail(at("image_based_lights", i) + ".intensity", "negative or not finite");
                }
                for (size_t j = 0; j < light.specular_images.size(); ++j)
                {
                    for (size_t f = 0; f < light.specular_images[j].size(); ++f)
                    {
                        if (!required_ref(
                                light.specular_images[j][f], s_.images.size(), "images",
                                [&] { return at(at(at("image_based_lights", i) + ".specular_images", j), f); }
                            ))
                        {
                            return false;
                        }
                    }
                }
            }
            return true;
        }
    } // namespace

    bool node_pointer(const std::string &pointer, uint32_t &node, AnimationPath &path)
    {
        constexpr std::string_view kPrefix = "/nodes/";
        const std::string_view text = pointer;
        if (!text.starts_with(kPrefix))
        {
            return false;
        }
        const size_t digits_end = text.find('/', kPrefix.size());
        if (digits_end == std::string_view::npos)
        {
            return false;
        }
        const std::string_view digits = text.substr(kPrefix.size(), digits_end - kPrefix.size());
        if (digits.empty() || (digits.size() > 1 && digits[0] == '0') ||
            digits.find_first_not_of("0123456789") != std::string_view::npos)
        {
            return false;
        }
        // Saturates past uint32_t, which the range check then rejects.
        const uint64_t index = std::accumulate(
            digits.begin(), digits.end(), uint64_t{ 0 }, [](uint64_t value, char digit)
            { return std::min((value * 10) + static_cast<uint64_t>(digit - '0'), uint64_t{ UINT32_MAX } + 1); }
        );
        const std::string_view property = text.substr(digits_end + 1);
        if (property == "translation")
        {
            path = AnimationPath::Translation;
        }
        else if (property == "rotation")
        {
            path = AnimationPath::Rotation;
        }
        else if (property == "scale")
        {
            path = AnimationPath::Scale;
        }
        else if (property == "weights")
        {
            path = AnimationPath::Weights;
        }
        else
        {
            return false;
        }
        node = index > UINT32_MAX ? NONE : static_cast<uint32_t>(index);
        return true;
    }

    std::string validate(const Scene &scene)
    {
        return Checker(scene).run();
    }
} // namespace scene

#include "src/import/formats/assimp_hierarchy.h"

#include "src/import/formats/assimp_scan.h"
#include "src/platform/path.h"
#include "src/platform/stack_thread.h"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <filesystem>
#include <functional>
#include <ios>
#include <istream>
#include <limits>
#include <map>
#include <optional>
#include <set>
#include <sstream>
#include <string>
#include <string_view>
#include <system_error>
#include <utility>
#include <vector>

namespace importer::assimp
{
    namespace
    {
        // The deepest tree accepted fills at most half the load stack at LEVEL_BYTES a level.
        // Collada takes the most: 1.2 KiB a level in GCC Release builds, 32-bit and 64-bit, and
        // 2.9 KiB in a Debug build with ASan. The rest is room for other compilers.
        constexpr size_t MAX_LEVELS = 2048;
        constexpr size_t LEVEL_BYTES = 4096;
        static_assert(MAX_LEVELS * LEVEL_BYTES * 2 <= platform::LOAD_STACK_BYTES);

        // A copy of a node with a small mesh takes about 3 KB until the scene is drawn, so this
        // many take 1.5 GB.
        constexpr uint64_t MAX_COPIES = uint64_t{ 1 } << 19U;

        // Each X3D file that inlines another stays open while Assimp reads that one, and Windows
        // allows 512 open files.
        constexpr size_t MAX_INLINES = 64;

        constexpr uint32_t NO_VERTEX = std::numeric_limits<uint32_t>::max();

        uint64_t saturating_add(uint64_t a, uint64_t b) noexcept
        {
            return a > std::numeric_limits<uint64_t>::max() - b ? std::numeric_limits<uint64_t>::max() : a + b;
        }

        // One tag of a document as the walks see it.
        struct Tag
        {
            std::string_view name;
            bool closing = false;
            bool empty = false;
        };

        bool parse_tag(const std::string &tag, Tag &out)
        {
            return xml_tag(tag, out.name, out.closing, out.empty);
        }

        // atoi as Assimp's 3MF reader applies it, without its undefined overflow.
        int leading_number(const std::string &text)
        {
            return static_cast<int>(std::strtol(text.c_str(), nullptr, 10));
        }

        bool is_scene_node(const Tag &tag)
        {
            return tag.name == "node" || tag.name == "visual_scene";
        }

        // Calls `visit` with each tag after the <COLLADA> document element and the count of scene
        // nodes open around it, until the document element closes. False when the document is
        // not Collada or its markup is malformed.
        bool walk_collada(std::istream &in, const std::function<void(const std::string &, const Tag &, size_t)> &visit)
        {
            std::string tag;
            if (next_xml_tag(in, tag) != 1 || !opens_element(tag, "COLLADA") || tag[tag.size() - 2] == '/')
            {
                return false;
            }
            std::vector<bool> open; // each open element: whether it is a scene node
            size_t open_nodes = 0;
            for (;;)
            {
                Tag parsed;
                if (next_xml_tag(in, tag) != 1 || !parse_tag(tag, parsed))
                {
                    return false;
                }
                if (parsed.closing)
                {
                    if (open.empty())
                    {
                        return true;
                    }
                    if (open.back())
                    {
                        open_nodes--;
                    }
                    open.pop_back();
                    continue;
                }
                visit(tag, parsed, open_nodes);
                if (!parsed.empty)
                {
                    const bool scene_node = is_scene_node(parsed);
                    open.push_back(scene_node);
                    if (scene_node)
                    {
                        open_nodes++;
                    }
                }
            }
        }

        // The key an <instance_node> inside a scene node names, which Assimp resolves to the
        // node or visual scene with that id, else to one with that name.
        std::optional<std::string> instance_key(const std::string &tag, const Tag &parsed, size_t open_nodes)
        {
            if (parsed.name != "instance_node" || open_nodes == 0)
            {
                return std::nullopt;
            }
            std::optional<std::string> url = xml_attribute(tag, "url");
            if (!url || !url->starts_with('#'))
            {
                return std::nullopt;
            }
            return url->substr(1);
        }

        // What a key may resolve to. Assimp first looks for the id among the visual scenes and
        // the nodes directly in a <library_nodes>, and only without one of those for the id or name of any node.
        struct KeyTargets
        {
            uint32_t choice = NO_VERTEX;
            std::vector<uint32_t> library;
            std::vector<uint32_t> others;
        };

        // A scene node has edges to its children and to a choice per key it references, which has
        // edges to every node the key may resolve to. Assimp leaves a missing id or name empty and
        // names a visual scene without one "Scene".
        HierarchyExtent collada_references(std::istream &in, const std::set<std::string> &referenced)
        {
            NodeGraph graph;
            std::map<std::string, KeyTargets, std::less<>> keys;
            for (const std::string &key : referenced)
            {
                keys[key].choice = graph.add_choice();
            }
            std::vector<uint32_t> open; // the open scene nodes' vertices
            const bool read = walk_collada(
                in,
                [&](const std::string &tag, const Tag &parsed, size_t open_nodes)
                {
                    // Drops the scene nodes that closed since the previous tag.
                    open.resize(open_nodes);
                    if (const std::optional<std::string> key = instance_key(tag, parsed, open_nodes))
                    {
                        graph.add_reference(open.back(), keys.at(*key).choice);
                    }
                    if (!is_scene_node(parsed))
                    {
                        return;
                    }
                    const uint32_t vertex = graph.add_node();
                    if (!open.empty())
                    {
                        graph.add_edge(open.back(), vertex);
                    }
                    const bool visual_scene = parsed.name == "visual_scene";
                    if (const auto id = keys.find(xml_attribute(tag, "id").value_or("")); id != keys.end())
                    {
                        (open.empty() ? id->second.library : id->second.others).push_back(vertex);
                    }
                    if (const auto name = keys.find(xml_attribute(tag, "name").value_or(visual_scene ? "Scene" : ""));
                        name != keys.end())
                    {
                        name->second.others.push_back(vertex);
                    }
                    if (!parsed.empty)
                    {
                        open.push_back(vertex);
                    }
                }
            );
            if (!read)
            {
                return {};
            }
            for (const auto &[key, targets] : keys)
            {
                for (const uint32_t target : targets.library.empty() ? targets.others : targets.library)
                {
                    graph.add_edge(targets.choice, target);
                }
            }
            return graph.extent();
        }
    } // namespace

    uint32_t NodeGraph::add_vertex(bool node)
    {
        node_.push_back(node ? 1 : 0);
        return static_cast<uint32_t>(node_.size() - 1);
    }

    uint32_t NodeGraph::add_node(bool stated)
    {
        stated_ += stated ? 1 : 0;
        return add_vertex(true);
    }

    uint32_t NodeGraph::add_choice()
    {
        return add_vertex(false);
    }

    void NodeGraph::add_edge(uint32_t from, uint32_t to)
    {
        edges_.emplace_back(from, to);
    }

    void NodeGraph::add_reference(uint32_t from, uint32_t to, bool stated)
    {
        stated_ += stated ? 1 : 0;
        add_edge(from, to);
    }

    HierarchyExtent NodeGraph::extent() const
    {
        // Adjacency in compressed rows.
        const size_t vertices = node_.size();
        std::vector<size_t> first(vertices + 1, 0);
        for (const auto &edge : edges_)
        {
            first[edge.first + size_t{ 1 }]++;
        }
        for (size_t v = 0; v < vertices; ++v)
        {
            first[v + 1] += first[v];
        }
        std::vector<uint32_t> targets(edges_.size());
        std::vector<size_t> fill(first.begin(), first.end() - 1);
        for (const auto &edge : edges_)
        {
            targets[fill[edge.first]++] = edge.second;
        }

        // Depth-first, without recursion: a vertex reached again while it is on the stack closes
        // a cycle.
        enum class State : uint8_t
        {
            New,
            Open,
            Done,
        };
        std::vector<State> state(vertices, State::New);
        std::vector<size_t> levels(vertices, 0);
        std::vector<uint64_t> built(vertices, 0);       // nodes Assimp makes for the vertex
        std::vector<std::pair<uint32_t, size_t>> stack; // vertex, next edge
        HierarchyExtent out;
        for (uint32_t root = 0; root < vertices; ++root)
        {
            if (state[root] != State::New)
            {
                continue;
            }
            state[root] = State::Open;
            stack.emplace_back(root, first[root]);
            while (!stack.empty())
            {
                auto &[vertex, edge] = stack.back();
                if (edge < first[vertex + size_t{ 1 }])
                {
                    const uint32_t next = targets[edge++];
                    if (state[next] == State::Open)
                    {
                        return { .levels = 0, .copies = 0, .cycle = true };
                    }
                    if (state[next] == State::New)
                    {
                        state[next] = State::Open;
                        stack.emplace_back(next, first[next]);
                    }
                    continue;
                }
                const bool node = node_[vertex] != 0;
                size_t below = 0;
                uint64_t count = 0;
                for (size_t e = first[vertex]; e < first[vertex + size_t{ 1 }]; ++e)
                {
                    below = std::max(below, levels[targets[e]]);
                    count = node ? saturating_add(count, built[targets[e]]) : std::max(count, built[targets[e]]);
                }
                levels[vertex] = below + (node ? 1 : 0);
                built[vertex] = node ? saturating_add(count, 1) : count;
                out.levels = std::max(out.levels, levels[vertex]);
                out.copies = std::max(out.copies, built[vertex] - std::min(built[vertex], stated_));
                state[vertex] = State::Done;
                stack.pop_back();
            }
        }
        return out;
    }

    std::string hierarchy_error(const HierarchyExtent &extent, const std::string &format, const std::string &path)
    {
        if (extent.cycle)
        {
            return format + " nodes in '" + path + "' instance each other in a cycle";
        }
        if (extent.levels > MAX_LEVELS)
        {
            return format + " node hierarchy in '" + path + "' is " + std::to_string(extent.levels) +
                   " levels deep, past the supported maximum of " + std::to_string(MAX_LEVELS);
        }
        if (extent.copies > MAX_COPIES)
        {
            return format + " instances in '" + path + "' make " + std::to_string(extent.copies) +
                   " copies of nodes, past the supported maximum of " + std::to_string(MAX_COPIES);
        }
        return {};
    }

    HierarchyExtent
    document_hierarchy(const std::function<HierarchyExtent(std::istream &)> &hierarchy, Document &document)
    {
        std::istream &in = document.text();
        std::string head(4, '\0');
        in.read(head.data(), static_cast<std::streamsize>(head.size()));
        head.resize(static_cast<size_t>(in.gcount()));
        if (!is_wide_xml(head))
        {
            return hierarchy(document.text());
        }
        std::ostringstream bytes;
        bytes << document.text().rdbuf();
        std::string text = std::move(bytes).str();
        make_utf8(text);
        std::istringstream utf8(std::move(text));
        return hierarchy(utf8);
    }

    HierarchyExtent collada_hierarchy(std::istream &in)
    {
        std::set<std::string> referenced;
        size_t nesting = 0;
        const bool read = walk_collada(
            in,
            [&](const std::string &tag, const Tag &parsed, size_t open_nodes)
            {
                if (std::optional<std::string> key = instance_key(tag, parsed, open_nodes))
                {
                    referenced.insert(std::move(*key));
                }
                nesting = std::max(nesting, open_nodes + (is_scene_node(parsed) ? 1 : 0));
            }
        );
        if (!read || referenced.empty())
        {
            return { .levels = read ? nesting : 0, .copies = 0, .cycle = false };
        }
        in.clear();
        in.seekg(0);
        return collada_references(in, referenced);
    }

    std::filesystem::path x3d_path(const std::string &path)
    {
        std::error_code failed;
        return std::filesystem::absolute(platform::utf8_path(path), failed).lexically_normal();
    }

    namespace
    {
        // The first string of an X3D string list, as Assimp's reader takes it.
        std::string first_string(const std::string &list)
        {
            const size_t begin = list.find_first_not_of(" \t\r\n,");
            if (begin == std::string::npos)
            {
                return {};
            }
            if (list[begin] != '"')
            {
                return list.substr(begin, list.find_first_of(" \t\r\n", begin) - begin);
            }
            std::string out;
            for (size_t i = begin + 1; i < list.size() && list[i] != '"'; ++i)
            {
                if (list[i] == '\\' && i + 1 < list.size() && (list[i + 1] == '"' || list[i + 1] == '\\'))
                {
                    ++i;
                }
                out.push_back(list[i]);
            }
            return out;
        }

        class X3dReader
        {
          public:
            X3dFiles read(Document &model)
            {
                const std::filesystem::path path = x3d_path(model.path());
                const bool read = read_file(model, path, Open{});
                out_.readable.insert(path);
                if (read || repeated_ > MAX_COPIES)
                {
                    out_.extent = graph_.extent();
                    out_.extent.copies = std::max(out_.extent.copies, repeated_);
                }
                return std::move(out_);
            }

          private:
            struct Open
            {
                uint32_t vertex = NO_VERTEX;
                bool grouping = false; // its children are scene nodes
                bool metadata = false; // its children are metadata
                uint32_t scope = 0;    // the first vertex a USE inside it can name
            };

            // What a file states about its nodes, whose tree hangs from `parent`. False when Assimp
            // may not read it.
            bool read_file(Document &document, const std::filesystem::path &path, const Open &parent)
            {
                const bool first = seen_.insert(path).second;
                bool holds_x3d = false;
                depth_++;
                (void)document_hierarchy(
                    [&](std::istream &in)
                    {
                        holds_x3d = read_nodes(in, path.parent_path(), parent, first);
                        return HierarchyExtent{};
                    },
                    document
                );
                depth_--;
                return holds_x3d;
            }

            void read_inline(const std::string &tag, const std::filesystem::path &folder, const Open &node)
            {
                const std::string load = xml_attribute(tag, "load").value_or("true");
                const std::string url = first_string(xml_attribute(tag, "url").value_or(""));
                if (load.empty() || std::string_view("1tTyY").find(load[0]) == std::string_view::npos || url.empty())
                {
                    return;
                }
                const std::string file = platform::path_utf8(folder) + "/" + url;
                if (depth_ > MAX_INLINES)
                {
                    out_.error = "X3D files inline each other more than " + std::to_string(MAX_INLINES) +
                                 " deep, ending at '" + file + "'";
                    return;
                }
                const std::filesystem::path path = x3d_path(file);
                Document document(platform::path_utf8(path));
                if (read_file(document, path, node))
                {
                    out_.readable.insert(path);
                }
            }

            // False for a document of another format or malformed markup.
            bool read_nodes(std::istream &in, const std::filesystem::path &folder, const Open &outer, bool first)
            {
                bool x3d = false;
                std::vector<Open> open;
                std::string tag;
                while (out_.error.empty() && repeated_ <= MAX_COPIES)
                {
                    const int result = next_xml_tag(in, tag);
                    if (result == 0)
                    {
                        return x3d;
                    }
                    Tag parsed;
                    if (result < 0 || !parse_tag(tag, parsed))
                    {
                        return false;
                    }
                    if (parsed.closing)
                    {
                        if (open.empty())
                        {
                            return false;
                        }
                        open.pop_back();
                        continue;
                    }
                    if (parsed.name == "X3D")
                    {
                        x3d = true;
                        if (!parsed.empty)
                        {
                            open.push_back(outer);
                        }
                        continue;
                    }
                    const Open element = read_node(tag, parsed, open.empty() ? Open{} : open.back(), folder, first);
                    if (!parsed.empty)
                    {
                        open.push_back(element);
                    }
                }
                return false;
            }

            Open read_node(
                const std::string &tag,
                const Tag &parsed,
                const Open &parent,
                const std::filesystem::path &folder,
                bool first
            )
            {
                Open element;
                element.scope = parent.scope;
                const bool scene = parsed.name == "Scene";
                const bool inlined = parsed.name == "Inline";
                const bool isolated = scene || inlined || parsed.name == "StaticGroup";
                const bool group =
                    isolated || parsed.name == "Group" || parsed.name == "Transform" || parsed.name == "Switch";
                // Assimp nests metadata by recursion too, under any node that takes it.
                const bool metadata = parsed.name.starts_with("Metadata");
                const bool scene_node = scene || ((group || parsed.name == "Shape") && parent.grouping);
                if (!scene_node && !metadata)
                {
                    return element;
                }
                repeated_ += first ? 0 : 1;
                const std::string kind = group ? "Group" : std::string(parsed.name);
                // The scene of an inlined file is a child of the Inline.
                const bool child = scene ? parent.vertex != NO_VERTEX : (metadata ? parent.metadata : parent.grouping);
                const std::string use = scene ? std::string() : xml_attribute(tag, "USE").value_or("");
                if (!use.empty())
                {
                    const auto found = defined_.find({ kind, use });
                    if (child && found != defined_.end())
                    {
                        const auto named = std::ranges::lower_bound(found->second, parent.scope);
                        if (named != found->second.end())
                        {
                            graph_.add_reference(parent.vertex, *named, first);
                        }
                    }
                    return element;
                }
                element.vertex = graph_.add_node(first);
                element.grouping = group && !inlined;
                element.metadata = metadata;
                if (isolated)
                {
                    element.scope = element.vertex;
                }
                if (child)
                {
                    graph_.add_edge(parent.vertex, element.vertex);
                }
                if (const std::string def = scene ? std::string() : xml_attribute(tag, "DEF").value_or("");
                    !def.empty())
                {
                    defined_[{ kind, def }].push_back(element.vertex);
                }
                if (inlined)
                {
                    read_inline(tag, folder, element);
                }
                return element;
            }

            X3dFiles out_;
            NodeGraph graph_;
            // The nodes with a DEF by kind and name, in document order. Assimp looks a USE up among
            // the nodes of its kind read so far inside the innermost open static node and takes the
            // first. Every grouping node is of one kind.
            std::map<std::pair<std::string, std::string>, std::vector<uint32_t>> defined_;
            std::set<std::filesystem::path> seen_;
            size_t depth_ = 0;
            uint64_t repeated_ = 0; // nodes and references of files read again
        };
    } // namespace

    X3dFiles x3d_files(Document &model)
    {
        return X3dReader().read(model);
    }

    void AmfHierarchy::read_tag(const std::string &tag)
    {
        if (opens_element(tag, "object"))
        {
            objects_.push_back(xml_attribute(tag, "id").value_or(""));
        }
        else if (opens_element(tag, "constellation"))
        {
            constellations_.push_back({ xml_attribute(tag, "id").value_or(""), {} });
        }
        else if (opens_element(tag, "instance") && !constellations_.empty())
        {
            constellations_.back().instances.push_back(xml_attribute(tag, "objectid").value_or(""));
        }
    }

    // Assimp builds every object, then the constellations in order. An instance is a node that holds
    // a copy of the first one built so far with the id it names, so no cycle can form.
    HierarchyExtent AmfHierarchy::extent() const
    {
        if (constellations_.empty())
        {
            return {};
        }
        NodeGraph graph;
        const uint32_t root = graph.add_node();
        std::map<std::string, uint32_t> built;
        for (const std::string &id : objects_)
        {
            const uint32_t object = graph.add_node();
            graph.add_edge(root, object);
            built.emplace(id, object);
        }
        for (const Constellation &constellation : constellations_)
        {
            const uint32_t vertex = graph.add_node();
            graph.add_edge(root, vertex);
            for (const std::string &id : constellation.instances)
            {
                const uint32_t instance = graph.add_node();
                graph.add_edge(vertex, instance);
                if (const auto found = built.find(id); found != built.end())
                {
                    graph.add_reference(instance, found->second);
                }
            }
            built.emplace(constellation.id, vertex);
        }
        return graph.extent();
    }

    HierarchyExtent
    three_mf_hierarchy(const std::string &root, const std::function<std::string(const std::string &)> &read_part)
    {
        struct Reference
        {
            uint32_t from = 0;
            std::string part;
            int object = 0;
        };
        NodeGraph graph;
        const uint32_t build = graph.add_node();
        std::map<std::pair<std::string, int>, uint32_t> objects; // the first of an id counts
        std::vector<Reference> references;
        const auto read = [&](const std::string &part, std::set<std::string> &named)
        {
            std::istringstream in(read_part(part));
            uint32_t object = NO_VERTEX;
            std::string tag;
            while (next_xml_tag(in, tag) == 1)
            {
                if (opens_element(tag, "object"))
                {
                    object = graph.add_node();
                    if (const std::optional<std::string> id = xml_attribute(tag, "id"))
                    {
                        objects.emplace(std::pair{ part, leading_number(*id) }, object);
                    }
                    continue;
                }
                if (tag.starts_with("</object"))
                {
                    object = NO_VERTEX;
                    continue;
                }
                const bool item = opens_element(tag, "item") && part == root;
                if (!item && (object == NO_VERTEX || !opens_element(tag, "component")))
                {
                    continue;
                }
                // The production extension's p:path names another part.
                std::string target = xml_attribute(tag, "p:path").value_or(part);
                target.erase(0, std::min(target.find_first_not_of('/'), target.size()));
                named.insert(target);
                references.push_back({ item ? build : object, std::move(target),
                                       leading_number(xml_attribute(tag, "objectid").value_or("")) });
            }
        };
        // Assimp reads the root part and the parts it names. A part those name in turn is only
        // there when the root part names it as well.
        std::set<std::string> named;
        std::set<std::string> ignored;
        read(root, named);
        for (const std::string &part : named)
        {
            if (part != root)
            {
                read(part, ignored);
            }
        }
        for (const Reference &reference : references)
        {
            if (const auto found = objects.find({ reference.part, reference.object }); found != objects.end())
            {
                graph.add_reference(reference.from, found->second);
            }
        }
        return graph.extent();
    }
} // namespace importer::assimp

#include "tests/test.h"

#include "src/import/formats/assimp_hierarchy.h"

#include <cstddef>
#include <cstdint>
#include <limits>
#include <map>
#include <sstream>
#include <string>
#include <vector>

namespace
{
    using importer::assimp::HierarchyExtent;
    using importer::assimp::NodeGraph;

    constexpr size_t MAX_LEVELS = 2048;

    std::string error_of(const HierarchyExtent &extent)
    {
        return importer::assimp::hierarchy_error(extent, "X", "f");
    }

    HierarchyExtent collada(const std::string &library)
    {
        std::istringstream in(
            "<COLLADA><library_nodes>" + library +
            "</library_nodes><library_visual_scenes><visual_scene id=\"s\"><instance_node url=\"#n0\"/></visual_scene>"
            "</library_visual_scenes></COLLADA>"
        );
        return importer::assimp::collada_hierarchy(in);
    }

    HierarchyExtent x3d(const std::string &scene)
    {
        std::istringstream in("<?xml version=\"1.0\"?><X3D><head/><Scene>" + scene + "</Scene></X3D>");
        return importer::assimp::x3d_hierarchy(in);
    }

    // Each part holds its resources, then its <build> if it has one.
    HierarchyExtent three_mf(const std::map<std::string, std::string> &parts)
    {
        const auto model = [&parts](const std::string &name)
        {
            const auto part = parts.find(name);
            if (part == parts.end())
            {
                return std::string();
            }
            std::string text = "<model><resources>" + part->second + "</model>";
            const size_t build = text.find("<build>");
            text.insert(build == std::string::npos ? text.rfind("</model>") : build, "</resources>");
            return text;
        };
        return importer::assimp::three_mf_hierarchy("3D/root.model", model);
    }

    std::string object(int id, const std::string &components)
    {
        return "<object id=\"" + std::to_string(id) + "\"><components>" + components + "</components></object>";
    }

    std::string component(int id, const std::string &path = "")
    {
        return "<component objectid=\"" + std::to_string(id) + "\"" +
               (path.empty() ? std::string() : " p:path=\"" + path + "\"") + "/>";
    }
} // namespace

TEST(assimp_hierarchy, graph_counts_levels_and_copies)
{
    NodeGraph graph;
    const uint32_t root = graph.add_node();
    const uint32_t shared = graph.add_node();
    const uint32_t leaf = graph.add_node();
    graph.add_edge(shared, leaf);
    ASSERT_EQ(graph.extent().levels, size_t{ 2 });
    // Each reference stands for the one node it brings, so only the leaf below it is a copy.
    for (int i = 0; i < 10; i++)
    {
        graph.add_reference(root, shared);
    }
    const HierarchyExtent extent = graph.extent();
    ASSERT_EQ(extent.levels, size_t{ 3 });
    ASSERT_EQ(extent.copies, uint64_t{ (1 + (10 * 2)) - (3 + 10) });
    ASSERT_FALSE(extent.cycle);

    graph.add_reference(leaf, shared);
    ASSERT_TRUE(graph.extent().cycle);
    ASSERT_TRUE(error_of(graph.extent()) == "X nodes in 'f' instance each other in a cycle");
}

TEST(assimp_hierarchy, choice_takes_its_largest_target)
{
    NodeGraph graph;
    const uint32_t root = graph.add_node();
    const uint32_t choice = graph.add_choice();
    graph.add_reference(root, choice);
    graph.add_edge(choice, graph.add_node());
    const uint32_t parent = graph.add_node();
    graph.add_edge(parent, graph.add_node());
    graph.add_edge(choice, parent);
    ASSERT_EQ(graph.extent().levels, size_t{ 3 });
    ASSERT_EQ(graph.extent().copies, uint64_t{ 0 });
}

TEST(assimp_hierarchy, doubling_past_the_counter_saturates)
{
    NodeGraph graph;
    uint32_t below = graph.add_node();
    for (int i = 0; i < 100; i++)
    {
        const uint32_t vertex = graph.add_node();
        graph.add_reference(vertex, below);
        graph.add_reference(vertex, below);
        below = vertex;
    }
    const HierarchyExtent extent = graph.extent();
    ASSERT_EQ(extent.levels, size_t{ 101 });
    ASSERT_TRUE(extent.copies > std::numeric_limits<uint64_t>::max() / 2);
    ASSERT_TRUE(error_of(extent).find("copies of nodes, past the supported maximum of 524288") != std::string::npos);
}

TEST(assimp_hierarchy, collada_doubling)
{
    const auto levels = [](int count)
    {
        std::string out;
        for (int i = 0; i < count; i++)
        {
            const std::string instance = "<instance_node url=\"#n" + std::to_string(i + 1) + "\"/>";
            out.append("<node id=\"n").append(std::to_string(i)).append("\">");
            out.append(instance).append(instance).append("</node>");
        }
        return out + "<node id=\"n" + std::to_string(count) + "\"/>";
    };
    ASSERT_TRUE(error_of(collada(levels(12))).empty());
    ASSERT_EQ(collada(levels(12)).levels, size_t{ 14 });
    ASSERT_TRUE(error_of(collada(levels(30))).starts_with("X instances in 'f' make "));
}

// Assimp looks for the id in the library before it looks at any name, so a node may be called what
// the node it instances has for an id.
TEST(assimp_hierarchy, collada_ids_come_before_names)
{
    const std::string named = R"(<node id="a" name="n0"><instance_node url="#n0"/></node>)";
    ASSERT_FALSE(collada(R"(<node id="n0"/>)" + named).cycle);
    ASSERT_TRUE(collada(named + R"(<node id="b"><instance_node url="#a"/></node>)").cycle);
}

// Assimp skips scene nodes that stand anywhere but in a library, a scene or another node.
TEST(assimp_hierarchy, collada_nodes_out_of_place)
{
    const std::string loop = R"(<node id="n0"><instance_node url="#n0"/></node>)";
    ASSERT_TRUE(collada(R"(<extra><technique><node id="n0"/></technique></extra>)" + loop).cycle);
    ASSERT_TRUE(collada(R"(<visual_scene id="n0"/>)" + loop).cycle);
    ASSERT_FALSE(collada(R"(<node id="n0"><extra><instance_node url="#n0"/></extra></node>)").cycle);
    std::istringstream other_first(
        "<x><y/></x><COLLADA><library_visual_scenes><visual_scene id=\"s\"><instance_node url=\"#s\"/>"
        "</visual_scene></library_visual_scenes></COLLADA>"
    );
    ASSERT_TRUE(importer::assimp::collada_hierarchy(other_first).cycle);
}

// pugixml ends the document at the NUL.
TEST(assimp_hierarchy, x3d_before_a_nul)
{
    std::string text = R"(<X3D><Scene><Group DEF="a"><Group USE="a"/></Group></Scene></X3D>)";
    text += '\0';
    std::istringstream in(text + "<");
    ASSERT_TRUE(importer::assimp::x3d_hierarchy(in).cycle);
}

TEST(assimp_hierarchy, x3d_uses)
{
    const std::string shape = "<Shape><Box/></Shape>";
    ASSERT_TRUE(x3d(R"(<Group DEF="a">)" + shape + R"(<Group USE="a"/></Group>)").cycle);
    ASSERT_TRUE(x3d(R"(<Transform DEF="a"><Switch><Group USE="a"/></Switch></Transform>)").cycle);
    ASSERT_TRUE(x3d(R"(<Shape><MetadataSet DEF="m"><MetadataSet USE="m"/></MetadataSet></Shape>)").cycle);
    // A name belongs to a kind of node, so this Shape is not the Group around it.
    ASSERT_FALSE(x3d(R"(<Shape DEF="a"/><Group DEF="a"><Shape USE="a"/></Group>)").cycle);
    // Inside a static node a USE sees only the nodes in it.
    ASSERT_FALSE(x3d(R"(<Group DEF="a"><StaticGroup><Group DEF="a"/><Group USE="a"/></StaticGroup></Group>)").cycle);
    // The first node of a name counts, not the innermost.
    ASSERT_FALSE(x3d(R"(<Group DEF="a"/><Group DEF="a"><Group USE="a"/></Group>)").cycle);

    std::string doubling = R"(<Group DEF="g0">)" + shape + "</Group>";
    for (int i = 1; i <= 30; i++)
    {
        const std::string use = "<Group USE=\"g" + std::to_string(i - 1) + "\"/>";
        doubling.append("<Group DEF=\"g").append(std::to_string(i)).append("\">");
        doubling.append(use).append(use).append("</Group>");
    }
    ASSERT_TRUE(error_of(x3d(doubling)).starts_with("X instances in 'f' make "));
}

TEST(assimp_hierarchy, x3d_nesting_depth)
{
    // `count` nested elements inside the Scene, which is a level of its own when they are groups.
    const auto nested = [](const std::string &name, size_t count)
    {
        std::string out;
        for (size_t i = 0; i < count; i++)
        {
            out += "<" + name + ">";
        }
        for (size_t i = 0; i < count; i++)
        {
            out += "</" + name + ">";
        }
        return out;
    };
    ASSERT_TRUE(error_of(x3d(nested("Group", MAX_LEVELS - 1))).empty());
    ASSERT_TRUE(
        error_of(x3d(nested("Transform", MAX_LEVELS))) ==
        "X node hierarchy in 'f' is 2049 levels deep, past the supported maximum of 2048"
    );
    ASSERT_FALSE(error_of(x3d(nested("MetadataFloat", MAX_LEVELS + 1))).empty());
    // Assimp skips a node it does not know with everything in it.
    ASSERT_TRUE(error_of(x3d("<Anchor>" + nested("Group", MAX_LEVELS + 1) + "</Anchor>")).empty());
}

TEST(assimp_hierarchy, three_mf_components)
{
    const std::string leaf = "<object id=\"1\"><mesh/></object>";
    const std::string build = "<build><item objectid=\"2\"/></build>";
    ASSERT_TRUE(three_mf({ { "3D/root.model", object(2, component(2)) + build } }).cycle);
    ASSERT_TRUE(three_mf({ { "3D/root.model", object(2, component(3)) + object(3, component(2)) + build } }).cycle);

    const HierarchyExtent pair =
        three_mf({ { "3D/root.model", leaf + object(2, component(1) + component(1)) + build } });
    ASSERT_FALSE(pair.cycle);
    ASSERT_EQ(pair.levels, size_t{ 3 });
    ASSERT_EQ(pair.copies, uint64_t{ 0 });

    // One line for each item is what the file states, however many there are.
    std::string items = "<build>";
    for (int i = 0; i < 300000; i++)
    {
        items += R"(<item objectid="1"/>)";
    }
    ASSERT_EQ(three_mf({ { "3D/root.model", leaf + items + "</build>" } }).copies, uint64_t{ 0 });

    std::string doubling = leaf;
    for (int i = 2; i <= 31; i++)
    {
        doubling += object(i, component(i - 1) + component(i - 1));
    }
    ASSERT_TRUE(error_of(three_mf({ { "3D/root.model", doubling + "<build><item objectid=\"31\"/></build>" } })
    ).starts_with("X instances in 'f' make "));
}

// Assimp reads objects in <resources> only, and an empty path names the same part.
TEST(assimp_hierarchy, three_mf_decoys)
{
    const std::string build = "<build><item objectid=\"2\"/></build>";
    const std::string loop = object(2, component(2));
    ASSERT_TRUE(three_mf({ { "3D/root.model", "<metadata>" + object(2, "") + "</metadata>" + loop + build } }).cycle);
    const std::string empty_path = R"(<component objectid="2" p:path="/"/>)";
    ASSERT_TRUE(three_mf({ { "3D/root.model", object(2, empty_path) + build } }).cycle);
}

// The production extension names objects in other parts, with or without the leading slash. A
// component without a path stays in its own part.
TEST(assimp_hierarchy, three_mf_components_across_parts)
{
    const std::string build = R"(<build><item objectid="2" p:path="/3D/a.model"/></build>)";
    ASSERT_TRUE(three_mf({ { "3D/root.model", build }, { "3D/a.model", object(2, component(2)) } }).cycle);
    ASSERT_TRUE(three_mf({ { "3D/root.model", object(2, component(5, "/3D/a.model")) + build },
                           { "3D/a.model", object(5, component(2, "3D/root.model")) } }
    ).cycle);
    // Object 2 of each part is another object.
    const HierarchyExtent chain = three_mf({ { "3D/root.model", object(2, component(2, "/3D/a.model")) + build },
                                             { "3D/a.model", object(2, component(3)) + object(3, "") } });
    ASSERT_FALSE(chain.cycle);
    ASSERT_EQ(chain.levels, size_t{ 3 });
    // Assimp reads no part that only another part names.
    ASSERT_FALSE(three_mf({ { "3D/root.model", build },
                            { "3D/a.model", object(2, component(2, "/3D/b.model")) },
                            { "3D/b.model", object(2, component(2)) } }
    ).cycle);
}

TEST(assimp_hierarchy, amf_constellations)
{
    // `ignored` stands where Assimp reads no objects.
    const auto read = [](int levels, const std::vector<std::string> &ignored = {})
    {
        importer::assimp::AmfHierarchy hierarchy;
        hierarchy.read_tag("<amf>");
        hierarchy.read_tag("<metadata>");
        for (const std::string &tag : ignored)
        {
            hierarchy.read_tag(tag);
        }
        hierarchy.read_tag("</metadata>");
        hierarchy.read_tag(R"(<object id="0"/>)");
        for (int i = 1; i <= levels; i++)
        {
            const std::string instance = "<instance objectid=\"" + std::to_string(i - 1) + "\"/>";
            hierarchy.read_tag("<constellation id=\"" + std::to_string(i) + "\">");
            hierarchy.read_tag(instance);
            hierarchy.read_tag(instance);
            hierarchy.read_tag("</constellation>");
        }
        return hierarchy.extent();
    };
    // The root, then a transform and a copy for each instance level.
    ASSERT_EQ(read(1).levels, size_t{ 4 });
    ASSERT_TRUE(error_of(read(10)).empty());
    ASSERT_TRUE(error_of(read(30)).starts_with("X instances in 'f' make "));
    ASSERT_EQ(read(20, { R"(<object id="19"/>)" }).copies, read(20).copies);
}

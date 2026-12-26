#pragma once

#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <functional>
#include <iosfwd>
#include <set>
#include <string>
#include <utility>
#include <vector>

namespace importer::assimp
{
    class Document;

    // Assimp builds its node tree by recursion and copies a node wherever the file references it,
    // without a limit. A few lines of text can state a cycle, or double the tree at every level.

    // What the tree of a file comes to.
    struct HierarchyExtent
    {
        size_t levels = 0;   // the longest chain of nodes
        uint64_t copies = 0; // nodes made beyond one for each node and reference; saturates
        bool cycle = false;  // a node reaches itself, and the other fields are 0
    };

    // The nodes a file states and what each one contains or references.
    class NodeGraph
    {
      public:
        // `stated` is false for what a file states that was read before, which makes it a copy.
        [[nodiscard]] uint32_t add_node(bool stated = true);
        // Stands for one of the nodes its edges lead to, for a reference that may resolve to
        // several. It adds no level and no copy of its own.
        [[nodiscard]] uint32_t add_choice();
        void add_edge(uint32_t from, uint32_t to);
        // An edge the file states with an element of its own.
        void add_reference(uint32_t from, uint32_t to, bool stated = true);

        [[nodiscard]] HierarchyExtent extent() const;

      private:
        [[nodiscard]] uint32_t add_vertex(bool node);

        std::vector<uint8_t> node_; // by vertex; 0 for a choice
        std::vector<std::pair<uint32_t, uint32_t>> edges_;
        uint64_t stated_ = 0; // nodes and references
    };

    // Why Assimp may not read the file at `path`, or nothing. `format` starts the message.
    [[nodiscard]] std::string
    hierarchy_error(const HierarchyExtent &extent, const std::string &format, const std::string &path);

    // What `hierarchy` reads from the document, as UTF-8 text.
    [[nodiscard]] HierarchyExtent
    document_hierarchy(const std::function<HierarchyExtent(std::istream &)> &hierarchy, Document &document);

    // Reads the document in `in`, which must be seekable, the way Assimp resolves its
    // references. All fields are 0 for a document of another format or malformed markup, which
    // Assimp reports itself.
    [[nodiscard]] HierarchyExtent collada_hierarchy(std::istream &in);

    // The files an X3D model is read from. Assimp opens a file as it meets the <Inline> that names
    // it, one inside the other.
    struct X3dFiles
    {
        HierarchyExtent extent; // of the tree all of them make together
        std::string error;      // why Assimp may not follow the <Inline> nodes, or empty
        // The model and the files it inlines that hold X3D, as x3d_path names them.
        std::set<std::filesystem::path> readable;
    };

    // One name for every way to write a path.
    [[nodiscard]] std::filesystem::path x3d_path(const std::string &path);

    [[nodiscard]] X3dFiles x3d_files(Document &model);

    // AMF constellations and their instances, from the tags of a document in order.
    class AmfHierarchy
    {
      public:
        void read_tag(const std::string &tag);
        [[nodiscard]] HierarchyExtent extent() const;

      private:
        struct Constellation
        {
            std::string id;
            std::vector<std::string> instances; // the id each one names
        };
        std::vector<std::string> objects_;
        std::vector<Constellation> constellations_;
    };

    // The build items and components of a 3MF package, whose root model part is named `root`.
    // `read_part` returns the text of a part, empty when the package has none of that name.
    [[nodiscard]] HierarchyExtent
    three_mf_hierarchy(const std::string &root, const std::function<std::string(const std::string &)> &read_part);
} // namespace importer::assimp

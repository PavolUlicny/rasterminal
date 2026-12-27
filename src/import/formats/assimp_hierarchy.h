#pragma once

#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <functional>
#include <iosfwd>
#include <map>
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
        uint64_t stated = 0; // nodes and references
        bool cycle = false;  // a node reaches itself, and the other fields are 0
    };

    // The nodes a file states and what each one contains or references.
    class NodeGraph
    {
      public:
        [[nodiscard]] uint32_t add_node();
        // Stands for one of the nodes its edges lead to, for a reference that may resolve to
        // several. It adds no level and no copy of its own.
        [[nodiscard]] uint32_t add_choice();
        void add_edge(uint32_t from, uint32_t to);
        // An edge the file states with an element of its own.
        void add_reference(uint32_t from, uint32_t to);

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
    [[nodiscard]] HierarchyExtent document_hierarchy(HierarchyExtent (*hierarchy)(std::istream &), Document &document);

    // Each reads the document in `in`, which must be seekable, the way Assimp resolves its
    // references. All fields are 0 for a document of another format, which Assimp reports itself.
    // Malformed markup gives 0 for Collada and what came before it for X3D.
    [[nodiscard]] HierarchyExtent collada_hierarchy(std::istream &in);
    [[nodiscard]] HierarchyExtent x3d_hierarchy(std::istream &in);

    // The tree that X3D <Inline> nodes assemble from several files, which Assimp opens as it meets
    // them, one inside the other.
    class X3dInlines
    {
      public:
        void enter() { levels_.push_back(0); }
        void leave() { levels_.pop_back(); }
        [[nodiscard]] bool inside() const { return !levels_.empty(); }

        // Counts the file at `path` as the innermost open one. Returns why Assimp may not read it,
        // or nothing. Each file is counted alone, so a USE that copies an Inline, or a node inside
        // the inlined file, is not multiplied by what that file holds.
        [[nodiscard]] std::string open(const std::string &path);

      private:
        std::map<std::filesystem::path, HierarchyExtent> files_;
        std::vector<size_t> levels_; // of each open file
        uint64_t copies_ = 0;
    };

    // AMF constellations and their instances, from the tags of a whole document in order.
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
        std::vector<std::string> open_; // the open elements, from the first <amf> on
        bool ended_ = false;            // that <amf> has closed
    };

    // The build items and components of a 3MF package, whose root model part is named `root`.
    // `read_part` returns the text of a part, empty when the package has none of that name.
    [[nodiscard]] HierarchyExtent
    three_mf_hierarchy(const std::string &root, const std::function<std::string(const std::string &)> &read_part);
} // namespace importer::assimp

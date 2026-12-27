#pragma once

#include <assimp/IOSystem.hpp>

#include <memory>

namespace importer::assimp
{
    class Document;

    // Gives Assimp the document's text under the path of its file, which Assimp's error messages
    // then name, and no other file. The document must outlive the result and every reader of it.
    [[nodiscard]] std::unique_ptr<Assimp::IOSystem> document_io(Document &document);

    // Reads files as Assimp does without an IOSystem set, and fails the import where X3D <Inline>
    // nodes would nest or multiply the scene past what the hierarchy checks accept in one file.
    [[nodiscard]] std::unique_ptr<Assimp::IOSystem> x3d_io();
} // namespace importer::assimp

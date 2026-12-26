#pragma once

#include <assimp/IOSystem.hpp>

#include <memory>

namespace importer
{
    class Diagnostics;
}

namespace importer::assimp
{
    class Document;
    struct X3dFiles;

    // Gives Assimp the document's text under the path of its file, which Assimp's error messages
    // then name, and no other file. The document must outlive the result and every reader of it.
    [[nodiscard]] std::unique_ptr<Assimp::IOSystem> document_io(Document &document);

    // Reads the files of an X3D model that `files` holds, and notes each other one an <Inline>
    // names. Both arguments must outlive the result.
    [[nodiscard]] std::unique_ptr<Assimp::IOSystem> x3d_io(const X3dFiles &files, Diagnostics &diagnostics);
} // namespace importer::assimp

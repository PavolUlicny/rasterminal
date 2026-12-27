#pragma once

#include <assimp/IOSystem.hpp>

#include <memory>

namespace importer::assimp
{
    class Document;

    // Gives Assimp the document's text under the path of its file, which Assimp's error messages
    // then name, and no other file. The document must outlive the result and every reader of it.
    [[nodiscard]] std::unique_ptr<Assimp::IOSystem> document_io(Document &document);
} // namespace importer::assimp

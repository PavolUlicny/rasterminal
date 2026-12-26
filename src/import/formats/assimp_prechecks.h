#pragma once

#include <optional>
#include <string>
#include <string_view>

namespace importer::assimp
{
    class Document;

    // The text the scans read for the file at `path`: the document Assimp picks from a zipped AMF
    // or a .zae archive, otherwise the file. nullopt with the reason in `error` for an archive
    // whose manifest names no document, where Assimp reads through a null pointer.
    [[nodiscard]] std::optional<Document>
    open_document(std::string_view extension, const std::string &path, std::string &error);

    // Checks a file before Assimp reads it, for importers that overflow, crash or loop on sizes
    // a file declares but does not hold, and for files Assimp reads but that hold no model.
    // `extension` is lowercase with its dot, two-part where Assimp registers one (".mesh.xml").
    // Returns an empty string when Assimp may read the file, otherwise the reason.
    [[nodiscard]] std::string precheck(std::string_view extension, Document &document);
} // namespace importer::assimp

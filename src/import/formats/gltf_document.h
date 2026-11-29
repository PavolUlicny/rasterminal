#pragma once

#include "src/import/context.h"

#include <cstdint>
#include <string>
#include <vector>

struct cgltf_data;

namespace importer::gltf
{
    // A parsed glTF file. Every buffer's `data` points into memory this object owns (the file
    // bytes for a GLB BIN chunk, a decoded data URI, an external file), with
    // cgltf_data_free_method_none, so freeing the cgltf data never frees them.
    class Document
    {
      public:
        Document() = default;
        ~Document();
        Document(const Document &) = delete;
        Document &operator=(const Document &) = delete;
        Document(Document &&other) noexcept;
        Document &operator=(Document &&other) noexcept;

        [[nodiscard]] cgltf_data *data() const noexcept { return data_; }

        // The file's bytes plus every buffer it loaded, which scales the import's zero-fill
        // budget.
        [[nodiscard]] uint64_t loaded_bytes() const noexcept;

        // Loads ctx.path: a GLB (by its magic) or a JSON glTF, then every buffer. False with
        // ctx.fail(reason) on malformed input or a missing buffer.
        [[nodiscard]] bool load(ImportContext &ctx);

      private:
        cgltf_data *data_ = nullptr;
        std::vector<uint8_t> file_;               // the file as read; cgltf's JSON points into it
        std::vector<std::vector<uint8_t>> owned_; // external and data-URI buffer contents
    };

    // An authored glTF string with its JSON escapes decoded; cgltf copies strings verbatim.
    // Empty for null. A surrogate pair comes out as two 3-byte sequences, as cgltf decodes it.
    [[nodiscard]] std::string json_text(const char *text);
} // namespace importer::gltf

#pragma once

#include "src/import/context.h"

#include <array>
#include <cstdint>
#include <optional>
#include <string>
#include <vector>

struct cgltf_data;

namespace importer::gltf
{
    // Per mesh and primitive, the Draco ids of the KHR_draco_mesh_compression attributes, in
    // the order cgltf lists them.
    using DracoIds = std::vector<std::vector<std::vector<uint32_t>>>;

    // A node's authored transform numbers in double, each present when the file wrote it in
    // full; cgltf keeps them as float.
    struct NodeTransform
    {
        std::optional<std::array<double, 16>> matrix;
        std::optional<std::array<double, 3>> translation;
        std::optional<std::array<double, 4>> rotation;
        std::optional<std::array<double, 3>> scale;
    };

    // A camera's authored clip planes from the block its type names, each present when the
    // file wrote it. cgltf keeps them as float, where close planes become equal, and reads an
    // absent one as 0, which an orthographic znear may be.
    struct CameraValues
    {
        std::optional<double> znear;
        std::optional<double> zfar;
    };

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
        [[nodiscard]] const DracoIds &draco_ids() const noexcept { return draco_ids_; }
        // One entry per node when the JSON parsed, else empty.
        [[nodiscard]] const std::vector<NodeTransform> &node_transforms() const noexcept { return node_transforms_; }
        // One entry per camera when the JSON parsed, else empty.
        [[nodiscard]] const std::vector<CameraValues> &camera_values() const noexcept { return camera_values_; }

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
        DracoIds draco_ids_;
        std::vector<NodeTransform> node_transforms_;
        std::vector<CameraValues> camera_values_;
    };

    // An authored glTF string with its JSON escapes decoded (decode_json_string); cgltf copies
    // strings verbatim. Empty for null.
    [[nodiscard]] std::string json_text(const char *text);
} // namespace importer::gltf

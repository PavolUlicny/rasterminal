#pragma once

#include <string>

struct cgltf_data;

namespace importer::gltf
{
    // Decodes every meshopt-compressed buffer view into a block allocated through
    // data.memory, which cgltf_free releases, and points view.data at it. The decoded bytes
    // are little-endian on every host. Run after validate(). False with a reason naming the
    // buffer view on a corrupt stream, a size overflow, a missing source buffer or an
    // allocation failure.
    [[nodiscard]] bool decode_meshopt(cgltf_data &data, std::string &error);
} // namespace importer::gltf

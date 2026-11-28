#pragma once

#include <string>

struct cgltf_data;

namespace importer::gltf
{
    // cgltf_validate's checks, in its order, with index bounds read little-endian and sizes
    // overflow-checked. Empty when the document is valid; otherwise the first failed check,
    // naming the object ("accessor 3: data runs past its buffer view").
    [[nodiscard]] std::string validate(const cgltf_data &data);
} // namespace importer::gltf

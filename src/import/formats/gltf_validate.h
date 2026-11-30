#pragma once

#include <cstddef>
#include <string>

struct cgltf_data;
struct cgltf_mesh;

namespace importer::gltf
{
    // A mesh's morph target count: that of its first primitive with targets. The others have
    // the same count, or none, which means targets with no deltas.
    [[nodiscard]] size_t morph_target_count(const cgltf_mesh &mesh) noexcept;

    // cgltf_validate's checks, in its order, with index bounds read little-endian and sizes
    // overflow-checked. Empty when the document is valid; otherwise the first failed check,
    // naming the object ("accessor 3: data runs past its buffer view"). It differs from cgltf
    // where glTF does: a padded matrix's last element ends at its last component, primitives
    // without morph targets may sit beside ones that have them, and sparse indices and
    // animations are left to their readers, which drop a malformed animation alone.
    [[nodiscard]] std::string validate(const cgltf_data &data);
} // namespace importer::gltf

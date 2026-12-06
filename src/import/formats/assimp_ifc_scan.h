#pragma once

#include <string>

namespace importer::assimp
{
    // The meters in the length unit an IFC project assigns, which Assimp applies as a scale on
    // the root node for SI units and ignores for others. 0 when the project assigns none, or
    // several, or the unit does not resolve. `.ifczip` packages are read as Assimp reads them,
    // through their first entry.
    [[nodiscard]] double ifc_meters_per_unit(const std::string &path);
} // namespace importer::assimp

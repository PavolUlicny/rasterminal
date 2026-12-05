#pragma once

#include <array>
#include <cstdint>
#include <string>
#include <vector>

namespace importer::assimp
{
    // Whether an AC3D loc survives Assimp, which reads it as float.
    enum class Ac3dLoc : uint8_t
    {
        Fits,
        NotFinite,
        PastFloatRange, // finite as written, infinite in float
    };

    // One AC3D OBJECT, in file order, which is the pre-order Assimp builds its nodes in.
    // Assimp adds the loc of an object whose polygons reference vertices to those vertices,
    // and gives its node the rotation alone.
    struct Ac3dObject
    {
        bool group = false;      // "OBJECT group": its node keeps the loc
        bool references = false; // its "refs" lines count at least one vertex
        std::string name;        // the text between the first two quotes
        std::array<double, 3> loc{};
        Ac3dLoc loc_range = Ac3dLoc::Fits; // of the last loc
    };

    // Empty when the file cannot be read.
    [[nodiscard]] std::vector<Ac3dObject> ac3d_objects(const std::string &path);
} // namespace importer::assimp

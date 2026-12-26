#pragma once

#include "src/import/formats/assimp_hierarchy.h"

#include <map>
#include <optional>
#include <string>

namespace importer::assimp
{
    // What alpha 0 in Assimp's 3MF colors stands for. Assimp reads "#RRGGBB" as alpha 0, the
    // same as an authored "#RRGGBB00"; the colors the root model writes decide: Opaque when
    // none has a zero alpha, Transparent when every color states one, Ambiguous when both
    // kinds occur.
    enum class ThreeMfZeroAlpha : unsigned char
    {
        Opaque,
        Transparent,
        Ambiguous,
    };

    // A 3MF texture2d's sampling as written, with the specification's defaults. Assimp reads
    // the tile styles and stores neither them nor the filter.
    struct ThreeMfTexture
    {
        std::string tile_u = "wrap";
        std::string tile_v = "wrap";
        std::string filter = "auto";
    };

    // What a 3MF package's root model declares that Assimp misreads or drops: the meaning of
    // zero alpha, the model element's unit as written (the spec defaults to millimeter) and
    // the sampling of each m:texture2d, keyed by its id as a decimal number, which names the
    // material Assimp makes for the texture.
    struct ThreeMfModel
    {
        ThreeMfZeroAlpha zero_alpha = ThreeMfZeroAlpha::Opaque;
        std::optional<std::string> unit;
        std::map<std::string, ThreeMfTexture> textures;
        HierarchyExtent hierarchy; // its components, those in other model parts included
    };

    [[nodiscard]] ThreeMfModel three_mf_model(const std::string &path);
} // namespace importer::assimp

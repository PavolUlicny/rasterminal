#pragma once

#include "src/scene/types.h"

#include <string>
#include <vector>

#include "ufbx.h"

namespace importer::fbx
{
    // ufbx strings carry their length and may hold NUL bytes; this keeps all of them.
    [[nodiscard]] std::string text(ufbx_string value);

    // A number as "%.17g", which reads back to the same double.
    [[nodiscard]] std::string number_text(double value);

    // Properties as name and text, in ufbx's order. `user_only` keeps only properties with
    // UFBX_PROP_FLAG_USER_DEFINED. Compounds, blobs and references are skipped; numbers and
    // vectors become space-separated number_text values, booleans "true" or "false".
    [[nodiscard]] std::vector<scene::Property> properties(const ufbx_props &props, bool user_only);
} // namespace importer::fbx

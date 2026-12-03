#pragma once

#include "src/import/diagnostics.h"
#include "src/import/resources.h"

#include <cstdint>
#include <map>
#include <string>
#include <utility>

namespace importer
{
    struct ImportOptions
    {
        int threads = 1; // image decoding and OBJ parsing; values below 1 mean 1
    };

    // What a format loader receives. Loaders find files through `resources`, report problems
    // that do not stop the load through `diagnostics`, and explain a failed load with fail().
    struct ImportContext
    {
        std::string path;      // the model file as given
        std::string extension; // the registry extension that matched, lowercase with its dot; empty
                               // for the fallback handler, which inspects the path itself
        ImportOptions options;
        Resources resources;
        Diagnostics diagnostics;
        // Normalized resolved path (or "missing:" + authored path) -> image index, so files
        // named several times become one image. Used by add_image_file.
        std::map<std::string, uint32_t> image_files;
        std::string error;

        // Keeps the first reason, so a specific message from deep in a parser survives the
        // generic ones its callers add on the way out.
        bool fail(std::string message)
        {
            if (error.empty())
            {
                error = std::move(message);
            }
            return false;
        }
    };
} // namespace importer

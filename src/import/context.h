#pragma once

#include "src/import/diagnostics.h"
#include "src/import/resources.h"

#include <cstdint>
#include <functional>
#include <map>
#include <string>
#include <utility>
#include <vector>

namespace platform
{
    class Progress;
    class ThreadPool;
} // namespace platform

namespace scene
{
    struct Material;
} // namespace scene

namespace importer
{
    // A factor a loader stored neutral because the format's texture replaces the value. When
    // none of the texture's images decodes, import calls `restore` to put the file's value
    // back, so the material does not draw the neutral one.
    struct ReplacedFactor
    {
        uint32_t material = 0;
        uint32_t texture = 0;
        std::function<void(scene::Material &)> restore;
    };

    struct ImportOptions
    {
        platform::ThreadPool *pool = nullptr; // image decoding and OBJ parsing; null runs on the caller
        // Reports the stages "reading" (no size) and "decoding images" (one unit per image).
        // Cancelling it fails the import at the next check: after reading, or between images.
        // Null reports nothing.
        platform::Progress *progress = nullptr;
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
        std::vector<ReplacedFactor> replaced_factors;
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

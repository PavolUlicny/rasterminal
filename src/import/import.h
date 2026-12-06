#pragma once

#include "src/import/context.h"
#include "src/import/diagnostics.h"
#include "src/import/registry.h"
#include "src/scene/scene.h"

#include <cstdio>
#include <string>

namespace importer
{
    struct ImportResult
    {
        bool ok = false;
        scene::Scene scene; // empty unless ok
        Diagnostics diagnostics;
        std::string error; // why the import failed; empty when ok
    };

    // Reads a model with the handler its file extension selects: the loader runs on a fresh
    // scene, the images its textures use are decoded, and the result must pass scene::validate.
    // Any exception from loading becomes the error; only building the result itself can throw.
    [[nodiscard]] ImportResult
    import_scene(const std::string &path, const ImportOptions &options, const HandlerTable &handlers);
    [[nodiscard]] ImportResult import_scene(const std::string &path, const ImportOptions &options);

    // One "note: <message>" line per diagnostic, then "note: <n> more notes not shown" when
    // some were dropped.
    void print_diagnostics(const Diagnostics &diagnostics, std::FILE *out);
} // namespace importer

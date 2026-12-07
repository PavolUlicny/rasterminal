#pragma once

#include "src/import/diagnostics.h"
#include "src/scene/scene.h"
#include "src/viewer/settings.h"

#include <cstdio>
#include <span>
#include <string>

namespace viewer
{
    // The --info report on one imported scene: the source, then each list as a count line followed
    // by at most 20 item lines, the import notes last. ASCII apart from names and notes from the
    // file, which keep their UTF-8; numbers use '.' whatever the locale.
    [[nodiscard]] std::string scene_report(const scene::Scene &scene, const importer::Diagnostics &notes);

    // Imports each file with the settings' thread count and writes its report to `out`. With
    // several files each report starts with "== <path>" and a blank line separates them. A failed
    // import writes "rasterminal: <path>: <error>" to `err` and the next file still runs. Returns
    // the exit status: 1 when any import failed, else 0.
    [[nodiscard]] int
    print_info(std::span<const std::string> files, const Settings &settings, std::FILE *out, std::FILE *err);
} // namespace viewer

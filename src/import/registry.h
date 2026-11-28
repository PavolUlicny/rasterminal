#pragma once

#include "src/import/context.h"
#include "src/scene/scene.h"

#include <cstddef>
#include <initializer_list>
#include <string_view>

namespace importer
{
    // Fills `out` and returns true, or returns ctx.fail(reason). `out` starts empty and is
    // discarded on failure.
    using LoadFn = bool (*)(ImportContext &ctx, scene::Scene &out);

    struct FormatHandler
    {
        const char *name = nullptr;                     // also SourceInfo::format, e.g. "glTF"
        std::initializer_list<const char *> extensions; // lowercase, with the dot: ".mesh.xml"
        LoadFn load = nullptr;
    };

    struct HandlerTable
    {
        const FormatHandler *data = nullptr;
        size_t size = 0;
    };

    // The formats this build reads.
    [[nodiscard]] HandlerTable builtin_handlers() noexcept;

    // The handler with the longest extension that ends the file name of `path`, ignoring
    // ASCII case, or nullptr. `matched` receives that extension. Only the file name counts:
    // "models.obj/readme" matches nothing.
    [[nodiscard]] const FormatHandler *
    find_handler(HandlerTable table, std::string_view path, std::string_view *matched = nullptr) noexcept;
} // namespace importer

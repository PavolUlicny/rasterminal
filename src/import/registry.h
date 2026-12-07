#pragma once

#include "src/import/context.h"
#include "src/scene/scene.h"

#include <cstddef>
#include <initializer_list>
#include <string>
#include <string_view>
#include <vector>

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
        // Used when no extension matches; its loader decides whether it reads the file (Assimp
        // claims dozens of extensions, two-part ones included).
        const FormatHandler *fallback = nullptr;
    };

    // The formats this build reads.
    [[nodiscard]] HandlerTable builtin_handlers() noexcept;

    // Every extension the vendored Assimp build registers, as its importers report them at run
    // time: lowercase with the dot, sorted, each once. Native handlers claim some of them first.
    [[nodiscard]] std::vector<std::string> assimp_extensions();

    // The handler with the longest extension that ends the file name of `path`, ignoring
    // ASCII case, else the table's fallback (which may be nullptr). `matched` receives that
    // extension, or stays untouched for the fallback. Only the file name counts:
    // "models.obj/readme" matches no extension.
    [[nodiscard]] const FormatHandler *
    find_handler(const HandlerTable &table, std::string_view path, std::string_view *matched = nullptr) noexcept;
} // namespace importer

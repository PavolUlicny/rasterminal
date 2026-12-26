#include "src/import/registry.h"

#include "src/import/formats/formats.h"

#include <algorithm>
#include <cstddef>
#include <iterator>
#include <string_view>

namespace importer
{
    namespace
    {
        constexpr char ascii_lower(char c) noexcept
        {
            return c >= 'A' && c <= 'Z' ? static_cast<char>(c - 'A' + 'a') : c;
        }

        bool ends_with_ignoring_case(std::string_view name, std::string_view extension) noexcept
        {
            if (name.size() < extension.size())
            {
                return false;
            }
            return std::equal(
                extension.begin(), extension.end(), name.end() - static_cast<std::ptrdiff_t>(extension.size()),
                [](char a, char b) noexcept { return ascii_lower(a) == ascii_lower(b); }
            );
        }

        std::string_view file_name(std::string_view path) noexcept
        {
            const size_t slash = path.find_last_of("/\\");
            return slash == std::string_view::npos ? path : path.substr(slash + 1);
        }

        const FormatHandler BUILTIN[] = {
            { "STL", { ".stl" }, &load_stl },           { "PLY", { ".ply" }, &load_ply },
            { "Wavefront OBJ", { ".obj" }, &load_obj }, { "glTF", { ".gltf", ".glb" }, &load_gltf },
            { "FBX", { ".fbx" }, &load_fbx },           { "OFF", { ".off" }, &load_off },
        };

        const FormatHandler ASSIMP = { "Assimp", {}, &load_assimp };
    } // namespace

    HandlerTable builtin_handlers() noexcept
    {
        return { BUILTIN, std::size(BUILTIN), &ASSIMP };
    }

    const FormatHandler *
    find_handler(const HandlerTable &table, std::string_view path, std::string_view *matched) noexcept
    {
        const std::string_view name = file_name(path);
        const FormatHandler *best = nullptr;
        std::string_view best_extension;
        for (size_t i = 0; i < table.size; ++i)
        {
            const FormatHandler &handler = table.data[i];
            for (const char *extension : handler.extensions)
            {
                const std::string_view candidate(extension);
                if (ends_with_ignoring_case(name, candidate) &&
                    (best == nullptr || candidate.size() > best_extension.size()))
                {
                    best = &handler;
                    best_extension = candidate;
                }
            }
        }
        if (best == nullptr)
        {
            return table.fallback;
        }
        if (matched != nullptr)
        {
            *matched = best_extension;
        }
        return best;
    }
} // namespace importer

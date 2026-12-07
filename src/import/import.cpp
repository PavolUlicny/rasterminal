#include "src/import/import.h"

#include "src/import/context.h"
#include "src/import/images.h"
#include "src/import/registry.h"
#include "src/platform/progress.h"
#include "src/scene/scene.h"
#include "src/scene/validate.h"

#include <cstdio>
#include <exception>
#include <optional>
#include <string>
#include <string_view>
#include <utility>

namespace importer
{
    ImportResult import_scene(const std::string &path, const ImportOptions &options, const HandlerTable &handlers)
    {
        ImportResult result;
        std::optional<ImportContext> ctx;
        try
        {
            std::string_view matched;
            const FormatHandler *handler = find_handler(handlers, path, &matched);
            if (handler == nullptr)
            {
                result.error = "unsupported file extension";
                return result;
            }

            ctx.emplace();
            ctx->path = path;
            ctx->extension = std::string(matched);
            ctx->options = options;
            ctx->resources = Resources(path);

            platform::Progress *progress = ctx->options.progress;
            const auto stopped = [&] { return progress != nullptr && progress->cancelled(); };
            if (progress != nullptr)
            {
                progress->begin("reading", 0);
            }
            if (stopped())
            {
                result.error = "cancelled";
                return result;
            }

            scene::Scene scene;
            // Each failure builds its message before taking the notes: building can throw, and
            // the handler below must still find them in the context.
            if (!handler->load(*ctx, scene))
            {
                std::string error = ctx->error.empty() ? "could not be parsed" : ctx->error;
                result.diagnostics = std::move(ctx->diagnostics);
                result.error = std::move(error);
                return result;
            }

            decode_images(scene, ctx->options.pool, ctx->diagnostics, progress);
            if (stopped())
            {
                result.error = "cancelled";
                result.diagnostics = std::move(ctx->diagnostics);
                return result;
            }
            restore_replaced_factors(scene, ctx->replaced_factors);

            const std::string problem = scene::validate(scene);
            if (!problem.empty())
            {
                std::string error = "invalid scene: " + problem;
                result.diagnostics = std::move(ctx->diagnostics);
                result.error = std::move(error);
                return result;
            }
            if (scene.source.format.empty())
            {
                scene.source.format = handler->name;
            }
            result.diagnostics = std::move(ctx->diagnostics);
            result.scene = std::move(scene);
            result.ok = true;
            return result;
        }
        catch (const std::exception &e)
        {
            if (ctx.has_value())
            {
                result.diagnostics = std::move(ctx->diagnostics);
            }
            result.ok = false;
            result.scene = scene::Scene{};
            result.error = std::string("threw an exception: ") + e.what();
            return result;
        }
        catch (...)
        {
            if (ctx.has_value())
            {
                result.diagnostics = std::move(ctx->diagnostics);
            }
            result.ok = false;
            result.scene = scene::Scene{};
            result.error = "threw an unknown exception";
            return result;
        }
    }

    ImportResult import_scene(const std::string &path, const ImportOptions &options)
    {
        return import_scene(path, options, builtin_handlers());
    }

    void print_diagnostics(const Diagnostics &diagnostics, std::FILE *out)
    {
        for (const std::string &message : diagnostics.messages())
        {
            std::fprintf(out, "note: %s\n", message.c_str());
        }
        if (diagnostics.dropped() > 0)
        {
            std::fprintf(out, "note: %zu more notes not shown\n", diagnostics.dropped());
        }
    }
} // namespace importer

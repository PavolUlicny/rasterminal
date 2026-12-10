#include "src/import/images.h"

#include "src/import/context.h"
#include "src/import/decode/image_decode.h"
#include "src/import/diagnostics.h"
#include "src/import/resources.h"
#include "src/platform/progress.h"
#include "src/platform/thread_pool.h"
#include "src/scene/image.h"
#include "src/scene/scene.h"
#include "src/scene/types.h"
#include "src/platform/path.h"

#include <algorithm>
#include <array>
#include <exception>
#include <new>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <stdexcept>
#include <string>
#include <string_view>
#include <system_error>
#include <utility>
#include <vector>

namespace importer
{
    namespace
    {
        // Why one image decode failed. Only the thread decoding that image writes it.
        struct Outcome
        {
            bool attempted = false;
            bool failed = false;
            bool not_found = false;
            std::string reason;
        };

        void decode_item(scene::Scene &scene, size_t index, Outcome &outcome)
        {
            scene::Image &image = scene.images[index];
            outcome.attempted = true;
            std::string error;
            if (!image.bytes.empty())
            {
                const bool decoded = decode_image(image.bytes.data(), image.bytes.size(), image, error);
                // The source is not needed again, and releasing it here bounds peak memory.
                std::vector<uint8_t>().swap(image.bytes);
                if (!decoded)
                {
                    outcome.failed = true;
                    outcome.reason = std::move(error);
                }
                return;
            }
            if (!image.path.empty())
            {
                std::vector<uint8_t> data;
                if (!read_file(image.path, data))
                {
                    outcome.failed = true;
                    outcome.reason = "could not be read";
                    return;
                }
                if (!decode_image(data.data(), data.size(), image, error))
                {
                    outcome.failed = true;
                    outcome.reason = std::move(error);
                }
                return;
            }
            outcome.failed = true;
            outcome.not_found = true;
        }

        // Each item catches, so a failing image becomes its own note instead of failing the import.
        void run_item(scene::Scene &scene, uint32_t index, Outcome &outcome) noexcept
        {
            try
            {
                decode_item(scene, index, outcome);
            }
            catch (const std::bad_alloc &)
            {
                outcome.failed = true;
                outcome.reason = "out of memory";
            }
            catch (const std::exception &e)
            {
                outcome.failed = true;
                // Copying the message can itself run out of memory, and this function must not
                // throw; the failure is still reported, without its reason.
                try
                {
                    outcome.reason = e.what();
                }
                catch (...)
                {
                    outcome.reason.clear();
                }
            }
            catch (...)
            {
                outcome.failed = true;
                outcome.reason = "unknown exception";
            }
        }

        void run_items(
            scene::Scene &scene,
            const std::vector<uint32_t> &items,
            platform::ThreadPool *pool,
            std::vector<Outcome> &outcomes,
            platform::Progress *progress
        )
        {
            // An empty pass would report a total of 0, which means unknown. A cancelled import
            // starts no pass.
            if (items.empty() || (progress != nullptr && progress->cancelled()))
            {
                return;
            }
            if (progress != nullptr)
            {
                progress->begin("decoding images", items.size());
            }
            const auto run = [&](size_t begin, size_t end, size_t /*slot*/)
            {
                for (size_t i = begin; i < end; i++)
                {
                    if (progress != nullptr && progress->cancelled())
                    {
                        return;
                    }
                    run_item(scene, items[i], outcomes[i]);
                    if (progress != nullptr)
                    {
                        progress->advance();
                    }
                }
            };
            if (pool == nullptr)
            {
                run(0, items.size(), 0);
                return;
            }
            pool->parallel_for(items.size(), 1, run);
        }

        std::string describe(const scene::Image &image, uint32_t index)
        {
            if (!image.uri.empty())
            {
                return "'" + image.uri + "'";
            }
            if (!image.name.empty())
            {
                return "'" + image.name + "'";
            }
            return "#" + std::to_string(index);
        }

        void report(
            const scene::Scene &scene,
            const std::vector<uint32_t> &items,
            const std::vector<Outcome> &outcomes,
            Diagnostics &diagnostics
        )
        {
            for (size_t k = 0; k < items.size(); k++)
            {
                const Outcome &outcome = outcomes[k];
                if (!outcome.failed)
                {
                    continue;
                }
                const scene::Image &image = scene.images[items[k]];
                if (outcome.not_found)
                {
                    diagnostics.note("image " + describe(image, items[k]) + " not found");
                }
                else
                {
                    diagnostics.note("image " + describe(image, items[k]) + " could not be decoded: " + outcome.reason);
                }
            }
        }

        void collect(const std::vector<uint8_t> &wanted, std::vector<uint32_t> &items)
        {
            items.clear();
            for (size_t i = 0; i < wanted.size(); i++)
            {
                if (wanted[i] != 0)
                {
                    items.push_back(static_cast<uint32_t>(i));
                }
            }
        }
    } // namespace

    uint32_t add_image_file(ImportContext &ctx, scene::Scene &scene, std::string_view authored)
    {
        return add_resolved_image_file(ctx, scene, authored, ctx.resources.resolve(authored, ctx.diagnostics));
    }

    uint32_t add_resolved_image_file(
        ImportContext &ctx, scene::Scene &scene, std::string_view authored, const std::string &resolved
    )
    {
        std::string key = "missing:" + std::string(authored);
        if (!resolved.empty())
        {
            // The file system decides which spellings are one file: a lexical ".." after a
            // symlink lands somewhere else than the link's parent. Hard links keep their own
            // paths and so become separate images, decoded twice to the same pixels.
            std::error_code ec;
            const std::filesystem::path path = platform::utf8_path(resolved);
            const std::filesystem::path canonical = std::filesystem::weakly_canonical(path, ec);
            key = ec ? platform::path_utf8(path.lexically_normal()) : platform::path_utf8(canonical);
        }
        const auto found = ctx.image_files.find(key);
        if (found != ctx.image_files.end())
        {
            return found->second;
        }
        if (scene.images.size() >= scene::NONE)
        {
            throw std::length_error("too many images");
        }

        const auto index = static_cast<uint32_t>(scene.images.size());
        scene::Image image;
        image.uri = std::string(authored);
        image.path = resolved;
        scene.images.push_back(std::move(image));
        ctx.image_files.emplace(key, index);
        return index;
    }

    uint32_t add_image_bytes(scene::Scene &scene, std::vector<uint8_t> bytes, std::string uri, std::string mime_type)
    {
        if (scene.images.size() >= scene::NONE)
        {
            throw std::length_error("too many images");
        }

        const auto index = static_cast<uint32_t>(scene.images.size());
        scene::Image image;
        image.uri = std::move(uri);
        image.mime_type = std::move(mime_type);
        image.bytes = std::move(bytes);
        scene.images.push_back(std::move(image));
        return index;
    }

    void decode_images(
        scene::Scene &scene, platform::ThreadPool *pool, Diagnostics &diagnostics, platform::Progress *progress
    )
    {
        std::vector<uint8_t> wanted(scene.images.size(), 0);
        // An image whose levels are already filled came decoded from the loader (Assimp's raw
        // texel arrays) and has nothing to read.
        const auto want = [&](uint32_t index)
        {
            if (index != scene::NONE && index < wanted.size() && scene.images[index].levels.empty())
            {
                wanted[index] = 1;
            }
        };

        for (const scene::Texture &texture : scene.textures)
        {
            if (texture.image != scene::NONE)
            {
                want(texture.image);
            }
            else
            {
                want(texture.fallback);
            }
        }
        for (const scene::ImageBasedLight &light : scene.image_based_lights)
        {
            for (const std::array<uint32_t, 6> &faces : light.specular_images)
            {
                for (const uint32_t index : faces)
                {
                    want(index);
                }
            }
        }

        std::vector<uint32_t> items;
        collect(wanted, items);
        std::vector<Outcome> outcomes(items.size());
        run_items(scene, items, pool, outcomes, progress);
        report(scene, items, outcomes, diagnostics);

        std::vector<uint8_t> attempted(scene.images.size(), 0);
        for (const uint32_t item : items)
        {
            attempted[item] = 1;
        }

        std::ranges::fill(wanted, 0);
        for (const scene::Texture &texture : scene.textures)
        {
            if (texture.image == scene::NONE || texture.fallback == scene::NONE)
            {
                continue;
            }
            if (texture.image >= scene.images.size() || !scene.images[texture.image].levels.empty())
            {
                continue;
            }
            if (texture.fallback < attempted.size() && attempted[texture.fallback] != 0)
            {
                continue;
            }
            want(texture.fallback);
        }

        collect(wanted, items);
        std::vector<Outcome> fallback_outcomes(items.size());
        run_items(scene, items, pool, fallback_outcomes, progress);
        report(scene, items, fallback_outcomes, diagnostics);

        for (scene::Image &image : scene.images)
        {
            std::vector<uint8_t>().swap(image.bytes);
        }
    }

    void restore_replaced_factors(scene::Scene &scene, const std::vector<ReplacedFactor> &factors)
    {
        const auto decoded = [&](uint32_t image)
        { return image < scene.images.size() && !scene.images[image].levels.empty(); };
        for (const ReplacedFactor &factor : factors)
        {
            const scene::Texture &texture = scene.textures.at(factor.texture);
            if (!decoded(texture.image) && !decoded(texture.fallback))
            {
                factor.restore(scene.materials.at(factor.material));
            }
        }
    }
} // namespace importer

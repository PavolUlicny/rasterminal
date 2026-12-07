#pragma once

#include "src/import/context.h"
#include "src/import/diagnostics.h"
#include "src/scene/scene.h"

#include <cstdint>
#include <string>
#include <string_view>
#include <vector>

namespace platform
{
    class Progress;
} // namespace platform

namespace importer
{
    // Registers an image file the model names and returns its index. `authored` is a file
    // path as the model stores it (glTF callers percent-decode first); it is resolved through
    // ctx.resources. Names that resolve to the same file share one image. A file that is not
    // found still gets an image, with an empty path, so the texture keeps its slot; decoding
    // reports it.
    [[nodiscard]] uint32_t add_image_file(ImportContext &ctx, scene::Scene &scene, std::string_view authored);
    // The same for a path the loader resolved itself, as MTL does against its own directory;
    // `resolved` is empty when no file was found.
    [[nodiscard]] uint32_t add_resolved_image_file(
        ImportContext &ctx, scene::Scene &scene, std::string_view authored, const std::string &resolved
    );

    // Registers image bytes the model embeds (a GLB buffer view, a data: URI payload, FBX
    // content) and returns its index. `uri` is for diagnostics and may be empty.
    [[nodiscard]] uint32_t
    add_image_bytes(scene::Scene &scene, std::vector<uint8_t> bytes, std::string uri, std::string mime_type);

    // Decodes every image a texture or an image-based light uses, on `pool` when it is not null.
    // An image used only as a fallback is decoded only when a texture's preferred image fails,
    // or from the start when that texture has none. Images nothing uses stay undecoded, and
    // images whose levels the loader filled stay as they are. Every image's bytes are released
    // afterwards. Notes come in image order within each pass, whatever the thread count: the
    // first pass decodes the preferred images, the light images and the fallbacks of textures
    // without a preferred image; the second the fallbacks of failed preferred images not
    // decoded in the first.
    //
    // `progress`, when not null, gets one unit per image under "decoding images", once per pass.
    // After it is cancelled no further image starts, the fallback pass is skipped, and the
    // images not reached stay undecoded without notes.
    void decode_images(
        scene::Scene &scene,
        platform::ThreadPool *pool,
        Diagnostics &diagnostics,
        platform::Progress *progress = nullptr
    );

    // Restores each replaced factor whose texture has no decoded image. Runs after
    // decode_images.
    void restore_replaced_factors(scene::Scene &scene, const std::vector<ReplacedFactor> &factors);
} // namespace importer

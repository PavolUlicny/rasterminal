#pragma once

#include "src/scene/types.h"

#include <cstdint>
#include <string>
#include <vector>

namespace scene
{
    // Decoded pixel layouts. Components are R, G, B, A in that order; 16-bit and float
    // components are in host byte order. An image's color space follows from the material slot
    // that uses it (see material.h), because one image can serve several slots.
    enum class PixelFormat : uint8_t
    {
        RGBA8,
        RGBA16,  // 16-bit PNG and similar
        RGBA32F, // HDR sources and BC6H
    };

    // One mip level, row-major, top-left texel first, tightly packed.
    struct ImageLevel
    {
        uint32_t width = 0;
        uint32_t height = 0;
        std::vector<uint8_t> pixels;
    };

    // Loaders register an image's source and import_scene decodes it, dropping `bytes`. A loader
    // that receives raw pixels instead of an encoded file (Assimp's uncompressed embedded
    // textures) fills `levels` itself, and decoding leaves the image as it is.
    struct Image
    {
        std::string name;
        std::string uri;            // as authored, for diagnostics; empty for buffer-view data
        std::string path;           // resolved file to read; empty when `bytes` holds the data
        std::vector<uint8_t> bytes; // embedded data: GLB buffer view, data: URI, FBX content
        std::string mime_type;      // authored hint only; decoders choose by content
        PixelFormat format = PixelFormat::RGBA8;
        std::vector<ImageLevel> levels; // empty: not decoded (missing, unsupported or failed)
        // Channels the encoded file stores (1 gray, 2 gray and alpha, 3 RGB, 4 RGBA), 0 when not
        // decoded. Decoding always widens to RGBA, so this is how a consumer tells whether the
        // alpha in `levels` was authored; EXT_lights_image_based reads 4-channel PNG faces as RGBD.
        uint8_t source_channels = 0;
        Extras extras;
    };

    enum class Wrap : uint8_t
    {
        Repeat,
        ClampToEdge,
        MirroredRepeat,
    };

    // Unspecified leaves the choice to the renderer, as glTF does.
    enum class Filter : uint8_t
    {
        Unspecified,
        Nearest,
        Linear,
    };

    // How to choose between mip levels. None samples level 0 only.
    enum class MipFilter : uint8_t
    {
        Unspecified,
        None,
        Nearest,
        Linear,
    };

    struct Sampler
    {
        std::string name;
        Wrap wrap_s = Wrap::Repeat;
        Wrap wrap_t = Wrap::Repeat;
        Filter mag = Filter::Unspecified;
        Filter min = Filter::Unspecified;
        MipFilter mip = MipFilter::Unspecified;
        Extras extras;
    };

    // `image` is the preferred source; `fallback` is used when it does not decode. glTF puts
    // the KTX2, WebP or DDS extension source first and the core `source` second.
    struct Texture
    {
        std::string name;
        uint32_t image = NONE;
        uint32_t fallback = NONE;
        uint32_t sampler = NONE; // NONE: repeat wrap, unspecified filters
        Extras extras;
    };
} // namespace scene

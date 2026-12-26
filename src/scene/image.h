#pragma once

#include "src/scene/types.h"

#include <cstdint>
#include <string>
#include <vector>

namespace scene
{
    // Decoded pixel layouts. Components are R, G, B, A in that order; 16-bit and float
    // components are in host byte order. RGBA8 and RGBA16 texels are in the color space of the
    // material slot that samples them (see material.h), because one image can serve several
    // slots: sRGB-encoded in color slots, linear elsewhere, alpha always linear. RGBA32F texels
    // are linear values in every slot.
    enum class PixelFormat : uint8_t
    {
        RGBA8,
        RGBA16,  // 16-bit PNG and similar
        RGBA32F, // HDR sources and BC6H
    };

    // Bytes per texel.
    [[nodiscard]] constexpr uint32_t texel_size(PixelFormat format) noexcept
    {
        switch (format)
        {
        case PixelFormat::RGBA8:
            return 4;
        case PixelFormat::RGBA16:
            return 8;
        case PixelFormat::RGBA32F:
            return 16;
        }
        return 0;
    }

    // The channels the encoded file stores. Decoding widens every layout to RGBA; this says what
    // the RGBA holds, so a consumer can tell authored alpha from the opaque fill and two
    // independent channels from gray and alpha.
    enum class SourceChannels : uint8_t
    {
        Unknown,   // not decoded
        Red,       // R holds the value; G and B are 0, A is 1 (BC4)
        Alpha,     // A holds the value; R, G and B are 0 (DDS A8)
        Gray,      // R, G and B repeat one value; A is 1
        GrayAlpha, // R, G and B repeat one value; A is authored
        RG,        // R and G are independent; B is 0, A is 1 (BC5, two-channel DDS, KTX2 RG)
        RGB,       // A is 1
        RGBA,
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
        std::string uri;            // as authored, for diagnostics; empty for glTF data inside the file
        std::string path;           // resolved file to read; empty when `bytes` holds the data
        std::vector<uint8_t> bytes; // embedded data: GLB buffer view, data: URI, FBX content
        std::string mime_type;      // authored hint only; decoders choose by content
        PixelFormat format = PixelFormat::RGBA8;
        std::vector<ImageLevel> levels; // empty: not decoded (missing, unsupported or failed)
        // EXT_lights_image_based reads RGBA PNG faces as RGBD.
        SourceChannels source_channels = SourceChannels::Unknown;
        // The transfer function the file declares (KTX2's data format descriptor, a DDS *_SRGB
        // format); Unknown when it declares none. Slot rules above still decide how texels are
        // read; this records what the file said, as a mismatch is the file's error.
        ColorSpace declared_space = ColorSpace::Unknown;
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

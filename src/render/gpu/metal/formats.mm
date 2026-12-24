#include "src/render/gpu/metal/device.h"

#include "src/render/gpu/layer.h"

#import <Metal/Metal.h>

namespace render::gpu::metal
{
    FormatInfo format_info(Format format)
    {
        switch (format)
        {
        case Format::RGBA8Unorm:
            return { MTLPixelFormatRGBA8Unorm, 4 };
        case Format::RGBA8Srgb:
            return { MTLPixelFormatRGBA8Unorm_sRGB, 4 };
        case Format::RGBA16Unorm:
            return { MTLPixelFormatRGBA16Unorm, 8 };
        case Format::RGBA16Float:
            return { MTLPixelFormatRGBA16Float, 8 };
        case Format::RGBA32Float:
            return { MTLPixelFormatRGBA32Float, 16 };
        case Format::RGB9E5Float:
            return { MTLPixelFormatRGB9E5Float, 4 };
        case Format::RG16Float:
            return { MTLPixelFormatRG16Float, 4 };
        case Format::R16Float:
            return { MTLPixelFormatR16Float, 2 };
        case Format::R32Float:
            return { MTLPixelFormatR32Float, 4 };
        case Format::R8Uint:
            return { MTLPixelFormatR8Uint, 1 };
        case Format::R32Uint:
            return { MTLPixelFormatR32Uint, 4 };
        case Format::RG32Uint:
            return { MTLPixelFormatRG32Uint, 8 };
        case Format::D32Float:
            return { MTLPixelFormatDepth32Float, 4 };
        }
        return { MTLPixelFormatInvalid, 0 };
    }
} // namespace render::gpu::metal

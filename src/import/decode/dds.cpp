#include "src/import/decode/dds.h"

#include "src/import/byte_reader.h"
#include "src/import/decode/bc_blocks.h"
#include "src/scene/image.h"
#include "src/scene/types.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <new>
#include <string>
#include <utility>
#include <vector>

#include "bcdec.h"

namespace importer
{
    namespace
    {
        constexpr uint32_t make_fourcc(char a, char b, char c, char d) noexcept
        {
            return static_cast<uint32_t>(static_cast<uint8_t>(a)) |
                   (static_cast<uint32_t>(static_cast<uint8_t>(b)) << 8U) |
                   (static_cast<uint32_t>(static_cast<uint8_t>(c)) << 16U) |
                   (static_cast<uint32_t>(static_cast<uint8_t>(d)) << 24U);
        }

        constexpr uint32_t kFourccDxt1 = make_fourcc('D', 'X', 'T', '1');
        constexpr uint32_t kFourccDxt2 = make_fourcc('D', 'X', 'T', '2');
        constexpr uint32_t kFourccDxt3 = make_fourcc('D', 'X', 'T', '3');
        constexpr uint32_t kFourccDxt4 = make_fourcc('D', 'X', 'T', '4');
        constexpr uint32_t kFourccDxt5 = make_fourcc('D', 'X', 'T', '5');
        constexpr uint32_t kFourccAti1 = make_fourcc('A', 'T', 'I', '1');
        constexpr uint32_t kFourccAti2 = make_fourcc('A', 'T', 'I', '2');
        constexpr uint32_t kFourccBc4u = make_fourcc('B', 'C', '4', 'U');
        constexpr uint32_t kFourccBc4s = make_fourcc('B', 'C', '4', 'S');
        constexpr uint32_t kFourccBc5u = make_fourcc('B', 'C', '5', 'U');
        constexpr uint32_t kFourccBc5s = make_fourcc('B', 'C', '5', 'S');
        constexpr uint32_t kFourccDx10 = make_fourcc('D', 'X', '1', '0');
        constexpr uint32_t kFourccRgba16Unorm = 36;
        constexpr uint32_t kFourccRgba16Float = 113;
        constexpr uint32_t kFourccRgba32Float = 116;

        constexpr uint32_t kDdsHeaderSize = 124;
        constexpr uint32_t kDdsPixelFormatSize = 32;
        constexpr uint32_t kDdsMaxDimension = 16384;

        constexpr uint32_t kDdsAlphaModeMask = 0x7;
        constexpr uint32_t kDdsAlphaModePremultiplied = 2;

        constexpr uint32_t kDdsdPitch = 0x8;
        constexpr uint32_t kDdsdMipMapCount = 0x20000;
        constexpr uint32_t kDdsdDepth = 0x800000;

        constexpr uint32_t kDdsc2CubeMap = 0x200;
        constexpr uint32_t kDdsc2Volume = 0x200000;

        constexpr uint32_t kDdpfAlphapixels = 0x1;
        constexpr uint32_t kDdpfAlpha = 0x2;
        constexpr uint32_t kDdpfFourcc = 0x4;
        constexpr uint32_t kDdpfRgb = 0x40;
        constexpr uint32_t kDdpfLuminance = 0x20000;
        constexpr uint32_t kDdpfBumpdudv = 0x80000;

        constexpr uint32_t kD3d10ResourceDimensionTexture2d = 3;
        constexpr uint32_t kD3d10ResourceMiscTextureCube = 0x4;

        enum class Codec : uint8_t
        {
            Bc1,
            Bc2,
            Bc3,
            Bc4Unsigned,
            Bc4Signed,
            Bc5Unsigned,
            Bc5Signed,
            Bc6hUnsigned,
            Bc6hSigned,
            Bc7,
            Rgba8,
            Bgra8,
            Bgrx8,
            Rgba16Unorm,
            Rgba16Float,
            Rgba32Float,
            Mask,
        };

        struct Format
        {
            Codec codec = Codec::Mask;
            uint32_t bits = 0;
            uint32_t r_mask = 0;
            uint32_t g_mask = 0;
            uint32_t b_mask = 0;
            uint32_t a_mask = 0;
            bool luminance = false;
            bool alpha_only = false;
            bool use_alpha = false;
            scene::PixelFormat output = scene::PixelFormat::RGBA8;
        };

        struct DdsHeader
        {
            uint32_t header_size = 0;
            uint32_t flags = 0;
            uint32_t height = 0;
            uint32_t width = 0;
            uint32_t pitch = 0;
            uint32_t depth = 0;
            uint32_t mip_count = 0;
            uint32_t pf_size = 0;
            uint32_t pf_flags = 0;
            uint32_t fourcc = 0;
            uint32_t bits = 0;
            uint32_t r_mask = 0;
            uint32_t g_mask = 0;
            uint32_t b_mask = 0;
            uint32_t a_mask = 0;
            uint32_t caps2 = 0;
        };

        constexpr bool is_block_codec(Codec codec) noexcept
        {
            switch (codec)
            {
            case Codec::Bc1:
            case Codec::Bc2:
            case Codec::Bc3:
            case Codec::Bc4Unsigned:
            case Codec::Bc4Signed:
            case Codec::Bc5Unsigned:
            case Codec::Bc5Signed:
            case Codec::Bc6hUnsigned:
            case Codec::Bc6hSigned:
            case Codec::Bc7:
                return true;
            case Codec::Rgba8:
            case Codec::Bgra8:
            case Codec::Bgrx8:
            case Codec::Rgba16Unorm:
            case Codec::Rgba16Float:
            case Codec::Rgba32Float:
            case Codec::Mask:
                return false;
            }
            return false;
        }

        constexpr uint32_t block_bytes(Codec codec) noexcept
        {
            switch (codec)
            {
            case Codec::Bc1:
            case Codec::Bc4Unsigned:
            case Codec::Bc4Signed:
                return 8;
            case Codec::Bc2:
            case Codec::Bc3:
            case Codec::Bc5Unsigned:
            case Codec::Bc5Signed:
            case Codec::Bc6hUnsigned:
            case Codec::Bc6hSigned:
            case Codec::Bc7:
                return 16;
            default:
                return 0;
            }
        }

        constexpr uint32_t output_bytes_per_texel(scene::PixelFormat format) noexcept
        {
            switch (format)
            {
            case scene::PixelFormat::RGBA8:
                return 4;
            case scene::PixelFormat::RGBA16:
                return 8;
            case scene::PixelFormat::RGBA32F:
                return 16;
            }
            return 0;
        }

        constexpr scene::SourceChannels stored_channels(const Format &format) noexcept
        {
            using scene::SourceChannels;
            switch (format.codec)
            {
            case Codec::Bc1:
            case Codec::Bc2:
            case Codec::Bc3:
            case Codec::Bc7:
            case Codec::Rgba8:
            case Codec::Bgra8:
            case Codec::Rgba16Unorm:
            case Codec::Rgba16Float:
            case Codec::Rgba32Float:
                return SourceChannels::RGBA;
            case Codec::Bc6hUnsigned:
            case Codec::Bc6hSigned:
            case Codec::Bgrx8:
                return SourceChannels::RGB;
            case Codec::Bc4Unsigned:
            case Codec::Bc4Signed:
                return SourceChannels::Red;
            case Codec::Bc5Unsigned:
            case Codec::Bc5Signed:
                return SourceChannels::RG;
            case Codec::Mask:
                break;
            }
            const bool alpha = format.use_alpha && format.a_mask != 0;
            if (format.alpha_only)
            {
                return SourceChannels::Alpha;
            }
            if (format.luminance)
            {
                return alpha ? SourceChannels::GrayAlpha : SourceChannels::Gray;
            }
            if (format.b_mask == 0 && !alpha)
            {
                return format.g_mask == 0 ? SourceChannels::Red : SourceChannels::RG;
            }
            return alpha ? SourceChannels::RGBA : SourceChannels::RGB;
        }

        bool level_data_size(const Format &format, uint32_t width, uint32_t height, size_t &out) noexcept
        {
            if (is_block_codec(format.codec))
            {
                const size_t blocks_x = (static_cast<size_t>(width) + 3) / 4;
                const size_t blocks_y = (static_cast<size_t>(height) + 3) / 4;
                size_t blocks = 0;
                return checked_mul(blocks_x, blocks_y, blocks) && checked_mul(blocks, block_bytes(format.codec), out);
            }
            size_t row_bits = 0;
            size_t row_bytes = 0;
            return checked_mul(static_cast<size_t>(width), format.bits, row_bits) &&
                   checked_add(row_bits, 7, row_bytes) && checked_mul(row_bytes / 8, height, out);
        }

        size_t packed_row_bytes(const Format &format, uint32_t width) noexcept
        {
            return ((static_cast<size_t>(width) * format.bits) + 7) / 8;
        }

        // The byte stride between the rows of each level. DDSD_PITCH declares the top level's row
        // pitch of an uncompressed format. Old D3DX writers padded every level's rows to four
        // bytes (24-bit RGB); other padding applies to the top level only, since the file states
        // no pitch for its mips, which are read packed.
        std::vector<size_t> row_strides(const DdsHeader &header, const Format &format, uint32_t mip_count)
        {
            const size_t packed = packed_row_bytes(format, header.width);
            const bool padded =
                !is_block_codec(format.codec) && (header.flags & kDdsdPitch) != 0 && header.pitch > packed;
            const bool four_byte = padded && header.pitch == ((packed + 3) & ~size_t{ 3 });
            std::vector<size_t> strides(mip_count);
            for (uint32_t level = 0; level < mip_count; level++)
            {
                const size_t row = packed_row_bytes(format, std::max(1U, header.width >> level));
                if (four_byte)
                {
                    strides[level] = (row + 3) & ~size_t{ 3 };
                }
                else
                {
                    strides[level] = padded && level == 0 ? header.pitch : row;
                }
            }
            return strides;
        }

        // 8-bit sRGB codes as linear values, and the linear value where each code rounds up to the
        // next one when encoded.
        struct SrgbTables
        {
            std::array<double, 256> linear = {};
            std::array<double, 255> round_up = {};
        };

        double srgb_to_linear(double encoded) noexcept
        {
            return encoded <= 0.04045 ? encoded / 12.92 : std::pow((encoded + 0.055) / 1.055, 2.4);
        }

        const SrgbTables &srgb_tables() noexcept
        {
            static const SrgbTables tables = []
            {
                SrgbTables out;
                for (size_t code = 0; code < out.linear.size(); code++)
                {
                    out.linear[code] = srgb_to_linear(static_cast<double>(code) / 255.0);
                }
                for (size_t code = 0; code < out.round_up.size(); code++)
                {
                    out.round_up[code] = srgb_to_linear((static_cast<double>(code) + 0.5) / 255.0);
                }
                return out;
            }();
            return tables;
        }

        // DXT2, DXT4 and DX10 files with the premultiplied alpha mode store color times alpha;
        // the scene holds straight alpha. An *_SRGB format multiplied the linear color, as
        // DirectXTex does, so the division happens on linear values. A transparent texel keeps
        // its color, which carries nothing.
        void unpremultiply(scene::PixelFormat format, bool srgb, scene::ImageLevel &level) noexcept
        {
            const SrgbTables *tables = srgb ? &srgb_tables() : nullptr;
            uint8_t *pixels = level.pixels.data();
            const size_t texels = level.pixels.size() / output_bytes_per_texel(format);
            for (size_t i = 0; i < texels; i++)
            {
                switch (format)
                {
                case scene::PixelFormat::RGBA8:
                {
                    uint8_t *texel = pixels + (i * 4);
                    const uint32_t alpha = texel[3];
                    for (size_t c = 0; alpha != 0 && c < 3; c++)
                    {
                        if (tables != nullptr)
                        {
                            const double straight = tables->linear[texel[c]] * 255.0 / static_cast<double>(alpha);
                            const auto code =
                                std::upper_bound(tables->round_up.begin(), tables->round_up.end(), straight) -
                                tables->round_up.begin();
                            texel[c] = static_cast<uint8_t>(code);
                        }
                        else
                        {
                            texel[c] = static_cast<uint8_t>(std::min(255U, ((texel[c] * 255U) + (alpha / 2)) / alpha));
                        }
                    }
                    break;
                }
                case scene::PixelFormat::RGBA16:
                {
                    uint16_t texel[4];
                    std::memcpy(texel, pixels + (i * 8), sizeof(texel));
                    const uint32_t alpha = texel[3];
                    for (size_t c = 0; alpha != 0 && c < 3; c++)
                    {
                        texel[c] = static_cast<uint16_t>(std::min(65535U, ((texel[c] * 65535U) + (alpha / 2)) / alpha));
                    }
                    std::memcpy(pixels + (i * 8), texel, sizeof(texel));
                    break;
                }
                case scene::PixelFormat::RGBA32F:
                {
                    float texel[4];
                    std::memcpy(texel, pixels + (i * 16), sizeof(texel));
                    for (size_t c = 0; texel[3] != 0.0f && c < 3; c++)
                    {
                        texel[c] /= texel[3];
                    }
                    std::memcpy(pixels + (i * 16), texel, sizeof(texel));
                    break;
                }
                }
            }
        }

        void store_le16(uint8_t *p, uint16_t value) noexcept
        {
            p[0] = static_cast<uint8_t>(value & 0xFFU);
            p[1] = static_cast<uint8_t>(value >> 8U);
        }

        void store_le32(uint8_t *p, uint32_t value) noexcept
        {
            p[0] = static_cast<uint8_t>(value & 0xFFU);
            p[1] = static_cast<uint8_t>((value >> 8U) & 0xFFU);
            p[2] = static_cast<uint8_t>((value >> 16U) & 0xFFU);
            p[3] = static_cast<uint8_t>(value >> 24U);
        }

        float half_to_float(uint16_t half) noexcept
        {
            const uint32_t half_bits = half;
            const uint32_t sign = (half_bits & 0x8000U) << 16U;
            const uint32_t exponent = (half_bits >> 10U) & 0x1FU;
            const uint32_t mantissa = half_bits & 0x3FFU;
            uint32_t bits = 0;
            if (exponent == 0)
            {
                if (mantissa == 0)
                {
                    bits = sign;
                }
                else
                {
                    uint32_t normalized = mantissa;
                    uint32_t biased = 113; // 127 - 15 + 1
                    while ((normalized & 0x400U) == 0)
                    {
                        normalized <<= 1U;
                        biased--;
                    }
                    bits = sign | (biased << 23U) | ((normalized & 0x3FFU) << 13U);
                }
            }
            else if (exponent == 0x1FU)
            {
                bits = sign | 0x7F800000U | (mantissa << 13U);
            }
            else
            {
                bits = sign | ((exponent + 112U) << 23U) | (mantissa << 13U);
            }
            float value = 0.0f;
            std::memcpy(&value, &bits, sizeof(value));
            return value;
        }

        // The masked field scaled to 0..full.
        uint32_t mask_channel(uint32_t texel, uint32_t mask, uint32_t full) noexcept
        {
            if (mask == 0)
            {
                return 0;
            }
            uint32_t shift = 0;
            while (((mask >> shift) & 1U) == 0)
            {
                shift++;
            }
            const uint32_t max = mask >> shift;
            const uint64_t value = (texel & mask) >> shift;
            const uint64_t scaled = ((value * full) + (max / 2U)) / max;
            return static_cast<uint32_t>(scaled);
        }

        uint32_t mask_bits(uint32_t mask) noexcept
        {
            uint32_t bits = 0;
            for (; mask != 0; mask &= mask - 1)
            {
                bits++;
            }
            return bits;
        }

        uint8_t signed_to_unorm(float value) noexcept
        {
            const long scaled = std::lround(((value * 0.5f) + 0.5f) * 255.0f);
            if (scaled < 0)
            {
                return 0;
            }
            if (scaled > 255)
            {
                return 255;
            }
            return static_cast<uint8_t>(scaled);
        }

        std::string fourcc_text(uint32_t value)
        {
            std::string text(4, '\0');
            text[0] = static_cast<char>(value & 0xFFU);
            text[1] = static_cast<char>((value >> 8U) & 0xFFU);
            text[2] = static_cast<char>((value >> 16U) & 0xFFU);
            text[3] = static_cast<char>(value >> 24U);
            return text;
        }

        Format block_format(Codec codec, scene::PixelFormat output) noexcept
        {
            Format format;
            format.codec = codec;
            format.output = output;
            return format;
        }

        Format texel_format(Codec codec, uint32_t bits, scene::PixelFormat output) noexcept
        {
            Format format;
            format.codec = codec;
            format.bits = bits;
            format.output = output;
            return format;
        }

        bool format_from_fourcc(uint32_t fourcc, Format &format, std::string &error)
        {
            switch (fourcc)
            {
            case kFourccDxt1:
                format = block_format(Codec::Bc1, scene::PixelFormat::RGBA8);
                return true;
            case kFourccDxt2:
            case kFourccDxt3:
                format = block_format(Codec::Bc2, scene::PixelFormat::RGBA8);
                return true;
            case kFourccDxt4:
            case kFourccDxt5:
                format = block_format(Codec::Bc3, scene::PixelFormat::RGBA8);
                return true;
            case kFourccAti1:
            case kFourccBc4u:
                format = block_format(Codec::Bc4Unsigned, scene::PixelFormat::RGBA8);
                return true;
            case kFourccBc4s:
                format = block_format(Codec::Bc4Signed, scene::PixelFormat::RGBA8);
                return true;
            case kFourccAti2:
            case kFourccBc5u:
                format = block_format(Codec::Bc5Unsigned, scene::PixelFormat::RGBA8);
                return true;
            case kFourccBc5s:
                format = block_format(Codec::Bc5Signed, scene::PixelFormat::RGBA8);
                return true;
            case kFourccRgba16Unorm:
                format = texel_format(Codec::Rgba16Unorm, 64, scene::PixelFormat::RGBA16);
                return true;
            case kFourccRgba16Float:
                format = texel_format(Codec::Rgba16Float, 64, scene::PixelFormat::RGBA32F);
                return true;
            case kFourccRgba32Float:
                format = texel_format(Codec::Rgba32Float, 128, scene::PixelFormat::RGBA32F);
                return true;
            default:
                error = "DDS format " + fourcc_text(fourcc) + " is not supported";
                return false;
            }
        }

        // R8G8B8A8, BC1, BC2, BC3, B8G8R8A8, B8G8R8X8 and BC7 UNORM_SRGB.
        bool dxgi_srgb(uint32_t dxgi) noexcept
        {
            return dxgi == 29 || dxgi == 72 || dxgi == 75 || dxgi == 78 || dxgi == 91 || dxgi == 93 || dxgi == 99;
        }

        bool format_from_dxgi(uint32_t dxgi, Format &format, std::string &error)
        {
            switch (dxgi)
            {
            case 2:
                format = texel_format(Codec::Rgba32Float, 128, scene::PixelFormat::RGBA32F);
                return true;
            case 10:
                format = texel_format(Codec::Rgba16Float, 64, scene::PixelFormat::RGBA32F);
                return true;
            case 11:
                format = texel_format(Codec::Rgba16Unorm, 64, scene::PixelFormat::RGBA16);
                return true;
            case 28:
            case 29:
                format = texel_format(Codec::Rgba8, 32, scene::PixelFormat::RGBA8);
                return true;
            case 71:
            case 72:
                format = block_format(Codec::Bc1, scene::PixelFormat::RGBA8);
                return true;
            case 74:
            case 75:
                format = block_format(Codec::Bc2, scene::PixelFormat::RGBA8);
                return true;
            case 77:
            case 78:
                format = block_format(Codec::Bc3, scene::PixelFormat::RGBA8);
                return true;
            case 80:
                format = block_format(Codec::Bc4Unsigned, scene::PixelFormat::RGBA8);
                return true;
            case 81:
                format = block_format(Codec::Bc4Signed, scene::PixelFormat::RGBA8);
                return true;
            case 83:
                format = block_format(Codec::Bc5Unsigned, scene::PixelFormat::RGBA8);
                return true;
            case 84:
                format = block_format(Codec::Bc5Signed, scene::PixelFormat::RGBA8);
                return true;
            case 87:
            case 91:
                format = texel_format(Codec::Bgra8, 32, scene::PixelFormat::RGBA8);
                return true;
            case 88:
            case 93:
                format = texel_format(Codec::Bgrx8, 32, scene::PixelFormat::RGBA8);
                return true;
            case 95:
                format = block_format(Codec::Bc6hUnsigned, scene::PixelFormat::RGBA32F);
                return true;
            case 96:
                format = block_format(Codec::Bc6hSigned, scene::PixelFormat::RGBA32F);
                return true;
            case 98:
            case 99:
                format = block_format(Codec::Bc7, scene::PixelFormat::RGBA8);
                return true;
            default:
                error = "DDS format " + std::to_string(dxgi) + " is not supported";
                return false;
            }
        }

        bool format_from_masks(
            uint32_t pf_flags,
            uint32_t bits,
            uint32_t r_mask,
            uint32_t g_mask,
            uint32_t b_mask,
            uint32_t a_mask,
            Format &format,
            std::string &error
        )
        {
            if (bits != 8 && bits != 16 && bits != 24 && bits != 32)
            {
                error = "DDS format with " + std::to_string(bits) + " bits per texel is not supported";
                return false;
            }
            format.codec = Codec::Mask;
            format.bits = bits;
            // A channel wider than 8 bits (G16R16, A2R10G10B10) keeps its precision in 16 bits.
            const uint32_t widest =
                std::max({ mask_bits(r_mask), mask_bits(g_mask), mask_bits(b_mask), mask_bits(a_mask) });
            format.output = widest > 8 ? scene::PixelFormat::RGBA16 : scene::PixelFormat::RGBA8;
            if ((pf_flags & kDdpfAlpha) != 0)
            {
                if (a_mask == 0)
                {
                    error = "invalid DDS masks";
                    return false;
                }
                format.alpha_only = true;
                format.use_alpha = true;
                format.a_mask = a_mask;
            }
            else if ((pf_flags & kDdpfLuminance) != 0)
            {
                if (r_mask == 0)
                {
                    error = "invalid DDS masks";
                    return false;
                }
                format.luminance = true;
                format.r_mask = r_mask;
                format.use_alpha = (pf_flags & kDdpfAlphapixels) != 0;
                format.a_mask = a_mask;
            }
            else
            {
                // Two-channel layouts such as G16R16 leave the blue mask zero on purpose.
                if (r_mask == 0 && g_mask == 0 && b_mask == 0)
                {
                    error = "invalid DDS masks";
                    return false;
                }
                format.r_mask = r_mask;
                format.g_mask = g_mask;
                format.b_mask = b_mask;
                format.use_alpha = (pf_flags & kDdpfAlphapixels) != 0;
                format.a_mask = a_mask;
            }
            return true;
        }

        bool read_header(ByteReader &reader, DdsHeader &header) noexcept
        {
            header.header_size = reader.read<uint32_t>();
            header.flags = reader.read<uint32_t>();
            header.height = reader.read<uint32_t>();
            header.width = reader.read<uint32_t>();
            header.pitch = reader.read<uint32_t>(); // dwPitchOrLinearSize
            header.depth = reader.read<uint32_t>();
            header.mip_count = reader.read<uint32_t>();
            reader.skip(11U * sizeof(uint32_t)); // dwReserved1
            header.pf_size = reader.read<uint32_t>();
            header.pf_flags = reader.read<uint32_t>();
            header.fourcc = reader.read<uint32_t>();
            header.bits = reader.read<uint32_t>();
            header.r_mask = reader.read<uint32_t>();
            header.g_mask = reader.read<uint32_t>();
            header.b_mask = reader.read<uint32_t>();
            header.a_mask = reader.read<uint32_t>();
            reader.skip(4); // dwCaps
            header.caps2 = reader.read<uint32_t>();
            reader.skip(8); // dwCaps3, dwCaps4
            reader.skip(4); // dwReserved2
            return reader.ok();
        }

        void decode_block(Codec codec, const uint8_t *block, uint8_t *out) noexcept
        {
            switch (codec)
            {
            case Codec::Bc1:
            case Codec::Bc2:
            case Codec::Bc3:
            {
                alignas(4) uint8_t texels[64];
                if (codec == Codec::Bc1)
                {
                    bc::decode_bc1(block, texels);
                }
                else if (codec == Codec::Bc2)
                {
                    bc::decode_bc2(block, texels);
                }
                else
                {
                    bc::decode_bc3(block, texels);
                }
                std::memcpy(out, texels, sizeof(texels));
                break;
            }
            case Codec::Bc4Unsigned:
            {
                alignas(4) uint8_t values[16];
                bcdec_bc4(block, values, 4, 0);
                for (size_t i = 0; i < 16; i++)
                {
                    out[i * 4] = values[i];
                    out[(i * 4) + 1] = 0;
                    out[(i * 4) + 2] = 0;
                    out[(i * 4) + 3] = 255;
                }
                break;
            }
            case Codec::Bc5Unsigned:
            {
                alignas(4) uint8_t values[32];
                bcdec_bc5(block, values, 8, 0);
                for (size_t i = 0; i < 16; i++)
                {
                    out[i * 4] = values[i * 2];
                    out[(i * 4) + 1] = values[(i * 2) + 1];
                    out[(i * 4) + 2] = 0;
                    out[(i * 4) + 3] = 255;
                }
                break;
            }
            case Codec::Bc4Signed:
            {
                alignas(4) float values[16];
                bcdec_bc4_float(block, values, 4, 1);
                for (size_t i = 0; i < 16; i++)
                {
                    out[i * 4] = signed_to_unorm(values[i]);
                    out[(i * 4) + 1] = 0;
                    out[(i * 4) + 2] = 0;
                    out[(i * 4) + 3] = 255;
                }
                break;
            }
            case Codec::Bc5Signed:
            {
                alignas(4) float values[32];
                bcdec_bc5_float(block, values, 8, 1);
                for (size_t i = 0; i < 16; i++)
                {
                    out[i * 4] = signed_to_unorm(values[i * 2]);
                    out[(i * 4) + 1] = signed_to_unorm(values[(i * 2) + 1]);
                    out[(i * 4) + 2] = 0;
                    out[(i * 4) + 3] = 255;
                }
                break;
            }
            case Codec::Bc6hUnsigned:
            case Codec::Bc6hSigned:
            {
                alignas(4) float values[48];
                bcdec_bc6h_float(block, values, 12, codec == Codec::Bc6hSigned ? 1 : 0);
                for (size_t i = 0; i < 16; i++)
                {
                    const float rgba[4] = { values[i * 3], values[(i * 3) + 1], values[(i * 3) + 2], 1.0f };
                    std::memcpy(out + (i * 16), rgba, sizeof(rgba));
                }
                break;
            }
            case Codec::Bc7:
            {
                alignas(4) uint8_t texels[64];
                bcdec_bc7(block, texels, 16);
                std::memcpy(out, texels, sizeof(texels));
                break;
            }
            default:
                break;
            }
        }

        void blit_block(
            const uint8_t *texels,
            uint32_t bytes_per_texel,
            uint32_t width,
            uint32_t height,
            uint32_t block_x,
            uint32_t block_y,
            uint8_t *dst
        )
        {
            const size_t row_bytes = static_cast<size_t>(width) * bytes_per_texel;
            for (uint32_t r = 0; r < 4; r++)
            {
                const uint32_t y = (block_y * 4) + r;
                if (y >= height)
                {
                    break;
                }
                for (uint32_t c = 0; c < 4; c++)
                {
                    const uint32_t x = (block_x * 4) + c;
                    if (x >= width)
                    {
                        break;
                    }
                    const size_t source = ((static_cast<size_t>(r) * 4) + c) * bytes_per_texel;
                    const size_t target =
                        (static_cast<size_t>(y) * row_bytes) + (static_cast<size_t>(x) * bytes_per_texel);
                    std::memcpy(dst + target, texels + source, bytes_per_texel);
                }
            }
        }

        void decode_block_level(const Format &format, const uint8_t *src, scene::ImageLevel &level)
        {
            const uint32_t blocks_x = (level.width + 3) / 4;
            const uint32_t blocks_y = (level.height + 3) / 4;
            const uint32_t texel_bytes = output_bytes_per_texel(format.output);
            const uint32_t source_block_bytes = block_bytes(format.codec);
            for (uint32_t by = 0; by < blocks_y; by++)
            {
                for (uint32_t bx = 0; bx < blocks_x; bx++)
                {
                    const size_t block_index = (static_cast<size_t>(by) * blocks_x) + bx;
                    alignas(4) uint8_t texels[16 * 16];
                    decode_block(format.codec, src + (block_index * source_block_bytes), texels);
                    blit_block(texels, texel_bytes, level.width, level.height, bx, by, level.pixels.data());
                }
            }
        }

        void decode_texel_level(Codec codec, const uint8_t *src, scene::ImageLevel &level)
        {
            const size_t texel_count = static_cast<size_t>(level.width) * level.height;
            uint8_t *dst = level.pixels.data();
            switch (codec)
            {
            case Codec::Rgba8:
                std::memcpy(dst, src, texel_count * 4);
                break;
            case Codec::Bgra8:
            case Codec::Bgrx8:
                for (size_t i = 0; i < texel_count; i++)
                {
                    const uint8_t *p = src + (i * 4);
                    dst[i * 4] = p[2];
                    dst[(i * 4) + 1] = p[1];
                    dst[(i * 4) + 2] = p[0];
                    dst[(i * 4) + 3] = static_cast<uint8_t>(codec == Codec::Bgra8 ? p[3] : 255);
                }
                break;
            case Codec::Rgba16Unorm:
                for (size_t i = 0; i < texel_count; i++)
                {
                    for (size_t c = 0; c < 4; c++)
                    {
                        const size_t component = (i * 4) + c;
                        const auto value = load_le<uint16_t>(src + (component * 2));
                        std::memcpy(dst + (component * 2), &value, sizeof(value));
                    }
                }
                break;
            case Codec::Rgba16Float:
                for (size_t i = 0; i < texel_count; i++)
                {
                    for (size_t c = 0; c < 4; c++)
                    {
                        const size_t component = (i * 4) + c;
                        const float value = half_to_float(load_le<uint16_t>(src + (component * 2)));
                        std::memcpy(dst + (component * 4), &value, sizeof(value));
                    }
                }
                break;
            case Codec::Rgba32Float:
                for (size_t i = 0; i < texel_count; i++)
                {
                    for (size_t c = 0; c < 4; c++)
                    {
                        const size_t component = (i * 4) + c;
                        const auto value = load_le<float>(src + (component * 4));
                        std::memcpy(dst + (component * 4), &value, sizeof(value));
                    }
                }
                break;
            default:
                break;
            }
        }

        void decode_mask_level(const Format &format, const uint8_t *src, scene::ImageLevel &level)
        {
            const size_t texel_bytes = format.bits / 8;
            const size_t texel_count = static_cast<size_t>(level.width) * level.height;
            for (size_t i = 0; i < texel_count; i++)
            {
                const uint8_t *p = src + (i * texel_bytes);
                uint32_t texel = 0;
                if (texel_bytes == 1)
                {
                    texel = p[0];
                }
                else if (texel_bytes == 2)
                {
                    texel = load_le<uint16_t>(p);
                }
                else if (texel_bytes == 3)
                {
                    texel = static_cast<uint32_t>(p[0]) | (static_cast<uint32_t>(p[1]) << 8U) |
                            (static_cast<uint32_t>(p[2]) << 16U);
                }
                else
                {
                    texel = load_le<uint32_t>(p);
                }

                const bool wide = format.output == scene::PixelFormat::RGBA16;
                const uint32_t full = wide ? 65535 : 255;
                uint32_t r = 0;
                uint32_t g = 0;
                uint32_t b = 0;
                if (!format.alpha_only)
                {
                    if (format.luminance)
                    {
                        r = mask_channel(texel, format.r_mask, full);
                        g = r;
                        b = r;
                    }
                    else
                    {
                        r = mask_channel(texel, format.r_mask, full);
                        g = mask_channel(texel, format.g_mask, full);
                        b = mask_channel(texel, format.b_mask, full);
                    }
                }
                const uint32_t a =
                    format.use_alpha && format.a_mask != 0 ? mask_channel(texel, format.a_mask, full) : full;
                if (wide)
                {
                    const uint16_t out[4] = { static_cast<uint16_t>(r), static_cast<uint16_t>(g),
                                              static_cast<uint16_t>(b), static_cast<uint16_t>(a) };
                    std::memcpy(level.pixels.data() + (i * 8), out, sizeof(out));
                }
                else
                {
                    uint8_t *out = level.pixels.data() + (i * 4);
                    out[0] = static_cast<uint8_t>(r);
                    out[1] = static_cast<uint8_t>(g);
                    out[2] = static_cast<uint8_t>(b);
                    out[3] = static_cast<uint8_t>(a);
                }
            }
        }

        void decode_level(const Format &format, const uint8_t *src, scene::ImageLevel &level)
        {
            if (is_block_codec(format.codec))
            {
                decode_block_level(format, src, level);
            }
            else if (format.codec == Codec::Mask)
            {
                decode_mask_level(format, src, level);
            }
            else
            {
                decode_texel_level(format.codec, src, level);
            }
        }

        void unpack_bc1(const uint32_t *decoded, uint8_t (&texels)[64]) noexcept
        {
            for (size_t i = 0; i < 16; i++)
            {
                const uint32_t value = decoded[i];
                texels[i * 4] = static_cast<uint8_t>(value & 0xFFU);
                texels[(i * 4) + 1] = static_cast<uint8_t>((value >> 8U) & 0xFFU);
                texels[(i * 4) + 2] = static_cast<uint8_t>((value >> 16U) & 0xFFU);
                texels[(i * 4) + 3] = static_cast<uint8_t>(value >> 24U);
            }
        }

        // The BC2/BC3 color half is always four-color; bcdec_bc1 chooses three-color mode when
        // c0 <= c1, so rebuild the endpoints and indices into the four-color case first.
        void decode_opaque_color_block(const uint8_t *color, uint8_t (&texels)[64]) noexcept
        {
            auto c0 = load_le<uint16_t>(color);
            auto c1 = load_le<uint16_t>(color + 2);
            auto indices = load_le<uint32_t>(color + 4);
            if (c0 < c1)
            {
                const uint16_t swap = c0;
                c0 = c1;
                c1 = swap;
                uint32_t flipped = 0;
                for (uint32_t i = 0; i < 16; i++)
                {
                    const uint32_t index = (indices >> (2 * i)) & 0x3U;
                    flipped |= (index ^ 1U) << (2 * i);
                }
                indices = flipped;
            }
            else if (c0 == c1)
            {
                uint32_t fixed = 0;
                for (uint32_t i = 0; i < 16; i++)
                {
                    const uint32_t index = (indices >> (2 * i)) & 0x3U;
                    fixed |= (index == 3U ? 0U : index) << (2 * i);
                }
                indices = fixed;
            }

            uint8_t rebuilt[8];
            store_le16(rebuilt, c0);
            store_le16(rebuilt + 2, c1);
            store_le32(rebuilt + 4, indices);
            alignas(4) uint32_t decoded[16];
            bcdec_bc1(rebuilt, decoded, 16);
            unpack_bc1(decoded, texels);
        }

        void decode_smooth_alpha(const uint8_t *block, uint8_t *texels) noexcept
        {
            const auto bits = load_le<uint64_t>(block);
            uint8_t alpha[8];
            alpha[0] = static_cast<uint8_t>(bits & 0xFFU);
            alpha[1] = static_cast<uint8_t>((bits >> 8U) & 0xFFU);
            if (alpha[0] > alpha[1])
            {
                alpha[2] = static_cast<uint8_t>(((6 * alpha[0]) + alpha[1]) / 7);
                alpha[3] = static_cast<uint8_t>(((5 * alpha[0]) + (2 * alpha[1])) / 7);
                alpha[4] = static_cast<uint8_t>(((4 * alpha[0]) + (3 * alpha[1])) / 7);
                alpha[5] = static_cast<uint8_t>(((3 * alpha[0]) + (4 * alpha[1])) / 7);
                alpha[6] = static_cast<uint8_t>(((2 * alpha[0]) + (5 * alpha[1])) / 7);
                alpha[7] = static_cast<uint8_t>((alpha[0] + (6 * alpha[1])) / 7);
            }
            else
            {
                alpha[2] = static_cast<uint8_t>(((4 * alpha[0]) + alpha[1]) / 5);
                alpha[3] = static_cast<uint8_t>(((3 * alpha[0]) + (2 * alpha[1])) / 5);
                alpha[4] = static_cast<uint8_t>(((2 * alpha[0]) + (3 * alpha[1])) / 5);
                alpha[5] = static_cast<uint8_t>((alpha[0] + (4 * alpha[1])) / 5);
                alpha[6] = 0;
                alpha[7] = 255;
            }
            const uint64_t indices = bits >> 16U;
            for (size_t i = 0; i < 16; i++)
            {
                texels[(i * 4) + 3] = alpha[(indices >> (3 * i)) & 0x7U];
            }
        }
    } // namespace

    namespace bc
    {
        void decode_bc1(const uint8_t *block, uint8_t (&texels)[64])
        {
            alignas(4) uint32_t decoded[16];
            bcdec_bc1(block, decoded, 16);
            unpack_bc1(decoded, texels);
        }

        void decode_bc2(const uint8_t *block, uint8_t (&texels)[64])
        {
            decode_opaque_color_block(block + 8, texels);
            const auto alpha = load_le<uint64_t>(block);
            for (size_t i = 0; i < 16; i++)
            {
                texels[(i * 4) + 3] = static_cast<uint8_t>(((alpha >> (4 * i)) & 0xFU) * 17U);
            }
        }

        void decode_bc3(const uint8_t *block, uint8_t (&texels)[64])
        {
            decode_opaque_color_block(block + 8, texels);
            decode_smooth_alpha(block, texels);
        }
    } // namespace bc

    bool is_dds(const uint8_t *data, size_t size) noexcept
    {
        return data != nullptr && size >= 4 && data[0] == 'D' && data[1] == 'D' && data[2] == 'S' && data[3] == ' ';
    }

    bool decode_dds(const uint8_t *data, size_t size, scene::Image &image, std::string &error)
    {
        try
        {
            if (!is_dds(data, size))
            {
                error = "not a DDS file";
                return false;
            }

            ByteReader reader(data + 4, size - 4, ByteOrder::Little);
            DdsHeader header;
            if (!read_header(reader, header))
            {
                error = "DDS data truncated";
                return false;
            }
            if (header.header_size != kDdsHeaderSize || header.pf_size != kDdsPixelFormatSize)
            {
                error = "bad DDS header size";
                return false;
            }

            bool dx10 = false;
            uint32_t dxgi_format = 0;
            bool premultiplied =
                (header.pf_flags & kDdpfFourcc) != 0 && (header.fourcc == kFourccDxt2 || header.fourcc == kFourccDxt4);
            if ((header.pf_flags & kDdpfFourcc) != 0 && header.fourcc == kFourccDx10)
            {
                dx10 = true;
                dxgi_format = reader.read<uint32_t>();
                const auto dimension = reader.read<uint32_t>();
                const auto misc = reader.read<uint32_t>();
                const auto array_size = reader.read<uint32_t>();
                const auto misc2 = reader.read<uint32_t>();
                premultiplied = (misc2 & kDdsAlphaModeMask) == kDdsAlphaModePremultiplied;
                if (!reader.ok())
                {
                    error = "DDS data truncated";
                    return false;
                }
                if (dimension != kD3d10ResourceDimensionTexture2d)
                {
                    error = "only 2D DDS textures are supported";
                    return false;
                }
                if ((misc & kD3d10ResourceMiscTextureCube) != 0)
                {
                    error = "DDS cube maps are not supported";
                    return false;
                }
                if (array_size != 1)
                {
                    error = "DDS texture arrays are not supported";
                    return false;
                }
            }
            else
            {
                if ((header.caps2 & kDdsc2CubeMap) != 0)
                {
                    error = "DDS cube maps are not supported";
                    return false;
                }
                if ((header.caps2 & kDdsc2Volume) != 0 || ((header.flags & kDdsdDepth) != 0 && header.depth > 1))
                {
                    error = "DDS volume textures are not supported";
                    return false;
                }
            }

            if (header.width < 1 || header.width > kDdsMaxDimension || header.height < 1 ||
                header.height > kDdsMaxDimension)
            {
                error = "DDS size " + std::to_string(header.width) + "x" + std::to_string(header.height) +
                        " is not supported";
                return false;
            }

            // Writers often store mips and fill dwMipMapCount without setting DDSD_MIPMAPCOUNT,
            // and DirectXTex reads the count whatever the flag says. Without the flag, a count the
            // size or the data cannot hold means the file has one level.
            const bool declared_mips = (header.flags & kDdsdMipMapCount) != 0;
            uint32_t mip_count = std::max(header.mip_count, 1U);
            uint32_t max_mip_count = 1;
            for (uint32_t size_limit = std::max(header.width, header.height); size_limit > 1; size_limit >>= 1U)
            {
                max_mip_count++;
            }
            if (mip_count > max_mip_count)
            {
                if (declared_mips)
                {
                    error = "DDS declares " + std::to_string(mip_count) + " mip levels for " +
                            std::to_string(header.width) + "x" + std::to_string(header.height);
                    return false;
                }
                mip_count = 1;
            }

            Format format;
            bool declared_srgb = false;
            if ((header.pf_flags & kDdpfBumpdudv) != 0)
            {
                error = "DDS bump formats are not supported";
                return false;
            }
            if (dx10)
            {
                if (!format_from_dxgi(dxgi_format, format, error))
                {
                    return false;
                }
                declared_srgb = dxgi_srgb(dxgi_format);
            }
            else if ((header.pf_flags & kDdpfFourcc) != 0)
            {
                if (!format_from_fourcc(header.fourcc, format, error))
                {
                    return false;
                }
            }
            else if ((header.pf_flags & (kDdpfRgb | kDdpfLuminance | kDdpfAlpha)) != 0)
            {
                if (!format_from_masks(
                        header.pf_flags, header.bits, header.r_mask, header.g_mask, header.b_mask, header.a_mask,
                        format, error
                    ))
                {
                    return false;
                }
            }
            else
            {
                error = "DDS format is not supported";
                return false;
            }

            std::vector<size_t> strides;
            std::vector<size_t> level_sizes;
            size_t payload_size = 0;
            // Lays out `levels` levels with the declared pitch or packed rows, and tells whether
            // the data holds them.
            const auto layout_fits = [&](uint32_t levels, bool packed)
            {
                mip_count = levels;
                strides = row_strides(header, format, mip_count);
                level_sizes.assign(mip_count, 0);
                payload_size = 0;
                for (uint32_t level_index = 0; level_index < mip_count; level_index++)
                {
                    const uint32_t width = std::max(1U, header.width >> level_index);
                    const uint32_t height = std::max(1U, header.height >> level_index);
                    if (packed)
                    {
                        strides[level_index] = packed_row_bytes(format, width);
                    }
                    size_t level_size = 0;
                    const bool sized = is_block_codec(format.codec)
                                           ? level_data_size(format, width, height, level_size)
                                           : checked_mul(strides[level_index], height, level_size);
                    if (!sized || !checked_add(payload_size, level_size, payload_size))
                    {
                        return false;
                    }
                    level_sizes[level_index] = level_size;
                }
                return reader.remaining() >= payload_size;
            };
            // A writer that set a pitch but stored packed rows leaves too little data for the
            // padding; packed rows are what fits. Every level count is tried with both before an
            // undeclared count falls back to one level.
            const uint32_t stated_mips = mip_count;
            const bool fits = layout_fits(stated_mips, false) || layout_fits(stated_mips, true) ||
                              (!declared_mips && stated_mips > 1 && (layout_fits(1, false) || layout_fits(1, true)));
            if (!fits)
            {
                error = "DDS data truncated";
                return false;
            }
            const uint8_t *payload = reader.bytes(payload_size);
            if (payload == nullptr)
            {
                error = "DDS data truncated";
                return false;
            }

            std::vector<scene::ImageLevel> levels;
            levels.reserve(mip_count);
            size_t offset = 0;
            for (uint32_t level_index = 0; level_index < mip_count; level_index++)
            {
                scene::ImageLevel level;
                level.width = std::max(1U, header.width >> level_index);
                level.height = std::max(1U, header.height >> level_index);
                size_t pixel_count = 0;
                size_t byte_count = 0;
                // On 32-bit hosts a 16384 x 8192 float level is 2 GiB, past what a vector can
                // hold, and resize would throw length_error rather than bad_alloc.
                if (!checked_mul(static_cast<size_t>(level.width), level.height, pixel_count) ||
                    !checked_mul(pixel_count, output_bytes_per_texel(format.output), byte_count) ||
                    byte_count > level.pixels.max_size())
                {
                    error = "DDS level too large";
                    return false;
                }
                try
                {
                    level.pixels.resize(byte_count);
                }
                catch (const std::bad_alloc &)
                {
                    error = "out of memory";
                    return false;
                }
                const size_t row = packed_row_bytes(format, level.width);
                if (!is_block_codec(format.codec) && strides[level_index] != row)
                {
                    std::vector<uint8_t> packed(row * level.height);
                    for (size_t y = 0; y < level.height; y++)
                    {
                        std::memcpy(packed.data() + (y * row), payload + offset + (y * strides[level_index]), row);
                    }
                    decode_level(format, packed.data(), level);
                }
                else
                {
                    decode_level(format, payload + offset, level);
                }
                offset += level_sizes[level_index];
                levels.push_back(std::move(level));
            }

            if (premultiplied)
            {
                for (scene::ImageLevel &level : levels)
                {
                    unpremultiply(format.output, declared_srgb, level);
                }
            }
            image.format = format.output;
            image.levels = std::move(levels);
            image.source_channels = stored_channels(format);
            // Only the DXGI *_SRGB formats declare a transfer function; the UNORM formats are
            // what tools write for color and data alike.
            image.declared_space = declared_srgb ? scene::ColorSpace::SRGB : scene::ColorSpace::Unknown;
            return true;
        }
        catch (const std::bad_alloc &)
        {
            try
            {
                error = "out of memory";
            }
            catch (const std::bad_alloc &)
            {
                error.clear();
            }
            return false;
        }
    }
} // namespace importer

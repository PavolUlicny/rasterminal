#include "src/render/gpu/metal/device.h"

#include "src/platform/expected.h"
#include "src/render/gpu/layer.h"
#include "src/render/gpu/metal/create.h"
#include "src/render/gpu/selection.h"

#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

#include <algorithm>
#include <bit>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace render::gpu::metal
{
    namespace
    {
        constexpr uint64_t MIN_STAGING_BYTES = uint64_t{ 16 } << 20U;
        // Buffer-to-texture copies need offsets that are multiples of the texel size; 16 covers
        // RGBA32Float.
        constexpr uint64_t STAGING_ALIGNMENT = 16;
        // Validation rejects a bound buffer shorter than one element of the struct the shader
        // reads from it, even where the shader reads none. The largest the shaders declare is
        // shading's 640-byte frame record. Buffers smaller than this, and the placeholder, get
        // this many bytes.
        constexpr uint64_t MIN_BUFFER_BYTES = 4096;
        constexpr uint32_t MAX_TEXTURE_SIZE = 16384;
        // Apple GPUs allow up to 2048 layers in a 2D array texture.
        constexpr uint32_t MAX_TEXTURE_LAYERS = 2048;

        uint64_t align_up(uint64_t value, uint64_t alignment)
        {
            return (value + alignment - 1) / alignment * alignment;
        }

        // The first baseline requirement the device lacks, or empty when it has them all. The
        // family is not checked: Apple's paravirtual device under-reports it, and every Apple GPU
        // is Apple7 or later.
        std::string missing_requirement(id<MTLDevice> device)
        {
            if (device.argumentBuffersSupport < MTLArgumentBuffersTier2)
            {
                return "argument buffers tier 2";
            }
            if (device.readWriteTextureSupport < MTLReadWriteTextureTier2)
            {
                return "read-write textures tier 2";
            }
            if (!device.hasUnifiedMemory)
            {
                return "unified memory";
            }
            return {};
        }

        Candidate candidate_of(id<MTLDevice> device)
        {
            return { .name = text(device.name),
                     .api = Api::Metal,
                     .type = device.hasUnifiedMemory ? DeviceType::Integrated : DeviceType::Discrete,
                     .missing = missing_requirement(device) };
        }

        // Whether a Metal validation layer is on, which only the environment decides.
        bool environment_flag(const char *name)
        {
            // Read once when the device is created; only the app's main sets these, before any
            // thread starts.
            const char *value = std::getenv(name); // NOLINT(concurrency-mt-unsafe)
            return value != nullptr && std::string_view(value) == "1";
        }

        std::string driver_text()
        {
            std::string driver = "Metal, macOS " + text([NSProcessInfo processInfo].operatingSystemVersionString);
            const bool api = environment_flag("MTL_DEBUG_LAYER");
            const bool shader = environment_flag("MTL_SHADER_VALIDATION");
            if (api || shader)
            {
                driver += api && shader ? ", API and shader validation"
                          : api         ? ", API validation"
                                        : ", shader validation";
            }
            return driver;
        }

        MTLSamplerAddressMode address_mode(Wrap wrap)
        {
            switch (wrap)
            {
            case Wrap::MirroredRepeat:
                return MTLSamplerAddressModeMirrorRepeat;
            case Wrap::ClampToEdge:
                return MTLSamplerAddressModeClampToEdge;
            // Zero outside the texture needs no border color, which Apple's paravirtual device
            // does not support in any color.
            case Wrap::ClampToBorder:
                return MTLSamplerAddressModeClampToZero;
            case Wrap::Repeat:
                break;
            }
            return MTLSamplerAddressModeRepeat;
        }

        MTLSamplerMinMagFilter min_mag_filter(Filter filter)
        {
            return filter == Filter::Nearest ? MTLSamplerMinMagFilterNearest : MTLSamplerMinMagFilterLinear;
        }

        MTLTextureType texture_type(TextureKind kind)
        {
            switch (kind)
            {
            case TextureKind::Cube:
                return MTLTextureTypeCube;
            case TextureKind::Array:
                return MTLTextureType2DArray;
            case TextureKind::Flat:
                break;
            }
            return MTLTextureType2D;
        }

        // Rejects what Metal would refuse, before it sees the descriptor: under the debug layer in
        // assert mode an invalid descriptor aborts the process instead of returning nil.
        void check_texture(const TextureDesc &desc, uint32_t width, uint32_t height, uint32_t levels)
        {
            const std::string name = desc.name != nullptr ? desc.name : "";
            if (width > MAX_TEXTURE_SIZE || height > MAX_TEXTURE_SIZE)
            {
                throw std::runtime_error(
                    "texture " + name + " of " + std::to_string(width) + "x" + std::to_string(height) +
                    " is larger than the GPU's " + std::to_string(MAX_TEXTURE_SIZE)
                );
            }
            const auto full_chain = static_cast<uint32_t>(std::bit_width(std::max(width, height)));
            if (levels > full_chain)
            {
                throw std::runtime_error("texture " + name + " has more levels than its size allows");
            }
            if (desc.kind == TextureKind::Cube && width != height)
            {
                throw std::runtime_error("cube texture " + name + " is not square");
            }
            if (desc.kind == TextureKind::Array && desc.layers > MAX_TEXTURE_LAYERS)
            {
                throw std::runtime_error("texture " + name + " has more layers than the GPU allows");
            }
            const bool depth = desc.format == Format::D32Float;
            if ((depth && (desc.usage.color_target || desc.usage.storage)) || (!depth && desc.usage.depth_target))
            {
                throw std::runtime_error("texture " + name + " has a usage its format cannot take");
            }
        }
    } // namespace

    NSString *label(const char *name)
    {
        return [NSString stringWithUTF8String:name != nullptr ? name : ""];
    }

    std::string text(NSString *string)
    {
        const char *utf8 = string.UTF8String;
        return utf8 != nullptr ? std::string(utf8) : std::string();
    }

    platform::Expected<std::unique_ptr<Device>, DeviceError>
    MetalDevice::create(size_t index, const Candidate &listed, const DeviceRequest &request)
    {
        @autoreleasepool
        {
            NSArray<id<MTLDevice>> *const devices = MTLCopyAllDevices();
            if (index >= devices.count || text(devices[index].name) != listed.name)
            {
                return platform::Unexpected{ DeviceError{
                    .message = listed.name + ": the Metal devices changed while one was chosen", .devices = {} } };
            }
            std::unique_ptr<MetalDevice> device(new MetalDevice());
            try
            {
                device->setup(devices[index], request);
            }
            catch (const std::runtime_error &error)
            {
                return platform::Unexpected{ DeviceError{ .message = listed.name + ": " + error.what(),
                                                          .devices = {} } };
            }
            return std::unique_ptr<Device>(std::move(device));
        }
    }

    void MetalDevice::setup(id<MTLDevice> device, const DeviceRequest &request)
    {
        m_device = device;
        m_compile_delay = request.compile_delay;
        // The passes' fences order every access they declare, which is all Apple GPUs need. Apple's
        // paravirtual device still renders some frames wrong with untracked resources, even with
        // each pass in its own command buffer waited to completion, so there Metal tracks hazards
        // as well.
        m_track_hazards = [device.name isEqualToString:@"Apple Paravirtual device"];
        m_queue = [device newCommandQueue];
        if (m_queue == nil)
        {
            throw std::runtime_error("newCommandQueue failed");
        }
        m_queue.label = @"rasterminal";
        // Residency sets need the Apple6 family, which Apple's paravirtual device lacks. Asking such
        // a device for one aborts under the debug layer in assert mode instead of returning nil.
        if (!request.metal_residency_fallback && [device supportsFamily:MTLGPUFamilyApple6])
        {
            if (@available(macOS 15.0, *))
            {
                MTLResidencySetDescriptor *const descriptor = [[MTLResidencySetDescriptor alloc] init];
                descriptor.label = @"rasterminal";
                NSError *error = nil;
                const id<MTLResidencySet> set = [device newResidencySetWithDescriptor:descriptor error:&error];
                if (set != nil)
                {
                    [m_queue addResidencySet:set];
                    m_residency_set = set;
                }
            }
        }

        m_info.name = text(device.name);
        m_info.api = api_name(Api::Metal);
        m_info.type = DeviceType::Integrated;
        m_info.driver = driver_text();
        m_info.memory_budget = device.recommendedMaxWorkingSetSize;
        if (request.memory_budget != 0)
        {
            m_info.memory_budget = std::min(m_info.memory_budget, request.memory_budget);
        }
        m_info.max_texture_size = MAX_TEXTURE_SIZE;
        // The shaders address byte buffers with 32-bit offsets.
        m_info.max_buffer_bytes = std::min<uint64_t>(device.maxBufferLength, UINT32_MAX);
        m_info.texture_slots = MAX_TEXTURE_SLOTS;
        m_info.sampler_slots =
            static_cast<uint32_t>(std::min<uint64_t>(MAX_SAMPLER_SLOTS, device.maxArgumentBufferSamplerCount));
        m_info.filters_rgba16_unorm = true;
        // Apple GPUs sample counters only at stage boundaries, and Apple's paravirtual device not
        // at all.
        if ([device supportsCounterSampling:MTLCounterSamplingPointAtStageBoundary])
        {
            for (id<MTLCounterSet> set in device.counterSets)
            {
                if ([set.name isEqualToString:MTLCommonCounterSetTimestamp])
                {
                    m_timestamp_set = set;
                }
            }
        }
        m_info.timestamps = m_timestamp_set != nil;
        [device sampleTimestamps:&m_first_cpu gpuTimestamp:&m_first_gpu];

        m_buffers.emplace_back();
        m_textures.emplace_back();
        m_samplers.push_back(nil);
        m_pipelines.emplace_back();
        m_texture_table = new_shared_buffer(uint64_t{ m_info.texture_slots } * sizeof(MTLResourceID), @"texture slots");
        m_sampler_table = new_shared_buffer(uint64_t{ m_info.sampler_slots } * sizeof(MTLResourceID), @"sampler slots");
        m_placeholder = new_shared_buffer(MIN_BUFFER_BYTES, @"placeholder");
        m_slot_textures.assign(m_info.texture_slots, 0);
        m_upload_fence = [device newFence];
        ensure_staging(MIN_STAGING_BYTES);
    }

    MetalDevice::~MetalDevice()
    {
        @autoreleasepool
        {
            if (m_residency_set != nil)
            {
                if (@available(macOS 15.0, *))
                {
                    [m_queue removeResidencySet:m_residency_set];
                }
            }
            m_buffers.clear();
            m_textures.clear();
            m_pipelines.clear();
            m_libraries.clear();
            m_residency_set = nil;
            m_queue = nil;
            m_device = nil;
        }
    }

    id<MTLBuffer> MetalDevice::new_shared_buffer(uint64_t size, NSString *name)
    {
        const MTLResourceOptions options =
            MTLResourceStorageModeShared |
            (m_track_hazards ? MTLResourceHazardTrackingModeTracked : MTLResourceHazardTrackingModeUntracked);
        const id<MTLBuffer> made = [m_device newBufferWithLength:size options:options];
        if (made == nil)
        {
            throw std::runtime_error(
                "newBufferWithLength failed for " + text(name) + " (" + std::to_string(size) + " bytes)"
            );
        }
        made.label = name;
        make_resident(made);
        return made;
    }

    void MetalDevice::make_resident(id<MTLResource> resource)
    {
        if (m_residency_set == nil)
        {
            return;
        }
        if (@available(macOS 15.0, *))
        {
            const id<MTLResidencySet> set = m_residency_set;
            [set addAllocation:resource];
            m_residency_dirty = true;
        }
    }

    void MetalDevice::evict(id<MTLResource> resource)
    {
        if (m_residency_set == nil)
        {
            return;
        }
        if (@available(macOS 15.0, *))
        {
            const id<MTLResidencySet> set = m_residency_set;
            [set removeAllocation:resource];
            m_residency_dirty = true;
        }
    }

    void MetalDevice::commit_residency()
    {
        if (!m_residency_dirty)
        {
            return;
        }
        if (@available(macOS 15.0, *))
        {
            const id<MTLResidencySet> set = m_residency_set;
            [set commit];
        }
        m_residency_dirty = false;
    }

    MetalDevice::Buffer &MetalDevice::buffer(BufferHandle handle)
    {
        if (handle.index == 0 || handle.index >= m_buffers.size() || m_buffers[handle.index].buffer == nil)
        {
            throw std::invalid_argument("not a live buffer");
        }
        return m_buffers[handle.index];
    }

    const MetalDevice::Buffer &MetalDevice::buffer(BufferHandle handle) const
    {
        if (handle.index == 0 || handle.index >= m_buffers.size() || m_buffers[handle.index].buffer == nil)
        {
            throw std::invalid_argument("not a live buffer");
        }
        return m_buffers[handle.index];
    }

    MetalDevice::Texture &MetalDevice::texture(TextureHandle handle)
    {
        if (handle.index == 0 || handle.index >= m_textures.size() || m_textures[handle.index].texture == nil)
        {
            throw std::invalid_argument("not a live texture");
        }
        return m_textures[handle.index];
    }

    BufferHandle MetalDevice::create_buffer(const BufferDesc &desc)
    {
        @autoreleasepool
        {
            Buffer made;
            made.size = std::max<uint64_t>(desc.size, 4);
            made.readback = desc.usage.readback;
            if (made.size > m_info.max_buffer_bytes)
            {
                throw std::runtime_error(
                    "buffer " + std::string(desc.name) + " of " + std::to_string(made.size) +
                    " bytes is larger than the GPU's largest of " + std::to_string(m_info.max_buffer_bytes)
                );
            }
            made.buffer = new_shared_buffer(std::max(made.size, MIN_BUFFER_BYTES), label(desc.name));

            uint32_t index = 0;
            if (!m_free_buffers.empty())
            {
                index = m_free_buffers.back();
                m_free_buffers.pop_back();
                m_buffers[index] = std::move(made);
            }
            else
            {
                index = static_cast<uint32_t>(m_buffers.size());
                m_buffers.push_back(std::move(made));
            }
            return BufferHandle{ index };
        }
    }

    TextureHandle MetalDevice::create_texture(const TextureDesc &desc)
    {
        @autoreleasepool
        {
            Texture made;
            made.desc = desc;
            made.desc.width = std::max(desc.width, 1U);
            made.desc.height = std::max(desc.height, 1U);
            made.desc.levels = std::max(desc.levels, 1U);
            made.layers = desc.kind == TextureKind::Cube    ? 6
                          : desc.kind == TextureKind::Array ? std::max(desc.layers, 1U)
                                                            : 1;
            check_texture(desc, made.desc.width, made.desc.height, made.desc.levels);

            MTLTextureDescriptor *const descriptor = [[MTLTextureDescriptor alloc] init];
            descriptor.textureType = texture_type(desc.kind);
            descriptor.pixelFormat = format_info(desc.format).format;
            descriptor.width = made.desc.width;
            descriptor.height = made.desc.height;
            descriptor.mipmapLevelCount = made.desc.levels;
            descriptor.arrayLength = desc.kind == TextureKind::Array ? made.layers : 1;
            descriptor.storageMode = MTLStorageModePrivate;
            descriptor.hazardTrackingMode =
                m_track_hazards ? MTLHazardTrackingModeTracked : MTLHazardTrackingModeUntracked;
            MTLTextureUsage usage = MTLTextureUsageUnknown;
            if (desc.usage.sampled)
            {
                usage |= MTLTextureUsageShaderRead;
            }
            if (desc.usage.storage)
            {
                usage |= MTLTextureUsageShaderRead | MTLTextureUsageShaderWrite;
            }
            if (desc.usage.color_target || desc.usage.depth_target)
            {
                usage |= MTLTextureUsageRenderTarget;
            }
            descriptor.usage = usage;
            made.texture = [m_device newTextureWithDescriptor:descriptor];
            if (made.texture == nil)
            {
                throw std::runtime_error("newTextureWithDescriptor failed for " + std::string(desc.name));
            }
            made.texture.label = label(desc.name);
            // An sRGB view of RGBA8 needs no pixel-format-view usage, which would cost compression.
            if (desc.both_views && (desc.format == Format::RGBA8Unorm || desc.format == Format::RGBA8Srgb))
            {
                made.srgb_view = [made.texture newTextureViewWithPixelFormat:MTLPixelFormatRGBA8Unorm_sRGB];
                made.linear_view = [made.texture newTextureViewWithPixelFormat:MTLPixelFormatRGBA8Unorm];
                if (made.srgb_view == nil || made.linear_view == nil)
                {
                    throw std::runtime_error("newTextureViewWithPixelFormat failed for " + std::string(desc.name));
                }
            }
            made.single_views.resize(static_cast<size_t>(made.desc.levels) * made.layers);
            made.levels.resize(made.desc.levels);
            make_resident(made.texture);

            uint32_t index = 0;
            if (!m_free_textures.empty())
            {
                index = m_free_textures.back();
                m_free_textures.pop_back();
                m_textures[index] = std::move(made);
            }
            else
            {
                index = static_cast<uint32_t>(m_textures.size());
                m_textures.push_back(std::move(made));
            }
            return TextureHandle{ index };
        }
    }

    id<MTLTexture> MetalDevice::single_view(Texture &tex, uint32_t level, uint32_t layer)
    {
        if (level >= tex.desc.levels || layer >= tex.layers)
        {
            throw std::out_of_range("texture level or layer");
        }
        if (tex.desc.kind == TextureKind::Flat && tex.desc.levels == 1)
        {
            return tex.texture;
        }
        __strong id<MTLTexture> &view = tex.single_views.at((static_cast<size_t>(level) * tex.layers) + layer);
        if (view == nil)
        {
            view = [tex.texture newTextureViewWithPixelFormat:tex.texture.pixelFormat
                                                  textureType:MTLTextureType2D
                                                       levels:NSMakeRange(level, 1)
                                                       slices:NSMakeRange(layer, 1)];
            if (view == nil)
            {
                throw std::runtime_error("newTextureViewWithPixelFormat failed");
            }
        }
        return view;
    }

    SamplerHandle MetalDevice::create_sampler(const SamplerDesc &desc)
    {
        @autoreleasepool
        {
            MTLSamplerDescriptor *const descriptor = [[MTLSamplerDescriptor alloc] init];
            descriptor.magFilter = min_mag_filter(desc.mag);
            descriptor.minFilter = min_mag_filter(desc.min);
            descriptor.mipFilter = desc.mip == Filter::Nearest ? MTLSamplerMipFilterNearest : MTLSamplerMipFilterLinear;
            descriptor.sAddressMode = address_mode(desc.wrap_u);
            descriptor.tAddressMode = address_mode(desc.wrap_v);
            // As Vulkan's addressModeW, so cube maps sample the same.
            descriptor.rAddressMode = address_mode(desc.wrap_v);
            // Metal takes a whole number from 1 to 16.
            const float anisotropy = std::isfinite(desc.anisotropy) ? desc.anisotropy : 1.0f;
            descriptor.maxAnisotropy = static_cast<NSUInteger>(std::lround(std::clamp(anisotropy, 1.0f, 16.0f)));
            descriptor.supportArgumentBuffers = YES;
            const id<MTLSamplerState> sampler = [m_device newSamplerStateWithDescriptor:descriptor];
            if (sampler == nil)
            {
                throw std::runtime_error("newSamplerStateWithDescriptor failed");
            }
            m_samplers.push_back(sampler);
            return SamplerHandle{ static_cast<uint32_t>(m_samplers.size() - 1) };
        }
    }

    void MetalDevice::destroy(BufferHandle handle)
    {
        @autoreleasepool
        {
            if (handle.index == 0 || handle.index >= m_buffers.size() || m_buffers[handle.index].buffer == nil)
            {
                return;
            }
            // A later buffer may reuse the index, and a binding must never reach it by mistake.
            std::ranges::replace(m_storage_buffers, handle.index, 0U);
            evict(m_buffers[handle.index].buffer);
            m_buffers[handle.index] = Buffer{};
            m_free_buffers.push_back(handle.index);
        }
    }

    void MetalDevice::destroy(TextureHandle handle)
    {
        @autoreleasepool
        {
            if (handle.index == 0 || handle.index >= m_textures.size() || m_textures[handle.index].texture == nil)
            {
                return;
            }
            // The copies wait for the next execute, by when another texture may have the index.
            std::erase_if(m_uploads, [handle](const Upload &u) { return u.texture.index == handle.index; });
            Texture &t = m_textures[handle.index];
            for (StorageImage &image : m_storage_images)
            {
                if (image.texture == handle.index)
                {
                    image = StorageImage{};
                }
            }
            // The slots keep their stale IDs, which no pass may read (layer.h).
            for (const uint32_t slot : t.slots)
            {
                m_slot_textures[slot] = 0;
            }
            m_slot_resources_dirty = m_slot_resources_dirty || !t.slots.empty();
            evict(t.texture);
            t = Texture{};
            m_free_textures.push_back(handle.index);
        }
    }

    void MetalDevice::ensure_staging(uint64_t size)
    {
        if (m_staging != nil && size <= m_staging.length)
        {
            return;
        }
        if (size > m_device.maxBufferLength)
        {
            throw std::runtime_error(
                "an upload of " + std::to_string(size) + " bytes is larger than the GPU's largest buffer of " +
                std::to_string(m_device.maxBufferLength) + " bytes"
            );
        }
        if (m_staging != nil)
        {
            evict(m_staging);
            m_staging = nil;
        }
        const uint64_t capacity =
            std::min<uint64_t>(std::bit_ceil(std::max(size, MIN_STAGING_BYTES)), m_device.maxBufferLength);
        m_staging = new_shared_buffer(capacity, @"staging");
    }

    // Copies bytes into the staging ring and returns their offset. A full ring is flushed first:
    // the uploads waiting in it are submitted and finished.
    uint64_t MetalDevice::stage(std::span<const std::byte> bytes)
    {
        uint64_t offset = align_up(m_staging_used, STAGING_ALIGNMENT);
        if (offset + bytes.size() > m_staging.length)
        {
            if (!m_uploads.empty() && !execute({}))
            {
                throw DeviceLostError("the GPU device was lost during an upload");
            }
            ensure_staging(bytes.size());
            offset = 0;
        }
        std::memcpy(static_cast<std::byte *>(m_staging.contents) + offset, bytes.data(), bytes.size());
        m_staging_used = offset + bytes.size();
        return offset;
    }

    // Buffers are shared memory and execute waits for the GPU, so a write lands in place.
    void MetalDevice::write_buffer(BufferHandle handle, uint64_t offset, std::span<const std::byte> bytes)
    {
        const Buffer &target = buffer(handle);
        if (bytes.empty())
        {
            return;
        }
        if (target.readback || offset > target.size || bytes.size() > target.size - offset)
        {
            throw std::out_of_range("write_buffer outside the buffer");
        }
        std::memcpy(static_cast<std::byte *>(target.buffer.contents) + offset, bytes.data(), bytes.size());
    }

    void
    MetalDevice::write_texture(TextureHandle handle, uint32_t level, uint32_t layer, std::span<const std::byte> texels)
    {
        @autoreleasepool
        {
            const Texture &target = texture(handle);
            if (level >= target.desc.levels || layer >= target.layers)
            {
                throw std::out_of_range("write_texture outside the texture");
            }
            const uint32_t height = level_size(target.desc.height, level);
            const uint64_t row =
                uint64_t{ level_size(target.desc.width, level) } * format_info(target.desc.format).bytes;
            if (texels.size() != row * height)
            {
                throw std::invalid_argument("write_texture needs one whole level of one layer");
            }
            // In bands, so that the staging buffer, which never shrinks, does not grow to a large
            // level.
            const auto band = static_cast<uint32_t>(std::clamp<uint64_t>(MIN_STAGING_BYTES / row, 1, height));
            for (uint32_t y = 0; y < height; y += band)
            {
                const uint32_t rows = std::min(band, height - y);
                const uint64_t staged = stage(texels.subspan(y * row, rows * row));
                m_uploads.push_back({ .offset = staged,
                                      .texture = handle,
                                      .level = level,
                                      .layer = layer,
                                      .first_row = y,
                                      .rows = rows });
            }
        }
    }

    void MetalDevice::bind_storage_buffer(uint32_t binding, BufferHandle handle)
    {
        if (binding >= STORAGE_BUFFER_BINDINGS)
        {
            throw std::out_of_range("storage buffer binding");
        }
        (void)buffer(handle);
        m_storage_buffers.at(binding) = handle.index;
    }

    void MetalDevice::bind_storage_image(uint32_t binding, TextureHandle handle, uint32_t level)
    {
        @autoreleasepool
        {
            if (binding < FIRST_STORAGE_IMAGE_BINDING ||
                binding >= FIRST_STORAGE_IMAGE_BINDING + STORAGE_IMAGE_BINDINGS)
            {
                throw std::out_of_range("storage image binding");
            }
            (void)single_view(texture(handle), level, 0);
            m_storage_images.at(binding - FIRST_STORAGE_IMAGE_BINDING) = { .texture = handle.index, .level = level };
        }
    }

    void MetalDevice::set_texture_slot(uint32_t slot, TextureHandle handle, View view)
    {
        if (slot >= m_info.texture_slots)
        {
            throw std::out_of_range("texture slot");
        }
        Texture &t = texture(handle);
        id<MTLTexture> chosen = t.texture;
        if (view == View::Srgb && t.srgb_view != nil)
        {
            chosen = t.srgb_view;
        }
        else if (view == View::Linear && t.linear_view != nil)
        {
            chosen = t.linear_view;
        }
        const MTLResourceID id = chosen.gpuResourceID;
        std::memcpy(
            static_cast<std::byte *>(m_texture_table.contents) + (size_t{ slot } * sizeof(id)), &id, sizeof(id)
        );

        const uint32_t previous = m_slot_textures[slot];
        if (previous != handle.index)
        {
            if (previous != 0)
            {
                std::erase(m_textures[previous].slots, slot);
            }
            t.slots.push_back(slot);
            m_slot_textures[slot] = handle.index;
            m_slot_resources_dirty = true;
        }
    }

    void MetalDevice::set_sampler_slot(uint32_t slot, SamplerHandle handle)
    {
        if (slot >= m_info.sampler_slots || handle.index == 0 || handle.index >= m_samplers.size())
        {
            throw std::out_of_range("sampler slot");
        }
        const MTLResourceID id = m_samplers[handle.index].gpuResourceID;
        std::memcpy(
            static_cast<std::byte *>(m_sampler_table.contents) + (size_t{ slot } * sizeof(id)), &id, sizeof(id)
        );
    }

    // The parent textures the slots name, once each. A residency set covers a parent's views too,
    // and so does making the parent resident.
    std::span<const id<MTLResource> __unsafe_unretained> MetalDevice::slot_textures()
    {
        if (m_slot_resources_dirty)
        {
            m_slot_resources.clear();
            for (size_t i = 1; i < m_textures.size(); i++)
            {
                if (!m_textures[i].slots.empty())
                {
                    m_slot_resources.push_back(m_textures[i].texture);
                }
            }
            m_slot_resources_dirty = false;
        }
        return m_slot_resources;
    }

    std::span<const std::byte> MetalDevice::mapped(BufferHandle readback) const
    {
        const Buffer &b = buffer(readback);
        if (!b.readback)
        {
            throw std::invalid_argument("not a readback buffer");
        }
        return { static_cast<const std::byte *>(b.buffer.contents), static_cast<size_t>(b.size) };
    }

    platform::Expected<std::vector<Candidate>, std::string> list_metal_candidates()
    {
        @autoreleasepool
        {
            std::vector<Candidate> candidates;
            for (id<MTLDevice> device in MTLCopyAllDevices())
            {
                candidates.push_back(candidate_of(device));
            }
            return candidates;
        }
    }

    platform::Expected<std::unique_ptr<Device>, DeviceError>
    create_metal_device(size_t index, const Candidate &listed, const DeviceRequest &request)
    {
        return MetalDevice::create(index, listed, request);
    }
} // namespace render::gpu::metal

#pragma once

// The thin layer between the GPU backend and a graphics API: Vulkan and Metal, in
// src/render/gpu/vulkan and metal. Nothing here names an API type. Pass code declares what each
// pass reads and writes; the layer derives every barrier, layout transition and the host read of
// the readback buffer from those declarations, and pass code never issues one.
//
// Threading: a Device is used from one thread at a time. Resource creation, writes and slot
// updates happen between execute calls; execute returns after the GPU finished the frame. Drivers
// compile pipelines on threads of the device's own, which touch nothing else in it.

#include "src/platform/expected.h"
#include "src/render/gpu/metal_shader.h"

#include <array>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <memory>
#include <optional>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

namespace render::gpu
{
    // Handles are indices into the device's own tables. Index 0 is never a live resource, so a
    // value-initialized handle means "none".
    struct BufferHandle
    {
        uint32_t index = 0;
        friend bool operator==(BufferHandle, BufferHandle) = default;
    };

    struct TextureHandle
    {
        uint32_t index = 0;
        friend bool operator==(TextureHandle, TextureHandle) = default;
    };

    struct SamplerHandle
    {
        uint32_t index = 0;
        friend bool operator==(SamplerHandle, SamplerHandle) = default;
    };

    struct PipelineHandle
    {
        uint32_t index = 0;
        friend bool operator==(PipelineHandle, PipelineHandle) = default;
    };

    enum class DeviceType : uint8_t
    {
        Discrete,
        Integrated,
        Virtual,
        Cpu, // lavapipe, SwiftShader: never picked unless --gpu names it
        Other,
    };

    struct DeviceInfo
    {
        std::string name;
        std::string api; // "Metal" or "Vulkan"
        DeviceType type = DeviceType::Other;
        std::string driver;      // driver name and version as the driver reports them
        bool timestamps = false; // per-pass timing is available
        // Bytes: Vulkan reads VK_EXT_memory_budget or takes 80% of device-local memory, or of any on
        // an integrated GPU. Metal takes the recommended working set.
        uint64_t memory_budget = 0;
        uint32_t max_texture_size = 0; // largest width or height of a flat texture
        // Largest storage buffer a shader binds whole, which also keeps byte offsets into it within
        // 32 bits.
        uint64_t max_buffer_bytes = 0;
        uint32_t texture_slots = 0; // capacity of the bindless texture table
        uint32_t sampler_slots = 0;
        bool filters_rgba16_unorm = false; // RGBA16Unorm sampled images filter linearly
        // Triangle draws are non-indexed: their vertex shader pulls the indices and passes the
        // triangle to the fragment shader, for devices without fragment shader primitive ids or
        // 32-bit index values.
        bool pulled_triangles = false;
    };

    // Set 0 bindings: storage buffers take 0 to 30, storage images 32 to 47. MoltenVK allows
    // no more storage buffers in a shader stage.
    inline constexpr uint32_t STORAGE_BUFFER_BINDINGS = 31;
    inline constexpr uint32_t FIRST_STORAGE_IMAGE_BINDING = 32;
    inline constexpr uint32_t STORAGE_IMAGE_BINDINGS = 16;
    // Every pipeline shares one push constant range of this size, the minimum Vulkan guarantees.
    inline constexpr uint32_t MAX_PUSH_CONSTANT_BYTES = 128;
    // Upper bounds on the set 1 tables; DeviceInfo has the capacity a device offers.
    inline constexpr uint32_t MAX_TEXTURE_SLOTS = 1U << 16U;
    inline constexpr uint32_t MAX_SAMPLER_SLOTS = 4096;

    // Paths a Vulkan device takes where it lacks a feature, forced where it has it.
    struct VulkanFallbacks
    {
        bool render_passes = false;    // render passes and framebuffers instead of dynamic rendering
        bool pulled_triangles = false; // DeviceInfo::pulled_triangles
        bool single_draws = false;     // one indirect record per draw call, as without multiDrawIndirect
    };

    struct DeviceRequest
    {
        std::string selector; // --gpu: index, name substring or API name; empty for the first hardware device
        bool validation = false;
        // Receives Vulkan validation messages, from any thread; null writes them to stderr.
        // Messages also arrive when the validation layer was enabled from the environment. Metal
        // never calls it: its validation layers write to stderr, or abort in assert mode.
        std::function<void(std::string_view)> on_message;
        // Lowers DeviceInfo::memory_budget to this many bytes when nonzero and smaller
        // (RASTERMINAL_GPU_MEMORY_BUDGET).
        uint64_t memory_budget = 0;
        std::chrono::milliseconds compile_delay{ 0 }; // RASTERMINAL_GPU_COMPILE_DELAY: added to every compile
        bool hide_metal = false;                      // RASTERMINAL_GPU_HIDE_METAL=1: list no Metal device
        bool metal_residency_fallback = false;        // RASTERMINAL_GPU_METAL_RESIDENCY=fallback: no residency set
        VulkanFallbacks vulkan_fallbacks;             // RASTERMINAL_GPU_VULKAN_FALLBACKS=1 sets every one
    };

    // Why no device was created: the missing baseline feature, a selector matching nothing, or no
    // loader. `devices` lists every device found, of every API, as describe in selection.h writes
    // them.
    struct DeviceError
    {
        std::string message;
        std::vector<std::string> devices;
        bool unmatched = false; // DeviceRequest::selector names no device
    };

    // A Vulkan call failed with VK_ERROR_DEVICE_LOST, or an upload on either API found the device
    // lost. The backend reports it as render::DeviceLost; nothing may use the device afterwards.
    class DeviceLostError : public std::runtime_error
    {
      public:
        using std::runtime_error::runtime_error;
    };

    // The roles a buffer can take. Storage buffers are bound in set 0. A readback buffer is
    // host-cached and persistently mapped, and takes no other role. Every buffer and texture can
    // be written from the host.
    struct BufferUsage
    {
        bool storage = false;
        bool index = false;
        bool indirect = false;
        bool transfer_src = false;
        bool readback = false;
    };

    struct BufferDesc
    {
        uint64_t size = 0;
        BufferUsage usage;
        const char *name = ""; // for validation messages and captures
    };

    enum class Format : uint8_t
    {
        RGBA8Unorm,
        RGBA8Srgb,
        RGBA16Unorm,
        RGBA16Float,
        RGBA32Float,
        RGB9E5Float, // sampled only
        RG16Float,
        R16Float,
        R32Float,
        R8Uint,
        R32Uint,
        RG32Uint,
        D32Float,
    };

    [[nodiscard]] constexpr bool integer_format(Format format) noexcept
    {
        return format == Format::R8Uint || format == Format::R32Uint || format == Format::RG32Uint;
    }

    enum class TextureKind : uint8_t
    {
        Flat, // 2D
        Cube,
        Array, // TextureDesc::layers 2D layers, sampled as one 2D array
    };

    struct TextureUsage
    {
        bool sampled = false;
        bool storage = false;
        bool color_target = false;
        bool depth_target = false;
        bool transfer_src = false;
    };

    struct TextureDesc
    {
        TextureKind kind = TextureKind::Flat;
        Format format = Format::RGBA8Unorm;
        uint32_t width = 0;
        uint32_t height = 0;
        uint32_t levels = 1;
        uint32_t layers = 1; // Array only
        TextureUsage usage;
        // RGBA8 only: the image also gets an sRGB view (RGBA8Unorm) or a linear one (RGBA8Srgb),
        // created so drivers keep compression.
        bool both_views = false;
        const char *name = "";
    };

    // Which view of a texture a sampled slot reads.
    enum class View : uint8_t
    {
        Default, // the texture's format
        Srgb,    // RGBA8 with both_views: decode sRGB when sampling
        Linear,  // RGBA8 with both_views: no decode
    };

    enum class Filter : uint8_t
    {
        Nearest,
        Linear,
    };

    enum class Wrap : uint8_t
    {
        Repeat,
        MirroredRepeat,
        ClampToEdge,
        ClampToBorder, // transparent black outside the texture
    };

    struct SamplerDesc
    {
        Filter mag = Filter::Linear;
        Filter min = Filter::Linear;
        Filter mip = Filter::Linear;
        Wrap wrap_u = Wrap::Repeat;
        Wrap wrap_v = Wrap::Repeat;
        float anisotropy = 1.0f;
    };

    // A shader entry point, one of the constants the build generates from the embedded shaders. What
    // it and a pipeline's name point at must outlive the device, since pipelines compile later.
    struct Shader
    {
        std::span<const std::byte> code; // SPIR-V, for Vulkan
        std::string_view entry;          // the entry point's name in `code`
        // The Metal library and binding tables; null in builds without the Metal backend.
        const MetalShader *metal = nullptr;
    };

    struct SpecConstant
    {
        uint32_t id = 0;
        uint32_t value = 0; // bool and int constants are stored as their 32 bits
    };

    struct ComputePipelineDesc
    {
        Shader shader;
        std::span<const SpecConstant> constants;
        uint32_t push_constant_bytes = 0;
        const char *name = "";
    };

    enum class CullMode : uint8_t
    {
        None,
        Back,
    };

    enum class FrontFace : uint8_t
    {
        CounterClockwise,
        Clockwise,
    };

    // Raster pipelines draw triangle lists only: points and lines are expanded into quads by the
    // vertex shader. Vertices are pulled from storage buffers, so there is no vertex input state.
    // Depth uses reverse-Z: the test is GREATER.
    struct RasterPipelineDesc
    {
        Shader vertex;
        Shader fragment; // empty code: depth only
        std::span<const SpecConstant> constants;
        uint32_t push_constant_bytes = 0;
        CullMode cull = CullMode::None;
        FrontFace front_face = FrontFace::CounterClockwise;
        bool depth_test = true;
        bool depth_write = true;
        std::vector<Format> color_formats;
        std::optional<Format> depth_format = Format::D32Float; // none: the passes have no depth target
        bool premultiplied_over = false;                       // fixed-function blend for the overlay lines
        float depth_bias_slope = 0.0f;                         // shadow maps
        float depth_bias_constant = 0.0f;
        const char *name = "";
    };

    // How a pass touches a resource. Each maps to the stages, accesses and image layout the
    // layer uses for barriers.
    enum class Usage : uint8_t
    {
        Sampled,
        StorageRead,
        StorageWrite,
        StorageReadWrite,
        ColorTarget,
        DepthTarget,
        DepthReadOnly,
        TransferSrc,
        TransferDst,
        Indirect,
        Index,
        HostRead, // the readback buffer, read by the CPU after execute returns
    };

    // A resource access. For textures, `level` and `level_count` choose mips; the layers of cube
    // and array textures are accessed as a whole.
    struct Access
    {
        BufferHandle buffer;
        TextureHandle texture;
        Usage usage = Usage::Sampled;
        uint32_t level = 0;
        uint32_t level_count = 1;
    };

    enum class LoadOp : uint8_t
    {
        Load,
        Clear,
        DontCare,
    };

    struct ColorTarget
    {
        TextureHandle texture;
        uint32_t level = 0;
        LoadOp load = LoadOp::Clear;
        std::array<float, 4> clear = {};         // float formats
        std::array<uint32_t, 4> clear_uint = {}; // integer formats
    };

    struct DepthTarget
    {
        TextureHandle texture;
        uint32_t layer = 0; // of a cube or array texture
        LoadOp load = LoadOp::Clear;
        float clear = 0.0f; // reverse-Z clears to 0
        bool read_only = false;
    };

    class Commands;

    // One step of a frame. A pass with targets is a raster pass, recorded inside a render scope
    // over those targets; its targets count as accesses. Any other pass is compute or transfer.
    // Texels of a raster pass's targets outside its area are undefined after the pass. A target
    // level or depth layer the texture lacks throws std::invalid_argument from execute.
    struct Pass
    {
        const char *name = "";
        std::vector<Access> accesses;
        std::vector<ColorTarget> color_targets;
        std::optional<DepthTarget> depth_target;
        // The area drawn, from the targets' top-left corner, which sets the render area, the
        // viewport and the scissor. 0 by 0 is the whole of the smallest target; a larger area
        // throws std::invalid_argument from execute. Targets that outgrow the frame
        // keep their size, and drawing into the corner keeps NDC mapped to the frame's pixels.
        uint32_t width = 0;
        uint32_t height = 0;
        std::function<void(Commands &)> record;
    };

    // What a pass's record function may do. No barriers and no target changes: those come from
    // the declarations. A command that breaks a rule below throws std::invalid_argument.
    class Commands
    {
      public:
        virtual ~Commands() = default;

        // In either kind of pass. Push constants do not outlive a bind.
        virtual void bind(PipelineHandle pipeline) = 0;
        // After a bind in the same pass, and before any draw or dispatch when the bound pipeline
        // declares push constants.
        virtual void push_constants(std::span<const std::byte> bytes) = 0;
        // After a bind, in a pass without targets. A zero dimension dispatches nothing.
        virtual void dispatch(uint32_t x, uint32_t y, uint32_t z) = 0;
        virtual void bind_index_buffer(BufferHandle buffer, uint64_t offset) = 0; // uint32 indices
        // Draws come after a bind, in a raster pass. Indirect draws read `count` packed argument
        // records at `offset`, as many calls as the device needs; their firstInstance indexes the
        // instance table and shaders read SV_VulkanInstanceID. An indexed draw needs a
        // bind_index_buffer earlier in the same pass.
        virtual void draw_indexed_indirect(BufferHandle arguments, uint64_t offset, uint32_t count) = 0;
        // The same for non-indexed draws, whose records are VkDrawIndirectCommand's four words.
        virtual void draw_indirect(BufferHandle arguments, uint64_t offset, uint32_t count) = 0;
        // Raster passes only. Restricts drawing to rows and columns of the targets; transparency
        // renders in strips when its node pool overflows.
        virtual void set_scissor(uint32_t x, uint32_t y, uint32_t width, uint32_t height) = 0;
        // The transfers are for passes without targets. A fill sets every byte of the range to
        // `value`; offset and size are multiples of 4, as Vulkan requires.
        virtual void fill_buffer(BufferHandle buffer, uint64_t offset, uint64_t size, uint8_t value) = 0;
        virtual void copy_buffer(
            BufferHandle source, uint64_t source_offset, BufferHandle target, uint64_t target_offset, uint64_t size
        ) = 0;
        // Writes the level's texels as tightly packed rows at `offset`, a multiple of the texel
        // size.
        virtual void
        copy_texture_to_buffer(TextureHandle texture, uint32_t level, BufferHandle buffer, uint64_t offset) = 0;

      protected:
        Commands() = default;
        Commands(const Commands &) = default;
        Commands &operator=(const Commands &) = default;
        Commands(Commands &&) = default;
        Commands &operator=(Commands &&) = default;
    };

    struct PassTiming
    {
        const char *pass = "";
        double ms = 0.0;
    };

    class Device
    {
      public:
        virtual ~Device() = default;

        Device(const Device &) = delete;
        Device &operator=(const Device &) = delete;
        Device(Device &&) = delete;
        Device &operator=(Device &&) = delete;

        [[nodiscard]] virtual const DeviceInfo &info() const = 0;

        // Creation throws std::runtime_error when the driver refuses, as when memory runs out.
        [[nodiscard]] virtual BufferHandle create_buffer(const BufferDesc &desc) = 0;
        [[nodiscard]] virtual TextureHandle create_texture(const TextureDesc &desc) = 0;
        [[nodiscard]] virtual SamplerHandle create_sampler(const SamplerDesc &desc) = 0;
        // Pipelines compile on their own threads. A bind waits for its pipeline and throws the
        // driver's refusal, which ends the device's use as a loss does.
        [[nodiscard]] virtual PipelineHandle create_pipeline(const ComputePipelineDesc &desc) = 0;
        [[nodiscard]] virtual PipelineHandle create_pipeline(const RasterPipelineDesc &desc) = 0;
        // Waits until `deadline` at most for the pipelines created so far; whether all have ended
        // compiling, a refused one included.
        [[nodiscard]] virtual bool pipelines_compiled(std::chrono::steady_clock::time_point deadline) = 0;
        // Waits for the pipelines created so far and throws the first refusal.
        virtual void finish_pipelines() = 0;
        // Created so far.
        [[nodiscard]] virtual size_t pipeline_count() const = 0;
        virtual void destroy(BufferHandle buffer) = 0;
        virtual void destroy(TextureHandle texture) = 0;

        // Host data reaches device memory through the staging ring and is visible to every pass
        // of the next execute. A texture write fills one level of one layer (cube face or array
        // layer) in full. Writes between two executes must not overlap.
        virtual void write_buffer(BufferHandle buffer, uint64_t offset, std::span<const std::byte> bytes) = 0;
        virtual void
        write_texture(TextureHandle texture, uint32_t level, uint32_t layer, std::span<const std::byte> texels) = 0;

        // Set 0: the frame's storage buffers and storage images, by binding number. Set 1: the
        // bindless table, sampled textures and samplers addressed by index from shaders. Both sets
        // are partially bound, so a binding or slot may keep naming a destroyed resource as long
        // as no pass of the next execute reads it.
        virtual void bind_storage_buffer(uint32_t binding, BufferHandle buffer) = 0;
        virtual void bind_storage_image(uint32_t binding, TextureHandle texture, uint32_t level) = 0;
        virtual void set_texture_slot(uint32_t slot, TextureHandle texture, View view) = 0;
        virtual void set_sampler_slot(uint32_t slot, SamplerHandle sampler) = 0;

        // Records the passes in order with the barriers their declarations need, submits, and
        // waits for the GPU. False means the device was lost; nothing may be used afterwards.
        [[nodiscard]] virtual bool execute(std::span<const Pass> passes) = 0;

        // A readback buffer's contents after the last execute, invalidated for host reads.
        [[nodiscard]] virtual std::span<const std::byte> mapped(BufferHandle readback) const = 0;

        // Per-pass GPU times of the last execute, each from the end of the previous pass, so they
        // add up to the frame; empty without timestamp support.
        [[nodiscard]] virtual std::span<const PassTiming> timings() const = 0;

      protected:
        Device() = default;
    };

    // Lists the devices of every graphics API, Metal's first, and creates the one `request`
    // selects. Defined in src/render/gpu/selection.cpp, with the selection rules.
    [[nodiscard]] platform::Expected<std::unique_ptr<Device>, DeviceError> create_device(const DeviceRequest &request);
} // namespace render::gpu

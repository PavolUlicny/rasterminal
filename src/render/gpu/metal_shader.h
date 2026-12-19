#pragma once

// What the Metal backend needs to know about an embedded entry point, generated at build time from
// slangc's reflection of the SPIR-V and the MSL (cmake/shader_tables.cmake). Plain C++, so the
// generated tables compile in every build that has slangc.

#include <array>
#include <cstdint>
#include <optional>
#include <span>
#include <string_view>

namespace render::gpu
{
    // The Vulkan binding a Metal argument stands for. StorageImage arguments are textures at
    // [[texture(index)]]; every other role is a buffer at [[buffer(index)]].
    enum class MetalRole : uint8_t
    {
        StorageBuffer, // set 0, `binding` 0 to 31
        StorageImage,  // set 0, `binding` 32 to 47
        // Set 1 binding 0. A shader declares the table once per texture kind, and each declaration
        // is its own buffer of MTLResourceIDs.
        TextureTable,
        SamplerTable,  // set 1 binding 1
        PushConstants, // `binding` 0
    };

    // One argument the entry point uses.
    struct MetalBinding
    {
        MetalRole role = MetalRole::StorageBuffer;
        uint32_t binding = 0;
        uint32_t index = 0;
    };

    enum class MetalConstantType : uint8_t
    {
        Bool,
        Uint,
    };

    // A function constant the library declares, by its specialization constant id.
    struct MetalConstant
    {
        uint32_t id = 0;
        MetalConstantType type = MetalConstantType::Uint;
    };

    // A compiled metallib, or MSL source the device compiles on first use. Empty for an entry
    // whose MSL exists only as baked variants.
    struct MetalLibrary
    {
        std::span<const uint8_t> bytes;
        bool metallib = false;
    };

    struct MetalShader
    {
        MetalLibrary library;
        std::string_view function; // the entry point's name in the library
        std::span<const MetalBinding> bindings;
        std::array<uint32_t, 3> threads{}; // compute: the thread group size
        // Empty when the library declares no function constants, which Metal then refuses to be
        // given.
        std::span<const MetalConstant> constants;
        // An entry whose MSL cannot take this constant at run time is built once per value, and
        // the pipeline's value of the constant picks the variant. Reflection gives no default
        // value, so these tables cannot say which variant a pipeline without the constant needs.
        // Every variant has `bindings`, `threads` and `constants`.
        std::optional<uint32_t> baked_constant;
        std::span<const MetalLibrary> variants; // one per value of variant_values
        std::span<const uint32_t> variant_values;
    };
} // namespace render::gpu

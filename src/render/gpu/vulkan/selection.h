#pragma once

// Which device --gpu picks (OPTIONS.md): kept apart from the Vulkan calls so the rules are
// tested without a GPU.

#include "src/platform/expected.h"
#include "src/render/gpu/layer.h"

#include <cstddef>
#include <span>
#include <string>
#include <string_view>

namespace render::gpu::vulkan
{
    struct Candidate
    {
        std::string name;
        DeviceType type = DeviceType::Other;
        std::string missing; // the first baseline requirement the device lacks; empty when usable
    };

    struct SelectionError
    {
        std::string message;
        // The selector names no device: an index past the last, or a name no device contains.
        // A device it names that lacks the baseline is not this.
        bool unmatched = false;
    };

    // An empty selector takes the first usable device that is not a CPU device, in the system's
    // order. A selector of digits is an index into that order. Anything else matches device names
    // without regard to case, and takes the first usable match; a named device may be a CPU
    // device. The error says why nothing was taken.
    [[nodiscard]] platform::Expected<size_t, SelectionError>
    choose_device(std::span<const Candidate> candidates, std::string_view selector);

    // "1: llvmpipe (LLVM 20.1.2, 256 bits) (cpu)", with the missing requirement when there is one.
    [[nodiscard]] std::string describe(const Candidate &candidate, size_t index);
} // namespace render::gpu::vulkan

#pragma once

#include "src/output/protocol.h"
#include "src/platform/expected.h"
#include "src/render/backend.h"

#include <cstdint>
#include <optional>
#include <string>

namespace app
{
    struct SupersampleFit
    {
        uint32_t factor = 1;
        // Why the factor is below the requested one, for the note; empty when it is not.
        std::string reduced_by;
    };

    // PLAN 5.9: the largest factor at or below `requested` for which a width * factor by
    // height * factor render fits `limits`, in both its largest dimension and its target memory
    // budget. Fails naming the limit when even factor 1 does not fit.
    [[nodiscard]] platform::Expected<SupersampleFit, std::string>
    fit_supersample(uint32_t requested, uint32_t width, uint32_t height, const render::Limits &limits);

    // --supersample auto per output and backend kind: the largest factor whose frame (render and
    // encode) stays under 33 ms on five scenes at the output's usual size (blocks 200x112 cells,
    // sixel and kitty 1280x720) and whose error against a 256-sample render is at least 10% below
    // the next lower factor's. CPU frames were measured on the CPU backend, GPU frames on an
    // integrated GPU (Radeon 780M). On the CPU, blocks at 4 take at most 10 ms and factor 2 at
    // 1280x720 takes 38 to 42 ms on Sponza's interior; on the 780M every output at 4 stays under
    // 25 ms.
    struct AutoSupersample
    {
        uint32_t cpu = 1;
        uint32_t gpu = 1;
    };
    inline constexpr AutoSupersample KITTY_AUTO_SUPERSAMPLE = { .cpu = 1, .gpu = 4 };
    inline constexpr AutoSupersample BLOCKS_AUTO_SUPERSAMPLE = { .cpu = 4, .gpu = 4 };
    inline constexpr AutoSupersample SIXEL_AUTO_SUPERSAMPLE = { .cpu = 1, .gpu = 4 };
    // --output writes one image, so no frame time limits its factor on either backend.
    inline constexpr uint32_t PNG_AUTO_SUPERSAMPLE = 4;

    // The factor --supersample auto asks for with `protocol` on a `kind` backend.
    [[nodiscard]] uint32_t auto_supersample(output::Protocol protocol, render::BackendKind kind);

    // The factor a run renders at for --supersample (unset: `automatic`) and the output size,
    // capped to the backend's largest factor, with the note to show when it is below the asked
    // one.
    struct SupersampleChoice
    {
        uint32_t factor = 1;
        std::optional<std::string> note;
    };

    [[nodiscard]] platform::Expected<SupersampleChoice, std::string> choose_supersample(
        std::optional<uint32_t> requested,
        uint32_t automatic,
        uint32_t width,
        uint32_t height,
        const render::Limits &limits
    );
} // namespace app

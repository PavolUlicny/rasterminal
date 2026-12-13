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

    // --supersample auto per output, measured on the CPU backend: the largest factor whose frame
    // (render and encode) stays under 33 ms on five scenes at the output's usual size (blocks
    // 200x112 cells, sixel and kitty 1280x720, PNG 1920x1080) and whose error against a
    // 256-sample render is at least 10% below the next lower factor's. Blocks at 4 take at most
    // 10 ms; at 1280x720, factor 2 takes 38 to 42 ms on Sponza's interior. Blocks in truecolor
    // and in 256 colors measured alike.
    inline constexpr uint32_t KITTY_AUTO_SUPERSAMPLE = 1;
    inline constexpr uint32_t BLOCKS_AUTO_SUPERSAMPLE = 4;
    inline constexpr uint32_t SIXEL_AUTO_SUPERSAMPLE = 1;
    inline constexpr uint32_t PNG_AUTO_SUPERSAMPLE = 1; // --output

    // The factor --supersample auto asks for with `protocol`.
    [[nodiscard]] uint32_t auto_supersample(output::Protocol protocol);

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

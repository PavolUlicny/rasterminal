#pragma once

#include "src/platform/expected.h"
#include "src/render/backend.h"

#include <cstdint>
#include <optional>
#include <string>

namespace app
{
    // TODO(3.2): raise to 4 when the backends supersample; until then they take only 1.
    inline constexpr uint32_t BACKEND_MAX_SUPERSAMPLE = 1;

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

    // The factor a run renders at for --supersample (unset: auto) and the output size, capped
    // to what the backends render now, with the note to print when it is below the requested
    // one.
    struct SupersampleChoice
    {
        uint32_t factor = 1;
        std::optional<std::string> note;
    };

    [[nodiscard]] platform::Expected<SupersampleChoice, std::string> choose_supersample(
        std::optional<uint32_t> requested, uint32_t width, uint32_t height, const render::Limits &limits
    );
} // namespace app

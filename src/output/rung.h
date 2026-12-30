#pragma once

namespace output
{
    // One of a presenter's quality steps for moving frames, roughest first.
    struct Rung
    {
        double cost = 1.0;   // bytes against the best rung
        double look = 1.0;   // how good its motion looks, 0 to 1
        double pixels = 1.0; // against the best rung
    };
} // namespace output

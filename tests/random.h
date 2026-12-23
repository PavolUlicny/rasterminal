#pragma once

#include <cstdint>

// A number below `end` from the engine `random`. std::mt19937 gives 32 bits in a type of 32 or 64,
// so that a cast is needed on some platforms, and an error for GCC on the others except in a template.
template <class Random> uint32_t random_below(Random &random, uint32_t end)
{
    return static_cast<uint32_t>(random() % end);
}

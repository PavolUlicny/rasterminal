#include "tests/test.h"

#include <cfloat>
#include <cstdint>
#include <cstring>
#include <thread>

namespace
{
    // Checks both flush modes: a subnormal result (half the smallest normal float) that comes out
    // zero, and a subnormal input read as zero, which alone is enough to break ufbx's comparison
    // of a sample time with its key. Volatile operands keep the compiler from folding either.
    bool this_thread_flushes_subnormals() noexcept
    {
        volatile float smallest = FLT_MIN;
        const float half = smallest * 0.5f;
        uint32_t half_bits = 0;
        std::memcpy(&half_bits, &half, sizeof half_bits);

        const uint32_t subnormal_bits = 0x00400000; // FLT_MIN / 2
        float subnormal = 0.0f;
        std::memcpy(&subnormal, &subnormal_bits, sizeof subnormal);
        volatile float input = subnormal;
        const float doubled = input * 2.0f;

        return half_bits == 0 || doubled != FLT_MIN;
    }
} // namespace

// Loaders run on the main thread and on threads they start, and ufbx's step sampling needs
// subnormals there. Linking with -ffast-math would make every thread flush from startup.
TEST(float_mode, threads_keep_subnormals)
{
    ASSERT_FALSE(this_thread_flushes_subnormals());
    bool flushed = true;
    std::thread fresh([&flushed] { flushed = this_thread_flushes_subnormals(); });
    fresh.join();
    ASSERT_FALSE(flushed);
}

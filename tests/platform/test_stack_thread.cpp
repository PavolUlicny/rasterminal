#include "src/platform/stack_thread.h"
#include "tests/test.h"

#include <array>
#include <stdexcept>
#include <string>

TEST(stack_thread, job_returns_its_value)
{
    platform::StackJob<int> job(platform::LOAD_STACK_BYTES, [] { return 42; });
    ASSERT_EQ(job.result().get(), 42);
}

TEST(stack_thread, job_rethrows_on_the_caller)
{
    platform::StackJob<int> job(platform::LOAD_STACK_BYTES, []() -> int { throw std::runtime_error("load failed"); });
    std::string message;
    try
    {
        (void)job.result().get();
    }
    catch (const std::runtime_error &e)
    {
        message = e.what();
    }
    ASSERT_TRUE(message == "load failed");
}

// Half the load stack in one frame is more than a default thread stack holds on any platform
// with a 64-bit load stack, so it only fits when the requested size reached the thread.
TEST(stack_thread, the_stack_holds_its_size)
{
    platform::StackJob<int> job(
        platform::LOAD_STACK_BYTES,
        []
        {
            std::array<volatile char, platform::LOAD_STACK_BYTES / 2> frame{};
            frame.front() = 1;
            frame.back() = 2;
            return frame.front() + frame.back();
        }
    );
    ASSERT_EQ(job.result().get(), 3);
}

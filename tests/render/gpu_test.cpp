#include "tests/render/gpu_test.h"

#include "tests/test.h"

#include <cstdio>
#include <cstdlib>
#include <string>
#include <string_view>
#include <utility>

namespace gpu_test
{
    Gpu::Gpu() : m_messages(std::make_shared<Messages>())
    {
        render::gpu::DeviceRequest request;
        const char *selector = std::getenv("RASTERMINAL_GPU_DEVICE"); // NOLINT(concurrency-mt-unsafe)
        request.selector = selector != nullptr ? selector : "0";
        request.on_message = [messages = m_messages](std::string_view text)
        {
            // Printed as they arrive too: a failing call explains itself only here.
            std::fprintf(stderr, "%.*s\n", static_cast<int>(text.size()), text.data());
            const std::scoped_lock lock(messages->mutex);
            messages->list.emplace_back(text);
        };
        auto created = render::gpu::create_vulkan_device(request);
        if (!created)
        {
            const char *require = std::getenv("RASTERMINAL_REQUIRE_GPU"); // NOLINT(concurrency-mt-unsafe)
            const std::string reason = "no GPU device: " + created.error().message;
            if (require != nullptr && std::string_view(require) == "1")
            {
                ASSERT_FAIL(reason);
            }
            SKIP(reason);
        }
        m_device = std::move(*created);
    }

    Gpu::~Gpu() = default;

    void Gpu::expect_clean() const
    {
        const std::scoped_lock lock(m_messages->mutex);
        if (!m_messages->list.empty())
        {
            ASSERT_FAIL(m_messages->list.front());
        }
    }
} // namespace gpu_test

#pragma once

// A GPU device or backend for tests. Without one the test skips, unless RASTERMINAL_REQUIRE_GPU=1
// makes that a failure. RASTERMINAL_GPU_DEVICE selects the device as --gpu does; the default is
// device 0, since test runs restrict the Vulkan drivers with VK_DRIVER_FILES and, to test Vulkan
// on a Mac, hide the Metal devices with RASTERMINAL_GPU_HIDE_METAL=1.
//
// Metal reports no validation messages, so the message checks here pass vacuously on a Metal
// device; there the environment sets Metal's validation layers to abort on a message instead.
//
// GpuBackend is defined inline: builds without the GPU backend compile the backend tests but not
// gpu_test.cpp.

#include "src/platform/expected.h"
#include "src/render/backend.h"
#include "src/render/gpu/layer.h"
#include "tests/test.h"

#include <cstddef>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <exception>
#include <functional>
#include <memory>
#include <mutex>
#include <span>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace gpu_test
{
    // Validation messages, which arrive on driver threads.
    struct Messages
    {
        std::mutex mutex;
        std::vector<std::string> list;
    };

    inline std::string device_selector()
    {
        const char *selector = std::getenv("RASTERMINAL_GPU_DEVICE"); // NOLINT(concurrency-mt-unsafe)
        return selector != nullptr ? selector : "0";
    }

    [[noreturn]] inline void no_gpu(const std::string &reason)
    {
        const char *require = std::getenv("RASTERMINAL_REQUIRE_GPU"); // NOLINT(concurrency-mt-unsafe)
        if (require != nullptr && std::string_view(require) == "1")
        {
            ASSERT_FAIL(reason);
        }
        SKIP(reason);
    }

    inline std::function<void(std::string_view)> collect_into(std::shared_ptr<Messages> messages)
    {
        return [messages = std::move(messages)](std::string_view text)
        {
            // Printed as they arrive too: a failing call explains itself only here.
            std::fprintf(stderr, "%.*s\n", static_cast<int>(text.size()), text.data());
            const std::scoped_lock lock(messages->mutex);
            messages->list.emplace_back(text);
        };
    }

    // Fails the test on any message so far.
    inline void expect_none(Messages &messages)
    {
        const std::scoped_lock lock(messages.mutex);
        if (!messages.list.empty())
        {
            ASSERT_FAIL(messages.list.front());
        }
    }

    class Gpu
    {
      public:
        Gpu() : Gpu(render::gpu::VulkanFallbacks{}) {}
        // A Vulkan device takes `forced` besides what RASTERMINAL_GPU_VULKAN_FALLBACKS forces.
        explicit Gpu(const render::gpu::VulkanFallbacks &forced, std::chrono::milliseconds compile_delay = {});
        ~Gpu();
        Gpu(const Gpu &) = delete;
        Gpu &operator=(const Gpu &) = delete;
        Gpu(Gpu &&) = delete;
        Gpu &operator=(Gpu &&) = delete;

        render::gpu::Device &operator*() const { return *m_device; }
        render::gpu::Device *operator->() const { return m_device.get(); }

        // Fails the test on any validation message so far, those of pipelines still compiling included.
        void expect_clean() const
        {
            m_device->finish_pipelines();
            expect_none(*m_messages);
        }

      private:
        std::shared_ptr<Messages> m_messages;
        std::unique_ptr<render::gpu::Device> m_device;
    };

    // The backend's validation messages fail the test when it goes out of scope, so a test checks
    // them on every way out, early returns included.
    class GpuBackend
    {
      public:
        // Makes a backend from the options that name the tests' device and collect its messages.
        using Create = std::function<
            platform::Expected<std::unique_ptr<render::Backend>, render::FallbackReason>(const render::GpuOptions &)>;

        GpuBackend() : GpuBackend(render::create_gpu_backend) {}
        explicit GpuBackend(const Create &create) : m_messages(std::make_shared<Messages>())
        {
            render::GpuOptions options;
            options.device = device_selector();
            options.on_message = collect_into(m_messages);
            auto made = create(options);
            if (!made)
            {
                no_gpu("no GPU backend: " + made.error().message);
            }
            m_backend = std::move(*made);
        }

        // The backend goes first, since its teardown can report too. A test that is already
        // failing keeps its own failure: throwing during unwinding would terminate.
        ~GpuBackend() noexcept(false)
        {
            m_backend.reset();
            if (std::uncaught_exceptions() == m_uncaught)
            {
                expect_none(*m_messages);
            }
        }

        GpuBackend(const GpuBackend &) = delete;
        GpuBackend &operator=(const GpuBackend &) = delete;
        GpuBackend(GpuBackend &&) = delete;
        GpuBackend &operator=(GpuBackend &&) = delete;

        render::Backend &operator*() const { return *m_backend; }
        render::Backend *operator->() const { return m_backend.get(); }

      private:
        std::shared_ptr<Messages> m_messages;
        std::unique_ptr<render::Backend> m_backend;
        int m_uncaught = std::uncaught_exceptions();
    };

    // Whether the backend's last frame named the passes it ran. GPU frames name them only through
    // timestamps (render::FrameStats), which Apple's paravirtual GPU on CI's macOS runners lacks, so
    // a check that a pass ran holds only where this is true. One that a pass did not run holds
    // either way.
    inline bool names_passes(const render::Backend &backend)
    {
        return !backend.stats().passes.empty();
    }

    template <class T> std::span<const std::byte> bytes_of(const std::vector<T> &values)
    {
        return std::as_bytes(std::span(values));
    }
} // namespace gpu_test

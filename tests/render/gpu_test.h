#pragma once

// A GPU device for tests. Without one the test skips, unless RASTERMINAL_REQUIRE_GPU=1 makes that a
// failure. RASTERMINAL_GPU_DEVICE selects the device as --gpu does; the default is device 0, since
// test runs restrict the drivers with VK_DRIVER_FILES.

#include "src/render/gpu/layer.h"

#include <cstddef>
#include <cstdint>
#include <memory>
#include <mutex>
#include <span>
#include <string>
#include <vector>

namespace gpu_test
{
    // Validation messages, which arrive on driver threads.
    struct Messages
    {
        std::mutex mutex;
        std::vector<std::string> list;
    };

    class Gpu
    {
      public:
        Gpu();
        ~Gpu();
        Gpu(const Gpu &) = delete;
        Gpu &operator=(const Gpu &) = delete;
        Gpu(Gpu &&) = delete;
        Gpu &operator=(Gpu &&) = delete;

        render::gpu::Device &operator*() const { return *m_device; }
        render::gpu::Device *operator->() const { return m_device.get(); }

        // Fails the test on any validation message so far.
        void expect_clean() const;

      private:
        std::shared_ptr<Messages> m_messages;
        std::unique_ptr<render::gpu::Device> m_device;
    };

    template <class T> std::span<const std::byte> bytes_of(const std::vector<T> &values)
    {
        return std::as_bytes(std::span(values));
    }

    template <size_t N> render::gpu::Shader shader(const uint32_t (&words)[N])
    {
        return { std::as_bytes(std::span(words)), "main" };
    }
} // namespace gpu_test

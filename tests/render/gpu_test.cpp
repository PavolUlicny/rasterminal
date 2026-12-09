#include "tests/render/gpu_test.h"

#include "src/render/gpu/layer.h"

#include <memory>
#include <string>
#include <utility>

namespace gpu_test
{
    Gpu::Gpu() : m_messages(std::make_shared<Messages>())
    {
        render::gpu::DeviceRequest request;
        request.selector = device_selector();
        request.on_message = collect_into(m_messages);
        auto created = render::gpu::create_vulkan_device(request);
        if (!created)
        {
            no_gpu("no GPU device: " + created.error().message);
        }
        m_device = std::move(*created);
    }

    Gpu::~Gpu() = default;
} // namespace gpu_test

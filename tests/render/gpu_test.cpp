#include "tests/render/gpu_test.h"

#include "src/render/gpu/layer.h"
#include "src/render/gpu/selection.h"

#include <memory>
#include <optional>
#include <string>
#include <utility>

namespace gpu_test
{
    Gpu::Gpu(bool vulkan_render_passes) : m_messages(std::make_shared<Messages>())
    {
        render::gpu::DeviceRequest request;
        request.selector = device_selector();
        request.on_message = collect_into(m_messages);
        if (const std::optional<std::string> hook_error = render::gpu::apply_device_hooks(request))
        {
            no_gpu("no GPU device: " + *hook_error);
        }
        request.vulkan_render_passes = request.vulkan_render_passes || vulkan_render_passes;
        auto created = render::gpu::create_device(request);
        if (!created)
        {
            no_gpu("no GPU device: " + created.error().message);
        }
        m_device = std::move(*created);
    }

    Gpu::~Gpu() = default;
} // namespace gpu_test

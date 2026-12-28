#include "tests/render/gpu_test.h"

#include "src/render/gpu/layer.h"
#include "src/render/gpu/selection.h"

#include <chrono>
#include <memory>
#include <optional>
#include <string>
#include <utility>

namespace gpu_test
{
    Gpu::Gpu(const render::gpu::VulkanFallbacks &forced, std::chrono::milliseconds compile_delay)
        : m_messages(std::make_shared<Messages>())
    {
        render::gpu::DeviceRequest request;
        request.selector = device_selector();
        request.on_message = collect_into(m_messages);
        request.compile_delay = compile_delay;
        if (const std::optional<std::string> hook_error = render::gpu::apply_device_hooks(request))
        {
            no_gpu("no GPU device: " + *hook_error);
        }
        render::gpu::VulkanFallbacks &fallbacks = request.vulkan_fallbacks;
        fallbacks.render_passes = fallbacks.render_passes || forced.render_passes;
        fallbacks.pulled_triangles = fallbacks.pulled_triangles || forced.pulled_triangles;
        fallbacks.single_draws = fallbacks.single_draws || forced.single_draws;
        auto created = render::gpu::create_device(request);
        if (!created)
        {
            no_gpu("no GPU device: " + created.error().message);
        }
        m_device = std::move(*created);
    }

    Gpu::~Gpu() = default;
} // namespace gpu_test

#include "src/render/gpu/vulkan/device.h"

#include "src/platform/stack_thread.h"
#include "src/render/gpu/layer.h"
#include "src/render/gpu/vulkan/vk.h"

#include <algorithm>
#include <array>
#include <bit>
#include <chrono>
#include <cstdint>
#include <functional>
#include <future>
#include <memory>
#include <span>
#include <stdexcept>
#include <string>
#include <thread>
#include <utility>
#include <vector>

namespace render::gpu::vulkan
{
    namespace
    {
        // Owns the shader modules of one pipeline creation; Vulkan needs them only until then.
        class Modules
        {
          public:
            Modules(VkDevice device, const VolkDeviceTable &vk) : m_device(device), m_vk(vk) {}
            ~Modules()
            {
                for (VkShaderModule module : m_modules)
                {
                    m_vk.vkDestroyShaderModule(m_device, module, nullptr);
                }
            }
            Modules(const Modules &) = delete;
            Modules &operator=(const Modules &) = delete;
            Modules(Modules &&) = delete;
            Modules &operator=(Modules &&) = delete;

            VkShaderModule load(const Shader &shader)
            {
                const VkShaderModuleCreateInfo create_info{
                    .sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO,
                    .codeSize = shader.code.size(),
                    // NOLINTNEXTLINE(cppcoreguidelines-pro-type-reinterpret-cast): blobs are embedded as words
                    .pCode = reinterpret_cast<const uint32_t *>(shader.code.data()),
                };
                VkShaderModule module = VK_NULL_HANDLE;
                check_result(
                    m_vk.vkCreateShaderModule(m_device, &create_info, nullptr, &module), "vkCreateShaderModule"
                );
                m_modules.push_back(module);
                return module;
            }

          private:
            VkDevice m_device;
            const VolkDeviceTable &m_vk;
            std::vector<VkShaderModule> m_modules;
        };

        // Every stage of a pipeline shares one set of constants.
        struct Specialization
        {
            explicit Specialization(std::span<const SpecConstant> constants)
            {
                for (const SpecConstant &constant : constants)
                {
                    entries.push_back({ constant.id, static_cast<uint32_t>(values.size() * sizeof(uint32_t)),
                                        sizeof(uint32_t) });
                    values.push_back(constant.value);
                }
                info = {
                    .mapEntryCount = static_cast<uint32_t>(entries.size()),
                    .pMapEntries = entries.data(),
                    .dataSize = values.size() * sizeof(uint32_t),
                    .pData = values.data(),
                };
            }

            std::vector<VkSpecializationMapEntry> entries;
            std::vector<uint32_t> values;
            VkSpecializationInfo info{};
        };

        void check_code(const Shader &shader)
        {
            if (shader.code.empty() || shader.code.size() % 4 != 0)
            {
                throw std::invalid_argument("SPIR-V must be a whole number of words");
            }
        }

        std::vector<VkFormat> vk_formats(std::span<const Format> formats)
        {
            std::vector<VkFormat> out(formats.size());
            std::ranges::transform(formats, out.begin(), [](Format format) { return format_info(format).format; });
            return out;
        }

        void check_push_constants(uint32_t bytes)
        {
            if (bytes > MAX_PUSH_CONSTANT_BYTES)
            {
                throw std::invalid_argument("a pipeline's push constants exceed 128 bytes");
            }
        }
    } // namespace

    PipelineHandle VulkanDevice::add_pipeline(Pipeline made, std::function<VkPipeline()> compile)
    {
        made.job = std::make_unique<platform::StackJob<VkPipeline>>(
            platform::WORKER_STACK_BYTES,
            [compile = std::move(compile), delay = m_compile_delay]
            {
                std::this_thread::sleep_for(delay);
                return compile();
            }
        );
        m_pipelines.push_back(std::move(made));
        return PipelineHandle{ static_cast<uint32_t>(m_pipelines.size() - 1) };
    }

    VkPipeline VulkanDevice::resolve(Pipeline &pipeline)
    {
        if (pipeline.job)
        {
            const std::unique_ptr<platform::StackJob<VkPipeline>> job = std::move(pipeline.job);
            pipeline.pipeline = job->result().get();
            name_object(VK_OBJECT_TYPE_PIPELINE, std::bit_cast<uint64_t>(pipeline.pipeline), pipeline.name);
        }
        return pipeline.pipeline;
    }

    bool VulkanDevice::pipelines_compiled(std::chrono::steady_clock::time_point deadline)
    {
        return std::ranges::all_of(
            m_pipelines, [deadline](const Pipeline &p)
            { return !p.job || p.job->result().wait_until(deadline) == std::future_status::ready; }
        );
    }

    void VulkanDevice::finish_pipelines()
    {
        for (Pipeline &pipeline : m_pipelines)
        {
            resolve(pipeline);
        }
    }

    PipelineHandle VulkanDevice::create_pipeline(const ComputePipelineDesc &desc)
    {
        check_push_constants(desc.push_constant_bytes);
        check_code(desc.shader);
        return add_pipeline(
            { .job = nullptr,
              .name = desc.name,
              .bind_point = VK_PIPELINE_BIND_POINT_COMPUTE,
              .push_constant_bytes = desc.push_constant_bytes },
            [this, shader = desc.shader, constants = std::vector(desc.constants.begin(), desc.constants.end())]
            {
                Modules modules(m_device, m_vk);
                const Specialization specialization(constants);
                const std::string entry(shader.entry);
                const VkComputePipelineCreateInfo create_info{
                    .sType = VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO,
                    .stage = {
                        .sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO,
                        .stage = VK_SHADER_STAGE_COMPUTE_BIT,
                        .module = modules.load(shader),
                        .pName = entry.c_str(),
                        .pSpecializationInfo = &specialization.info,
                    },
                    .layout = m_layout,
                };
                VkPipeline pipeline = VK_NULL_HANDLE;
                check_result(
                    m_vk.vkCreateComputePipelines(m_device, VK_NULL_HANDLE, 1, &create_info, nullptr, &pipeline),
                    "vkCreateComputePipelines"
                );
                return pipeline;
            }
        );
    }

    PipelineHandle VulkanDevice::create_pipeline(const RasterPipelineDesc &desc)
    {
        check_push_constants(desc.push_constant_bytes);
        check_code(desc.vertex);
        if (!desc.fragment.code.empty())
        {
            check_code(desc.fragment);
        }
        // Found here, since the cache of render passes belongs to this thread.
        VkRenderPass pass = VK_NULL_HANDLE;
        if (m_render_passes)
        {
            pass = render_pass(RenderPassKey::compatible(
                vk_formats(desc.color_formats),
                desc.depth_format ? format_info(*desc.depth_format).format : VK_FORMAT_UNDEFINED
            ));
        }
        return add_pipeline(
            { .job = nullptr,
              .name = desc.name,
              .bind_point = VK_PIPELINE_BIND_POINT_GRAPHICS,
              .push_constant_bytes = desc.push_constant_bytes,
              .writes_depth = desc.depth_write && desc.depth_format.has_value() },
            [this, owned = desc, constants = std::vector(desc.constants.begin(), desc.constants.end()), pass]
            {
                RasterPipelineDesc own = owned;
                own.constants = constants;
                return compile(own, pass);
            }
        );
    }

    VkPipeline VulkanDevice::compile(const RasterPipelineDesc &desc, VkRenderPass pass) const
    {
        Modules modules(m_device, m_vk);
        const Specialization specialization(desc.constants);
        const std::string vertex_entry(desc.vertex.entry);
        const std::string fragment_entry(desc.fragment.entry);
        std::vector<VkPipelineShaderStageCreateInfo> stages;
        stages.push_back({
            .sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO,
            .stage = VK_SHADER_STAGE_VERTEX_BIT,
            .module = modules.load(desc.vertex),
            .pName = vertex_entry.c_str(),
            .pSpecializationInfo = &specialization.info,
        });
        if (!desc.fragment.code.empty())
        {
            stages.push_back({
                .sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO,
                .stage = VK_SHADER_STAGE_FRAGMENT_BIT,
                .module = modules.load(desc.fragment),
                .pName = fragment_entry.c_str(),
                .pSpecializationInfo = &specialization.info,
            });
        }

        const VkPipelineVertexInputStateCreateInfo vertex_input{
            .sType = VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_STATE_CREATE_INFO,
        };
        const VkPipelineInputAssemblyStateCreateInfo assembly{
            .sType = VK_STRUCTURE_TYPE_PIPELINE_INPUT_ASSEMBLY_STATE_CREATE_INFO,
            .topology = VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST,
        };
        const VkPipelineViewportStateCreateInfo viewport{
            .sType = VK_STRUCTURE_TYPE_PIPELINE_VIEWPORT_STATE_CREATE_INFO,
            .viewportCount = 1,
            .scissorCount = 1,
        };
        const bool biased = desc.depth_bias_slope != 0.0f || desc.depth_bias_constant != 0.0f;
        const VkPipelineRasterizationStateCreateInfo raster{
            .sType = VK_STRUCTURE_TYPE_PIPELINE_RASTERIZATION_STATE_CREATE_INFO,
            .polygonMode = VK_POLYGON_MODE_FILL,
            .cullMode = desc.cull == CullMode::Back ? VkCullModeFlags{ VK_CULL_MODE_BACK_BIT }
                                                    : VkCullModeFlags{ VK_CULL_MODE_NONE },
            .frontFace =
                desc.front_face == FrontFace::Clockwise ? VK_FRONT_FACE_CLOCKWISE : VK_FRONT_FACE_COUNTER_CLOCKWISE,
            .depthBiasEnable = biased ? VK_TRUE : VK_FALSE,
            .depthBiasConstantFactor = desc.depth_bias_constant,
            .depthBiasSlopeFactor = desc.depth_bias_slope,
            .lineWidth = 1.0f,
        };
        const VkPipelineMultisampleStateCreateInfo multisample{
            .sType = VK_STRUCTURE_TYPE_PIPELINE_MULTISAMPLE_STATE_CREATE_INFO,
            .rasterizationSamples = VK_SAMPLE_COUNT_1_BIT,
        };
        const VkPipelineDepthStencilStateCreateInfo depth{
            .sType = VK_STRUCTURE_TYPE_PIPELINE_DEPTH_STENCIL_STATE_CREATE_INFO,
            .depthTestEnable = desc.depth_test ? VK_TRUE : VK_FALSE,
            .depthWriteEnable = desc.depth_write ? VK_TRUE : VK_FALSE,
            .depthCompareOp = VK_COMPARE_OP_GREATER,
        };

        VkPipelineColorBlendAttachmentState attachment{
            .colorWriteMask =
                VkColorComponentFlags{ VK_COLOR_COMPONENT_R_BIT } | VkColorComponentFlags{ VK_COLOR_COMPONENT_G_BIT } |
                VkColorComponentFlags{ VK_COLOR_COMPONENT_B_BIT } | VkColorComponentFlags{ VK_COLOR_COMPONENT_A_BIT },
        };
        if (desc.premultiplied_over)
        {
            attachment.blendEnable = VK_TRUE;
            attachment.srcColorBlendFactor = VK_BLEND_FACTOR_ONE;
            attachment.dstColorBlendFactor = VK_BLEND_FACTOR_ONE_MINUS_SRC_ALPHA;
            attachment.colorBlendOp = VK_BLEND_OP_ADD;
            attachment.srcAlphaBlendFactor = VK_BLEND_FACTOR_ONE;
            attachment.dstAlphaBlendFactor = VK_BLEND_FACTOR_ONE_MINUS_SRC_ALPHA;
            attachment.alphaBlendOp = VK_BLEND_OP_ADD;
        }
        const std::vector<VkPipelineColorBlendAttachmentState> attachments(desc.color_formats.size(), attachment);
        const VkPipelineColorBlendStateCreateInfo blend{
            .sType = VK_STRUCTURE_TYPE_PIPELINE_COLOR_BLEND_STATE_CREATE_INFO,
            .attachmentCount = static_cast<uint32_t>(attachments.size()),
            .pAttachments = attachments.data(),
        };
        const std::array<VkDynamicState, 2> dynamic_states = { VK_DYNAMIC_STATE_VIEWPORT, VK_DYNAMIC_STATE_SCISSOR };
        const VkPipelineDynamicStateCreateInfo dynamic{
            .sType = VK_STRUCTURE_TYPE_PIPELINE_DYNAMIC_STATE_CREATE_INFO,
            .dynamicStateCount = static_cast<uint32_t>(dynamic_states.size()),
            .pDynamicStates = dynamic_states.data(),
        };

        const std::vector<VkFormat> color_formats = vk_formats(desc.color_formats);
        const VkPipelineRenderingCreateInfo rendering{
            .sType = VK_STRUCTURE_TYPE_PIPELINE_RENDERING_CREATE_INFO,
            .colorAttachmentCount = static_cast<uint32_t>(color_formats.size()),
            .pColorAttachmentFormats = color_formats.data(),
            .depthAttachmentFormat = desc.depth_format ? format_info(*desc.depth_format).format : VK_FORMAT_UNDEFINED,
        };
        const VkGraphicsPipelineCreateInfo create_info{
            .sType = VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO,
            .pNext = m_render_passes ? nullptr : &rendering,
            .stageCount = static_cast<uint32_t>(stages.size()),
            .pStages = stages.data(),
            .pVertexInputState = &vertex_input,
            .pInputAssemblyState = &assembly,
            .pViewportState = &viewport,
            .pRasterizationState = &raster,
            .pMultisampleState = &multisample,
            .pDepthStencilState = &depth,
            .pColorBlendState = &blend,
            .pDynamicState = &dynamic,
            .layout = m_layout,
            .renderPass = pass,
        };
        VkPipeline pipeline = VK_NULL_HANDLE;
        check_result(
            m_vk.vkCreateGraphicsPipelines(m_device, VK_NULL_HANDLE, 1, &create_info, nullptr, &pipeline),
            "vkCreateGraphicsPipelines"
        );
        return pipeline;
    }
} // namespace render::gpu::vulkan

#include "src/render/gpu/ao.h"

#include "src/frame/frame_desc.h"
#include "src/render/ao.h"
#include "src/render/gpu/layer.h"
#include "src/render/gpu/scene_geometry.h"
#include "src/render/gpu/visibility.h"
#include "src/scene/scene.h"

#include "rasterminal_render_shaders.h"

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <span>
#include <stdexcept>
#include <utility>
#include <vector>

namespace render::gpu
{
    namespace
    {
        using float4 = std::array<float, 4>;

        // ao.slang's AoFrame.
        struct AoFrame
        {
            std::array<float4, 3> clip{};
            std::array<float4, 3> view{};
            std::array<float4, 4> inverse_projection{};
            float4 values{}; // projection[0][0], world radius, orthographic
            std::array<uint32_t, 4> size{};
        };
        static_assert(sizeof(AoFrame) == 192);

        constexpr uint32_t GROUP_SIZE = 8; // ao.slang's numthreads per axis
        // ao.slang's TABLE_SAMPLE_NOISE and TABLE_DIRECTIONS, in 32-bit words.
        constexpr uint32_t TABLE_SAMPLE_NOISE = AO_NOISE_COUNT;
        constexpr uint32_t TABLE_DIRECTIONS = 2 * AO_NOISE_COUNT;
        // Image copies into a buffer start on a multiple of four bytes.
        constexpr uint64_t COPY_ALIGNMENT = 4;

        template <size_t N> Shader shader(const uint32_t (&words)[N])
        {
            return { std::as_bytes(std::span(words)), "main" };
        }

        uint64_t final_offset(uint32_t width, uint32_t height)
        {
            const uint64_t raw = uint64_t{ width } * height;
            return (raw + COPY_ALIGNMENT - 1) / COPY_ALIGNMENT * COPY_ALIGNMENT;
        }

        // The noise indices of the 4x4 pattern by row, the sample noise per index, then the slice
        // directions, as ao.slang reads them.
        std::vector<uint32_t> table_of(uint32_t slices)
        {
            std::vector<uint32_t> words(TABLE_DIRECTIONS + (size_t{ AO_NOISE_COUNT } * slices * 2));
            for (uint32_t y = 0; y < AO_NOISE_SIZE; ++y)
            {
                for (uint32_t x = 0; x < AO_NOISE_SIZE; ++x)
                {
                    words.at((y * AO_NOISE_SIZE) + x) = ao_noise_index(x, y);
                }
            }
            for (uint32_t index = 0; index < AO_NOISE_COUNT; ++index)
            {
                words.at(TABLE_SAMPLE_NOISE + index) = std::bit_cast<uint32_t>(ao_noise(index)[1]);
            }
            const std::vector<std::array<float, 2>> directions = ao_directions(slices);
            for (size_t k = 0; k < directions.size(); ++k)
            {
                words.at(TABLE_DIRECTIONS + (k * 2)) = std::bit_cast<uint32_t>(directions[k][0]);
                words.at(TABLE_DIRECTIONS + (k * 2) + 1) = std::bit_cast<uint32_t>(directions[k][1]);
            }
            return words;
        }

        // TODO(5.4a): points and lines.
        bool rasters_anything(const frame::FrameDesc &frame)
        {
            return frame.ground.on || std::ranges::any_of(
                                          frame.draws,
                                          [](const frame::Draw &draw)
                                          {
                                              return (draw.draw_class == frame::DrawClass::Opaque ||
                                                      draw.draw_class == frame::DrawClass::Mask) &&
                                                     draw.instance_count > 0;
                                          }
                                      );
        }
    } // namespace

    Ao::Ao(Device &device, const AoOptions &options) : m_device(&device), m_options(options)
    {
        if (options.counts.slices == 0 || options.counts.steps == 0)
        {
            throw std::invalid_argument("ambient occlusion needs at least one slice and one step");
        }
    }

    Ao::~Ao()
    {
        release();
    }

    uint64_t Ao::bytes() const
    {
        if (m_final.index == 0)
        {
            return 0;
        }
        const uint64_t table = (TABLE_DIRECTIONS + (uint64_t{ AO_NOISE_COUNT } * m_options.counts.slices * 2)) * 4;
        const uint64_t readback = m_readback.index != 0 ? final_offset(m_width, m_height) * 2 : 0;
        return (uint64_t{ m_width } * m_height * AO_BYTES_PER_PIXEL) + sizeof(AoFrame) + table + readback;
    }

    void Ao::release()
    {
        for (const TextureHandle texture : { m_normals, m_raw, m_final })
        {
            m_device->destroy(texture);
        }
        for (const BufferHandle buffer : { m_frame, m_table, m_readback })
        {
            m_device->destroy(buffer);
        }
        m_normals = {};
        m_raw = {};
        m_final = {};
        m_frame = {};
        m_table = {};
        m_readback = {};
        m_width = 0;
        m_height = 0;
    }

    void Ao::create_targets(uint32_t width, uint32_t height)
    {
        const bool copied = m_options.report != nullptr;
        m_normals = m_device->create_texture({ .format = Format::R32Uint,
                                               .width = width,
                                               .height = height,
                                               .usage = { .storage = true },
                                               .name = "ao normals" });
        m_raw = m_device->create_texture({ .format = Format::R8Uint,
                                           .width = width,
                                           .height = height,
                                           .usage = { .storage = true, .transfer_src = copied },
                                           .name = "ao raw" });
        m_final = m_device->create_texture({ .format = Format::R8Uint,
                                             .width = width,
                                             .height = height,
                                             .usage = { .storage = true, .transfer_src = copied },
                                             .name = "ao" });
        if (copied)
        {
            m_readback = m_device->create_buffer(
                { .size = final_offset(width, height) * 2, .usage = { .readback = true }, .name = "ao readback" }
            );
        }
        m_width = width;
        m_height = height;
        m_device->bind_storage_image(AO_NORMAL_BINDING, m_normals, 0);
        m_device->bind_storage_image(AO_RAW_BINDING, m_raw, 0);
        m_device->bind_storage_image(AO_BINDING, m_final, 0);
    }

    bool Ao::prepare(const frame::FrameDesc &frame, const AoInputs &inputs)
    {
        const frame::View &view = frame.view;
        const bool runs = inputs.needed && frame.look.ao && std::isfinite(frame.ao_radius) && frame.ao_radius > 0.0f &&
                          rasters_anything(frame);
        if (!runs)
        {
            release();
            return false;
        }
        PipelineHandle &prepass = m_prepass.at(frame.look.flat_shading ? 1 : 0);
        if (prepass.index == 0)
        {
            const std::array<SpecConstant, 1> flat = { { { .id = 2, .value = frame.look.flat_shading ? 1U : 0U } } };
            prepass = m_device->create_pipeline(ComputePipelineDesc{
                .shader = shader(shaders::ao_prepass), .constants = flat, .name = "ao prepass" });
        }
        m_prepared = prepass;
        if (m_main.index == 0)
        {
            const std::array<SpecConstant, 2> counts = { { { .id = 0, .value = m_options.counts.slices },
                                                           { .id = 1, .value = m_options.counts.steps } } };
            m_main = m_device->create_pipeline(ComputePipelineDesc{
                .shader = shader(shaders::ao_main), .constants = counts, .name = "ao main" });
            m_denoise = m_device->create_pipeline(ComputePipelineDesc{ .shader = shader(shaders::ao_denoise),
                                                                       .name = "ao denoise" });
        }
        if (view.render_width != m_width || view.render_height != m_height)
        {
            release();
            create_targets(view.render_width, view.render_height);
        }
        if (m_frame.index == 0)
        {
            m_frame =
                m_device->create_buffer({ .size = sizeof(AoFrame), .usage = { .storage = true }, .name = "ao frame" });
            const std::vector<uint32_t> table = table_of(m_options.counts.slices);
            m_table = m_device->create_buffer(
                { .size = std::span(table).size_bytes(), .usage = { .storage = true }, .name = "ao table" }
            );
            m_device->write_buffer(m_table, 0, std::as_bytes(std::span(table)));
        }
        m_device->bind_storage_buffer(AO_FRAME_BINDING, m_frame);
        m_device->bind_storage_buffer(AO_TABLE_BINDING, m_table);

        AoFrame values;
        values.clip = clip_rows(view);
        for (size_t r = 0; r < 3; ++r)
        {
            values.view.at(r) = { view.view.m[0][r], view.view.m[1][r], view.view.m[2][r], 0.0f };
        }
        const mat4 &unproject = view.inverse_projection;
        for (size_t r = 0; r < 4; ++r)
        {
            values.inverse_projection.at(r) = { unproject.m[0][r], unproject.m[1][r], unproject.m[2][r],
                                                unproject.m[3][r] };
        }
        const bool orthographic = view.projection_kind == scene::Projection::Orthographic;
        values.values = { view.projection.m[0][0], frame.ao_radius, orthographic ? 1.0f : 0.0f, 0.0f };
        values.size = { view.render_width, view.render_height, 0, 0 };
        m_device->write_buffer(m_frame, 0, std::as_bytes(std::span(&values, 1)));

        const SceneGeometry &geometry = *inputs.geometry;
        m_prepass_reads = { { .texture = inputs.ids, .usage = Usage::StorageRead },
                            { .buffer = m_frame, .usage = Usage::StorageRead },
                            { .buffer = inputs.instances, .usage = Usage::StorageRead },
                            { .buffer = inputs.draws, .usage = Usage::StorageRead },
                            { .buffer = inputs.instance_draws, .usage = Usage::StorageRead } };
        // Before the first upload the scene buffers do not exist; only ground pixels are covered then.
        for (const BufferHandle buffer :
             { geometry.positions(), geometry.indices(), geometry.normals(), geometry.records() })
        {
            if (buffer.index != 0)
            {
                m_prepass_reads.push_back({ .buffer = buffer, .usage = Usage::StorageRead });
            }
        }
        m_depth = inputs.depth;
        return true;
    }

    void Ao::append_passes(std::vector<Pass> &passes) const
    {
        const uint32_t groups_x = (m_width + GROUP_SIZE - 1) / GROUP_SIZE;
        const uint32_t groups_y = (m_height + GROUP_SIZE - 1) / GROUP_SIZE;
        const auto dispatch = [groups_x, groups_y](PipelineHandle pipeline)
        {
            return [pipeline, groups_x, groups_y](Commands &c)
            {
                c.bind(pipeline);
                c.dispatch(groups_x, groups_y, 1);
            };
        };
        const Access depth{ .texture = m_depth, .usage = Usage::Sampled };
        std::vector<Access> prepass = m_prepass_reads;
        prepass.push_back({ .texture = m_normals, .usage = Usage::StorageWrite });
        passes.push_back(Pass{ .name = "ao prepass", .accesses = std::move(prepass), .record = dispatch(m_prepared) });
        passes.push_back(Pass{ .name = "ao main",
                               .accesses = { depth,
                                             { .buffer = m_frame, .usage = Usage::StorageRead },
                                             { .buffer = m_table, .usage = Usage::StorageRead },
                                             { .texture = m_normals, .usage = Usage::StorageRead },
                                             { .texture = m_raw, .usage = Usage::StorageWrite } },
                               .record = dispatch(m_main) });
        passes.push_back(Pass{ .name = "ao denoise",
                               .accesses = { depth,
                                             { .buffer = m_frame, .usage = Usage::StorageRead },
                                             { .texture = m_normals, .usage = Usage::StorageRead },
                                             { .texture = m_raw, .usage = Usage::StorageRead },
                                             { .texture = m_final, .usage = Usage::StorageWrite } },
                               .record = dispatch(m_denoise) });
        if (m_readback.index == 0)
        {
            return;
        }
        const uint64_t second = final_offset(m_width, m_height);
        passes.push_back(Pass{ .name = "ao report",
                               .accesses = { { .texture = m_raw, .usage = Usage::TransferSrc },
                                             { .texture = m_final, .usage = Usage::TransferSrc },
                                             { .buffer = m_readback, .usage = Usage::TransferDst } },
                               .record = [raw = m_raw, final = m_final, readback = m_readback, second](Commands &c)
                               {
                                   c.copy_texture_to_buffer(raw, 0, readback, 0);
                                   c.copy_texture_to_buffer(final, 0, readback, second);
                               } });
        passes.push_back(Pass{ .name = "ao report host read",
                               .accesses = { { .buffer = m_readback, .usage = Usage::HostRead } } });
    }

    void Ao::report(bool ran) const
    {
        AoReport *out = m_options.report;
        if (out == nullptr)
        {
            return;
        }
        if (!ran)
        {
            *out = AoReport{};
            return;
        }
        const size_t count = size_t{ m_width } * m_height;
        const std::span<const std::byte> mapped = m_device->mapped(m_readback);
        out->width = m_width;
        out->height = m_height;
        out->raw.resize(count);
        out->final.resize(count);
        std::memcpy(out->raw.data(), mapped.data(), count);
        std::memcpy(out->final.data(), mapped.subspan(final_offset(m_width, m_height)).data(), count);
    }
} // namespace render::gpu

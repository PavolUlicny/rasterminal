#include "src/render/cpu/front/shadows.h"

#include "src/frame/frame_desc.h"
#include "src/frame/shadows.h"
#include "src/math/linalg.h"
#include "src/platform/thread_pool.h"
#include "src/prep/prepared_scene.h"
#include "src/render/cpu/data/frame.h"
#include "src/render/cpu/data/scene.h"
#include "src/render/cpu/data/tile.h"
#include "src/render/cpu/data/triangles.h"
#include "src/render/cpu/front/front_end.h"
#include "src/render/cpu/kernels.h"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <numeric>
#include <stdexcept>
#include <vector>

namespace render::cpu
{
    namespace
    {
        // Instances per range when the masked casters' clip rows change with the face.
        constexpr size_t INSTANCE_GRAIN = 256;

        size_t faces_of(const frame::ShadowMap &map)
        {
            return map.kind == frame::ShadowMapKind::Cube ? 6 : 1;
        }

        // `in` drawn into a map face whose camera-relative clip transform is `clip_from_camera`.
        void place(ShadeInstance &in, const mat4 &clip_from_camera)
        {
            mat4 local = mat4::identity();
            for (size_t r = 0; r < 3; ++r)
            {
                for (size_t c = 0; c < 4; ++c)
                {
                    local.m[c][r] = in.rows[r][c];
                }
            }
            const mat4 clip = clip_from_camera * local;
            for (size_t r = 0; r < 4; ++r)
            {
                for (size_t c = 0; c < 4; ++c)
                {
                    in.clip_rows[r][c] = clip.m[c][r];
                }
            }
        }
    } // namespace

    bool ShadowMaps::update(
        const frame::FrameDesc &frame,
        const prep::PreparedScene *scene,
        const FrameInputs &inputs,
        const Kernels &kernels,
        platform::ThreadPool &pool
    )
    {
        if (frame.shadow_maps.empty())
        {
            clear();
            return false;
        }
        if (std::ranges::any_of(
                frame.shadow_maps,
                [](const frame::ShadowMap &map) { return map.size == 0 || map.size % TILE_SIZE != 0; }
            ))
        {
            throw std::invalid_argument("a shadow map's size is not a positive multiple of 32");
        }
        // Slots past the frame's maps go with their storage.
        m_slots.resize(frame.shadow_maps.size());
        const bool casters_changed = frame.dirty.shadow_casters_changed();
        bool rendered = false;
        for (size_t i = 0; i < m_slots.size(); ++i)
        {
            Slot &slot = m_slots[i];
            const frame::ShadowMap &want = frame.shadow_maps[i];
            if (slot.valid && !casters_changed && frame::same_shadow_map(slot.map, want) &&
                slot.textures == frame.look.textures)
            {
                continue;
            }
            if (!slot.valid || slot.map.kind != want.kind || slot.map.size != want.size)
            {
                // The old storage goes before the new one is allocated; clear() would keep it.
                std::vector<float>().swap(slot.depth);
                slot.depth.resize(size_t{ want.size } * want.size * faces_of(want));
            }
            slot.valid = false;
            slot.map = want;
            render(frame, scene, inputs, kernels, pool, slot);
            slot.textures = frame.look.textures;
            slot.valid = true;
            rendered = true;
        }
        if (!rendered)
        {
            m_front_end = FrontEnd{};
            std::vector<ShadeInstance>().swap(m_instances);
        }
        return rendered;
    }

    void ShadowMaps::render(
        const frame::FrameDesc &frame,
        const prep::PreparedScene *scene,
        const FrameInputs &inputs,
        const Kernels &kernels,
        platform::ThreadPool &pool,
        Slot &slot
    )
    {
        const frame::ShadowMap &map = slot.map;
        const bool masked = std::ranges::any_of(
            frame.draws, [](const frame::Draw &d) { return d.draw_class == frame::DrawClass::Mask; }
        );
        // Masked casters reconstruct their triangles in the face's pixel grid, so mip selection
        // follows the light's footprint.
        FrameInputs face_inputs = inputs;
        face_inputs.view.ndc_x = 2.0f / static_cast<float>(map.size);
        face_inputs.view.ndc_y = face_inputs.view.ndc_x;
        if (masked)
        {
            m_instances.assign(inputs.scene.instances, inputs.scene.instances + frame.instances.size());
            face_inputs.scene.instances = m_instances.data();
        }
        mat4 anchor_from_camera = mat4::identity();
        anchor_from_camera.m[3][0] = frame.eye_from_anchor.x;
        anchor_from_camera.m[3][1] = frame.eye_from_anchor.y;
        anchor_from_camera.m[3][2] = frame.eye_from_anchor.z;

        const uint32_t tiles_x = map.size / TILE_SIZE;
        const size_t tiles = size_t{ tiles_x } * tiles_x;
        const size_t face_texels = size_t{ map.size } * map.size;
        for (size_t face = 0; face < faces_of(map); ++face)
        {
            const mat4 &clip_from_anchor = map.view_projection.at(face);
            m_front_end.run_shadow(frame, scene, clip_from_anchor, map.size, kernels, pool);
            if (masked)
            {
                const mat4 clip_from_camera = clip_from_anchor * anchor_from_camera;
                pool.parallel_for(
                    m_instances.size(), INSTANCE_GRAIN,
                    [this, &clip_from_camera](size_t first, size_t end, size_t /*slot*/)
                    {
                        for (size_t i = first; i < end; ++i)
                        {
                            if (m_instances[i].positions != nullptr)
                            {
                                place(m_instances[i], clip_from_camera);
                            }
                        }
                    }
                );
            }
            const std::vector<BinChunk> &chunks = m_front_end.chunks();
            float *face_depth = slot.depth.data() + (face * face_texels);
            pool.parallel_for(
                tiles, 1,
                [&](size_t first, size_t end, size_t /*slot*/)
                {
                    for (size_t t = first; t < end; ++t)
                    {
                        const TileJob job{ .chunks = chunks.data(),
                                           .chunk_count = chunks.size(),
                                           .tile = static_cast<uint32_t>(t),
                                           .x = static_cast<uint32_t>(t % tiles_x) * TILE_SIZE,
                                           .y = static_cast<uint32_t>(t / tiles_x) * TILE_SIZE,
                                           .depth = face_depth + (t * TILE_PIXELS),
                                           .inputs = masked ? &face_inputs : nullptr };
                        kernels.raster_depth_tile(job);
                    }
                }
            );
        }
    }

    void ShadowMaps::clear()
    {
        std::vector<Slot>().swap(m_slots);
        m_front_end = FrontEnd{};
        std::vector<ShadeInstance>().swap(m_instances);
    }

    uint64_t ShadowMaps::bytes() const
    {
        return std::accumulate(
            m_slots.begin(), m_slots.end(), uint64_t{ 0 },
            [](uint64_t total, const Slot &slot) { return total + (uint64_t{ slot.depth.capacity() } * sizeof(float)); }
        );
    }
} // namespace render::cpu

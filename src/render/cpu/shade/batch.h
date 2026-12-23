#if defined(RT_SHADE_BATCH_H) == defined(HWY_TARGET_TOGGLE)
#ifdef RT_SHADE_BATCH_H
#undef RT_SHADE_BATCH_H
#else
#define RT_SHADE_BATCH_H
#endif

// What a shading pass works on at a time, and where a tile's rows get it from. A pass walks the rows
// with for_pixels. Where it reads materials, it splits each vector with for_programs, since a batch
// shows one program.
// Needs: data/frame.h, data/materials.h, data/scene.h, data/tile.h, <algorithm>, <array>, <bit>

#include "src/render/cpu/geometry/reconstruct.h" // IWYU pragma: export
#include "src/render/cpu/simd/simd.h"            // IWYU pragma: export

namespace shading
{
    using reconstruct::Barycentrics;
    using simd::f32v;
    using simd::i32v;
    using simd::LANE_ALIGN;
    using simd::LANES;
    using simd::m32v;
    using simd::u32v;
    using wide::broadcast;
    using wide::real3;

    // LANES bits.
    inline constexpr uint32_t ALL_LANES = (1U << LANES) - 1;

    struct Batch
    {
        // LANES ids each. A lane that is not in `covered` repeats one that is, so that every lane
        // has a triangle.
        const uint32_t *instance = nullptr;
        const uint32_t *primitive = nullptr;
        // The pixel centers in NDC.
        f32v px;
        f32v py;
        // LANES final ambient occlusion codes; null where it is off and for transparent fragments,
        // which take visibility 1.
        const uint8_t *ao = nullptr;
        uint32_t covered = 0;
        // The program of every lane for `purpose`; null where no material is read.
        const ShadeProgram *program = nullptr;
        Purpose purpose = Purpose::Lit;
    };

    // Storage for a batch's ids.
    struct BatchIds
    {
        alignas(LANE_ALIGN) std::array<uint32_t, LANES> instance;
        alignas(LANE_ALIGN) std::array<uint32_t, LANES> primitive;
    };

    // Points `batch` at the ids of its covered lanes among LANES, repeated in the others.
    inline void
    set_ids(Batch &batch, uint32_t covered, const uint32_t *instance, const uint32_t *primitive, BatchIds &ids) noexcept
    {
        batch.covered = covered;
        if (covered == ALL_LANES)
        {
            batch.instance = instance;
            batch.primitive = primitive;
            return;
        }
        const auto live = static_cast<size_t>(std::countr_zero(covered));
        const m32v on = simd::lanes_of(covered);
        simd::store(ids.instance.data(), simd::select(on, simd::loadu(instance), u32v(instance[live])));
        simd::store(ids.primitive.data(), simd::select(on, simd::loadu(primitive), u32v(primitive[live])));
        batch.instance = ids.instance.data();
        batch.primitive = ids.primitive.data();
    }

    // LANES pixels of a tile's row, of which `covered` show geometry and `ground` the ground catcher.
    struct Pixels
    {
        size_t offset = 0; // of the first one in the tile's planes
        uint32_t x = 0;    // its render pixel
        uint32_t y = 0;
        uint32_t covered = 0;
        uint32_t ground = 0;
    };

    // Calls each(pixels) for every vector of the tile's rows inside the frame.
    template <class Each>
    RASTERMINAL_ALWAYS_INLINE void for_pixels(const FrameInputs &frame, const TileJob &tile, Each each) noexcept
    {
        const uint32_t rows = std::min(TILE_SIZE, frame.view.height - tile.y);
        for (uint32_t row = 0; row < rows; ++row)
        {
            for (uint32_t column = 0; column < TILE_SIZE; column += LANES)
            {
                const size_t offset = (size_t{ row } * TILE_SIZE) + column;
                const u32v ids = simd::loadu(tile.instance + offset);
                each(Pixels{ .offset = offset,
                             .x = tile.x + column,
                             .y = tile.y + row,
                             .covered = simd::bitmask(ids != u32v(NO_GEOMETRY)),
                             .ground = simd::bitmask(ids == u32v(GROUND_INSTANCE)) });
            }
        }
    }

    // A batch of the pixels `lanes` of `at`, without a program.
    inline Batch
    batch_of(const FrameInputs &frame, const TileJob &tile, const Pixels &at, uint32_t lanes, BatchIds &ids) noexcept
    {
        Batch batch{ .px = reconstruct::center_x(simd::lane_indices() + static_cast<int32_t>(at.x), frame.view.ndc_x),
                     .py = f32v(reconstruct::center_y(at.y, frame.view.ndc_y)),
                     .ao = tile.ao != nullptr ? tile.ao + at.offset : nullptr };
        set_ids(batch, lanes, tile.instance + at.offset, tile.primitive + at.offset, ids);
        return batch;
    }

    // The program draw-instance `instance` evaluates with for `purpose`.
    inline uint32_t program_of(const FrameInputs &frame, uint32_t instance, Purpose purpose) noexcept
    {
        return frame.scene.instances[instance].material->binding[static_cast<size_t>(purpose)].program;
    }

    // Calls each(program, lanes) for every program among the lanes `covered` of `instance`.
    template <class Each>
    RASTERMINAL_ALWAYS_INLINE void for_programs(
        const FrameInputs &frame, const uint32_t *instance, uint32_t covered, Purpose purpose, Each each
    ) noexcept
    {
        std::array<uint32_t, LANES> number{};
        for (uint32_t rest = covered; rest != 0; rest &= rest - 1)
        {
            const auto l = static_cast<size_t>(std::countr_zero(rest));
            number[l] = program_of(frame, instance[l], purpose);
        }
        for (uint32_t pending = covered; pending != 0;)
        {
            const uint32_t program = number[static_cast<size_t>(std::countr_zero(pending))];
            const uint32_t lanes = pending & simd::bitmask(simd::loadu(number.data()) == u32v(program));
            each(frame.scene.programs[program], lanes);
            pending &= ~lanes;
        }
    }

    // Radiance as the planes hold it: NaN becomes 0, and the rest clamps to the half range.
    inline real3 stored(const real3 &radiance) noexcept
    {
        return wide::min(wide::max(radiance, 0.0f), MAX_HALF);
    }

    // Stores the color of the pixels `lanes`, whose planes start at `offset`.
    inline void store_pixels(const TilePlanes &planes, size_t offset, uint32_t lanes, const real3 &color) noexcept
    {
        const m32v on = simd::lanes_of(lanes);
        simd::store_masked(planes[Plane::Red] + offset, on, color.x);
        simd::store_masked(planes[Plane::Green] + offset, on, color.y);
        simd::store_masked(planes[Plane::Blue] + offset, on, color.z);
    }
} // namespace shading

#endif

#if defined(RT_SHADE_STREAM_H) == defined(HWY_TARGET_TOGGLE)
#ifdef RT_SHADE_STREAM_H
#undef RT_SHADE_STREAM_H
#else
#define RT_SHADE_STREAM_H
#endif

// The order in which shading takes a tile's pixels and fragments, so that a full vector shows one
// program and mostly one triangle, wherever its pixels lie.
// Needs: data/frame.h, data/materials.h, data/scene.h, data/scratch.h, data/tile.h, src/platform/compiler.h,
// Needs: <algorithm>, <array>, <bit>, <cstring>

#include "src/render/cpu/shade/batch.h" // IWYU pragma: export

namespace shading
{
    // Splits an order among programs: count every entry, place the programs, then take each entry's
    // position. Programs keep the order they were first counted in, and a program's entries the order
    // they are taken in.
    class ProgramOrder
    {
      public:
        explicit ProgramOrder(ProgramRange *ranges) noexcept : m_ranges(ranges) {}
        ~ProgramOrder()
        {
            each([](uint32_t /*program*/, ProgramRange &range) { range = {}; });
        }
        ProgramOrder(const ProgramOrder &) = delete;
        ProgramOrder &operator=(const ProgramOrder &) = delete;
        ProgramOrder(ProgramOrder &&) = delete;
        ProgramOrder &operator=(ProgramOrder &&) = delete;

        void count(uint32_t program, uint32_t entries) noexcept
        {
            ProgramRange &range = m_ranges[program];
            if (range.end == 0)
            {
                (m_last != NONE ? m_ranges[m_last].next : m_first) = program;
                range.next = NONE;
                m_last = program;
            }
            range.end += entries;
        }

        // NOLINTNEXTLINE(readability-make-member-function-const): it changes the ranges
        void place() noexcept
        {
            uint32_t total = 0;
            each(
                [&total](uint32_t /*program*/, ProgramRange &range)
                {
                    const uint32_t entries = range.end;
                    range.first = range.end = total;
                    total += entries;
                }
            );
        }

        // The first of the next `entries` positions of `program`.
        uint32_t take(uint32_t program, uint32_t entries) noexcept
        {
            const uint32_t first = m_ranges[program].end;
            m_ranges[program].end += entries;
            return first;
        }

        // Calls visit(program, range) for each program counted.
        template <class Visit> RASTERMINAL_ALWAYS_INLINE void each(Visit visit) const noexcept
        {
            for (uint32_t program = m_first; program != NONE;)
            {
                const uint32_t next = m_ranges[program].next;
                visit(program, m_ranges[program]);
                program = next;
            }
        }

      private:
        static constexpr uint32_t NONE = ~0U;

        ProgramRange *m_ranges;
        uint32_t m_first = NONE;
        uint32_t m_last = NONE;
    };

    // Numbers the triangles of a tile in the order its pixels show them.
    class TriangleTable
    {
      public:
        static constexpr uint16_t NONE = 0xFFFF;

        explicit TriangleTable(PixelStream &stream) noexcept : m_stream(stream)
        {
            std::memset(stream.by_hash, 0xFF, sizeof(stream.by_hash));
        }

        [[nodiscard]] uint32_t size() const noexcept { return m_size; }

        // The number of the triangle `ids` that pixel `i` shows. Mostly it is the last one asked for or
        // the one the pixel above shows.
        uint16_t number_of(size_t i, uint64_t ids) noexcept
        {
            if (m_size != 0 && ids == m_stream.ids[m_last])
            {
                return m_last;
            }
            const uint16_t above = i >= TILE_SIZE ? m_stream.triangle_of[i - TILE_SIZE] : NONE;
            m_last = above != NONE && m_stream.ids[above] == ids ? above : find(ids);
            return m_last;
        }

      private:
        uint16_t find(uint64_t ids) noexcept
        {
            constexpr auto shift = static_cast<uint32_t>(64 - std::countr_zero(PixelStream::HASH_SIZE));
            constexpr uint32_t mask{ PixelStream::HASH_SIZE - 1 };
            auto at = static_cast<uint32_t>((ids * 0x9E3779B97F4A7C15U) >> shift);
            while (m_stream.by_hash[at] != NONE && m_stream.ids[m_stream.by_hash[at]] != ids)
            {
                at = (at + 1) & mask;
            }
            uint16_t &number = m_stream.by_hash[at];
            if (number == NONE)
            {
                number = static_cast<uint16_t>(m_size++);
                m_stream.ids[number] = ids;
                m_stream.count[number] = 0;
            }
            return number;
        }

        PixelStream &m_stream; // NOLINT(cppcoreguidelines-avoid-const-or-ref-data-members): lives for one tile
        uint32_t m_size = 0;
        uint16_t m_last = 0;
    };

    // Sorts the pixels of the tile that show surfaces, not the ground catcher, into `stream`, and
    // leaves in `order` the pixels of each program of `purpose`. LANES neighbors that show one triangle
    // move together.
    RASTERMINAL_NOINLINE inline void sort_pixels(
        const FrameInputs &frame, const TileJob &tile, Purpose purpose, PixelStream &stream, ProgramOrder &order
    ) noexcept
    {
        static_assert(GROUND_INSTANCE == NO_GEOMETRY - 1 && std::has_single_bit(PixelStream::HASH_SIZE));
        const auto drawn = [](uint32_t instance) { return instance < GROUND_INSTANCE; };
        const auto ids_at = [&tile](size_t i) { return (uint64_t{ tile.instance[i] } << 32U) | tile.primitive[i]; };
        const size_t pixels = size_t{ std::min(TILE_SIZE, frame.view.height - tile.y) } * TILE_SIZE;
        TriangleTable triangles(stream);
        std::array<bool, TILE_PIXELS / LANES> whole; // NOLINT(cppcoreguidelines-pro-type-member-init): set below
        for (size_t i = 0; i < pixels; i += LANES)
        {
            const m32v same = (simd::loadu(tile.instance + i) == u32v(tile.instance[i])) &
                              (simd::loadu(tile.primitive + i) == u32v(tile.primitive[i]));
            whole[i / LANES] = simd::all(same);
            if (whole[i / LANES])
            {
                const bool surface = drawn(tile.instance[i]);
                const uint16_t t = surface ? triangles.number_of(i, ids_at(i)) : TriangleTable::NONE;
                std::fill_n(stream.triangle_of + i, LANES, t);
                if (surface)
                {
                    stream.count[t] = static_cast<uint16_t>(stream.count[t] + LANES);
                }
                continue;
            }
            for (size_t j = i; j < i + LANES; ++j)
            {
                stream.triangle_of[j] = TriangleTable::NONE;
                if (drawn(tile.instance[j]))
                {
                    const uint16_t t = triangles.number_of(j, ids_at(j));
                    stream.triangle_of[j] = t;
                    ++stream.count[t];
                }
            }
        }
        for (uint32_t t = 0; t < triangles.size(); ++t)
        {
            stream.program[t] = program_of(frame, static_cast<uint32_t>(stream.ids[t] >> 32U), purpose);
            order.count(stream.program[t], stream.count[t]);
        }
        order.place();
        for (uint32_t t = 0; t < triangles.size(); ++t)
        {
            stream.place[t] = static_cast<uint16_t>(order.take(stream.program[t], stream.count[t]));
        }
        for (size_t i = 0; i < pixels; i += LANES)
        {
            if (whole[i / LANES])
            {
                const uint16_t t = stream.triangle_of[i];
                if (t != TriangleTable::NONE)
                {
                    const uint16_t at = stream.place[t];
                    for (size_t l = 0; l < LANES; ++l)
                    {
                        stream.pixel[at + l] = static_cast<uint16_t>(i + l);
                    }
                    std::fill_n(stream.triangle + at, LANES, t);
                    stream.place[t] = static_cast<uint16_t>(at + LANES);
                }
                continue;
            }
            for (size_t j = i; j < i + LANES; ++j)
            {
                const uint16_t t = stream.triangle_of[j];
                if (t != TriangleTable::NONE)
                {
                    const uint16_t at = stream.place[t]++;
                    stream.pixel[at] = static_cast<uint16_t>(j);
                    stream.triangle[at] = t;
                }
            }
        }
    }

    // Storage for a batch of pixels or fragments from different places.
    struct Gathered
    {
        BatchIds ids;
        alignas(LANE_ALIGN) std::array<uint32_t, LANES> target;
        alignas(LANE_ALIGN) std::array<uint8_t, LANES> ao;
    };

    // The NDC of the centers of render pixels (x, y).
    inline void set_centers(const FrameInputs &frame, const i32v &x, const i32v &y, Batch &batch) noexcept
    {
        batch.px = reconstruct::center_x(x, frame.view.ndc_x);
        // reconstruct::center_y per lane.
        batch.py = 1.0f - ((simd::to_f32(y) + 0.5f) * frame.view.ndc_y);
    }

    // Shades the tile's surfaces in the stream's order: calls each(batch, targets) for vectors of
    // pixels that show one program.
    template <class Each>
    RASTERMINAL_ALWAYS_INLINE void for_sorted_pixels(
        const FrameInputs &frame, const TileJob &tile, Purpose purpose, const ShadeScratch &scratch, Each each
    ) noexcept
    {
        PixelStream &stream = *scratch.stream;
        ProgramOrder order(scratch.programs);
        sort_pixels(frame, tile, purpose, stream, order);
        order.each(
            [&](uint32_t program, const ProgramRange &range) SIMD_LAMBDA
            {
                Batch batch;
                batch.program = &frame.scene.programs[program];
                batch.purpose = purpose;
                Gathered lanes;
                batch.instance = lanes.ids.instance.data();
                batch.primitive = lanes.ids.primitive.data();
                batch.ao = tile.ao != nullptr ? lanes.ao.data() : nullptr;
                for (uint32_t first = range.first; first < range.end; first += LANES)
                {
                    // Lanes past the end repeat the first.
                    const uint32_t used = std::min<uint32_t>(range.end - first, LANES);
                    for (uint32_t l = 0; l < LANES; ++l)
                    {
                        const uint32_t from = first + (l < used ? l : 0);
                        const uint64_t ids = stream.ids[stream.triangle[from]];
                        lanes.ids.instance[l] = static_cast<uint32_t>(ids >> 32U);
                        lanes.ids.primitive[l] = static_cast<uint32_t>(ids);
                        lanes.target[l] = stream.pixel[from];
                    }
                    for (size_t l = 0; tile.ao != nullptr && l < LANES; ++l)
                    {
                        lanes.ao[l] = tile.ao[lanes.target[l]];
                    }
                    const i32v pixel = simd::as_i32(simd::loadu(lanes.target.data()));
                    static_assert(std::has_single_bit(TILE_SIZE));
                    set_centers(
                        frame, (pixel & static_cast<int32_t>(TILE_SIZE - 1)) + static_cast<int32_t>(tile.x),
                        (pixel >> std::countr_zero(TILE_SIZE)) + static_cast<int32_t>(tile.y), batch
                    );
                    batch.covered = ALL_LANES >> (LANES - used);
                    each(batch, Targets(lanes.target.data(), batch.covered));
                }
            }
        );
    }
} // namespace shading

#endif

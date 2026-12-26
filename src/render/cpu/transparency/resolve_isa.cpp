// The transparent resolve: composites a tile's fragment runs over its opaque result.

#include "src/platform/compiler.h"
#include "src/prep/material.h"
#include "src/render/backdrop.h"
#include "src/render/cpu/data/fragments.h"
#include "src/render/cpu/data/frame.h"
#include "src/render/cpu/data/scratch.h"
#include "src/render/cpu/data/tile.h"
#include "src/render/cpu/data/triangles.h"

#include <algorithm>
#include <array>
#include <bit>
#include <cstddef>
#include <cstdint>

#undef HWY_TARGET_INCLUDE
#define HWY_TARGET_INCLUDE "src/render/cpu/transparency/resolve_isa.cpp"
#include "hwy/foreach_target.h"
#include "src/render/cpu/simd/begin.h"

namespace render::cpu::HWY_NAMESPACE
{
#include "src/render/cpu/math/shared_math.h"
#include "src/render/cpu/simd/simd.h"
#include "src/render/cpu/transparency/backdrop.h"
#include "src/render/cpu/transparency/resolve_isa.h"

    namespace
    {
        using prep::BlendMode;
        using simd::f32v;
        using simd::i32v;
        using simd::LANES;
        using simd::m32v;
        using wide::real3;

        // A run is one vector.
        static_assert(RUN_PIXELS == LANES);
        constexpr uint32_t WHOLE_RUN = (1U << RUN_PIXELS) - 1;

        // Lists longer than this sort with std::sort; shorter ones with insertion, which most are.
        constexpr uint32_t INSERTION_SORT = 16;

        // The render-pixel shift from which glass refracts, as transparent_lists.slang's refracts.
        constexpr float MIN_SHIFT = 1.0f / 16.0f;

        BlendMode mode_of(const FragmentRun &run) noexcept
        {
            return static_cast<BlendMode>(run.primitive >> BLEND_MODE_SHIFT);
        }

        // Sorts list[0] to list[count - 1] by `before`, a strict order.
        template <class T, class Before>
        RASTERMINAL_ALWAYS_INLINE void sort_short(T *list, uint32_t count, Before before) noexcept
        {
            if (count > INSERTION_SORT)
            {
                std::sort(list, list + count, before);
                return;
            }
            for (uint32_t i = 1; i < count; ++i)
            {
                const T moving = list[i];
                uint32_t j = i;
                for (; j > 0 && before(moving, list[j - 1]); --j)
                {
                    list[j] = list[j - 1];
                }
                list[j] = moving;
            }
        }

        // One fragment at each of the lanes `on`, all of one blend mode.
        struct Layer
        {
            BlendMode mode{};
            m32v on;
            f32v depth;
            f32v alpha;
            real3 color;
            // Of transmission.
            real3 weight;
            f32v offset_x;
            f32v offset_y;
            f32v blur;
            // Of transmission in scenes with dispersion.
            wide::real2 red;
            wide::real2 blue;

            // Written out: GCC builds a generated constructor for the baseline, which then calls those of the
            // vectors.
            Layer() noexcept {} // NOLINT(hicpp-use-equals-default,modernize-use-equals-default)
        };

        // The modes that show the backdrop through glass.
        constexpr bool shows_backdrop(Resolve mode) noexcept
        {
            return mode == Resolve::Refract || mode == Resolve::Disperse;
        }

        // The layer of blend mode `mode` at the lanes `on`, each plane's values from `value(plane)`.
        // It reads the refraction's planes only where `Mode` does.
        template <Resolve Mode, class Value>
        RASTERMINAL_ALWAYS_INLINE void
        read_layer(BlendMode mode, const m32v &on, const Value &value, Layer &layer) noexcept
        {
            layer.mode = mode;
            layer.on = on;
            layer.depth = value(FragmentPlane::Depth);
            layer.color = real3(value(FragmentPlane::Red), value(FragmentPlane::Green), value(FragmentPlane::Blue));
            layer.alpha = value(FragmentPlane::Alpha);
            if (mode != BlendMode::Transmission)
            {
                return;
            }
            layer.weight =
                real3(value(FragmentPlane::WeightR), value(FragmentPlane::WeightG), value(FragmentPlane::WeightB));
            if constexpr (Mode != Resolve::Layers)
            {
                layer.offset_x = value(FragmentPlane::OffsetX);
                layer.offset_y = value(FragmentPlane::OffsetY);
                layer.blur = value(FragmentPlane::Blur);
            }
            if constexpr (Mode == Resolve::Disperse)
            {
                layer.red = { value(FragmentPlane::RedX), value(FragmentPlane::RedY) };
                layer.blue = { value(FragmentPlane::BlueX), value(FragmentPlane::BlueY) };
            }
        }

        // The offsets of red and blue light from green's of a walk's refracting layer.
        struct GlassEnds
        {
            wide::real2 glass_red{ f32v(0.0f), f32v(0.0f) };
            wide::real2 glass_blue{ f32v(0.0f), f32v(0.0f) };

            GlassEnds() noexcept {} // NOLINT(hicpp-use-equals-default,modernize-use-equals-default): as Walk's
        };
        struct NoGlassEnds
        {
        };

        // What the front-to-back walk has composited at each pixel of a group: the light the layers
        // add, what they let through, and the depth of the nearest, 0 for none. The rest is the
        // first refracting layer of the lanes `refracting`, and 0 in the others.
        template <Resolve Mode> struct Walk : std::conditional_t<Mode == Resolve::Disperse, GlassEnds, NoGlassEnds>
        {
            real3 light{ 0.0f };
            real3 through{ 1.0f };
            f32v nearest{ 0.0f };
            m32v refracting = simd::lanes_of(0);
            f32v glass_depth{ 0.0f };
            f32v glass_alpha{ 0.0f };
            real3 glass_color{ 0.0f };
            real3 glass_weight{ 0.0f };
            f32v glass_x{ 0.0f };
            f32v glass_y{ 0.0f };
            f32v glass_blur{ 0.0f };

            // Written out: GCC builds a generated constructor for the baseline.
            Walk() noexcept {} // NOLINT(hicpp-use-equals-default,modernize-use-equals-default)

            // Starts the lanes `at` over. `refracting` keeps its value.
            void restart(const m32v &at) noexcept
            {
                light = wide::select(at, real3(0.0f), light);
                through = wide::select(at, real3(1.0f), through);
                nearest = simd::select(at, f32v(0.0f), nearest);
            }
        };

        // Whether each lane's glass refracts, as transparent_lists.slang's refracts: it covers
        // something and shifts the backdrop by MIN_SHIFT or more, or blurs it at least as much as
        // code r_min does. The stored values are exact, so both runs over the tiles and both
        // backends find the same fragments.
        m32v refracts(const Layer &glass, uint32_t r_min) noexcept
        {
            const f32v shift = simd::max(simd::abs(glass.offset_x), simd::abs(glass.offset_y));
            return (glass.alpha > 0.0f) & ((shift >= MIN_SHIFT) | (glass.blur >= static_cast<float>(r_min)));
        }

        // Puts `layer` behind what `w` holds: a blend layer adds T a c to the light and scales T by
        // 1 - a, an additive one adds T a c, a multiply one scales T by lerp(1, c, a), and a
        // transmission one with radiance c and background weight W adds T a c and scales T by
        // (1 - a) + a W. The first refracting layer of a pixel ends its walk in the modes that
        // show the backdrop, and in the Backdrop mode what lies behind it starts over.
        template <Resolve Mode>
        RASTERMINAL_ALWAYS_INLINE void composite(Walk<Mode> &w, const Layer &layer, uint32_t r_min) noexcept
        {
            const bool glass = layer.mode == BlendMode::Transmission;
            m32v on = layer.on;
            if (glass)
            {
                on = on & (layer.alpha != NO_FRAGMENT);
            }
            if constexpr (Mode != Resolve::Layers)
            {
                if (glass)
                {
                    const m32v found = on & ~w.refracting & refracts(layer, r_min);
                    w.refracting = w.refracting | found;
                    w.glass_depth = simd::select(found, layer.depth, w.glass_depth);
                    if constexpr (Mode == Resolve::Backdrop)
                    {
                        w.restart(found);
                        on = on & ~found;
                    }
                    else
                    {
                        w.glass_alpha = simd::select(found, layer.alpha, w.glass_alpha);
                        w.glass_color = wide::select(found, layer.color, w.glass_color);
                        w.glass_weight = wide::select(found, layer.weight, w.glass_weight);
                        w.glass_x = simd::select(found, layer.offset_x, w.glass_x);
                        w.glass_y = simd::select(found, layer.offset_y, w.glass_y);
                        w.glass_blur = simd::select(found, layer.blur, w.glass_blur);
                    }
                    if constexpr (Mode == Resolve::Disperse)
                    {
                        w.glass_red = { simd::select(found, layer.red.x, w.glass_red.x),
                                        simd::select(found, layer.red.y, w.glass_red.y) };
                        w.glass_blue = { simd::select(found, layer.blue.x, w.glass_blue.x),
                                         simd::select(found, layer.blue.y, w.glass_blue.y) };
                    }
                }
                if constexpr (shows_backdrop(Mode))
                {
                    on = on & ~w.refracting;
                }
            }
            w.nearest = simd::select(on & (w.nearest == 0.0f), layer.depth, w.nearest);
            // An alpha of 0 leaves the other lanes as they are.
            const f32v a = simd::select(on, layer.alpha, f32v(0.0f));
            if (layer.mode == BlendMode::Multiply)
            {
                w.through = w.through * (1.0f + (a * (layer.color - 1.0f)));
                return;
            }
            w.light = w.light + (w.through * a * layer.color);
            if (layer.mode == BlendMode::Blend)
            {
                w.through = w.through * (1.0f - a);
            }
            else if (glass)
            {
                w.through = w.through * ((1.0f - a) + (a * layer.weight));
            }
        }

        // What a pixel shows after the walk, and what the overlay is dimmed by.
        struct Shown
        {
            real3 light;
            real3 through;
            f32v dim;
        };

        // The refracting glass of the lanes `w.refracting` over the backdrop, under the layers in
        // front, as post.slang's refracted: the glass's own light, the backdrop at the pixel through
        // what the glass does not cover and, through what it covers, the backdrop at its offset
        // blurred by its roughness, spread over a spectrum where the glass disperses. A sample gives way to
        // the pixel's own where the backdrop's content there lies in front of the glass. The group starts at
        // the render pixel (x, y).
        template <Resolve Mode> Shown refracted(const Backdrop &b, const Walk<Mode> &w, uint32_t x, uint32_t y) noexcept
        {
            const BackdropLevel &base = b.levels[0];
            const i32v column = simd::lane_indices() + static_cast<int32_t>(x);
            const f32v qx = simd::to_f32(column) + w.glass_x;
            const f32v qy = static_cast<float>(y) + w.glass_y;
            const f32v lod = wide::backdrop_lod(
                w.glass_blur * (1.0f / 255.0f), f32v(b.width_scale), f32v(static_cast<float>(b.chain_top))
            );
            // The group can reach past the frame.
            const i32v at =
                simd::select(w.refracting, column + static_cast<int32_t>(base.offset + (y * base.stride)), i32v(0));
            const BackdropTexel here = backdrop_texel(b.texels, at);
            const auto nearest = [](const f32v &q, uint32_t size) SIMD_LAMBDA {
                return simd::trunc_to_i32(
                    wide::clamp(simd::floor(q + 0.5f), f32v(0.0f), f32v(static_cast<float>(size - 1)))
                );
            };
            const wide::real4 terms(
                f32v(b.guard.terms[0]), f32v(b.guard.terms[1]), f32v(b.guard.terms[2]), f32v(b.guard.terms[3])
            );
            const auto seen_through = [&](const f32v &px, const f32v &py, const f32v &level)
                                          SIMD_LAMBDA -> BackdropTexel
            {
                const BackdropTexel there = backdrop_sample(b.texels, b.levels.data(), b.built_top, px, py, level);
                const f32v depth_b = simd::gather(
                    b.depth, (nearest(py, base.height) * static_cast<int32_t>(b.depth_stride)) + nearest(px, base.width)
                );
                const f32v g =
                    wide::depth_guard(w.glass_depth, depth_b, terms, f32v(b.guard.eps_scale), f32v(b.guard.eps_offset));
                return { wide::lerp(here.radiance, there.radiance, g),
                         wide::lerp(here.transmittance, there.transmittance, g) };
            };
            // NOLINTNEXTLINE(misc-const-correctness): Disperse changes it
            BackdropTexel shown = seen_through(qx, qy, lod);
            if constexpr (Mode == Resolve::Disperse)
            {
                // Lanes without refracting glass have no span.
                const wide::real2 &red = w.glass_red;
                const wide::real2 &blue = w.glass_blue;
                const f32v dx = blue.x - red.x;
                const f32v dy = blue.y - red.y;
                const f32v span = simd::sqrt((dx * dx) + (dy * dy));
                const f32v share = wide::spectrum_share(span);
                const m32v split = share > 0.0f;
                if (simd::any(split))
                {
                    const f32v count = wide::spectrum_count(span);
                    const f32v level = simd::max(lod, wide::spectrum_lod(span, count));
                    shown = { shown.radiance * (1.0f - share), shown.transmittance * (1.0f - share) };
                    // Lanes with fewer samples than the others give the rest no weight.
                    for (f32v i(0.0f); simd::any(split & (i < count)); i = i + 1.0f)
                    {
                        const f32v position = wide::spectrum_position(i, count);
                        const BackdropTexel part = seen_through(
                            qx + wide::spectrum_offset(red.x, blue.x, position),
                            qy + wide::spectrum_offset(red.y, blue.y, position), level
                        );
                        const f32v weight = simd::select(i < count, share * (4.0f / count), f32v(0.0f));
                        const real3 color = wide::spectrum_color(position) * weight;
                        shown = { shown.radiance + (color * part.radiance),
                                  shown.transmittance + (color * part.transmittance) };
                    }
                }
            }
            const f32v open = 1.0f - w.glass_alpha;
            const real3 weight = w.glass_alpha * w.glass_weight;
            const real3 seen = w.through * (open + weight);
            return { w.light + (w.through *
                                ((w.glass_alpha * w.glass_color) + (open * here.radiance) + (weight * shown.radiance))),
                     w.through * ((open * here.transmittance) + (weight * shown.transmittance)),
                     (seen.x + seen.y + seen.z) * (1.0f / 3.0f) };
        }

        // The runs of the arena by group: group g's are order[start[g]] to order[start[g + 1] - 1],
        // in the arena's order.
        std::array<uint32_t, TILE_GROUPS + 1> group_runs(const FragmentArena &arena, uint32_t *order) noexcept
        {
            std::array<uint32_t, TILE_GROUPS + 1> start{};
            for (uint32_t i = 0; i < arena.kept_runs; ++i)
            {
                ++start[arena.runs[i].group + 1U];
            }
            for (size_t g = 0; g < TILE_GROUPS; ++g)
            {
                start[g + 1] += start[g];
            }
            std::array<uint32_t, TILE_GROUPS> next{};
            std::copy(start.begin(), start.end() - 1, next.begin());
            for (uint32_t i = 0; i < arena.kept_runs; ++i)
            {
                order[next[arena.runs[i].group]++] = i;
            }
            return start;
        }

        // Smaller for a larger, which is a nearer, depth. Depths are positive.
        uint32_t depth_key(float depth) noexcept
        {
            return ~std::bit_cast<uint32_t>(depth);
        }

        // Walks lane `lane` alone, whose fragments the order of the `count` runs in `keys` does not
        // sort: nearer first, then the lower draw-instance index, then the lower primitive index.
        // No two fragments of a pixel have the same instance and primitive, so the order is total.
        template <Resolve Mode>
        void walk_lane(
            const FragmentArena &arena,
            const uint64_t *keys,
            uint32_t count,
            uint32_t lane,
            ResolveScratch::Entry *pixel,
            uint32_t r_min,
            Walk<Mode> &w
        ) noexcept
        {
            using Entry = ResolveScratch::Entry;
            uint32_t entries = 0;
            for (uint32_t k = 0; k < count; ++k)
            {
                const auto index = static_cast<uint32_t>(keys[k]);
                const FragmentRun &run = arena.runs[index];
                if (((uint32_t{ run.mask } >> lane) & 1U) != 0)
                {
                    const uint32_t before = run.mask & ((1U << lane) - 1);
                    pixel[entries++] = { .run = index, .at = run.first + static_cast<uint32_t>(std::popcount(before)) };
                }
            }
            sort_short(
                pixel, entries,
                [&arena, depth = arena[FragmentPlane::Depth]](const Entry &a, const Entry &b)
                {
                    if (depth[a.at] != depth[b.at])
                    {
                        return depth[a.at] > depth[b.at];
                    }
                    const FragmentRun &p = arena.runs[a.run];
                    const FragmentRun &q = arena.runs[b.run];
                    return p.instance != q.instance ? p.instance < q.instance
                                                    : (p.primitive & PRIMITIVE_INDEX) < (q.primitive & PRIMITIVE_INDEX);
                }
            );
            const m32v on = simd::lanes_of(1U << lane);
            for (uint32_t i = 0; i < entries; ++i)
            {
                const uint32_t at = pixel[i].at;
                Layer layer;
                read_layer<Mode>(
                    mode_of(arena.runs[pixel[i].run]), on,
                    [&arena, at](FragmentPlane plane) SIMD_LAMBDA { return f32v(arena[plane][at]); }, layer
                );
                composite<Mode>(w, layer, r_min);
            }
        }

        // The walk over one group's runs order[0] to order[count - 1], as vectors in the order of
        // each run's leftmost depth. The lanes that order does not sort walk again on their own.
        template <Resolve Mode>
        void walk_group(
            const FragmentArena &arena,
            const uint32_t *order,
            uint32_t count,
            const ResolveScratch &scratch,
            uint32_t r_min,
            Walk<Mode> &w
        ) noexcept
        {
            const float *depths = arena[FragmentPlane::Depth];
            uint64_t *const keys = scratch.keys;
            const auto key = [&arena, depths](uint32_t run)
            { return (uint64_t{ depth_key(depths[arena.runs[run].first]) } << 32U) | run; };
            // Draws come back to front as often as front to back, which insertion takes longest for.
            const bool reversed = key(order[0]) > key(order[count - 1]);
            for (uint32_t i = 0; i < count; ++i)
            {
                keys[i] = key(order[reversed ? count - 1 - i : i]);
            }
            sort_short(keys, count, [](uint64_t a, uint64_t b) { return a < b; });

            // Above every depth.
            f32v last(2.0f);
            m32v unsorted = simd::lanes_of(0);
            for (uint32_t k = 0; k < count; ++k)
            {
                const FragmentRun &run = arena.runs[static_cast<uint32_t>(keys[k])];
                const m32v on = simd::lanes_of(run.mask);
                Layer layer;
                read_layer<Mode>(
                    mode_of(run), on,
                    [&arena, &run, &on](FragmentPlane plane) SIMD_LAMBDA
                    {
                        const float *values = arena[plane] + run.first;
                        return run.mask == WHOLE_RUN ? simd::loadu(values) : simd::load_expanded(values, on);
                    },
                    layer
                );
                unsorted = unsorted | (on & (layer.depth >= last));
                last = simd::select(on, layer.depth, last);
                composite<Mode>(w, layer, r_min);
            }
            const uint32_t again = simd::bitmask(unsorted);
            if (again == 0)
            {
                return;
            }
            w.restart(unsorted);
            w.refracting = w.refracting & ~unsorted;
            for (uint32_t lanes = again; lanes != 0; lanes &= lanes - 1)
            {
                walk_lane<Mode>(
                    arena, keys, count, static_cast<uint32_t>(std::countr_zero(lanes)), scratch.pixel, r_min, w
                );
            }
        }

        // The three planes from `first` on.
        static_assert(
            static_cast<size_t>(Plane::Blue) == static_cast<size_t>(Plane::Red) + 2 &&
            static_cast<size_t>(Plane::TransmittanceB) == static_cast<size_t>(Plane::TransmittanceR) + 2
        );
        real3 load3(const TilePlanes &planes, Plane first, size_t at) noexcept
        {
            const auto channel = [&planes, first, at](size_t c) SIMD_LAMBDA
            { return simd::loadu(planes.at[static_cast<size_t>(first) + c] + at); };
            return { channel(0), channel(1), channel(2) };
        }
        void store3(const TilePlanes &planes, Plane first, size_t at, const real3 &v) noexcept
        {
            const auto channel = [&planes, first, at](size_t c)
            { return planes.at[static_cast<size_t>(first) + c] + at; };
            simd::storeu(channel(0), v.x);
            simd::storeu(channel(1), v.y);
            simd::storeu(channel(2), v.z);
        }

        // Every pixel of the arena's rows inside the frame gets the per-channel planes. Pixels
        // without geometry hold no radiance from shade_tile, which skips their runs, and start at
        // L = 0, T = 1. The backdrop's depth starts at the opaque depth.
        template <Resolve Mode>
        void start_rows(
            const FrameInputs &frame, const TileJob &tile, const FragmentArena &arena, const TilePlanes &planes
        ) noexcept
        {
            const uint32_t end = std::min(arena.row_end, frame.view.height - tile.y);
            for (size_t at = size_t{ arena.row_begin } * TILE_SIZE; at < size_t{ end } * TILE_SIZE; at += LANES)
            {
                const m32v hit = simd::loadu(tile.instance + at) != simd::u32v(NO_GEOMETRY);
                const f32v t = simd::select(hit, simd::loadu(planes[Plane::TransmittanceR] + at), f32v(1.0f));
                store3(planes, Plane::Red, at, wide::select(hit, load3(planes, Plane::Red, at), real3(0.0f)));
                store3(planes, Plane::TransmittanceR, at, real3(t));
                if constexpr (Mode == Resolve::Backdrop)
                {
                    simd::storeu(planes[Plane::BackdropDepth] + at, simd::loadu(tile.depth + at));
                    simd::storeu(planes[Plane::RefractingDepth] + at, f32v(0.0f));
                }
            }
        }

        template <Resolve Mode>
        RASTERMINAL_NOINLINE bool resolve(
            const FrameInputs &frame,
            const TileJob &tile,
            const FragmentArena &arena,
            const ResolveScratch &scratch,
            const TilePlanes &planes
        ) noexcept
        {
            start_rows<Mode>(frame, tile, arena, planes);
            const uint32_t r_min = Mode != Resolve::Layers ? frame.backdrop->r_min : 0;
            const std::array<uint32_t, TILE_GROUPS + 1> start = group_runs(arena, scratch.order);
            m32v seen = simd::lanes_of(0);
            for (size_t g = 0; g < TILE_GROUPS; ++g)
            {
                const uint32_t count = start[g + 1] - start[g];
                if (count == 0)
                {
                    continue;
                }
                Walk<Mode> w;
                walk_group<Mode>(arena, scratch.order + start[g], count, scratch, r_min, w);
                seen = seen | w.refracting;

                const size_t at = g * RUN_PIXELS;
                // The instantiation for layers changes nothing below.
                // NOLINTNEXTLINE(misc-const-correctness)
                Shown shown{ w.light + (w.through * load3(planes, Plane::Red, at)),
                             w.through * load3(planes, Plane::TransmittanceR, at),
                             (w.through.x + w.through.y + w.through.z) * (1.0f / 3.0f) };
                if constexpr (Mode == Resolve::Backdrop)
                {
                    float *const depth = planes[Plane::BackdropDepth] + at;
                    simd::storeu(depth, simd::select(w.nearest == 0.0f, simd::loadu(depth), w.nearest));
                    simd::storeu(planes[Plane::RefractingDepth] + at, w.glass_depth);
                    // The second run composites the tiles of these pixels again.
                    shown.dim = simd::select(w.refracting, f32v(1.0f), shown.dim);
                }
                if constexpr (shows_backdrop(Mode))
                {
                    if (simd::any(w.refracting))
                    {
                        const Shown glass = refracted<Mode>(
                            *frame.backdrop, w, tile.x + static_cast<uint32_t>(at % TILE_SIZE),
                            tile.y + static_cast<uint32_t>(at / TILE_SIZE)
                        );
                        shown.light = wide::select(w.refracting, glass.light, shown.light);
                        shown.through = wide::select(w.refracting, glass.through, shown.through);
                        shown.dim = simd::select(w.refracting, glass.dim, shown.dim);
                    }
                }
                // Additive layers can sum past the half range the stored radiance keeps to.
                store3(planes, Plane::Red, at, wide::min(shown.light, MAX_HALF));
                store3(planes, Plane::TransmittanceR, at, shown.through);
                // The glass in front dims the overlay opaque shading wrote.
                if (planes[Plane::OverlayR] != nullptr)
                {
                    for (const Plane plane :
                         { Plane::OverlayR, Plane::OverlayG, Plane::OverlayB, Plane::OverlayCoverage })
                    {
                        float *const values = planes[plane] + at;
                        simd::storeu(values, simd::loadu(values) * shown.dim);
                    }
                }
            }
            return simd::any(seen);
        }
    } // namespace

    // There is no early exit on opacity, so every fragment counts whatever the depth of the pixel's
    // list.
    bool resolve_fragments(
        const FrameInputs &frame,
        const TileJob &tile,
        const FragmentArena &arena,
        const ResolveScratch &scratch,
        const TilePlanes &planes,
        Resolve mode
    ) noexcept
    {
        switch (mode)
        {
        case Resolve::Layers:
            break;
        case Resolve::Backdrop:
            return resolve<Resolve::Backdrop>(frame, tile, arena, scratch, planes);
        case Resolve::Refract:
            return resolve<Resolve::Refract>(frame, tile, arena, scratch, planes);
        case Resolve::Disperse:
            return resolve<Resolve::Disperse>(frame, tile, arena, scratch, planes);
        }
        return resolve<Resolve::Layers>(frame, tile, arena, scratch, planes);
    }
} // namespace render::cpu::HWY_NAMESPACE

#include "src/render/cpu/simd/end.h"

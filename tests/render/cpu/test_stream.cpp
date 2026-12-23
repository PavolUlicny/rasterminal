#include "tests/random.h"
#include "tests/render/cpu/probes.h"
#include "tests/test.h"

#include "src/render/cpu/data/frame.h"
#include "src/render/cpu/data/materials.h"
#include "src/render/cpu/data/scene.h"
#include "src/render/cpu/data/scratch.h"
#include "src/render/cpu/data/tile.h"
#include "src/render/cpu/kernels.h"
#include "src/render/cpu/levels.h"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <map>
#include <memory>
#include <random>
#include <string>
#include <tuple>
#include <utility>
#include <vector>

namespace
{
    using render::cpu::GROUND_INSTANCE;
    using render::cpu::Kernels;
    using render::cpu::NO_GEOMETRY;
    using render::cpu::Purpose;
    using render::cpu::TILE_PIXELS;
    using render::cpu::TILE_SIZE;
    using render::cpu::checks::StreamLanes;

    constexpr uint32_t INSTANCES = 40;
    constexpr uint32_t PROGRAMS = 7;
    constexpr uint32_t TILE_X = 64;
    constexpr uint32_t TILE_Y = 96;

    struct Tile
    {
        std::vector<uint32_t> instance = std::vector<uint32_t>(TILE_PIXELS, NO_GEOMETRY);
        std::vector<uint32_t> primitive = std::vector<uint32_t>(TILE_PIXELS, 0);
        uint32_t rows = TILE_SIZE;

        void rectangle(std::mt19937 &random, uint32_t largest, uint32_t of_instance, uint32_t of_primitive)
        {
            const uint32_t left = random_below(random, TILE_SIZE);
            const uint32_t top = random_below(random, TILE_SIZE);
            const uint32_t right = std::min(TILE_SIZE, left + 1 + random_below(random, largest));
            const uint32_t bottom = std::min(TILE_SIZE, top + 1 + random_below(random, largest));
            for (uint32_t y = top; y < bottom; ++y)
            {
                for (uint32_t x = left; x < right; ++x)
                {
                    instance.at((size_t{ y } * TILE_SIZE) + x) = of_instance;
                    primitive.at((size_t{ y } * TILE_SIZE) + x) = of_primitive;
                }
            }
        }
    };

    std::vector<Tile> tiles(std::mt19937 &random)
    {
        std::vector<Tile> all(3);
        // One triangle; the ground alone; and as many triangles as pixels, whose ids differ in
        // either half.
        std::ranges::fill(all[0].instance, 5U);
        std::ranges::fill(all[1].instance, GROUND_INSTANCE);
        for (uint32_t i = 0; i < TILE_PIXELS; ++i)
        {
            all[2].instance.at(i) = i % INSTANCES;
            all[2].primitive.at(i) = i / INSTANCES * 0x01000000U;
        }
        // Triangles that several others split, with the ground and holes among them.
        for (const uint32_t largest : { 2U, 9U, 40U })
        {
            for (int n = 0; n < 40; ++n)
            {
                Tile tile;
                const uint32_t count = random_below(random, 200);
                for (uint32_t r = 0; r < count; ++r)
                {
                    const uint32_t kind = random_below(random, 12);
                    const uint32_t shown = random_below(random, INSTANCES);
                    const uint32_t instance = kind == 0 ? NO_GEOMETRY : (kind == 1 ? GROUND_INSTANCE : shown);
                    tile.rectangle(random, largest, instance, random_below(random, 5));
                }
                tile.rows = random_below(random, 3) == 0 ? 1 + random_below(random, TILE_SIZE) : TILE_SIZE;
                all.push_back(std::move(tile));
            }
        }
        return all;
    }

    // The tile's surface pixels by program, triangle and place, where programs and triangles come in
    // the order the tile's rows first show them.
    std::vector<uint32_t> plain_order(const Tile &tile, const std::vector<uint32_t> &program_of)
    {
        std::map<std::pair<uint32_t, uint32_t>, uint32_t> triangles;
        std::map<uint32_t, uint32_t> programs;
        std::vector<std::tuple<uint32_t, uint32_t, uint32_t>> keys;
        for (uint32_t i = 0; i < tile.rows * TILE_SIZE; ++i)
        {
            const uint32_t instance = tile.instance.at(i);
            if (instance != NO_GEOMETRY && instance != GROUND_INSTANCE)
            {
                const auto triangle = triangles.try_emplace({ instance, tile.primitive.at(i) }, triangles.size()).first;
                const auto program = programs.try_emplace(program_of.at(instance), programs.size()).first;
                keys.emplace_back(program->second, triangle->second, i);
            }
        }
        std::ranges::sort(keys);
        std::vector<uint32_t> order;
        order.reserve(keys.size());
        for (const auto &key : keys)
        {
            order.push_back(std::get<2>(key));
        }
        return order;
    }
} // namespace

TEST(cpu_stream, sorts_pixels_by_program_and_triangle)
{
    // NOLINTNEXTLINE(bugprone-random-generator-seed,cert-msc32-c,cert-msc51-cpp): the same tiles every run
    std::mt19937 random(11);
    std::vector<render::cpu::ShadeProgram> programs(PROGRAMS);
    std::vector<render::cpu::ShadeMaterial> materials(INSTANCES);
    std::vector<render::cpu::ShadeInstance> instances(INSTANCES);
    std::vector<uint32_t> program_of(INSTANCES);
    for (uint32_t i = 0; i < INSTANCES; ++i)
    {
        // The last program has no instance.
        program_of.at(i) = random_below(random, PROGRAMS - 1);
        for (render::cpu::MaterialBinding &binding : materials.at(i).binding)
        {
            binding.program = PROGRAMS - 1;
        }
        materials.at(i).binding[static_cast<size_t>(Purpose::Lit)].program = program_of.at(i);
        instances.at(i).material = &materials.at(i);
    }
    std::vector<uint8_t> ao(TILE_PIXELS);
    std::ranges::generate(ao, [&random] { return static_cast<uint8_t>(random_below(random, 256)); });

    const auto stream = std::make_unique<render::cpu::PixelStream>();
    const auto lanes = std::make_unique<StreamLanes>();
    std::vector<render::cpu::ProgramRange> ranges(PROGRAMS);
    const render::cpu::ShadeScratch scratch{ .stream = stream.get(), .programs = ranges.data(), .runs = nullptr };

    const std::vector<Tile> all = tiles(random);
    for (const Kernels *kernels : render::cpu::available_kernels())
    {
        const auto &probes = render::cpu::checks::probes_at(*kernels);
        for (size_t n = 0; n < all.size(); ++n)
        {
            const Tile &tile = all.at(n);
            render::cpu::FrameInputs frame;
            frame.view.height = TILE_Y + tile.rows;
            frame.view.ndc_x = 2.0f / 200.0f;
            frame.view.ndc_y = 2.0f / static_cast<float>(frame.view.height);
            frame.scene.instances = instances.data();
            frame.scene.programs = programs.data();
            frame.scene.program_count = programs.size();
            render::cpu::TileJob job;
            job.x = TILE_X;
            job.y = TILE_Y;
            std::vector<uint32_t> instance = tile.instance;
            std::vector<uint32_t> primitive = tile.primitive;
            job.instance = instance.data();
            job.primitive = primitive.data();
            job.ao = n % 2 == 0 ? ao.data() : nullptr;
            probes.stream(frame, job, Purpose::Lit, scratch, *lanes);

            const auto check = [&](bool holds, const char *what)
            {
                if (!holds)
                {
                    ASSERT_FAIL(
                        std::string(render::cpu::level_name(*kernels)) + ", tile " + std::to_string(n) + ": " + what
                    );
                }
            };
            std::vector<uint32_t> pixel_of(lanes->count, TILE_PIXELS);
            for (uint32_t i = 0; i < TILE_PIXELS; ++i)
            {
                if (lanes->lane_of[i] >= 0.0f)
                {
                    pixel_of.at(static_cast<size_t>(lanes->lane_of[i])) = i;
                }
            }
            std::vector<uint32_t> order;
            for (size_t l = 0; l < lanes->count; ++l)
            {
                const bool same_batch = l > 0 && lanes->batch[l] == lanes->batch[l - 1];
                check(!same_batch || lanes->program[l] == lanes->program[l - 1], "one program per batch");
                // A lane that is not covered still has a triangle of the batch's program.
                check(lanes->instance[l] < INSTANCES, "an instance in every lane");
                check(program_of.at(lanes->instance[l]) == lanes->program[l], "the instance's program");
                check(lanes->covered[l] == (pixel_of.at(l) != TILE_PIXELS), "covered lanes and stored pixels");
                if (!lanes->covered[l])
                {
                    continue;
                }
                const uint32_t i = pixel_of.at(l);
                order.push_back(i);
                check(lanes->instance[l] == tile.instance.at(i), "instance");
                check(lanes->primitive[l] == tile.primitive.at(i), "primitive");
                check(lanes->ao[l] == (job.ao != nullptr ? ao.at(i) : 0), "ambient occlusion");
                const uint32_t row = i / TILE_SIZE;
                const float x = static_cast<float>(TILE_X + (i % TILE_SIZE)) + 0.5f;
                const float y = static_cast<float>(TILE_Y + row) + 0.5f;
                check(std::fabs(lanes->px[l] - ((x * frame.view.ndc_x) - 1.0f)) < 1e-6f, "x");
                check(std::fabs(lanes->py[l] - (1.0f - (y * frame.view.ndc_y))) < 1e-6f, "y");
            }
            check(order == plain_order(tile, program_of), "order");
            // The next tile counts from empty ranges.
            check(
                std::ranges::all_of(ranges, [](const auto &r) { return r.first == 0 && r.end == 0 && r.next == 0; }),
                "empty ranges"
            );
        }
    }
}

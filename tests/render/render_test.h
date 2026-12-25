#pragma once

// The helpers most renderer tests share: making a CPU backend, uploading, reading pixels, and small
// scene parts.

#include "src/frame/frame_desc.h"
#include "src/math/dlinalg.h"
#include "src/math/linalg.h"
#include "src/platform/expected.h"
#include "src/platform/progress.h"
#include "src/platform/thread_pool.h"
#include "src/prep/prepared_scene.h"
#include "src/render/backend.h"
#include "src/render/image.h"
#include "tests/test.h"

#include <array>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <memory>
#include <string>
#include <utility>
#include <vector>

namespace render_test
{
    inline std::unique_ptr<render::Backend>
    cpu_backend(platform::ThreadPool &pool, render::CpuIsa isa = render::CpuIsa::Best)
    {
        platform::Expected<std::unique_ptr<render::Backend>, std::string> made =
            render::create_cpu_backend(pool, render::CpuOptions{ .isa = isa });
        if (!made)
        {
            ASSERT_FAIL(made.error());
        }
        return std::move(*made);
    }

    inline void upload(render::Backend &backend, const prep::PreparedScene &scene)
    {
        platform::Progress progress;
        backend.upload(scene, progress);
        const platform::Progress::Snapshot s = progress.snapshot();
        ASSERT_EQ(s.done, s.total);
    }

    // Rows packed tightly, whatever the image's stride.
    inline std::vector<uint8_t> bytes_of(const render::Image &image)
    {
        std::vector<uint8_t> out(size_t{ image.width } * image.height * 4);
        for (uint32_t y = 0; y < image.height; ++y)
        {
            std::memcpy(out.data() + (size_t{ y } * image.width * 4), image.row(y), size_t{ image.width } * 4);
        }
        return out;
    }

    // A pixel of bytes_of an image `width` wide.
    inline std::array<uint8_t, 4> pixel_of(const std::vector<uint8_t> &image, uint32_t width, uint32_t x, uint32_t y)
    {
        const size_t at = ((size_t{ y } * width) + x) * 4;
        return { image[at], image[at + 1], image[at + 2], image[at + 3] };
    }

    inline frame::Light directional(vec3 travel, float radiance)
    {
        frame::Light l;
        l.type = frame::LightType::Directional;
        l.direction = travel;
        l.radiance = { radiance, radiance, radiance };
        l.range = std::numeric_limits<float>::infinity();
        return l;
    }

    inline frame::Light ambient(float radiance)
    {
        frame::Light l;
        l.type = frame::LightType::Ambient;
        l.radiance = { radiance, radiance, radiance };
        return l;
    }

    inline prep::PreparedMesh mesh_of(prep::PreparedPrimitive primitive)
    {
        primitive.vertex_count = primitive.positions.size();
        prep::PreparedMesh mesh;
        mesh.primitives.push_back(std::move(primitive));
        return mesh;
    }

    inline prep::WorldBounds bounds_of(const dvec3 &lo, const dvec3 &hi)
    {
        prep::WorldBounds b;
        b.min = lo;
        b.max = hi;
        b.center = (lo + hi) * 0.5;
        b.radius = length(hi - lo) * 0.5;
        return b;
    }

    // Checks that `f` gives the same bytes at 1, 3 and 16 threads, twice on each backend, and at the
    // baseline level. `name` names the frame in a failure.
    inline void
    expect_threads_and_levels(const prep::PreparedScene &scene, const frame::FrameDesc &f, const std::string &name)
    {
        std::vector<uint8_t> reference;
        for (const size_t threads : { size_t{ 1 }, size_t{ 3 }, size_t{ 16 } })
        {
            platform::ThreadPool pool(threads);
            const std::unique_ptr<render::Backend> cpu = cpu_backend(pool);
            upload(*cpu, scene);
            const std::vector<uint8_t> image = bytes_of(cpu->render(f));
            if (reference.empty())
            {
                reference = image;
            }
            if (image != reference || bytes_of(cpu->render(f)) != reference)
            {
                ASSERT_FAIL(name + " at " + std::to_string(threads) + " threads");
            }
        }
        platform::ThreadPool pool(4);
        const std::unique_ptr<render::Backend> baseline = cpu_backend(pool, render::CpuIsa::Baseline);
        upload(*baseline, scene);
        if (bytes_of(baseline->render(f)) != reference)
        {
            ASSERT_FAIL(name + " at the baseline level");
        }
    }
} // namespace render_test

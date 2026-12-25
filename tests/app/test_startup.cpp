#include "tests/test.h"
#include "src/app/terminal/startup.h"
#include "src/import/diagnostics.h"
#include "src/import/import.h"
#include "src/platform/expected.h"
#include "src/platform/progress.h"
#include "src/platform/thread_pool.h"
#include "src/prep/prepared_scene.h"
#include "src/viewer/settings.h"

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <optional>
#include <string>
#include <string_view>
#include <thread>
#include <vector>

namespace
{
    constexpr const char *FIXTURE = "tests/fixtures/blend_stack.gltf";

    platform::Expected<prep::PreparedScene, std::string>
    load(const viewer::Settings &settings, const std::string &file, size_t threads)
    {
        platform::ThreadPool pool(threads);
        platform::Progress progress;
        importer::Diagnostics notes;
        return app::load_scene(settings, file, pool, progress, notes);
    }

    // The environment's bytes, which are all that preparing it beside the scene could change.
    std::vector<uint8_t> environment_bytes(const prep::Environment &env)
    {
        std::vector<uint8_t> out(env.specular.texels);
        const auto append = [&](const void *data, size_t bytes)
        {
            const size_t at = out.size();
            out.resize(at + bytes);
            std::memcpy(out.data() + at, data, bytes);
        };
        append(env.background.texels.data(), env.background.texels.size() * sizeof(uint32_t));
        append(env.irradiance.data(), sizeof(env.irradiance));
        return out;
    }
} // namespace

// One slot prepares the environment after the scene and more prepare it beside; the bytes match.
TEST(startup, load_scene_is_the_same_beside_or_after)
{
    const viewer::Settings settings;
    const auto after = load(settings, FIXTURE, 1);
    const auto beside = load(settings, FIXTURE, 16);
    ASSERT_TRUE(after.has_value());
    ASSERT_TRUE(beside.has_value());
    ASSERT_EQ(after->environments.size(), beside->environments.size());
    ASSERT_TRUE(environment_bytes(after->environments[0]) == environment_bytes(beside->environments[0]));
    ASSERT_EQ(after->meshes.size(), beside->meshes.size());
}

// An unreadable environment file and a failing import each give their own message, the import's
// first, and a failed load leaves nothing behind (ASan checks the leaks).
TEST(startup, load_scene_failures)
{
    viewer::Settings unreadable;
    unreadable.environment = { viewer::EnvironmentSource::File, "tests/fixtures/missing.hdr" };
    const std::string missing_model = "tests/fixtures/missing.gltf";
    const std::string import_error =
        missing_model + ": " + importer::import_scene(missing_model, importer::ImportOptions{}).error;
    for (const size_t threads : { size_t{ 1 }, size_t{ 4 } })
    {
        const auto bad_environment = load(unreadable, FIXTURE, threads);
        ASSERT_FALSE(bad_environment.has_value());
        ASSERT_TRUE(bad_environment.error() == "tests/fixtures/missing.hdr: cannot read the file");

        const auto bad_model = load(viewer::Settings{}, missing_model, threads);
        ASSERT_FALSE(bad_model.has_value());
        ASSERT_TRUE(bad_model.error() == import_error);

        const auto both = load(unreadable, missing_model, threads);
        ASSERT_FALSE(both.has_value());
        ASSERT_TRUE(both.error() == import_error);
    }
}

// A cancel once import has ended lands while the environment, which takes tens of milliseconds
// on any pool, is still preparing; the load returns promptly with the cancelled error. On a busy
// machine this thread can sleep past the end of the load, so a load that finished is tried again.
TEST(startup, load_scene_cancellation)
{
    for (const size_t threads : { size_t{ 1 }, size_t{ 4 } })
    {
        platform::ThreadPool pool(threads);
        std::optional<platform::Expected<prep::PreparedScene, std::string>> result;
        for (int attempt = 0; attempt < 10 && (!result.has_value() || result->has_value()); ++attempt)
        {
            platform::Progress progress;
            importer::Diagnostics notes;
            std::atomic<bool> finished{ false };
            std::thread worker(
                [&]
                {
                    result.emplace(app::load_scene(viewer::Settings{}, FIXTURE, pool, progress, notes));
                    finished.store(true);
                }
            );
            const auto importing = [&progress]
            {
                const std::string_view stage = progress.snapshot().stage;
                return stage.empty() || stage == "reading" || stage == "decoding images";
            };
            // A load that fails before reporting a stage, such as a missing fixture, must fail the
            // assertions below instead of spinning here.
            while (importing() && !finished.load())
            {
                std::this_thread::yield();
            }
            progress.cancel();
            worker.join();
        }
        ASSERT_TRUE(result.has_value());
        ASSERT_FALSE(result->has_value());
        ASSERT_TRUE(result->error() == std::string(FIXTURE) + ": cancelled");
    }
}

#pragma once

#include "src/app/common/progress_line.h"
#include "src/import/diagnostics.h"
#include "src/platform/expected.h"
#include "src/prep/prepared_scene.h"
#include "src/render/backend.h"
#include "src/viewer/settings.h"

#include <cstddef>
#include <cstdint>
#include <memory>
#include <optional>
#include <string>
#include <vector>

namespace platform
{
    class Progress;
    class ThreadPool;
} // namespace platform

namespace app
{
    // Milliseconds. The two jobs run at the same time, so wall is less than their sum when
    // they overlap.
    struct StartupTimes
    {
        double load = 0.0;   // import and preparation
        double device = 0.0; // the GPU device job; 0 when the CPU backend was asked for
        double wall = 0.0;   // from starting the jobs until both finished
        double upload = 0.0;
    };

    // A file loaded into a backend. Held by pointer: the CPU backend renders from `scene` in
    // place, so the scene keeps its address from upload until the backend is destroyed.
    struct Loaded
    {
        prep::PreparedScene scene;
        std::unique_ptr<render::Backend> backend; // declared after `scene`, destroyed before it
        importer::Diagnostics import_notes;
        // Why the CPU backend runs though --backend asked for a GPU, when it fell back.
        std::optional<std::string> fallback;
        // GPU devices lost so far: start's `losses` and those lost during its upload. `lost` has
        // why each of the latter was lost, in order.
        uint32_t losses = 0;
        std::vector<std::string> lost;
        StartupTimes times;
    };

    // Whether the upload went on to a new GPU device after `loaded.lost[i]`, rather than to the
    // CPU backend. `backend` is the one it ended with, which may have left `loaded`.
    [[nodiscard]] bool lost_to_gpu(const Loaded &loaded, const render::Backend &backend, size_t i);

    // The device job's result.
    struct DeviceResult
    {
        platform::Expected<std::unique_ptr<render::Backend>, render::FallbackReason> backend =
            platform::Unexpected{ render::FallbackReason{} };
        double ms = 0.0;
    };

    // The device --gpu and --gpu-validation ask for.
    [[nodiscard]] render::GpuOptions gpu_options(const viewer::Settings &settings);

    // The device job's work, run on a thread of its own with platform::WORKER_STACK_BYTES. An
    // exception becomes the fallback reason.
    [[nodiscard]] DeviceResult create_device(const render::GpuOptions &options);

    // The load job: imports `file` and prepares it on `pool`. Once import succeeds, the
    // environment the settings choose decodes and prepares on a thread of its own beside the
    // scene's preparation when the pool has more than one slot, and after it otherwise.
    // `progress` sees every stage, the environment's last, and once it is cancelled the call
    // returns "<file>: cancelled" with the environment stopped. Errors are the whole message,
    // as start's; `notes` gets the import's notes either way.
    [[nodiscard]] platform::Expected<prep::PreparedScene, std::string> load_scene(
        const viewer::Settings &settings,
        const std::string &file,
        platform::ThreadPool &pool,
        platform::Progress &progress,
        importer::Diagnostics &notes
    );

    // The pool size: -j, else the hardware threads.
    [[nodiscard]] size_t thread_count(const viewer::Settings &settings);

    // The load job (import, then preparation, on `pool`) and, for --backend auto and gpu, the
    // device job on its own thread, then the fallback and the upload. Where a failed device job
    // falls back to the CPU, so does a GPU upload that throws. Progress goes to `line` while the
    // jobs run, and the line is clear on return. Errors are the whole message to print after
    // "rasterminal: ", possibly several lines; a device job still running when the load fails is
    // waited for first.
    //
    // `losses` counts the GPU devices lost so far. After one the device job runs again, and any
    // GPU failure falls back to the CPU even with --backend gpu, since the run is already under
    // way; after two the CPU backend runs. A device lost during the upload counts too: the
    // upload goes on to a new device, made on this thread, or to the CPU.
    [[nodiscard]] platform::Expected<std::unique_ptr<Loaded>, std::string> start(
        const viewer::Settings &settings,
        const std::string &file,
        platform::ThreadPool &pool,
        ProgressLine &line,
        uint32_t losses
    );
} // namespace app

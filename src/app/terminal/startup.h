#pragma once

#include "src/app/terminal/progress_line.h"
#include "src/frame/look.h"
#include "src/import/diagnostics.h"
#include "src/platform/expected.h"
#include "src/prep/prepared_scene.h"
#include "src/render/backend.h"
#include "src/viewer/settings.h"

#include <cstddef>
#include <memory>
#include <optional>
#include <string>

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
        // Why --backend auto runs on the CPU, when it fell back.
        std::optional<std::string> fallback;
        StartupTimes times;
    };

    // PLAN 4.2 startup step 4: frees what `backend` copied at upload and neither it nor frame
    // reads afterwards. The CPU backend renders from the scene and converts only the specular
    // cubes, so those texels go. After a GPU upload primitives with morph targets or joint sets
    // keep the positions, normals and tangents frame deforms; every primitive keeps its vertex
    // count, bounds, materials, joint sets and morph targets. Materials, environments without
    // their texels, notes and the metadata stay. No backend accepts the scene afterwards.
    void drop_uploaded(prep::PreparedScene &scene, render::BackendKind backend);

    // PLAN 4.2 step 2, the load job: imports `file` and prepares it on `pool`. Once import
    // succeeds, the environment the settings choose decodes and prepares on a thread of its own
    // beside the scene's preparation when the pool has more than one slot, and after it
    // otherwise. `progress` sees every stage, the environment's last, and once it is cancelled
    // the call returns "<file>: cancelled" with the environment stopped. Errors are the whole
    // message, as start's; `notes` gets the import's notes either way.
    [[nodiscard]] platform::Expected<prep::PreparedScene, std::string> load_scene(
        const viewer::Settings &settings,
        const std::string &file,
        platform::ThreadPool &pool,
        platform::Progress &progress,
        importer::Diagnostics &notes
    );

    // The pool size: -j, else the hardware threads.
    [[nodiscard]] size_t thread_count(const viewer::Settings &settings);

    // PLAN 4.2 steps 2 to 4: the load job (import, then preparation, on `pool`) and, for
    // --backend auto and gpu, the device job on its own thread, then the fallback and the upload.
    // `first_look` is the launch look the device job builds pipelines for. Progress goes to `line`
    // while the jobs run, and the line is clear on return. Errors are the whole message to print
    // after "rasterminal: ", possibly several lines; a device job still running when the load
    // fails is waited for first.
    [[nodiscard]] platform::Expected<std::unique_ptr<Loaded>, std::string> start(
        const viewer::Settings &settings,
        const std::string &file,
        const frame::Look &first_look,
        platform::ThreadPool &pool,
        ProgressLine &line
    );
} // namespace app

#include "src/app/terminal/startup.h"

#include "src/app/terminal/progress_line.h"
#include "src/frame/look.h"
#include "src/import/context.h"
#include "src/import/diagnostics.h"
#include "src/import/decode/image_decode.h"
#include "src/import/environment.h"
#include "src/import/import.h"
#include "src/import/resources.h"
#include "src/platform/expected.h"
#include "src/platform/progress.h"
#include "src/platform/stack_thread.h"
#include "src/platform/thread_pool.h"
#include "src/prep/environment.h"
#include "src/prep/prepare.h"
#include "src/prep/prepared_scene.h"
#include "src/render/backend.h"
#include "src/scene/image.h"
#include "src/viewer/settings.h"

#include <algorithm>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <exception>
#include <future>
#include <memory>
#include <optional>
#include <ratio>
#include <string>
#include <thread>
#include <utility>
#include <variant>
#include <vector>

namespace app
{
    namespace
    {
        using Clock = std::chrono::steady_clock;

        // How often the waiting thread redraws the progress line; ProgressLine limits the rate.
        constexpr std::chrono::milliseconds POLL{ 20 };

        double ms_since(Clock::time_point since)
        {
            return std::chrono::duration<double, std::milli>(Clock::now() - since).count();
        }

        struct LoadResult
        {
            platform::Expected<prep::PreparedScene, std::string> scene = platform::Unexpected<std::string>{ "" };
            importer::Diagnostics notes;
            double ms = 0.0;
        };

        struct DeviceResult
        {
            platform::Expected<std::unique_ptr<render::Backend>, render::FallbackReason> backend =
                platform::Unexpected{ render::FallbackReason{} };
            double ms = 0.0;
        };

        platform::Expected<std::optional<scene::Image>, std::string>
        environment_image(const viewer::EnvironmentChoice &choice)
        {
            switch (choice.source)
            {
            case viewer::EnvironmentSource::None:
                return std::optional<scene::Image>{};
            case viewer::EnvironmentSource::Default:
                return std::optional<scene::Image>{ importer::default_environment() };
            case viewer::EnvironmentSource::File:
                break;
            }
            std::vector<uint8_t> bytes;
            if (!importer::read_file(choice.path, bytes))
            {
                return platform::Unexpected{ choice.path + ": cannot read the file" };
            }
            scene::Image image;
            image.name = choice.path;
            std::string error;
            if (!importer::decode_image(bytes.data(), bytes.size(), image, error))
            {
                return platform::Unexpected{ choice.path + ": " + error };
            }
            return std::optional<scene::Image>{ std::move(image) };
        }

        LoadResult load(
            const viewer::Settings &settings,
            const std::string &file,
            platform::ThreadPool &pool,
            platform::Progress &progress
        )
        {
            const Clock::time_point began = Clock::now();
            LoadResult result;
            importer::ImportOptions options;
            options.pool = &pool;
            options.progress = &progress;
            importer::ImportResult imported = importer::import_scene(file, options);
            result.notes = std::move(imported.diagnostics);
            if (!imported.ok)
            {
                result.scene = platform::Unexpected{ file + ": " + imported.error };
                result.ms = ms_since(began);
                return result;
            }
            auto environment = environment_image(settings.environment);
            if (!environment)
            {
                result.scene = platform::Unexpected{ std::move(environment.error()) };
                result.ms = ms_since(began);
                return result;
            }
            prep::PrepareOptions prepare;
            if (environment->has_value())
            {
                prepare.environment = [image = std::move(**environment), &pool, &progress]() mutable
                { return prep::prepare_environment(std::move(image), &pool, &progress); };
            }
            prepare.geometry.smooth_angle_degrees = static_cast<float>(settings.smooth_angle);
            prepare.max_anisotropy = settings.max_anisotropy;
            result.scene = prep::prepare_scene(std::move(imported.scene), prepare, &pool, &progress);
            if (!result.scene)
            {
                result.scene = platform::Unexpected{ file + ": " + result.scene.error() };
            }
            result.ms = ms_since(began);
            return result;
        }

        render::GpuOptions gpu_options(const viewer::Settings &settings, const frame::Look &first_look)
        {
            render::GpuOptions options;
            if (settings.gpu)
            {
                if (const auto *index = std::get_if<uint32_t>(&*settings.gpu))
                {
                    options.device = std::to_string(*index);
                }
                else
                {
                    options.device = std::get<std::string>(*settings.gpu);
                }
            }
            options.validation = settings.gpu_validation;
            options.look = first_look;
            return options;
        }

        // The reason, then every device found with its --gpu index.
        std::string device_error(const render::FallbackReason &reason)
        {
            std::string out = "no GPU backend: " + reason.message + '\n';
            if (reason.devices.empty())
            {
                out += "rasterminal: no Vulkan devices found";
                return out;
            }
            out += "rasterminal: Vulkan devices, by --gpu index:";
            for (const std::string &device : reason.devices)
            {
                out += "\n  " + device;
            }
            return out;
        }

        template <class T> void wait(std::future<T> &job, const platform::Progress &progress, ProgressLine &line)
        {
            while (job.wait_for(POLL) != std::future_status::ready)
            {
                line.update(progress.snapshot(), Clock::now());
            }
        }

        // Assigning {} to a vector keeps its buffer; a swap with an empty one frees it.
        template <class T> void release(std::vector<T> &values)
        {
            std::vector<T>().swap(values);
        }
    } // namespace

    void drop_uploaded(prep::PreparedScene &scene, render::BackendKind backend)
    {
        for (prep::Environment &environment : scene.environments)
        {
            release(environment.specular.texels);
        }
        scene.upload_data_dropped = true;
        if (backend == render::BackendKind::Cpu)
        {
            return;
        }
        for (prep::PreparedMesh &mesh : scene.meshes)
        {
            for (prep::PreparedPrimitive &primitive : mesh.primitives)
            {
                if (primitive.targets.empty() && primitive.joints.empty())
                {
                    release(primitive.positions);
                    release(primitive.normals);
                    release(primitive.tangents);
                }
                release(primitive.uvs);
                release(primitive.colors);
                release(primitive.indices);
                release(primitive.edge_masks);
                release(primitive.edges);
            }
        }
        release(scene.layer_table);
        release(scene.images);
        release(scene.samplers);
        release(scene.textures);
        for (prep::Environment &environment : scene.environments)
        {
            release(environment.background.texels);
        }
        scene.brdf_table = nullptr;
    }

    size_t thread_count(const viewer::Settings &settings)
    {
        return settings.threads.value_or(std::max(std::thread::hardware_concurrency(), 1U));
    }

    platform::Expected<std::unique_ptr<Loaded>, std::string> start(
        const viewer::Settings &settings,
        const std::string &file,
        const frame::Look &first_look,
        platform::ThreadPool &pool,
        ProgressLine &line
    )
    {
        const Clock::time_point start_time = Clock::now();
        platform::Progress progress;
        std::future<DeviceResult> device_job;
        if (settings.backend != viewer::Backend::Cpu)
        {
            device_job = std::async(
                std::launch::async,
                [options = gpu_options(settings, first_look)]
                {
                    const Clock::time_point began = Clock::now();
                    DeviceResult result;
                    try
                    {
                        result.backend = render::create_gpu_backend(options);
                    }
                    catch (const std::exception &e)
                    {
                        result.backend = platform::Unexpected{ render::FallbackReason{ .message = e.what() } };
                    }
                    result.ms = ms_since(began);
                    return result;
                }
            );
        }
        platform::StackJob<LoadResult> load_job(
            platform::LOAD_STACK_BYTES, [&] { return load(settings, file, pool, progress); }
        );

        // Both futures are waited for before any return, so a device job outlives no failure.
        wait(load_job.result(), progress, line);
        std::optional<DeviceResult> device;
        if (device_job.valid())
        {
            wait(device_job, progress, line);
        }
        line.clear();

        LoadResult loaded;
        try
        {
            loaded = load_job.result().get();
            if (device_job.valid())
            {
                device = device_job.get();
            }
        }
        catch (const std::exception &e)
        {
            return platform::Unexpected{ file + ": " + e.what() };
        }

        auto out = std::make_unique<Loaded>();
        out->import_notes = std::move(loaded.notes);
        out->times.load = loaded.ms;
        out->times.device = device ? device->ms : 0.0;
        out->times.wall = ms_since(start_time);
        if (!loaded.scene)
        {
            return platform::Unexpected{ std::move(loaded.scene.error()) };
        }
        out->scene = std::move(*loaded.scene);

        if (device && device->backend)
        {
            out->backend = std::move(*device->backend);
        }
        else
        {
            if (device)
            {
                if (settings.backend == viewer::Backend::Gpu)
                {
                    return platform::Unexpected{ device_error(device->backend.error()) };
                }
                out->fallback = device->backend.error().message;
            }
            auto cpu = render::create_cpu_backend(pool, render::CpuOptions{});
            if (!cpu)
            {
                return platform::Unexpected{ std::move(cpu.error()) };
            }
            out->backend = std::move(*cpu);
        }

        const Clock::time_point upload_start = Clock::now();
        try
        {
            out->backend->upload(out->scene, progress);
        }
        catch (const std::exception &e)
        {
            return platform::Unexpected{ std::string("upload: ") + e.what() };
        }
        out->times.upload = ms_since(upload_start);
        drop_uploaded(out->scene, out->backend->info().kind);
        return out;
    }
} // namespace app

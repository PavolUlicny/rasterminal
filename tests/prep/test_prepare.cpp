#include "tests/test.h"
#include "tests/prep/spherical_harmonics_helpers.h"

#include "src/import/environment.h"
#include "src/import/import.h"
#include "src/math/linalg.h"
#include "src/platform/expected.h"
#include "src/platform/progress.h"
#include "src/platform/thread_pool.h"
#include "src/prep/environment.h"
#include "src/prep/panorama.h"
#include "src/prep/prepare.h"
#include "src/prep/prepared_scene.h"
#include "src/prep/spherical_harmonics.h"
#include "src/prep/texture_mips.h"
#include "src/scene/image.h"
#include "src/scene/material.h"
#include "src/scene/scene.h"
#include "src/scene/types.h"
#include "src/scene/validate.h"

#include <array>
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <functional>
#include <future>
#include <optional>
#include <string>
#include <string_view>
#include <thread>
#include <utility>
#include <vector>

namespace
{
    // A cube of side 2 around the origin with one UV set, six quads split into two triangles.
    scene::Primitive cube(uint32_t material)
    {
        scene::Primitive p;
        p.vertices.positions = { { -1, -1, -1 }, { 1, -1, -1 }, { 1, 1, -1 }, { -1, 1, -1 },
                                 { -1, -1, 1 },  { 1, -1, 1 },  { 1, 1, 1 },  { -1, 1, 1 } };
        p.vertices.uvs.emplace_back();
        for (const vec3 &v : p.vertices.positions)
        {
            p.vertices.uvs[0].values.emplace_back((v.x + 1.0f) * 0.5f, (v.y + 1.0f) * 0.5f);
        }
        const std::array<std::array<uint32_t, 4>, 6> quads = {
            { { 4, 5, 6, 7 }, { 0, 3, 2, 1 }, { 1, 2, 6, 5 }, { 0, 4, 7, 3 }, { 3, 7, 6, 2 }, { 0, 1, 5, 4 } }
        };
        for (const auto &q : quads)
        {
            p.indices.insert(p.indices.end(), { q[0], q[1], q[2], q[0], q[2], q[3] });
            p.polygon_sizes.push_back(4);
        }
        p.material = material;
        return p;
    }

    // n by n unit quads in the XY plane.
    scene::Primitive grid(uint32_t n)
    {
        scene::Primitive p;
        for (uint32_t y = 0; y <= n; ++y)
        {
            for (uint32_t x = 0; x <= n; ++x)
            {
                p.vertices.positions.emplace_back(static_cast<float>(x), static_cast<float>(y), 0.0f);
            }
        }
        for (uint32_t y = 0; y < n; ++y)
        {
            for (uint32_t x = 0; x < n; ++x)
            {
                const uint32_t a = (y * (n + 1)) + x;
                const uint32_t b = a + 1;
                const uint32_t c = b + n + 1;
                const uint32_t d = a + n + 1;
                p.indices.insert(p.indices.end(), { a, b, c, a, c, d });
                p.polygon_sizes.push_back(4);
            }
        }
        return p;
    }

    scene::Image checker()
    {
        scene::Image image;
        image.source_channels = scene::SourceChannels::RGBA;
        scene::ImageLevel level;
        level.width = 4;
        level.height = 4;
        for (uint32_t i = 0; i < 16; ++i)
        {
            const auto v = static_cast<uint8_t>(((i + (i / 4)) % 2) * 255);
            level.pixels.insert(level.pixels.end(), { v, v, v, 255 });
        }
        image.levels.push_back(std::move(level));
        return image;
    }

    // Two meshes on two nodes, the cube textured and lightmapped (a layer table entry) with a
    // roughness above 1 (a load note); a camera node; an animation moving the grid's node.
    scene::Scene fixture(uint32_t grid_size)
    {
        scene::Scene s;
        s.images.push_back(checker());
        scene::Texture texture;
        texture.image = 0;
        s.textures.push_back(texture);
        scene::Material material;
        material.base_color_texture.texture = 0;
        material.roughness = 2.0f;
        material.lightmap_texture.texture = 0;
        s.materials.push_back(material);

        scene::Mesh boxed;
        boxed.primitives.push_back(cube(0));
        s.meshes.push_back(std::move(boxed));
        scene::Mesh flat;
        flat.primitives.push_back(grid(grid_size));
        s.meshes.push_back(std::move(flat));

        s.cameras.emplace_back();
        s.nodes.resize(3);
        s.nodes[0].mesh = 0;
        s.nodes[1].mesh = 1;
        s.nodes[1].local.trs.translation = { 3.0, 0.0, 0.0 };
        s.nodes[2].camera = 0;
        s.nodes[2].local.trs.translation = { 0.0, 0.0, 10.0 };
        s.scenes.push_back(scene::SceneRoot{ .nodes = { 0, 1, 2 } });
        s.default_scene = 0;

        scene::Animation animation;
        scene::AnimationSampler sampler;
        sampler.times = { 0.0, 1.0 };
        sampler.values = { 3.0f, 0.0f, 0.0f, 3.0f, 2.0f, 0.0f };
        sampler.components = 3;
        animation.samplers.push_back(sampler);
        animation.channels.push_back({ .sampler = 0, .node = 1, .path = scene::AnimationPath::Translation });
        s.animations.push_back(std::move(animation));

        const std::string problem = scene::validate(s);
        if (!problem.empty())
        {
            ASSERT_FAIL("fixture: " + problem);
        }
        return s;
    }

    // A linear equirect of one radiance, as the image decoder hands over .hdr and .exr files.
    scene::Image constant_equirect(uint32_t width, const vec3 &radiance)
    {
        scene::Image image;
        image.format = scene::PixelFormat::RGBA32F;
        image.source_channels = scene::SourceChannels::RGB;
        scene::ImageLevel level;
        level.width = width;
        level.height = width / 2;
        const std::array<float, 4> texel = { radiance.x, radiance.y, radiance.z, 1.0f };
        for (size_t i = 0; i < size_t{ width } * level.height; ++i)
        {
            const size_t at = level.pixels.size();
            level.pixels.resize(at + sizeof(texel));
            std::memcpy(level.pixels.data() + at, texel.data(), sizeof(texel));
        }
        image.levels.push_back(std::move(level));
        return image;
    }

    // prepare_scene's environment from `image`, prepared when prepare_scene asks for it.
    std::function<platform::Expected<prep::Environment, std::string>()>
    environment_of(scene::Image image, platform::ThreadPool *pool, platform::Progress *progress = nullptr)
    {
        return [image = std::move(image), pool, progress] { return prep::prepare_environment(image, pool, progress); };
    }

    prep::PreparedScene prepare_ok(scene::Scene s, const prep::PrepareOptions &options, platform::ThreadPool *pool)
    {
        platform::Expected<prep::PreparedScene, std::string> result =
            prep::prepare_scene(std::move(s), options, pool, nullptr);
        if (!result)
        {
            ASSERT_FAIL("prepare_scene failed: " + result.error());
        }
        return std::move(*result);
    }

    scene::Scene import_ok(const std::string &path)
    {
        importer::ImportResult result = importer::import_scene(path, importer::ImportOptions{});
        if (!result.ok)
        {
            ASSERT_FAIL("import of " + path + " failed: " + result.error);
        }
        return std::move(result.scene);
    }

    vec3 texel_rgb(const prep::PreparedImage &image, size_t texel)
    {
        std::array<uint16_t, 3> half{};
        std::memcpy(half.data(), image.texels.data() + (texel * 8), sizeof(half));
        return { prep::half_to_float(half[0]), prep::half_to_float(half[1]), prep::half_to_float(half[2]) };
    }

    bool all_black(const prep::PreparedImage &image)
    {
        for (size_t i = 0; i < image.texels.size() / 8; ++i)
        {
            const vec3 c = texel_rgb(image, i);
            if (c.x != 0.0f || c.y != 0.0f || c.z != 0.0f)
            {
                return false;
            }
        }
        return true;
    }

    template <class T> void append_bytes(std::vector<uint8_t> &out, const std::vector<T> &values)
    {
        const size_t at = out.size();
        out.resize(at + (values.size() * sizeof(T)));
        if (!values.empty())
        {
            std::memcpy(out.data() + at, values.data(), values.size() * sizeof(T));
        }
    }

    void append_bytes(std::vector<uint8_t> &out, const prep::Environment &env)
    {
        append_bytes(out, env.specular.texels);
        append_bytes(out, env.background.texels);
        append_bytes(out, std::vector<vec3>(env.irradiance.begin(), env.irradiance.end()));
        append_bytes(out, std::vector<vec3>(env.ambient.begin(), env.ambient.end()));
        append_bytes(out, std::vector<vec3>{ env.light_direction, env.light_color });
    }

    // Every array of a prepared scene as bytes, for comparing two preparations.
    std::vector<uint8_t> bytes_of(const prep::PreparedScene &scene)
    {
        std::vector<uint8_t> out;
        for (const prep::PreparedMesh &mesh : scene.meshes)
        {
            for (const prep::PreparedPrimitive &p : mesh.primitives)
            {
                append_bytes(out, p.positions);
                append_bytes(out, p.normals);
                append_bytes(out, p.tangents);
                for (const std::vector<vec2> &set : p.uvs)
                {
                    append_bytes(out, set);
                }
                append_bytes(out, p.colors);
                append_bytes(out, p.indices);
                append_bytes(out, p.edge_masks);
                append_bytes(out, std::vector<dvec3>{ p.bounds.min, p.bounds.max });
            }
        }
        append_bytes(out, scene.layer_table);
        for (const prep::PreparedImage &image : scene.images)
        {
            append_bytes(out, image.texels);
        }
        for (const prep::Environment &env : scene.environments)
        {
            append_bytes(out, env);
        }
        return out;
    }
} // namespace

TEST(prepare, moves_everything_into_place)
{
    platform::ThreadPool pool(4);
    prep::PrepareOptions options;
    options.environment = environment_of(constant_equirect(64, { 0.5f, 0.25f, 1.0f }), &pool);
    const prep::PreparedScene out = prepare_ok(fixture(4), options, &pool);

    ASSERT_EQ(out.meshes.size(), size_t{ 2 });
    for (const prep::PreparedMesh &mesh : out.meshes)
    {
        ASSERT_EQ(mesh.primitives.size(), size_t{ 1 });
        ASSERT_FALSE(mesh.primitives[0].positions.empty());
        ASSERT_EQ(mesh.primitives[0].vertex_count, mesh.primitives[0].positions.size());
        ASSERT_FALSE(mesh.primitives[0].normals.empty());
        ASSERT_FALSE(mesh.primitives[0].indices.empty());
    }
    // Scene material 0 is prepared material 1, after the default material.
    ASSERT_EQ(out.meshes[0].primitives[0].material, 1u);
    ASSERT_FALSE(out.meshes[0].primitives[0].uvs.empty());
    ASSERT_EQ(out.materials.size(), size_t{ 2 });
    ASSERT_FALSE(out.layer_table.empty());
    ASSERT_EQ(out.images.size(), size_t{ 1 });
    ASSERT_FALSE(out.images[0].texels.empty());
    ASSERT_EQ(out.textures.size(), size_t{ 1 });
    ASSERT_FALSE(out.samplers.empty());
    ASSERT_EQ(out.environments.size(), size_t{ 1 });
    ASSERT_EQ(out.environments[0].specular.levels.size(), size_t{ prep::SPECULAR_LEVELS });
    ASSERT_FALSE(out.environments[0].background.texels.empty());
    ASSERT_TRUE(out.brdf_table != nullptr);
    ASSERT_TRUE(out.brdf_table == prep::brdf_table(nullptr));
    bool clamped = false;
    for (const std::string &note : out.notes)
    {
        clamped = clamped || note.find("clamped") != std::string::npos;
    }
    ASSERT_TRUE(clamped);

    // The metadata keeps what frame reads; the moved arrays are gone.
    const scene::Scene &meta = out.metadata;
    ASSERT_EQ(meta.nodes.size(), size_t{ 3 });
    ASSERT_EQ(meta.nodes[0].mesh, 0u);
    ASSERT_EQ(meta.cameras.size(), size_t{ 1 });
    ASSERT_EQ(meta.animations.size(), size_t{ 1 });
    ASSERT_EQ(meta.scenes.size(), size_t{ 1 });
    ASSERT_EQ(meta.default_scene, 0u);
    ASSERT_EQ(meta.materials.size(), size_t{ 1 });
    ASSERT_TRUE(meta.meshes.empty());
    ASSERT_TRUE(meta.images.empty());
    ASSERT_TRUE(meta.textures.empty());
}

TEST(prepare, max_anisotropy_reaches_the_samplers)
{
    prep::PrepareOptions options;
    ASSERT_EQ(options.max_anisotropy, 8u);
    const prep::PreparedScene standard = prepare_ok(fixture(2), options, nullptr);
    ASSERT_EQ(standard.samplers.size(), size_t{ 1 });
    ASSERT_NEAR(standard.samplers[0].anisotropy, 8.0, 0.0);
    options.max_anisotropy = 1;
    const prep::PreparedScene capped = prepare_ok(fixture(2), options, nullptr);
    ASSERT_EQ(capped.samplers.size(), size_t{ 1 });
    ASSERT_NEAR(capped.samplers[0].anisotropy, 1.0, 0.0);
}

TEST(prepare, environment_choices)
{
    platform::ThreadPool pool(8);

    prep::PrepareOptions builtin;
    builtin.environment = environment_of(importer::default_environment(), &pool);
    const prep::PreparedScene with_default = prepare_ok(scene::Scene{}, builtin, &pool);
    ASSERT_EQ(with_default.environments.size(), size_t{ 1 });
    const prep::Environment &studio = with_default.environments[0];
    ASSERT_EQ(studio.background.levels[0].width, 1024u);
    ASSERT_EQ(studio.background.levels[0].height, 512u);
    ASSERT_EQ(studio.specular.levels.size(), size_t{ prep::SPECULAR_LEVELS });
    ASSERT_TRUE(studio.irradiance[0].x > 0.0f);
    const vec3 above = prep_test::irradiance_at(studio.irradiance, { 0.0f, 1.0f, 0.0f });
    ASSERT_TRUE(above.x > 0.0f && above.y > 0.0f && above.z > 0.0f);
    ASSERT_TRUE(studio.light_color.x >= 0.0f && studio.light_color.y >= 0.0f && studio.light_color.z >= 0.0f);

    prep::PrepareOptions file;
    const vec3 radiance = { 0.5f, 0.25f, 2.0f };
    file.environment = environment_of(constant_equirect(64, radiance), &pool);
    const prep::PreparedScene with_file = prepare_ok(scene::Scene{}, file, &pool);
    const prep::Environment &flat = with_file.environments[0];
    ASSERT_EQ(flat.background.levels[0].width, 64u);
    ASSERT_EQ(flat.background.levels[0].height, 32u);
    const vec3 texel = prep::rgb9e5_unpack(flat.background.texels[100]);
    ASSERT_NEAR(texel.x, radiance.x, 1e-3);
    ASSERT_NEAR(texel.y, radiance.y, 1e-3);
    ASSERT_NEAR(texel.z, radiance.z, 1e-3);

    // `none`: shaped as a prepared environment, with no radiance anywhere.
    const prep::PreparedScene with_none = prepare_ok(scene::Scene{}, prep::PrepareOptions{}, &pool);
    ASSERT_EQ(with_none.environments.size(), size_t{ 1 });
    const prep::Environment &none = with_none.environments[0];
    ASSERT_EQ(none.specular.layers, 6u);
    ASSERT_EQ(none.specular.levels.size(), size_t{ prep::SPECULAR_LEVELS });
    ASSERT_EQ(none.specular.levels[0].width, prep::SPECULAR_SIZE);
    ASSERT_EQ(none.specular.levels.back().width, prep::SPECULAR_SIZE >> (prep::SPECULAR_LEVELS - 1));
    ASSERT_TRUE(none.specular.format == prep::TexelFormat::RGBA16F);
    ASSERT_EQ(none.background.levels[0].width, 2 * none.background.levels[0].height);
    ASSERT_TRUE(all_black(none.specular));
    ASSERT_TRUE(std::ranges::all_of(none.background.texels, [](uint32_t word) { return word == 0; }));
    for (size_t k = 0; k < 9; ++k)
    {
        ASSERT_TRUE(none.irradiance[k].x == 0.0f && none.irradiance[k].y == 0.0f && none.irradiance[k].z == 0.0f);
        ASSERT_TRUE(none.ambient[k].x == 0.0f && none.ambient[k].y == 0.0f && none.ambient[k].z == 0.0f);
    }
    ASSERT_TRUE(none.light_color.x == 0.0f && none.light_color.y == 0.0f && none.light_color.z == 0.0f);
}

// Lights that only other scenes name are left out: each takes megabytes and a prefilter.
TEST(prepare, the_default_scenes_light_follows)
{
    scene::Scene s = import_ok("tests/fixtures/ibl.gltf");
    ASSERT_EQ(s.image_based_lights.size(), size_t{ 1 });
    ASSERT_EQ(s.scenes[s.default_scene].image_based_light, 0u);
    // A second light after the file's, told apart by its intensity.
    scene::ImageBasedLight second = s.image_based_lights[0];
    second.intensity = 2.5f;
    s.image_based_lights.push_back(second);
    s.scenes.push_back(s.scenes[s.default_scene]);
    s.scenes.back().image_based_light = 1;
    std::vector<std::string> notes;
    const platform::Expected<prep::Environment, std::string> direct =
        prep::prepare_image_based_light(s, s.image_based_lights[0], nullptr, notes);
    ASSERT_TRUE(direct.has_value());

    platform::ThreadPool pool(4);
    for (const bool swapped : { false, true })
    {
        scene::Scene copy = s;
        copy.default_scene = swapped ? static_cast<uint32_t>(s.scenes.size() - 1) : s.default_scene;
        const prep::PreparedScene out = prepare_ok(std::move(copy), prep::PrepareOptions{}, &pool);
        ASSERT_EQ(out.environments.size(), size_t{ 2 });
        ASSERT_TRUE(all_black(out.environments[0].specular));
        ASSERT_NEAR(out.environments[1].intensity, swapped ? 2.5f : s.image_based_lights[0].intensity, 0.0);
        ASSERT_TRUE(out.environments[1].background.levels.empty());
        ASSERT_TRUE(out.environments[1].specular.texels == direct->specular.texels);
        // The resampling note of the light that is used.
        ASSERT_FALSE(out.notes.empty());
        ASSERT_TRUE(out.notes.back().find("resampled to 256 and prefiltered") != std::string::npos);
    }
}

TEST(prepare, cancellation)
{
    platform::Progress before;
    before.cancel();
    const platform::Expected<prep::PreparedScene, std::string> early =
        prep::prepare_scene(fixture(2), prep::PrepareOptions{}, nullptr, &before);
    ASSERT_FALSE(early.has_value());
    ASSERT_TRUE(early.error() == "cancelled");

    // A grid large enough that geometry is usually still running when the cancel arrives. The
    // environment comes last and waits for the cancel, so the preparation cannot end before it.
    platform::Progress progress;
    std::atomic<bool> last_stage{ false };
    std::optional<platform::Expected<prep::PreparedScene, std::string>> result;
    prep::PrepareOptions options;
    options.environment = [&, prepare = environment_of(constant_equirect(256, { 1, 1, 1 }), nullptr, &progress)]
    {
        last_stage.store(true);
        while (!progress.cancelled())
        {
            std::this_thread::yield();
        }
        return prepare();
    };
    scene::Scene large = fixture(400);
    std::thread worker([&] { result.emplace(prep::prepare_scene(std::move(large), options, nullptr, &progress)); });
    while (!last_stage.load() && std::string_view(progress.snapshot().stage) != "geometry")
    {
        std::this_thread::yield();
    }
    progress.cancel();
    worker.join();
    ASSERT_TRUE(result.has_value());
    ASSERT_FALSE(result->has_value());
    ASSERT_TRUE(result->error() == "cancelled");
}

// The caller may prepare the environment before prepare_scene, beside it on another thread
// sharing the pool, or when prepare_scene asks; no byte depends on which, or on the pool size.
TEST(prepare, environment_order_is_invisible)
{
    scene::Image image = constant_equirect(128, { 0.75f, 0.5f, 0.25f });
    // A bright texel, so the light, SH and prefiltered levels are not uniform.
    const std::array<float, 4> sun = { 400.0f, 300.0f, 200.0f, 1.0f };
    std::memcpy(image.levels[0].pixels.data() + (((size_t{ 20 } * 128) + 37) * sizeof(sun)), sun.data(), sizeof(sun));
    prep::PrepareOptions options;
    options.environment = environment_of(image, nullptr);
    const std::vector<uint8_t> serial = bytes_of(prepare_ok(fixture(48), options, nullptr));
    ASSERT_FALSE(serial.empty());
    for (const size_t threads : { size_t{ 1 }, size_t{ 16 } })
    {
        platform::ThreadPool pool(threads);
        options.environment = environment_of(image, &pool);
        ASSERT_TRUE(bytes_of(prepare_ok(fixture(48), options, &pool)) == serial);

        platform::Expected<prep::Environment, std::string> before = prep::prepare_environment(image, &pool, nullptr);
        options.environment = [&before] { return std::move(before); };
        ASSERT_TRUE(bytes_of(prepare_ok(fixture(48), options, &pool)) == serial);

        std::future<platform::Expected<prep::Environment, std::string>> beside =
            std::async(std::launch::async, [&] { return prep::prepare_environment(image, &pool, nullptr); });
        options.environment = [&beside] { return beside.get(); };
        ASSERT_TRUE(bytes_of(prepare_ok(fixture(48), options, &pool)) == serial);
    }
}

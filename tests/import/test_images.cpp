#include "tests/test.h"
#include "tests/image_fixtures.h"
#include "src/import/images.h"
#include "src/import/import.h"
#include "src/platform/path.h"
#include "src/platform/thread_pool.h"

#include <array>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <string>
#include <system_error>
#include <utility>
#include <vector>

namespace
{
    // Fixtures live under one directory per test so a leftover tree never reaches another case.
    struct TempDir
    {
        std::filesystem::path root;

        explicit TempDir(const std::string &test_name)
            : root(std::filesystem::temp_directory_path() / platform::utf8_path("rasterminal_images_" + test_name))
        {
            std::error_code ec;
            std::filesystem::remove_all(root, ec);
            std::filesystem::create_directories(root, ec);
            ASSERT_TRUE(!ec);
        }
        ~TempDir()
        {
            std::error_code ec;
            std::filesystem::remove_all(root, ec);
        }
        TempDir(const TempDir &) = delete;
        TempDir &operator=(const TempDir &) = delete;
        TempDir(TempDir &&) = delete;
        TempDir &operator=(TempDir &&) = delete;

        void write(const std::string &name, const void *data, size_t n) const
        {
            const std::filesystem::path full = root / platform::utf8_path(name);
            std::error_code ec;
            std::filesystem::create_directories(full.parent_path(), ec);
            ASSERT_TRUE(!ec);
            std::ofstream out(full, std::ios::binary);
            out.write(static_cast<const char *>(data), static_cast<std::streamsize>(n));
            out.close();
            ASSERT_TRUE(!out.fail());
        }

        [[nodiscard]] std::string path(const std::string &name) const
        {
            return platform::path_utf8(root / platform::utf8_path(name));
        }
    };

    constexpr unsigned char GARBAGE[8] = { 0x00, 0x11, 0x22, 0x33, 0x44, 0x55, 0x66, 0x77 };

    constexpr uint32_t THREAD_COUNT_IMAGES = 30;

    scene::Image png_image()
    {
        scene::Image image;
        image.bytes.assign(k_png8_rgb_2x2, k_png8_rgb_2x2 + k_png8_rgb_2x2_len);
        return image;
    }

    scene::Image garbage_image()
    {
        scene::Image image;
        image.bytes.assign(GARBAGE, GARBAGE + sizeof(GARBAGE));
        return image;
    }

    scene::Texture texture_using(uint32_t image, uint32_t fallback = scene::NONE)
    {
        scene::Texture texture;
        texture.image = image;
        texture.fallback = fallback;
        return texture;
    }

    scene::Scene threading_scene()
    {
        scene::Scene scene;
        for (uint32_t i = 0; i < THREAD_COUNT_IMAGES; i++)
        {
            scene.images.push_back(i % 3 == 0 ? garbage_image() : png_image());
            scene.textures.push_back(texture_using(i));
        }
        return scene;
    }

    void assert_same_levels(const scene::Image &first, const scene::Image &second)
    {
        ASSERT_EQ(first.levels.size(), second.levels.size());
        for (size_t j = 0; j < first.levels.size(); j++)
        {
            ASSERT_EQ(first.levels[j].width, second.levels[j].width);
            ASSERT_EQ(first.levels[j].height, second.levels[j].height);
            ASSERT_TRUE(first.levels[j].pixels == second.levels[j].pixels);
        }
    }

    bool add_embedded_test_scene(scene::Scene &out, const void *data, size_t size)
    {
        const auto *begin = static_cast<const uint8_t *>(data);
        std::vector<uint8_t> bytes(begin, begin + size);
        const uint32_t image = importer::add_image_bytes(out, std::move(bytes), "embedded", "image/png");
        scene::Texture texture;
        texture.image = image;
        out.textures.push_back(std::move(texture));
        scene::Material material;
        material.base_color_texture.texture = 0;
        out.materials.push_back(std::move(material));
        scene::Node node;
        node.name = "root";
        out.nodes.push_back(std::move(node));
        scene::SceneRoot scene_root;
        scene_root.nodes.push_back(0);
        out.scenes.push_back(std::move(scene_root));
        out.default_scene = 0;
        return true;
    }

    bool load_embedded_png(importer::ImportContext & /*unused*/, scene::Scene &out)
    {
        return add_embedded_test_scene(out, k_png8_rgb_2x2, k_png8_rgb_2x2_len);
    }

    bool load_embedded_garbage(importer::ImportContext & /*unused*/, scene::Scene &out)
    {
        return add_embedded_test_scene(out, GARBAGE, sizeof(GARBAGE));
    }

    const importer::FormatHandler PNG_TABLE[] = {
        { "Image", { ".img" }, load_embedded_png },
    };

    const importer::FormatHandler GARBAGE_TABLE[] = {
        { "Image", { ".img" }, load_embedded_garbage },
    };
} // namespace

TEST(images, files_resolving_to_one_path_share_an_image)
{
    TempDir dir("files_resolving_to_one_path_share_an_image");
    dir.write("tex.png", k_png8_rgb_2x2, k_png8_rgb_2x2_len);

    scene::Scene scene;
    importer::ImportContext ctx;
    ctx.resources = importer::Resources(dir.path("m.gltf"));

    const uint32_t first = importer::add_image_file(ctx, scene, "tex.png");
    // Each spelling resolves to the same file, which the key recognizes.
    const uint32_t second = importer::add_image_file(ctx, scene, "./tex.png");
    const uint32_t third = importer::add_image_file(ctx, scene, "sub/../tex.png");

    ASSERT_EQ(first, second);
    ASSERT_EQ(first, third);
    ASSERT_EQ(scene.images.size(), size_t{ 1 });
    ASSERT_TRUE(scene.images[0].uri == "tex.png");
    ASSERT_TRUE(scene.images[0].path == dir.path("tex.png"));
}

// Through a symlink to other/target, "link/../image.png" is other/image.png on POSIX. Windows
// drops "link/.." before it looks at the disk, so there it is image.png itself. The two share
// an image exactly when the file system says they are one file.
TEST(images, spellings_through_a_symlink_follow_the_file_system)
{
    TempDir dir("spellings_through_a_symlink");
    dir.write("image.png", k_png8_rgb_2x2, k_png8_rgb_2x2_len);
    dir.write("other/image.png", k_png8_rgb_2x2, k_png8_rgb_2x2_len);
    dir.write("other/target/keep", GARBAGE, sizeof GARBAGE);
    std::error_code ec;
    std::filesystem::create_directory_symlink(
        platform::utf8_path(dir.path("other/target")), platform::utf8_path(dir.path("link")), ec
    );
    if (ec)
    {
        SKIP("no permission to create a symlink");
    }

    scene::Scene scene;
    importer::ImportContext ctx;
    ctx.resources = importer::Resources(dir.path("m.gltf"));
    const uint32_t first = importer::add_image_file(ctx, scene, "image.png");
    const uint32_t second = importer::add_image_file(ctx, scene, "link/../image.png");
    const bool one_file = std::filesystem::equivalent(
        platform::utf8_path(dir.path("image.png")), platform::utf8_path(dir.path("link/../image.png")), ec
    );
    ASSERT_TRUE(!ec);
    ASSERT_EQ(first == second, one_file);
}

TEST(images, missing_files_keep_a_slot)
{
    TempDir dir("missing_files_keep_a_slot");

    scene::Scene scene;
    importer::ImportContext ctx;
    ctx.resources = importer::Resources(dir.path("m.gltf"));

    const uint32_t first = importer::add_image_file(ctx, scene, "missing.png");
    const uint32_t again = importer::add_image_file(ctx, scene, "missing.png");
    const uint32_t other = importer::add_image_file(ctx, scene, "other.png");

    ASSERT_EQ(first, uint32_t{ 0 });
    ASSERT_EQ(again, first);
    ASSERT_EQ(other, uint32_t{ 1 });
    ASSERT_TRUE(scene.images[0].path.empty());
    ASSERT_TRUE(scene.images[0].uri == "missing.png");
    ASSERT_TRUE(scene.images[1].path.empty());
}

TEST(images, embedded_bytes_are_not_deduplicated)
{
    scene::Scene scene;
    const std::vector<uint8_t> bytes = { 1, 2, 3 };
    const uint32_t first = importer::add_image_bytes(scene, bytes, "a.bin", "application/octet-stream");
    const uint32_t second = importer::add_image_bytes(scene, bytes, "b.bin", "application/octet-stream");

    ASSERT_EQ(first, uint32_t{ 0 });
    ASSERT_EQ(second, uint32_t{ 1 });
    ASSERT_EQ(scene.images.size(), size_t{ 2 });
    ASSERT_TRUE(scene.images[0].uri == "a.bin");
    ASSERT_TRUE(scene.images[0].mime_type == "application/octet-stream");
    ASSERT_TRUE(scene.images[0].bytes == bytes);
    ASSERT_TRUE(scene.images[1].uri == "b.bin");
    ASSERT_TRUE(scene.images[1].mime_type == "application/octet-stream");
    ASSERT_TRUE(scene.images[1].bytes == bytes);
}

TEST(images, used_images_decode_and_unused_ones_do_not)
{
    scene::Scene scene;
    scene.images.push_back(png_image());
    scene.images.push_back(png_image());
    scene.textures.push_back(texture_using(0));

    importer::Diagnostics diagnostics;
    importer::decode_images(scene, nullptr, diagnostics);

    ASSERT_EQ(scene.images[0].levels.size(), size_t{ 1 });
    ASSERT_EQ(scene.images[0].levels[0].width, uint32_t{ 2 });
    ASSERT_EQ(scene.images[0].levels[0].height, uint32_t{ 2 });
    ASSERT_TRUE(scene.images[0].format == scene::PixelFormat::RGBA8);
    ASSERT_TRUE(scene.images[0].bytes.empty());
    ASSERT_TRUE(scene.images[1].levels.empty());
    ASSERT_TRUE(scene.images[1].bytes.empty());
    ASSERT_TRUE(diagnostics.empty());
}

TEST(images, images_the_loader_decoded_stay_as_they_are)
{
    scene::Scene scene;
    scene::Image raw;
    raw.levels.push_back({ 1, 1, { 10, 20, 30, 255 } });
    raw.source_channels = scene::SourceChannels::RGBA;
    scene.images.push_back(raw);
    // A preferred image that is already decoded keeps its fallback untouched too.
    scene.images.push_back(png_image());
    scene.textures.push_back(texture_using(0, 1));

    importer::Diagnostics diagnostics;
    importer::decode_images(scene, nullptr, diagnostics);

    ASSERT_EQ(scene.images[0].levels.size(), size_t{ 1 });
    ASSERT_TRUE(scene.images[0].levels[0].pixels == std::vector<uint8_t>({ 10, 20, 30, 255 }));
    ASSERT_EQ(scene.images[0].source_channels, scene::SourceChannels::RGBA);
    ASSERT_TRUE(scene.images[1].levels.empty());
    ASSERT_TRUE(diagnostics.empty());
}

TEST(images, fallback_is_used_only_when_needed)
{
    scene::Scene scene;
    scene.images.push_back(garbage_image());
    scene.images.push_back(png_image());
    scene.images.push_back(png_image());
    scene.images.push_back(png_image());
    scene.textures.push_back(texture_using(0, 1));
    // Image 2 decodes, so image 3 must stay untouched.
    scene.textures.push_back(texture_using(2, 3));

    importer::Diagnostics diagnostics;
    importer::decode_images(scene, nullptr, diagnostics);

    ASSERT_TRUE(scene.images[0].levels.empty());
    ASSERT_FALSE(scene.images[1].levels.empty());
    ASSERT_FALSE(scene.images[2].levels.empty());
    ASSERT_TRUE(scene.images[3].levels.empty());
    ASSERT_TRUE(scene.images[3].bytes.empty());
    ASSERT_EQ(diagnostics.messages().size(), size_t{ 1 });
    ASSERT_TRUE(diagnostics.messages()[0].find("image #0 could not be decoded: ") == 0);
}

TEST(images, fallback_without_preferred_image_is_decoded)
{
    scene::Scene scene;
    scene.images.push_back(png_image());
    scene.textures.push_back(texture_using(scene::NONE, 0));

    importer::Diagnostics diagnostics;
    importer::decode_images(scene, nullptr, diagnostics);

    ASSERT_EQ(scene.images[0].levels.size(), size_t{ 1 });
    ASSERT_TRUE(scene.images[0].bytes.empty());
    ASSERT_TRUE(diagnostics.empty());
}

TEST(images, file_images_are_read_and_decoded)
{
    TempDir dir("file_images_are_read_and_decoded");
    dir.write("tex.png", k_png8_rgb_2x2, k_png8_rgb_2x2_len);

    scene::Scene scene;
    importer::ImportContext ctx;
    ctx.resources = importer::Resources(dir.path("m.gltf"));
    const uint32_t present = importer::add_image_file(ctx, scene, "tex.png");
    const uint32_t absent = importer::add_image_file(ctx, scene, "missing.png");
    scene.textures.push_back(texture_using(present));
    scene.textures.push_back(texture_using(absent));

    importer::Diagnostics diagnostics;
    importer::decode_images(scene, nullptr, diagnostics);

    ASSERT_EQ(scene.images[0].levels.size(), size_t{ 1 });
    ASSERT_TRUE(scene.images[1].levels.empty());
    ASSERT_EQ(diagnostics.messages().size(), size_t{ 1 });
    ASSERT_TRUE(diagnostics.messages()[0] == "image 'missing.png' not found");
}

TEST(images, image_based_light_images_are_decoded)
{
    scene::Scene scene;
    scene.images.push_back(png_image());
    scene::ImageBasedLight light;
    light.specular_images.push_back(std::array<uint32_t, 6>{ 0, 0, 0, 0, 0, 0 });
    scene.image_based_lights.push_back(std::move(light));

    importer::Diagnostics diagnostics;
    importer::decode_images(scene, nullptr, diagnostics);

    ASSERT_EQ(scene.images[0].levels.size(), size_t{ 1 });
    ASSERT_TRUE(scene.images[0].bytes.empty());
    ASSERT_TRUE(diagnostics.empty());
}

TEST(images, notes_do_not_depend_on_the_thread_count)
{
    scene::Scene single = threading_scene();
    scene::Scene many = threading_scene();
    importer::Diagnostics single_diagnostics;
    importer::Diagnostics many_diagnostics;
    importer::decode_images(single, nullptr, single_diagnostics);
    platform::ThreadPool pool(8);
    importer::decode_images(many, &pool, many_diagnostics);

    ASSERT_TRUE(single_diagnostics.messages() == many_diagnostics.messages());
    ASSERT_EQ(single_diagnostics.messages().size(), size_t{ 10 });
    for (size_t k = 0; k < single_diagnostics.messages().size(); k++)
    {
        const std::string prefix = "image #" + std::to_string(3 * k) + " could not be decoded: ";
        ASSERT_TRUE(single_diagnostics.messages()[k].find(prefix) == 0);
    }
    for (uint32_t i = 0; i < THREAD_COUNT_IMAGES; i++)
    {
        assert_same_levels(single.images[i], many.images[i]);
    }
}

TEST(images, import_scene_decodes_what_the_loader_registered)
{
    const importer::ImportResult result = importer::import_scene(
        "model.img", importer::ImportOptions{}, importer::HandlerTable{ PNG_TABLE, std::size(PNG_TABLE) }
    );

    ASSERT_TRUE(result.ok);
    ASSERT_TRUE(result.error.empty());
    ASSERT_EQ(result.scene.images.size(), size_t{ 1 });
    ASSERT_EQ(result.scene.images[0].levels.size(), size_t{ 1 });
    ASSERT_TRUE(result.scene.images[0].bytes.empty());
    ASSERT_TRUE(result.diagnostics.empty());
}

TEST(images, undecodable_images_do_not_fail_the_import)
{
    const importer::ImportResult result = importer::import_scene(
        "model.img", importer::ImportOptions{}, importer::HandlerTable{ GARBAGE_TABLE, std::size(GARBAGE_TABLE) }
    );

    ASSERT_TRUE(result.ok);
    ASSERT_TRUE(result.error.empty());
    ASSERT_TRUE(result.scene.images[0].levels.empty());
    ASSERT_TRUE(result.scene.images[0].bytes.empty());
    ASSERT_EQ(result.diagnostics.messages().size(), size_t{ 1 });
    ASSERT_TRUE(result.diagnostics.messages()[0].find("image 'embedded' could not be decoded: ") == 0);
}

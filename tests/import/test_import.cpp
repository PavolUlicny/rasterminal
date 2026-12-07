#include "tests/test.h"
#include "src/import/images.h"
#include "src/import/import.h"
#include "src/platform/progress.h"
#include "src/platform/thread_pool.h"
#include "src/scene/image.h"
#include "src/scene/scene.h"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <iterator>
#include <new>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>

namespace
{
    struct Seen
    {
        std::string path;
        std::string extension;
        const platform::ThreadPool *pool = nullptr;
        std::string directory;
    };

    // NOLINTNEXTLINE(cppcoreguidelines-avoid-non-const-global-variables): a LoadFn cannot capture
    Seen seen;

    bool load_nothing(importer::ImportContext & /*unused*/, scene::Scene & /*unused*/)
    {
        return true;
    }

    bool load_root(importer::ImportContext & /*unused*/, scene::Scene &out)
    {
        scene::Node node;
        node.name = "root";
        out.nodes.push_back(std::move(node));
        scene::SceneRoot root;
        root.nodes.push_back(0);
        out.scenes.push_back(std::move(root));
        out.default_scene = 0;
        return true;
    }

    bool load_custom_format(importer::ImportContext & /*unused*/, scene::Scene &out)
    {
        out.source.format = "Custom";
        return true;
    }

    bool load_recording(importer::ImportContext &ctx, scene::Scene & /*unused*/)
    {
        seen.path = ctx.path;
        seen.extension = ctx.extension;
        seen.pool = ctx.options.pool;
        seen.directory = ctx.resources.directory();
        return true;
    }

    bool load_failing_with_reason(importer::ImportContext &ctx, scene::Scene & /*unused*/)
    {
        ctx.diagnostics.note("bad texture");
        ctx.fail("bad header");
        return ctx.fail("generic");
    }

    bool load_failing_silently(importer::ImportContext & /*unused*/, scene::Scene & /*unused*/)
    {
        return false;
    }

    bool load_throwing_runtime(importer::ImportContext & /*unused*/, scene::Scene & /*unused*/)
    {
        throw std::runtime_error("boom");
    }

    bool load_throwing_bad_alloc(importer::ImportContext & /*unused*/, scene::Scene & /*unused*/)
    {
        throw std::bad_alloc();
    }

    bool load_throwing_int(importer::ImportContext & /*unused*/, scene::Scene & /*unused*/)
    {
        // NOLINTNEXTLINE(hicpp-exception-baseclass): the import boundary must catch non-std exceptions
        throw 42;
    }

    bool load_note_then_throwing(importer::ImportContext &ctx, scene::Scene & /*unused*/)
    {
        ctx.diagnostics.note("kept");
        throw std::runtime_error("boom");
    }

    // The stage the loader ran under; the loader then cancels, as switching files mid-load does.
    // NOLINTNEXTLINE(cppcoreguidelines-avoid-non-const-global-variables): a LoadFn cannot capture
    std::string stage_while_reading;

    bool load_cancelling(importer::ImportContext &ctx, scene::Scene &out)
    {
        stage_while_reading = ctx.options.progress->snapshot().stage;
        ctx.options.progress->cancel();
        out.textures.push_back(scene::Texture{});
        out.textures.back().image = importer::add_image_bytes(out, { 1, 2, 3 }, "", "image/png");
        return true;
    }

    bool load_invalid_scene(importer::ImportContext & /*unused*/, scene::Scene &out)
    {
        out.default_scene = 5;
        return true;
    }

    const importer::FormatHandler LONG_SUFFIX_TABLE[] = {
        { "XML", { ".xml" }, load_nothing },
        { "Mesh XML", { ".mesh.xml" }, load_nothing },
    };

    const importer::FormatHandler LONG_SUFFIX_TABLE_REVERSED[] = {
        { "Mesh XML", { ".mesh.xml" }, load_nothing },
        { "XML", { ".xml" }, load_nothing },
    };

    const importer::FormatHandler EXTENSION_TABLE[] = {
        { "OBJ", { ".obj" }, load_nothing },
        { "STL", { ".stl" }, load_nothing },
    };

    const importer::FormatHandler TIE_TABLE[] = {
        { "First", { ".dat" }, load_nothing },
        { "Second", { ".dat" }, load_nothing },
    };

    const importer::FormatHandler ROOT_TABLE[] = {
        { "Root", { ".root" }, load_root },
    };

    const importer::FormatHandler CANCELLING_TABLE[] = {
        { "Cancelling", { ".cancel" }, load_cancelling },
    };

    const importer::FormatHandler CUSTOM_TABLE[] = {
        { "Fallback", { ".custom" }, load_custom_format },
    };

    const importer::FormatHandler RECORDING_TABLE[] = {
        { "GLB", { ".glb" }, load_recording },
    };

    const importer::FormatHandler REASON_TABLE[] = {
        { "Failing", { ".fail" }, load_failing_with_reason },
    };

    const importer::FormatHandler SILENT_TABLE[] = {
        { "Silent", { ".silent" }, load_failing_silently },
    };

    const importer::FormatHandler RUNTIME_THROW_TABLE[] = {
        { "Runtime", { ".runtime" }, load_throwing_runtime },
    };

    const importer::FormatHandler BAD_ALLOC_TABLE[] = {
        { "BadAlloc", { ".badalloc" }, load_throwing_bad_alloc },
    };

    const importer::FormatHandler INT_THROW_TABLE[] = {
        { "Int", { ".int" }, load_throwing_int },
    };

    const importer::FormatHandler NOTE_THROW_TABLE[] = {
        { "NoteThrow", { ".notethrow" }, load_note_then_throwing },
    };

    const importer::FormatHandler INVALID_TABLE[] = {
        { "Invalid", { ".invalid" }, load_invalid_scene },
    };

    std::string printed(const importer::Diagnostics &diagnostics)
    {
        std::FILE *file = std::tmpfile();
        ASSERT_TRUE(file != nullptr);
        importer::print_diagnostics(diagnostics, file);
        std::fflush(file);
        ASSERT_EQ(std::fseek(file, 0, SEEK_SET), 0);
        std::string text;
        char buffer[256];
        size_t count = 0;
        while ((count = std::fread(buffer, 1, sizeof(buffer), file)) > 0)
        {
            text.append(buffer, count);
        }
        std::fclose(file);
        return text;
    }
} // namespace

TEST(import, find_handler_matches_the_longest_suffix)
{
    std::string_view matched;
    const importer::FormatHandler *found = importer::find_handler(
        importer::HandlerTable{ LONG_SUFFIX_TABLE, std::size(LONG_SUFFIX_TABLE) }, "a.mesh.xml", &matched
    );
    ASSERT_TRUE(found != nullptr);
    ASSERT_TRUE(std::string_view(found->name) == "Mesh XML");
    ASSERT_TRUE(matched == ".mesh.xml");

    found = importer::find_handler(
        importer::HandlerTable{ LONG_SUFFIX_TABLE, std::size(LONG_SUFFIX_TABLE) }, "a.xml", &matched
    );
    ASSERT_TRUE(found != nullptr);
    ASSERT_TRUE(std::string_view(found->name) == "XML");
    ASSERT_TRUE(matched == ".xml");

    // Length, not table order, decides.
    found = importer::find_handler(
        importer::HandlerTable{ LONG_SUFFIX_TABLE_REVERSED, std::size(LONG_SUFFIX_TABLE_REVERSED) }, "a.mesh.xml",
        &matched
    );
    ASSERT_TRUE(found != nullptr);
    ASSERT_TRUE(std::string_view(found->name) == "Mesh XML");
    ASSERT_TRUE(matched == ".mesh.xml");

    found = importer::find_handler(
        importer::HandlerTable{ LONG_SUFFIX_TABLE_REVERSED, std::size(LONG_SUFFIX_TABLE_REVERSED) }, "a.xml", &matched
    );
    ASSERT_TRUE(found != nullptr);
    ASSERT_TRUE(std::string_view(found->name) == "XML");
}

TEST(import, find_handler_ignores_case_and_directories)
{
    const importer::HandlerTable table{ EXTENSION_TABLE, std::size(EXTENSION_TABLE) };
    std::string_view matched;

    ASSERT_TRUE(importer::find_handler(table, "MODEL.OBJ", &matched) != nullptr);
    ASSERT_TRUE(matched == ".obj");
    ASSERT_TRUE(importer::find_handler(table, "Model.Obj", &matched) != nullptr);
    ASSERT_TRUE(matched == ".obj");
    ASSERT_TRUE(importer::find_handler(table, "dir.obj/readme", &matched) == nullptr);
    ASSERT_TRUE(importer::find_handler(table, "dir.obj\\readme", &matched) == nullptr);
    ASSERT_TRUE(importer::find_handler(table, "x.obj.bak", &matched) == nullptr);
    ASSERT_TRUE(importer::find_handler(table, "/abs/path/x.stl", &matched) != nullptr);
    ASSERT_TRUE(matched == ".stl");
    ASSERT_TRUE(importer::find_handler(table, ".obj", &matched) != nullptr);
    ASSERT_TRUE(matched == ".obj");
    ASSERT_TRUE(importer::find_handler(table, "noextension", &matched) == nullptr);
    ASSERT_TRUE(importer::find_handler(table, "x.obj", nullptr) != nullptr);
}

TEST(import, find_handler_tie_takes_table_order)
{
    const importer::FormatHandler *found =
        importer::find_handler(importer::HandlerTable{ TIE_TABLE, std::size(TIE_TABLE) }, "x.dat");
    ASSERT_TRUE(found != nullptr);
    ASSERT_TRUE(std::string_view(found->name) == "First");
}

TEST(import, successful_load_moves_the_scene_out)
{
    const importer::ImportResult result = importer::import_scene(
        "model.root", importer::ImportOptions{}, importer::HandlerTable{ ROOT_TABLE, std::size(ROOT_TABLE) }
    );
    ASSERT_TRUE(result.ok);
    ASSERT_TRUE(result.error.empty());
    ASSERT_EQ(result.scene.nodes.size(), size_t{ 1 });
    ASSERT_TRUE(result.scene.nodes[0].name == "root");
    ASSERT_EQ(result.scene.scenes.size(), size_t{ 1 });
    ASSERT_EQ(result.scene.default_scene, uint32_t{ 0 });
    ASSERT_TRUE(result.scene.source.format == "Root");
}

TEST(import, loader_format_name_is_kept)
{
    const importer::ImportResult result = importer::import_scene(
        "model.custom", importer::ImportOptions{}, importer::HandlerTable{ CUSTOM_TABLE, std::size(CUSTOM_TABLE) }
    );
    ASSERT_TRUE(result.ok);
    ASSERT_TRUE(result.scene.source.format == "Custom");
}

TEST(import, context_carries_path_extension_options_and_directory)
{
    const importer::HandlerTable table{ RECORDING_TABLE, std::size(RECORDING_TABLE) };
    platform::ThreadPool pool(2);
    importer::ImportOptions options;
    options.pool = &pool;

    seen = Seen{};
    ASSERT_TRUE(importer::import_scene("some/dir/Model.GLB", options, table).ok);
    ASSERT_TRUE(seen.path == "some/dir/Model.GLB");
    ASSERT_TRUE(seen.extension == ".glb");
    ASSERT_TRUE(seen.pool == &pool);
    ASSERT_TRUE(seen.directory == "some/dir/");
}

TEST(import, failure_keeps_the_loaders_reason_and_notes)
{
    const importer::ImportResult result = importer::import_scene(
        "model.fail", importer::ImportOptions{}, importer::HandlerTable{ REASON_TABLE, std::size(REASON_TABLE) }
    );
    ASSERT_FALSE(result.ok);
    ASSERT_TRUE(result.error == "bad header");
    ASSERT_EQ(result.diagnostics.messages().size(), size_t{ 1 });
    ASSERT_TRUE(result.diagnostics.messages()[0] == "bad texture");
    ASSERT_TRUE(result.scene.nodes.empty());
}

TEST(import, failure_without_reason_gets_a_generic_error)
{
    const importer::ImportResult result = importer::import_scene(
        "model.silent", importer::ImportOptions{}, importer::HandlerTable{ SILENT_TABLE, std::size(SILENT_TABLE) }
    );
    ASSERT_FALSE(result.ok);
    ASSERT_TRUE(result.error == "could not be parsed");
}

TEST(import, exceptions_become_errors)
{
    importer::ImportResult result = importer::import_scene(
        "model.runtime", importer::ImportOptions{},
        importer::HandlerTable{ RUNTIME_THROW_TABLE, std::size(RUNTIME_THROW_TABLE) }
    );
    ASSERT_FALSE(result.ok);
    ASSERT_TRUE(result.error == "threw an exception: boom");

    // The what() text of bad_alloc differs by library, so only the prefix is checked.
    result = importer::import_scene(
        "model.badalloc", importer::ImportOptions{},
        importer::HandlerTable{ BAD_ALLOC_TABLE, std::size(BAD_ALLOC_TABLE) }
    );
    ASSERT_FALSE(result.ok);
    const std::string exception_prefix = "threw an exception: ";
    ASSERT_TRUE(result.error.compare(0, exception_prefix.size(), exception_prefix) == 0);

    result = importer::import_scene(
        "model.int", importer::ImportOptions{}, importer::HandlerTable{ INT_THROW_TABLE, std::size(INT_THROW_TABLE) }
    );
    ASSERT_FALSE(result.ok);
    ASSERT_TRUE(result.error == "threw an unknown exception");

    result = importer::import_scene(
        "model.notethrow", importer::ImportOptions{},
        importer::HandlerTable{ NOTE_THROW_TABLE, std::size(NOTE_THROW_TABLE) }
    );
    ASSERT_FALSE(result.ok);
    ASSERT_EQ(result.diagnostics.messages().size(), size_t{ 1 });
    ASSERT_TRUE(result.diagnostics.messages()[0] == "kept");
}

TEST(import, invalid_scene_is_rejected)
{
    const importer::ImportResult result = importer::import_scene(
        "model.invalid", importer::ImportOptions{}, importer::HandlerTable{ INVALID_TABLE, std::size(INVALID_TABLE) }
    );
    ASSERT_FALSE(result.ok);
    ASSERT_TRUE(result.error.compare(0, 28, "invalid scene: default_scene") == 0);
    ASSERT_TRUE(result.scene.scenes.empty());
    ASSERT_TRUE(result.scene.nodes.empty());
}

TEST(import, unsupported_extension)
{
    importer::ImportResult result =
        importer::import_scene("model.x", importer::ImportOptions{}, importer::HandlerTable{});
    ASSERT_FALSE(result.ok);
    ASSERT_TRUE(result.error == "unsupported file extension");

    result = importer::import_scene(
        "model.other", importer::ImportOptions{}, importer::HandlerTable{ EXTENSION_TABLE, std::size(EXTENSION_TABLE) }
    );
    ASSERT_FALSE(result.ok);
    ASSERT_TRUE(result.error == "unsupported file extension");

    // The built-in table falls back to Assimp, which names what it does not read.
    result = importer::import_scene("model.rasterminal_no_such_format", importer::ImportOptions{});
    ASSERT_FALSE(result.ok);
    ASSERT_TRUE(result.error == "Assimp does not read '.rasterminal_no_such_format' files");
}

TEST(import, print_diagnostics_format)
{
    importer::Diagnostics diagnostics;
    diagnostics.note("a");
    diagnostics.note("b");
    ASSERT_TRUE(printed(diagnostics) == "note: a\nnote: b\n");

    importer::Diagnostics many;
    std::string expected;
    for (int i = 0; i < 66; ++i)
    {
        many.note("n" + std::to_string(i));
    }
    for (size_t i = 0; i < importer::Diagnostics::MAX_MESSAGES; ++i)
    {
        expected += "note: n" + std::to_string(i) + "\n";
    }
    expected += "note: 2 more notes not shown\n";
    ASSERT_TRUE(printed(many) == expected);
}

// ibl.gltf embeds its cube faces as PNG data, so every image goes through the decode loop.
TEST(import, progress_counts_each_decoded_image)
{
    platform::Progress progress;
    importer::ImportOptions options;
    options.progress = &progress;
    const importer::ImportResult result = importer::import_scene("tests/fixtures/ibl.gltf", options);
    ASSERT_TRUE(result.ok);
    const auto decoded =
        std::ranges::count_if(result.scene.images, [](const scene::Image &image) { return !image.levels.empty(); });
    ASSERT_EQ(decoded, std::ptrdiff_t{ 24 });
    const platform::Progress::Snapshot snapshot = progress.snapshot();
    ASSERT_TRUE(std::strcmp(snapshot.stage, "decoding images") == 0);
    ASSERT_EQ(snapshot.done, uint64_t{ 24 });
    ASSERT_EQ(snapshot.total, uint64_t{ 24 });
}

TEST(import, cancelled_before_reading_fails)
{
    platform::Progress progress;
    progress.cancel();
    importer::ImportOptions options;
    options.progress = &progress;
    const importer::ImportResult result = importer::import_scene("tests/fixtures/ibl.gltf", options);
    ASSERT_FALSE(result.ok);
    ASSERT_TRUE(result.error == "cancelled");
    ASSERT_TRUE(result.scene.images.empty());
    ASSERT_TRUE(std::strcmp(progress.snapshot().stage, "reading") == 0);
}

// The loader's image would fail to decode with a note; cancelling while reading skips decoding.
TEST(import, cancelled_while_reading_decodes_nothing)
{
    platform::Progress progress;
    importer::ImportOptions options;
    options.progress = &progress;
    stage_while_reading.clear();
    const importer::ImportResult result = importer::import_scene(
        "model.cancel", options, importer::HandlerTable{ CANCELLING_TABLE, std::size(CANCELLING_TABLE) }
    );
    ASSERT_FALSE(result.ok);
    ASSERT_TRUE(result.error == "cancelled");
    ASSERT_TRUE(stage_while_reading == "reading");
    ASSERT_TRUE(std::strcmp(progress.snapshot().stage, "reading") == 0);
    ASSERT_TRUE(result.diagnostics.messages().empty());
}

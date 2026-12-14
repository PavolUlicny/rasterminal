#include "tests/test.h"
#include "src/viewer/files.h"

#include <chrono>
#include <filesystem>
#include <fstream>
#include <string>
#include <vector>

namespace
{
    // A fresh directory under the system's temporary one, removed with the object.
    struct Scratch
    {
        std::filesystem::path root;

        explicit Scratch(const char *name) : root(std::filesystem::temp_directory_path() / name)
        {
            std::filesystem::remove_all(root);
            std::filesystem::create_directories(root);
        }
        ~Scratch()
        {
            std::error_code ignored;
            std::filesystem::remove_all(root, ignored);
        }
        Scratch(const Scratch &) = delete;
        Scratch &operator=(const Scratch &) = delete;
        Scratch(Scratch &&) = delete;
        Scratch &operator=(Scratch &&) = delete;

        void touch(const std::string &name) const { std::ofstream(root / name) << "x"; }
    };
} // namespace

TEST(viewer_files, supported_by_extension)
{
    ASSERT_TRUE(viewer::supported_file("model.glb"));
    ASSERT_TRUE(viewer::supported_file("MODEL.OBJ"));
    ASSERT_TRUE(viewer::supported_file("old.3ds"));
    ASSERT_FALSE(viewer::supported_file("readme.txt"));
    ASSERT_FALSE(viewer::supported_file("model"));
}

// A directory gives its supported files sorted by name, without recursing; files and paths that
// do not exist stay as given, so loading reports them.
TEST(viewer_files, directories_expand_in_name_order)
{
    const Scratch scratch("rasterminal-test-files");
    for (const char *name : { "b.obj", "a.glb", "C.stl", "notes.txt" })
    {
        scratch.touch(name);
    }
    std::filesystem::create_directories(scratch.root / "nested.glb");
    scratch.touch("nested.glb/inner.obj");
    const std::string dir = scratch.root.string();
    const std::vector<std::string> given = { "first.ply", dir, "missing.gltf" };
    const auto files = viewer::expand_files(given);
    ASSERT_TRUE(files.has_value());
    const std::vector<std::string> expected = { "first.ply", (scratch.root / "C.stl").string(),
                                                (scratch.root / "a.glb").string(), (scratch.root / "b.obj").string(),
                                                "missing.gltf" };
    ASSERT_TRUE(*files == expected);
}

TEST(viewer_files, a_directory_without_models_fails)
{
    const Scratch scratch("rasterminal-test-files-empty");
    scratch.touch("notes.txt");
    const std::vector<std::string> given = { scratch.root.string() };
    const auto files = viewer::expand_files(given);
    ASSERT_FALSE(files.has_value());
    ASSERT_TRUE(files.error().find("no file in this directory") != std::string::npos);
}

// The watch looks at the file only once INTERVAL has passed, and reports each new time once. The
// test moves the file's time instead of waiting for the clock to tick.
TEST(viewer_files, watch_reports_a_new_time_once)
{
    const Scratch scratch("rasterminal_test_files_watch");
    const std::filesystem::path file = scratch.root / "model.obj";
    std::ofstream(file) << "v 0 0 0\n";
    using Clock = viewer::FileWatch::Clock;
    const Clock::time_point start = Clock::now();
    viewer::FileWatch watch(file.string(), start);
    ASSERT_FALSE(watch.changed(start + viewer::FileWatch::INTERVAL));
    std::filesystem::last_write_time(file, std::filesystem::last_write_time(file) + std::chrono::seconds(5));
    ASSERT_FALSE(watch.changed(start + viewer::FileWatch::INTERVAL + std::chrono::milliseconds(500)));
    ASSERT_TRUE(watch.changed(start + (2 * viewer::FileWatch::INTERVAL)));
    ASSERT_FALSE(watch.changed(start + (3 * viewer::FileWatch::INTERVAL)));
    // A file that is gone keeps its last time, so it counts as changed only once written again.
    std::filesystem::remove(file);
    ASSERT_FALSE(watch.changed(start + (4 * viewer::FileWatch::INTERVAL)));
    std::ofstream(file) << "v 0 0 0\n";
    std::filesystem::last_write_time(file, std::filesystem::last_write_time(file) + std::chrono::seconds(10));
    ASSERT_TRUE(watch.changed(start + (5 * viewer::FileWatch::INTERVAL)));
    ASSERT_FALSE(viewer::FileWatch{}.next_poll().has_value());
}

#include "tests/test.h"
#include "src/app/terminal/gpu_messages.h"
#include "src/app/terminal/progress_line.h"

#include <chrono>
#include <cstddef>
#include <cstdio>
#include <memory>
#include <optional>
#include <string>
#include <thread>
#include <vector>

namespace
{
    using File = std::unique_ptr<std::FILE, int (*)(std::FILE *)>;
    using Clock = app::ProgressLine::Clock;

    File temporary()
    {
        File file(std::tmpfile(), std::fclose);
        ASSERT_TRUE(file != nullptr);
        return file;
    }

    std::string contents(std::FILE *file)
    {
        std::fflush(file);
        ASSERT_EQ(std::fseek(file, 0, SEEK_SET), 0);
        std::string out;
        for (int c = std::fgetc(file); c != EOF; c = std::fgetc(file))
        {
            out += static_cast<char>(c);
        }
        return out;
    }

    void expect_text(const std::string &actual, const std::string &expected)
    {
        if (actual != expected)
        {
            ASSERT_FAIL("got '" + actual + "', expected '" + expected + "'");
        }
    }
} // namespace

// Drivers write the text, so an escape in it must not reach the terminal.
TEST(gpu_messages, print_at_once_without_control_characters)
{
    const File file = temporary();
    app::GpuMessages messages(file.get(), true);
    messages.add("vulkan warning: one");
    messages.add("vulkan error: \x1b[2Jtwo");
    expect_text(contents(file.get()), "vulkan warning: one\nvulkan error: ?[2Jtwo\n");
}

// The progress line moves below the message instead of running into it.
TEST(gpu_messages, print_above_the_progress_line)
{
    const File file = temporary();
    const Clock::time_point t0 = Clock::now();
    {
        app::ProgressLine line(file.get(), true);
        app::GpuMessages messages(file.get(), true);
        const app::AttachedLine attached(messages, line);
        line.update({ .stage = "environment", .done = 9, .total = 9 }, t0);
        messages.add("vulkan warning: blend");
        // Drawn again at once, within the tenth of a second the line otherwise waits.
        line.update({ .stage = "uploading", .done = 0, .total = 0 }, t0 + std::chrono::milliseconds(10));
    }
    const std::string first = "rasterminal: environment 9 of 9";
    const std::string second = "rasterminal: uploading";
    expect_text(
        contents(file.get()), "\r" + first + "\r" + std::string(first.size(), ' ') + "\rvulkan warning: blend\n\r" +
                                  second + "\r" + std::string(second.size(), ' ') + "\r"
    );
}

TEST(gpu_messages, held_until_released_then_printed_in_order)
{
    const File file = temporary();
    app::GpuMessages messages(file.get(), true);
    messages.hold();
    for (size_t i = 0; i < app::GpuMessages::MAX_HELD + 3; ++i)
    {
        messages.add("m" + std::to_string(i));
    }
    expect_text(contents(file.get()), "");
    messages.release();
    std::string expected;
    for (size_t i = 0; i < app::GpuMessages::MAX_HELD; ++i)
    {
        expected += "m" + std::to_string(i) + "\n";
    }
    expected += "note: 3 more GPU messages not shown\n";
    expect_text(contents(file.get()), expected);

    // The release ends holding, so a message after it must not wait for a second release.
    messages.add("after");
    messages.release();
    expect_text(contents(file.get()), expected + "after\n");
}

// A redirected stream cannot spoil the image, and a message just before a crash is kept there.
TEST(gpu_messages, not_held_off_a_terminal)
{
    const File file = temporary();
    app::GpuMessages messages(file.get(), false);
    messages.hold();
    messages.add("vulkan error: now");
    expect_text(contents(file.get()), "vulkan error: now\n");
}

TEST(gpu_messages, held_messages_print_when_the_holder_goes)
{
    const File file = temporary();
    app::GpuMessages messages(file.get(), true);
    {
        app::HeldMessages held(messages);
        held.hold();
        messages.add("vulkan warning: kept");
        expect_text(contents(file.get()), "");
    }
    expect_text(contents(file.get()), "vulkan warning: kept\n");
}

TEST(gpu_messages, news_counts_every_message_since_the_last_take)
{
    const File file = temporary();
    app::GpuMessages messages(file.get(), true);
    ASSERT_EQ(messages.take_news().count, size_t{ 0 });
    messages.add("first");
    messages.hold();
    messages.add("second");
    messages.add("third");
    const app::GpuMessages::News news = messages.take_news();
    ASSERT_EQ(news.count, size_t{ 3 });
    expect_text(news.first, "first");
    ASSERT_EQ(messages.take_news().count, size_t{ 0 });
    messages.release();
}

TEST(gpu_messages, hud_message_counts_the_messages_and_names_the_first)
{
    ASSERT_FALSE(app::news_message({}).has_value());
    const std::optional<viewer::HudMessage> one = app::news_message({ .count = 1, .first = "vulkan error: a" });
    ASSERT_TRUE(one.has_value());
    expect_text(one->text, "vulkan error: a");
    ASSERT_TRUE(one->kind == viewer::MessageKind::Warning);
    // The bar has one line, so a message's later lines stay for the print at exit, and the count
    // goes before a long message the bar cuts.
    const std::optional<viewer::HudMessage> many =
        app::news_message({ .count = 4, .first = "vulkan error: a\nThe spec states: b" });
    ASSERT_TRUE(many.has_value());
    expect_text(many->text, "4 GPU messages: vulkan error: a");
}

// Messages come from driver threads while the main thread draws progress; the sanitizer builds
// check the locking.
TEST(gpu_messages, threads_add_while_the_line_updates)
{
    const File file = temporary();
    {
        app::ProgressLine line(file.get(), true);
        app::GpuMessages messages(file.get(), true);
        const app::AttachedLine attached(messages, line);
        std::vector<std::thread> threads;
        threads.reserve(4);
        for (int t = 0; t < 4; ++t)
        {
            threads.emplace_back(
                [&messages]
                {
                    for (int i = 0; i < 50; ++i)
                    {
                        messages.add("vulkan warning: x");
                    }
                }
            );
        }
        for (int i = 0; i < 200; ++i)
        {
            line.update({ .stage = "uploading", .done = 0, .total = 0 }, Clock::now());
        }
        for (std::thread &thread : threads)
        {
            thread.join();
        }
        ASSERT_EQ(messages.take_news().count, size_t{ 200 });
    }
    const std::string out = contents(file.get());
    size_t lines = 0;
    for (size_t at = out.find("vulkan warning: x\n"); at != std::string::npos;
         at = out.find("vulkan warning: x\n", at + 1))
    {
        ++lines;
    }
    ASSERT_EQ(lines, size_t{ 200 });
}

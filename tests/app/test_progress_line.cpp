#include "tests/test.h"
#include "src/app/terminal/progress_line.h"

#include <chrono>
#include <cstdio>
#include <memory>
#include <string>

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

// A redirected stderr gets no progress, so logs hold only the messages.
TEST(progress_line, nothing_without_a_terminal)
{
    const File file = temporary();
    {
        app::ProgressLine line(file.get(), false);
        line.update({ .stage = "geometry", .done = 1, .total = 2 }, Clock::now());
        line.clear();
    }
    expect_text(contents(file.get()), "");
}

TEST(progress_line, rewrites_at_most_ten_times_a_second_and_clears)
{
    const File file = temporary();
    const Clock::time_point t0 = Clock::now();
    {
        app::ProgressLine line(file.get(), true);
        line.update({ .stage = "decoding images", .done = 3, .total = 10 }, t0);
        line.update({ .stage = "decoding images", .done = 4, .total = 10 }, t0 + std::chrono::milliseconds(50));
        // A shorter line pads over the longer one's tail.
        line.update({ .stage = "reading", .done = 0, .total = 0 }, t0 + std::chrono::milliseconds(150));
    }
    const std::string first = "rasterminal: decoding images 3 of 10";
    const std::string second = "rasterminal: reading";
    const std::string expected = "\r" + first + "\r" + second + std::string(first.size() - second.size(), ' ') + "\r" +
                                 std::string(second.size(), ' ') + "\r";
    expect_text(contents(file.get()), expected);
}

TEST(progress_line, clear_without_a_draw_writes_nothing)
{
    const File file = temporary();
    app::ProgressLine line(file.get(), true);
    line.clear();
    expect_text(contents(file.get()), "");
}

// Another thread's message goes where the line was, and the next update draws the line below it.
TEST(progress_line, print_takes_the_line_and_the_next_update_draws_it_again)
{
    const File file = temporary();
    const Clock::time_point t0 = Clock::now();
    {
        app::ProgressLine line(file.get(), true);
        line.print("before");
        line.update({ .stage = "reading", .done = 0, .total = 0 }, t0);
        line.print("during");
        line.update({ .stage = "reading", .done = 0, .total = 0 }, t0);
    }
    const std::string drawn = "rasterminal: reading";
    const std::string blank = "\r" + std::string(drawn.size(), ' ') + "\r";
    expect_text(contents(file.get()), "before\n\r" + drawn + blank + "during\n\r" + drawn + blank);
}

TEST(progress_line, print_without_a_terminal_is_just_the_text)
{
    const File file = temporary();
    {
        app::ProgressLine line(file.get(), false);
        line.update({ .stage = "reading", .done = 0, .total = 0 }, Clock::now());
        line.print("message");
    }
    expect_text(contents(file.get()), "message\n");
}

#include "src/terminal/terminals.h"

#include "src/output/protocol.h"
#include "src/platform/terminal_io.h"
#include "src/platform/tmux.h"
#include "src/terminal/capabilities.h"
#include "src/terminal/input.h"
#include "src/terminal/replies.h"
#include "tests/test.h"

#include <algorithm>
#include <chrono>
#include <string>
#include <string_view>
#include <vector>

namespace
{
    using output::Protocol;
    using terminal::Capabilities;
    using terminal::QueryReplies;
    using terminal::Quirks;

    constexpr terminal::CellMetrics NO_PIXELS = {};
    constexpr terminal::BlockGlyphs FULL = terminal::BlockGlyphs::Full;

    // What a real terminal answered to each question, in the order they are asked; the status
    // reply is added before DA1.
    struct Recorded
    {
        const char *name;
        std::vector<std::string> replies;
        const char *da1;
        Protocol local;
        bool shared_memory = false;
        // Where the terminal cannot open the shared-memory object.
        Protocol over_ssh = Protocol::Blocks;
        bool synchronized_output = false;
        Quirks quirks = {};
        platform::Multiplexer environment = platform::Multiplexer::No;
        bool answers_status = true;
        const char *term = "xterm-256color";
    };

    std::string dcs(const char *version)
    {
        return std::string("\033P>|") + version + "\033\\";
    }

    constexpr char SHM_OK[] = "\033_Gi=32;OK\033\\";
    constexpr char SHM_MISSING[] = "\033_Gi=32;ENOENT:no such object\033\\";
    constexpr char PNG_OK[] = "\033_Gi=33;OK\033\\";
    constexpr char BROKEN_OK[] = "\033_Gi=34;OK\033\\";
    constexpr char SYNC[] = "\033[?2026;2$y";
    constexpr char MOUSE[] = "\033[?1016;2$y";
    constexpr char KEYS[] = "\033[?0u";
    constexpr char STATUS[] = "\033[0n";

    const std::vector<Recorded> &recorded()
    {
        static const std::vector<Recorded> all = {
            { "kitty 0.51.1",
              { dcs("kitty(0.51.1)"), "\033[>1;4000;51c", SHM_OK, PNG_OK,
                "\033_Gi=34;EBADPNG:PNG data is truncated: not enough bytes to satisfy read request\033\\",
                "\033[6;18;9t", SYNC, MOUSE, KEYS },
              "\033[?62;52;c",
              Protocol::Kitty,
              true,
              Protocol::Kitty,
              true,
              { .glyphs = FULL, .erases_in_color = true } },
            { "kitty 0.32.2",
              { dcs("kitty(0.32.2)"), "\033[>1;4000;32c", SHM_OK, PNG_OK,
                "\033_Gi=34;EBADPNG:ing[00]: invalid chunk type\033\\", "\033[6;18;9t", SYNC, MOUSE, KEYS },
              "\033[?62;c",
              Protocol::Kitty,
              true,
              Protocol::Kitty,
              true,
              { .glyphs = FULL, .erases_in_color = true } },
            { "Ghostty 1.4.0",
              { dcs("ghostty 1.4.0-arch2"), "\033[>1;10;0c", SHM_OK, PNG_OK, "\033_Gi=34;EINVAL: invalid data\033\\",
                "\033[6;21;10t", SYNC, MOUSE, KEYS },
              "\033[?62;22;52c",
              Protocol::Kitty,
              true,
              Protocol::Kitty,
              true,
              { .png_unproven = true, .glyphs = FULL, .erases_in_color = true } },
            { "Ghostty 1.3.1",
              { dcs("ghostty 1.3.1"), "\033[>1;10;0c", SHM_OK, PNG_OK, BROKEN_OK, "\033[6;21;10t", SYNC, MOUSE, KEYS },
              "\033[?62;22;52c",
              Protocol::Kitty,
              true,
              Protocol::Kitty,
              true,
              { .png_unproven = true, .glyphs = FULL, .erases_in_color = true } },
            { "WezTerm 20260716",
              { dcs("WezTerm 20260716-195552-76b606ec"), "\033[>1;277;0c", SHM_OK, PNG_OK, BROKEN_OK, "\033[6;22;10t",
                "\033[?2;0;1900;1056S", "\033[?1;0;65536S", SYNC, MOUSE },
              "\033[?65;4;6;18;22;52c",
              Protocol::Kitty,
              true,
              Protocol::Kitty,
              true,
              { .png_unproven = true,
                .most_sixel_images = 40,
                .sixel_over_sixel = true,
                .glyphs = FULL,
                .erases_in_color = true } },
            { "WezTerm 20240203 on Windows, through its console",
              { "\033[>0;10;1c", "\033[?2026;0$y", "\033[?1016;0$y" },
              "\033[?61;6;7;22;23;24;28;32;42c",
              Protocol::Blocks,
              false,
              Protocol::Blocks,
              false,
              { .erases_in_color = true } },
            { "Konsole 26.12.0",
              { dcs("Konsole 26.12.0"), "\033[>1;115;0c", "\033_Gi=32;ENOTSUPPORTED:\033\\", PNG_OK, BROKEN_OK,
                "\033[6;14;7t", "\033[?2;0;16384;16384S", "\033[?1;0;256S", KEYS },
              "\033[?62;1;4c",
              Protocol::Kitty,
              false,
              Protocol::Kitty,
              false,
              { .png_unproven = true,
                .most_sixel_images = 40,
                .sixel_over_sixel = true,
                .glyphs = FULL,
                .erases_in_color = true } },
            { "Konsole 23.08.5",
              { dcs("Konsole 23.08.5"), "\033[>1;115;0c", "\033_Gi=32;ENOTSUPPORTED:\033\\", PNG_OK, BROKEN_OK,
                "\033[6;14;7t", "\033[?2;0;16384;16384S", "\033[?1;0;256S" },
              "\033[?62;1;4c",
              Protocol::Kitty,
              false,
              Protocol::Kitty,
              false,
              { .png_unproven = true,
                .most_sixel_images = 40,
                .sixel_over_sixel = true,
                .glyphs = FULL,
                .erases_in_color = true } },
            { "Rio 0.6.0",
              { dcs("Rio 0.6.0"), "\033[>0;600;1c", SHM_OK, PNG_OK, "\033_Gi=34;EINVAL: invalid data\033\\",
                "\033[6;16;8t", "\033[?2;0;1912;999S", "\033[?1;0;1024S", SYNC, "\033[?1016;0$y", KEYS },
              "\033[?62;4;6;21;22;52c",
              Protocol::Kitty,
              true,
              Protocol::Kitty,
              true,
              { .most_sixel_images = 40, .glyphs = FULL, .erases_in_color = true } },
            { "VS Code 1.138 with images",
              { dcs("xterm.js(6.1.0-beta.304)"), "\033[>0;276;0c",
                "\033_Gi=32;EINVAL:unsupported transmission medium\033\\", PNG_OK, BROKEN_OK, "\033[6;17;8t",
                "\033[?2;0;1232;986S", "\033[?1;0;4096S", SYNC, MOUSE, KEYS },
              "\033[?62;4;9;22c",
              Protocol::Kitty,
              false,
              Protocol::Kitty,
              true,
              { .png_unproven = true,
                .most_sixel_images = 40,
                .glyphs = FULL,
                .erases_in_color = true,
                .slow_new_cells = true } },
            { "VS Code 1.138",
              { dcs("xterm.js(6.1.0-beta.304)"), "\033[>0;276;0c", "\033[6;17;8t", SYNC, MOUSE, KEYS },
              "\033[?1;2c",
              Protocol::Blocks,
              false,
              Protocol::Blocks,
              true,
              { .png_unproven = true,
                .most_sixel_images = 40,
                .glyphs = FULL,
                .erases_in_color = true,
                .slow_new_cells = true } },
            // Draws a PNG's bytes as pixels, so its two OKs must not count.
            { "Contour 0.8.0",
              { dcs("contour 0.8.0-v0.8.0.9335-ae6922a9e"), "\033[>65;800;0c",
                "\033_Gi=32;ENOTSUP:only direct transmission is supported\033\\", PNG_OK, BROKEN_OK, "\033[6;19;10t",
                "\033[?2;0;1890;1026S", "\033[?1;0;4096S", SYNC, MOUSE, KEYS },
              "\033[?65;1;3;4;7;9;18;21;22;29;52;314c",
              Protocol::Sixel,
              false,
              Protocol::Sixel,
              true,
              { .most_sixel_images = 40, .sixel_over_sixel = true, .glyphs = FULL, .erases_in_color = true } },
            { "foot 1.29.0",
              { dcs("foot(1.29.0)"), "\033[>1;012900;0c", "\033[6;13;6t", "\033[?2;0;1920;1053S", "\033[?1;0;1024S",
                SYNC, MOUSE, KEYS },
              "\033[?62;4;22;28;52c",
              Protocol::Sixel,
              false,
              Protocol::Sixel,
              true,
              { .most_sixel_images = 40, .sixel_over_sixel = true, .glyphs = FULL, .erases_in_color = true } },
            { "foot 1.16.2",
              { dcs("foot(1.16.2)"), "\033[>1;011602;0c", "\033[6;13;6t", "\033[?2;0;1920;1053S", "\033[?1;0;1024S",
                SYNC, MOUSE, KEYS },
              "\033[?62;4;22c",
              Protocol::Sixel,
              false,
              Protocol::Sixel,
              true,
              { .cell_from_window = true,
                .most_sixel_images = 40,
                .sixel_over_sixel = true,
                .glyphs = FULL,
                .erases_in_color = true } },
            { "xterm 415",
              { dcs("XTerm(415)"), "\033[>19;415;0c", "\033[6;13;6t", "\033[?2;0;1916;1076S", "\033[?1;0;1024S",
                "\033[?2026;0$y", MOUSE },
              "\033[?63;1;2;3;4;6;9;15;17;22;28c",
              Protocol::Sixel,
              false,
              Protocol::Sixel,
              false,
              { .glyphs = FULL, .erases_in_color = true } },
            { "xterm 390",
              { dcs("XTerm(390)"), "\033[>19;390;0c", "\033[6;13;6t", "\033[?2;0;1000;1000S", "\033[?1;0;1024S",
                "\033[?2026;0$y", MOUSE },
              "\033[?63;1;2;4;6;9;15;16;22;28c",
              Protocol::Sixel,
              false,
              Protocol::Sixel,
              false,
              { .sixel_max_bytes = 590000, .glyphs = FULL, .erases_in_color = true } },
            { "mlterm 3.9.3",
              { dcs("mlterm(3.9.3)"), "\033[>24;279;0c", "\033[6;17;8t", "\033[?2026;0$y" },
              "\033[?63;1;2;3;4;6;7;15;18;22;29c",
              Protocol::Sixel,
              false,
              Protocol::Sixel,
              false,
              { .most_sixel_images = 40, .sixel_over_sixel = true, .glyphs = FULL, .erases_in_color = true } },
            { "GNOME Terminal, VTE 8403",
              { dcs("VTE(8403)"), "\033[>61;8403;1c", "\033[?2;1S", "\033[?1;1S", "\033[?2026;4$y", "\033[?1016;4$y" },
              "\033[?61;1;21;22;28c",
              Protocol::Blocks,
              false,
              Protocol::Blocks,
              false,
              { .most_sixel_images = 40, .glyphs = FULL, .erases_in_color = true } },
            { "Tabby 1.0.238",
              { "\033[>0;276;0c", "\033[6;18;8t", "\033[?2;0;1880;1008S", "\033[?1;0;256S", "\033[?2026;0$y", MOUSE },
              "\033[?62;4;9;22c",
              Protocol::Sixel,
              false,
              Protocol::Sixel },
            { "Alacritty 0.17",
              { "\033[>0;2600;1c", SYNC, "\033[?1016;0$y", KEYS },
              "\033[?6c",
              Protocol::Blocks,
              false,
              Protocol::Blocks,
              true,
              { .glyphs = FULL, .erases_in_color = true },
              platform::Multiplexer::No,
              true,
              "alacritty" },
            { "Linux text console", {}, "\033[?6c", Protocol::Blocks },
            { "Windows Terminal 1.25",
              { "\033[>0;10;1c", "\033[6;20;10t", SYNC, "\033[?1016;0$y", KEYS },
              "\033[?61;4;6;7;14;21;22;23;24;28;32;42;52c",
              Protocol::Sixel,
              false,
              Protocol::Sixel,
              true,
              { .most_sixel_images = 40, .glyphs = FULL, .erases_in_color = true } },
            { "Windows 11 console",
              { "\033[>0;10;1c", "\033[?2026;0$y", "\033[?1016;0$y" },
              "\033[?61;1;6;7;21;22;23;24;28;32;42;52c",
              Protocol::Blocks,
              false,
              Protocol::Blocks,
              false,
              { .erases_in_color = true } },
            { "Windows 10 console",
              {},
              "\033[?1;0c",
              Protocol::Blocks,
              false,
              Protocol::Blocks,
              false,
              {},
              platform::Multiplexer::No,
              false },
            { "mintty 3.8.4",
              { dcs("mintty 3.8.4"), "\033[>77;30804;0c", "\033[6;14;7t", "\033[?2026;0$y", MOUSE },
              "\033[?64;2;3;4;6;9;11;15;21;28;29;1;22c",
              Protocol::Sixel,
              false,
              Protocol::Sixel,
              false,
              { .sixel_clear_every = 20,
                .frame_marks = { .begin = "\033P=1;420s\033\\", .end = "\033P=2s\033\\" },
                .glyphs = FULL,
                .erases_in_color = true } },
            // The console between a Windows program and mintty answers first and has none of its
            // quirks; the name comes through late.
            { "mintty 3.8.3 through the Windows console",
              { "\033[>0;10;1c", "\033[?2026;0$y", "\033[?1016;0$y", dcs("mintty 3.8.3") },
              "\033[?61;6;7;21;22;23;24;28;32;42c",
              Protocol::Blocks,
              false,
              Protocol::Blocks,
              false,
              { .glyphs = FULL, .erases_in_color = true } },
            // Offers no shared memory and tells the truth about PNG.
            { "zellij 0.46.2 in kitty",
              { dcs("Zellij(4602)"), "\033[>0;4602;1c",
                "\033_Gi=32;ENOTSUPPORTED:shared memory transfer is not supported\033\\", PNG_OK,
                "\033_Gi=34;EINVAL:invalid png data\033\\", "\033[6;18;9t", "\033[?2;3;0S", "\033[?1;3;0S", SYNC,
                KEYS },
              "\033[?62;52c",
              Protocol::Kitty,
              false,
              Protocol::Blocks,
              true },
            { "tmux 3.8a in kitty",
              { dcs("tmux 3.8a"), "\033[>84;0;0c", "\033[6;18;9t", "\033[?2;3;0S", "\033[?1;0;1024S", SYNC,
                "\033[?1016;0$y" },
              "\033[?1;2;4c",
              Protocol::Blocks,
              false,
              Protocol::Blocks,
              false,
              { .erases_in_color = true },
              platform::Multiplexer::Yes },
            // With a TERM that hides it, over ssh for one, tmux gets the kitty questions, and this
            // version accepts them whatever the terminal outside can show.
            { "tmux next-3.9 behind TERM=xterm",
              { dcs("tmux next-3.9"), "\033[>84;0;0c", "\033_Gi=32;ENOTSUP\033\\", PNG_OK, "\033_Gi=34;EINVAL\033\\",
                "\033[6;18;9t", "\033[?2;3;0S", "\033[?1;0;1024S", SYNC, "\033[?1016;0$y" },
              "\033[?1;2;4c",
              Protocol::Blocks,
              false,
              Protocol::Blocks,
              false,
              { .erases_in_color = true } },
            { "GNU screen 5.0.4",
              { "\033[>83;50004;0c" },
              "\033[?1;2c",
              Protocol::Blocks,
              false,
              Protocol::Blocks,
              false,
              {},
              platform::Multiplexer::Yes },
        };
        return all;
    }

    std::string stream(const Recorded &terminal)
    {
        std::string out;
        for (const std::string &reply : terminal.replies)
        {
            out += reply;
        }
        return out + (terminal.answers_status ? STATUS : "") + terminal.da1;
    }

    QueryReplies parse(const std::string &bytes, size_t step)
    {
        QueryReplies replies;
        std::string buffer;
        for (size_t at = 0; at < bytes.size(); at += step)
        {
            buffer += bytes.substr(at, step);
            buffer.erase(
                0, static_cast<size_t>(terminal::parse_replies(buffer.data(), static_cast<int>(buffer.size()), replies))
            );
        }
        return replies;
    }

    void expect(const Recorded &terminal, bool condition, const char *what)
    {
        if (!condition)
        {
            ASSERT_FAIL(std::string(terminal.name) + ": " + what);
        }
    }

    bool same(const Quirks &a, const Quirks &b)
    {
        return a.png_unproven == b.png_unproven && a.cell_from_window == b.cell_from_window &&
               a.sixel_max_bytes == b.sixel_max_bytes && a.sixel_clear_every == b.sixel_clear_every &&
               a.most_sixel_images == b.most_sixel_images && a.frame_marks.begin == b.frame_marks.begin &&
               a.frame_marks.end == b.frame_marks.end && a.sixel_over_sixel == b.sixel_over_sixel &&
               a.glyphs == b.glyphs && a.erases_in_color == b.erases_in_color && a.slow_new_cells == b.slow_new_cells;
    }

    void expect_recorded(const Recorded &terminal, const std::string &bytes, size_t step)
    {
        const QueryReplies replies = parse(bytes, step);
        expect(terminal, replies.complete() == terminal.answers_status, "end markers");
        const Capabilities caps = terminal::capabilities_of(replies, terminal.environment, { .term = terminal.term });
        expect(terminal, output::auto_protocol(caps, caps.cell) == terminal.local, "protocol");
        expect(terminal, caps.kitty_shared_memory == terminal.shared_memory, "shared memory");
        expect(terminal, caps.synchronized_output == terminal.synchronized_output, "synchronized output");
        expect(terminal, same(caps.quirks, terminal.quirks), "quirks");
    }
} // namespace

TEST(terminals, recorded_replies_choose_the_protocol)
{
    for (const Recorded &terminal : recorded())
    {
        expect_recorded(terminal, stream(terminal), 4096);
    }
}

TEST(terminals, replies_split_anywhere_and_in_another_order_choose_the_same)
{
    for (const Recorded &terminal : recorded())
    {
        for (const size_t step : { 1u, 2u, 3u, 7u })
        {
            expect_recorded(terminal, stream(terminal), step);
        }
        Recorded reversed = terminal;
        std::ranges::reverse(reversed.replies);
        expect_recorded(terminal, stream(reversed), 4096);
    }
}

TEST(terminals, over_ssh_shared_memory_gives_way_to_png)
{
    for (const Recorded &terminal : recorded())
    {
        Recorded remote = terminal;
        std::ranges::replace(remote.replies, std::string(SHM_OK), std::string(SHM_MISSING));
        const Capabilities caps = terminal::capabilities_of(
            parse(stream(remote), 4096), terminal.environment, { .over_ssh = true, .multiplexer_is_here = true }
        );
        expect(terminal, output::auto_protocol(caps, caps.cell) == terminal.over_ssh, "protocol over ssh");
        expect(terminal, !caps.kitty_shared_memory, "shared memory over ssh");
    }
}

// A terminal that accepts a broken PNG has not decoded it, so its name must speak for it.
TEST(terminals, png_needs_a_refused_broken_one_or_a_known_name)
{
    struct Case
    {
        const char *version;
        bool good;
        bool refused_broken;
        bool kitty;
    };
    constexpr const char *KNOWN = "Konsole 26.12.0";
    constexpr const char *UNKNOWN = "Unheard Of 1.0";
    for (const Case c :
         { Case{ UNKNOWN, false, false, false }, Case{ UNKNOWN, false, true, false },
           Case{ UNKNOWN, true, false, false }, Case{ UNKNOWN, true, true, true }, Case{ KNOWN, false, false, false },
           Case{ KNOWN, false, true, false }, Case{ KNOWN, true, false, true }, Case{ KNOWN, true, true, true } })
    {
        QueryReplies replies;
        replies.version = c.version;
        replies.kitty_png = c.good;
        replies.kitty_refused_broken_png = c.refused_broken;
        const Capabilities caps = terminal::capabilities_of(replies, platform::Multiplexer::No);
        ASSERT_EQ(caps.kitty_graphics, c.kitty);
        ASSERT_FALSE(caps.kitty_shared_memory);
    }
}

// One started before ssh is part of the terminal: its answers cross the link as the pictures do.
TEST(terminals, only_a_multiplexer_on_this_side_hides_the_link)
{
    using std::chrono::milliseconds;
    constexpr terminal::Way SSH = { .over_ssh = true, .multiplexer_is_here = true, .first_answer = milliseconds(5) };
    const auto hides = [](const char *version, const terminal::Way &way, bool color = false)
    {
        QueryReplies replies;
        replies.version = version;
        replies.color = color;
        return terminal::capabilities_of(replies, platform::Multiplexer::No, way).hides_link;
    };
    for (const char *version : { "tmux 3.4", "screen 5.0.0", "Zellij(4602)" })
    {
        ASSERT_TRUE(hides(version, SSH));
        ASSERT_FALSE(hides(version, { .over_ssh = true }));
        ASSERT_FALSE(hides(version, { .multiplexer_is_here = true }));
    }
    ASSERT_FALSE(hides("tmux 3.6", SSH, true));
    // A window started from inside one inherits its variable.
    ASSERT_FALSE(hides("kitty(0.40.1)", SSH));
}

// Windows' console answers in place of the terminal that ssh connects.
TEST(terminals, a_console_that_answers_hides_the_link)
{
    const auto hides = [](const terminal::Way &way)
    { return terminal::capabilities_of({}, platform::Multiplexer::No, way).hides_link; };
    ASSERT_TRUE(hides({ .over_ssh = true, .console_answers = true }));
    ASSERT_FALSE(hides({ .over_ssh = true }));
    ASSERT_FALSE(hides({ .console_answers = true }));
}

TEST(terminals, mosh_is_known_by_all_of_its_signs)
{
    using std::chrono::microseconds;
    const auto hides = [](const std::string &replies, bool over_ssh, microseconds first_answer)
    {
        return terminal::capabilities_of(
                   parse(replies, 4096), platform::Multiplexer::No,
                   { .over_ssh = over_ssh, .first_answer = first_answer }
        )
            .hides_link;
    };
    const std::string mosh = "\033[0n\033[?62c";
    ASSERT_TRUE(hides(mosh, true, microseconds(100)));
    ASSERT_FALSE(hides(mosh, false, microseconds(100)));
    ASSERT_FALSE(hides(mosh, true, microseconds(10000)));
    ASSERT_FALSE(hides("\033[0n\033[?62;4c", true, microseconds(100)));
    ASSERT_FALSE(hides(dcs("kitty(0.40.1)") + mosh, true, microseconds(100)));
}

TEST(terminals, pixel_graphics_need_the_cell_size)
{
    for (const Recorded &terminal : recorded())
    {
        const Capabilities caps = terminal::capabilities_of(parse(stream(terminal), 4096), terminal.environment);
        ASSERT_TRUE(output::auto_protocol(caps, NO_PIXELS) == Protocol::Blocks);
        ASSERT_TRUE(output::auto_protocol(caps, { 8, 0 }) == Protocol::Blocks);
    }
}

TEST(terminals, a_reply_names_the_multiplexer_before_the_environment_does)
{
    using terminal::Multiplexer;
    using terminal::multiplexer_of;
    using Environment = platform::Multiplexer;
    for (const Environment environment : { Environment::No, Environment::Maybe, Environment::Yes })
    {
        ASSERT_TRUE(multiplexer_of("tmux 3.8a", environment) == Multiplexer::TmuxOrScreen);
        ASSERT_TRUE(multiplexer_of("screen 6.0", environment) == Multiplexer::TmuxOrScreen);
        ASSERT_TRUE(multiplexer_of("Zellij(4602)", environment) == Multiplexer::Zellij);
    }
    ASSERT_TRUE(multiplexer_of("", Environment::No) == Multiplexer::None);
    // A terminal started from inside tmux inherits its variables.
    ASSERT_TRUE(multiplexer_of("foot(1.29.0)", Environment::Maybe) == Multiplexer::None);
    // GNU screen and tmux before 3.2 do not answer.
    ASSERT_TRUE(multiplexer_of("", Environment::Maybe) == Multiplexer::TmuxOrScreen);
    ASSERT_TRUE(multiplexer_of("", Environment::Yes) == Multiplexer::TmuxOrScreen);
}

TEST(terminals, a_quirk_covers_its_versions_only)
{
    using terminal::quirks_of;
    for (const auto &[version, bytes] : { std::pair{ "XTerm(385)", 0u },
                                          { "XTerm(386)", 590000u },
                                          { "XTerm(392)", 590000u },
                                          { "XTerm(393)", 0u },
                                          { "XTerm(", 0u },
                                          { "XTerm(99999999999999999999)", 0u } })
    {
        ASSERT_EQ(quirks_of({ .version = version }).sixel_max_bytes, bytes);
    }
    ASSERT_TRUE(quirks_of({ .version = "foot(1.16.2)" }).cell_from_window);
    ASSERT_TRUE(quirks_of({ .version = "foot(1.9.0)" }).cell_from_window);
    ASSERT_FALSE(quirks_of({ .version = "foot(1.17.0)" }).cell_from_window);
    ASSERT_FALSE(quirks_of({ .version = "foot(2.0.0)" }).cell_from_window);
}

TEST(terminals, old_tmux_limits_what_waits_in_it)
{
    const auto limit = [](const char *version, platform::Multiplexer environment)
    {
        QueryReplies replies;
        replies.version = version;
        return terminal::capabilities_of(replies, environment).quirks.most_bytes_per_cell;
    };
    ASSERT_TRUE(limit("tmux 3.2a", platform::Multiplexer::Yes) > 0);
    ASSERT_TRUE(limit("tmux 3.5a", platform::Multiplexer::Yes) > 0);
    ASSERT_EQ(limit("tmux 3.6", platform::Multiplexer::Yes), 0u);
    // tmux before 3.2 gives no name.
    ASSERT_TRUE(limit("", platform::Multiplexer::Yes) > 0);
    ASSERT_EQ(limit("", platform::Multiplexer::No), 0u);
}

TEST(terminals, updates_are_not_marked_inside_tmux)
{
    const auto marks = [](const char *version)
    {
        QueryReplies replies;
        replies.version = version;
        replies.synchronized_output = true;
        return terminal::capabilities_of(replies, platform::Multiplexer::Maybe).synchronized_output;
    };
    ASSERT_FALSE(marks("tmux 3.8a"));
    ASSERT_TRUE(marks("Zellij(4602)"));
    ASSERT_TRUE(marks("kitty(0.40.1)"));
}

// Neither the unknown terminal nor the one that hides behind a multiplexer may get characters its font
// can lack.
TEST(terminals, all_block_characters_need_a_known_terminal)
{
    using terminal::BlockGlyphs;
    const auto glyphs = [](const terminal::Identity &identity) { return terminal::quirks_of(identity).glyphs; };
    ASSERT_TRUE(glyphs({}) == BlockGlyphs::Reduced);
    ASSERT_TRUE(glyphs({ .version = "SomeTerm 1.0" }) == BlockGlyphs::Reduced);
    // The reply wins over a TERM left from another terminal.
    ASSERT_TRUE(glyphs({ .version = "SomeTerm 1.0", .term = "alacritty" }) == BlockGlyphs::Reduced);
    ASSERT_TRUE(glyphs({ .term = "xterm-256color" }) == BlockGlyphs::Reduced);
    ASSERT_TRUE(glyphs({ .term = "alacritty-direct" }) == BlockGlyphs::Full);
    ASSERT_TRUE(glyphs({ .device_type = 1, .device_version = 95 }) == BlockGlyphs::Full);
    ASSERT_TRUE(glyphs({ .device_type = 1, .device_version = 96 }) == BlockGlyphs::Reduced);
    ASSERT_TRUE(glyphs({ .device_type = 65, .device_version = 6003 }) == BlockGlyphs::Full);
}

TEST(terminals, tmux_draws_what_its_poorest_client_does)
{
    using platform::TmuxViewers;
    using terminal::BlockGlyphs;
    const auto glyphs = [](const char *version, const std::vector<TmuxViewers::Client> &clients)
    {
        QueryReplies replies;
        replies.version = version;
        return terminal::capabilities_of(
                   replies, platform::Multiplexer::Yes, { .term = "foot", .tmux_clients = clients }
        )
            .quirks.glyphs;
    };
    const TmuxViewers::Client foot = { .version = "foot(1.16.2)", .term = "foot" };
    const TmuxViewers::Client alacritty = { .version = "", .term = "alacritty" };
    const TmuxViewers::Client unknown = { .version = "", .term = "xterm-256color" };
    ASSERT_TRUE(glyphs("tmux 3.4", { foot }) == BlockGlyphs::Full);
    ASSERT_TRUE(glyphs("tmux 3.4", { foot, alacritty }) == BlockGlyphs::Full);
    ASSERT_TRUE(glyphs("tmux 3.4", { foot, unknown }) == BlockGlyphs::Reduced);
    ASSERT_TRUE(glyphs("tmux 3.4", {}) == BlockGlyphs::Reduced);
    // GNU screen, which has none to name.
    ASSERT_TRUE(glyphs("", {}) == BlockGlyphs::Reduced);
}

TEST(terminals, tmux_tells_its_clients_and_whether_the_last_came_over_ssh)
{
    const platform::TmuxViewers two = platform::parse_tmux_viewers(
        "client foot(1.16.2)|foot\nclient |xterm-256color\nSSH_CONNECTION=10.0.0.1 5 10.0.0.2 22\n"
    );
    ASSERT_EQ(two.clients.size(), size_t{ 2 });
    ASSERT_EQ(two.clients[0].version, "foot(1.16.2)");
    ASSERT_EQ(two.clients[0].term, "foot");
    ASSERT_EQ(two.clients[1].version, "");
    ASSERT_EQ(two.clients[1].term, "xterm-256color");
    ASSERT_TRUE(two.over_ssh);
    ASSERT_FALSE(platform::parse_tmux_viewers("client foot(1.16.2)|foot\n-SSH_CONNECTION\n").over_ssh);
    ASSERT_TRUE(platform::parse_tmux_viewers("").clients.empty());
    ASSERT_TRUE(platform::parse_tmux_viewers("client no bar\nclient").clients.empty());
}

// A reply can come after the query gave up, and must not press a key then.
TEST(terminals, the_input_parser_drops_late_replies)
{
    for (const Recorded &terminal : recorded())
    {
        const std::string bytes = stream(terminal);
        size_t at = 0;
        while (at < bytes.size())
        {
            const terminal::detail::ParseResult r =
                terminal::detail::parse_input(bytes.data() + at, static_cast<int>(bytes.size() - at));
            expect(terminal, r.consumed > 0, "a reply the input parser cannot end");
            const bool key = r.kind == terminal::detail::ParseResult::Kind::Complete &&
                             r.event.type == terminal::InputEvent::Type::Key;
            expect(terminal, !key, "a late reply typed a key");
            at += static_cast<size_t>(r.consumed);
        }
    }
}

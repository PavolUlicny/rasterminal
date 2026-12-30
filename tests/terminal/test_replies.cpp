#include "src/terminal/replies.h"
#include "tests/test.h"

#include <string>

namespace
{

    using terminal::QueryReplies;

    constexpr char PNG_OK[] = "\033_Gi=33;OK\033\\";
    constexpr char CELL_SIZE[] = "\033[6;33;15t"; // 33 px tall, 15 px wide
    constexpr char STATUS[] = "\033[0n";
    constexpr char DA1[] = "\033[?62;22c";
    constexpr char END[] = "\033[0n\033[?62;22c";

    // One scan of a byte string, as when everything arrives in one read.
    QueryReplies scan(const std::string &s)
    {
        QueryReplies replies;
        (void)terminal::parse_replies(s.data(), static_cast<int>(s.size()), replies);
        return replies;
    }

    // The reader's loop with one byte per read: append, scan, drop what the scan took.
    QueryReplies drip_feed(const std::string &s)
    {
        QueryReplies replies;
        std::string buf;
        for (const char c : s)
        {
            buf += c;
            buf.erase(
                0, static_cast<size_t>(terminal::parse_replies(buf.data(), static_cast<int>(buf.size()), replies))
            );
        }
        return replies;
    }

} // namespace

TEST(replies, a_status_reply_alone_supports_nothing)
{
    const QueryReplies r = scan(STATUS);
    ASSERT_TRUE(r.status);
    ASSERT_FALSE(r.attributes || r.complete());
    ASSERT_FALSE(r.kitty_png || r.kitty_shared_memory || r.kitty_refused_broken_png || r.sixel);
    ASSERT_EQ(r.cell_w, 0);
    ASSERT_EQ(r.cell_h, 0);
}

// The Windows 10 console answers DA1 and never the status request; another terminal can swap them.
TEST(replies, both_end_markers_in_either_order_complete_the_replies)
{
    ASSERT_TRUE(scan(END).complete());
    ASSERT_TRUE(scan(std::string(DA1) + STATUS).complete());
    ASSERT_FALSE(scan(DA1).complete());
    // What follows stays for the caller.
    QueryReplies r;
    const std::string s = std::string(END) + "q";
    ASSERT_EQ(terminal::parse_replies(s.data(), static_cast<int>(s.size()), r), static_cast<int>(sizeof END - 1));
}

TEST(replies, a_whole_batch)
{
    const std::string batch = std::string("\033P>|foot(1.29.0)\033\\") + "\033[>1;012900;0c" + "\033_Gi=32;OK\033\\" +
                              PNG_OK + "\033_Gi=34;EINVAL: invalid data\033\\" + CELL_SIZE + "\033[?2;0;1920;1053S" +
                              "\033[?1;0;1024S" + "\033[?2026;2$y" + "\033[?1016;1$y" + "\033[?0u" + STATUS +
                              "\033[?62;4;22c";
    for (const QueryReplies &r : { scan(batch), drip_feed(batch) })
    {
        ASSERT_TRUE(r.complete());
        ASSERT_TRUE(r.version == "foot(1.29.0)");
        ASSERT_EQ(r.device_type, 1);
        ASSERT_TRUE(r.kitty_shared_memory);
        ASSERT_TRUE(r.kitty_png);
        ASSERT_TRUE(r.kitty_refused_broken_png);
        ASSERT_EQ(r.cell_w, 15);
        ASSERT_EQ(r.cell_h, 33);
        ASSERT_EQ(r.sixel_max_w, 1920);
        ASSERT_EQ(r.sixel_max_h, 1053);
        ASSERT_EQ(r.sixel_registers, 1024);
        ASSERT_TRUE(r.synchronized_output);
        ASSERT_TRUE(r.pixel_mouse);
        ASSERT_TRUE(r.kitty_keyboard);
        ASSERT_TRUE(r.sixel);
    }
}

TEST(replies, junk_between_replies_is_skipped)
{
    // Keys, an arrow, an Alt chord and an OSC reply between ours.
    const QueryReplies r =
        scan(std::string("qq") + PNG_OK + "w\033[A\033x" + "\033]0;title\a" + CELL_SIZE + "  " + END + "trailing");
    ASSERT_TRUE(r.complete());
    ASSERT_TRUE(r.kitty_png);
    ASSERT_EQ(r.cell_w, 15);
    ASSERT_EQ(r.cell_h, 33);
}

// A typed ESC takes no introducer of the reply behind it, which would lose the reply or, before an
// end marker, wait out the full timeout.
TEST(replies, a_typed_escape_ends_at_the_next_reply)
{
    const QueryReplies r = scan(std::string("\033") + PNG_OK + "\033" + END);
    ASSERT_TRUE(r.complete());
    ASSERT_TRUE(r.kitty_png);
}

// Alt+] and Alt+_ open strings that never end; the next reply's terminator is not theirs.
TEST(replies, a_typed_string_introducer_does_not_swallow_the_reply)
{
    for (const char *typed : { "\033]junk", "\033_x" })
    {
        const QueryReplies r = scan(typed + std::string(PNG_OK) + CELL_SIZE + END);
        ASSERT_TRUE(r.complete());
        ASSERT_TRUE(r.kitty_png);
        ASSERT_EQ(r.cell_w, 15);
    }
}

TEST(replies, an_unfinished_reply_is_not_taken)
{
    const std::string s = "x\033_Gi=33;O";
    QueryReplies r;
    ASSERT_EQ(terminal::parse_replies(s.data(), static_cast<int>(s.size()), r), 1); // the key alone
    ASSERT_FALSE(r.kitty_png);
}

TEST(replies, each_kitty_question_has_its_own_answer)
{
    const QueryReplies shm = scan("\033_Gi=32;OK\033\\");
    ASSERT_TRUE(shm.kitty_shared_memory);
    ASSERT_FALSE(shm.kitty_png || shm.kitty_refused_broken_png);
    // The far end of an ssh session cannot open the object.
    ASSERT_FALSE(scan("\033_Gi=32;ENOENT:no such object\033\\").kitty_shared_memory);
    ASSERT_FALSE(scan("\033_Gi=33;EINVAL:bad\033\\").kitty_png);
    ASSERT_FALSE(scan("\033_Gi=34;OK\033\\").kitty_refused_broken_png);
    ASSERT_TRUE(scan("\033_Gi=34;EBADPNG:x;y\033\\").kitty_refused_broken_png);
}

TEST(replies, kitty_ids_match_whole_keys)
{
    ASSERT_FALSE(scan("\033_Gi=99;OK\033\\").kitty_png);
    ASSERT_FALSE(scan("\033_Gi=330;OK\033\\").kitty_png);
    ASSERT_FALSE(scan("\033_GIi=33;OK\033\\").kitty_png);
    ASSERT_FALSE(scan("\033_Gi=33\033\\").kitty_png);
    ASSERT_TRUE(scan("\033_Gs=1,i=33,p=2;OK\033\\").kitty_png);
}

TEST(replies, sixel_is_a_plain_4_in_da1)
{
    for (const char *yes : { "\033[?62;4;22c", "\033[?4c", "\033[?62;4c" })
    {
        ASSERT_TRUE(scan(yes).sixel);
    }
    // 44 and 40 contain a 4, and only the form with ? is DA1: > starts DA2 and = DA3.
    for (const char *no :
         { "\033[?62;22c", "\033[?62;44;40c", "\033[62;4c", "\033[c", "\033[?c", "\033[>1;4;0c", "\033[=4c" })
    {
        ASSERT_FALSE(scan(no).sixel);
    }
}

TEST(replies, only_the_color_asked_for_counts)
{
    ASSERT_TRUE(scan("\033]4;255;rgb:eeee/eeee/eeee\033\\").color);
    ASSERT_TRUE(scan("\033]4;255;rgb:eeee/eeee/eeee\a").color);
    ASSERT_FALSE(scan("\033]4;25;rgb:eeee/eeee/eeee\033\\").color);
    ASSERT_FALSE(scan("\033]11;rgb:eeee/eeee/eeee\033\\").color);
}

TEST(replies, a_malformed_da1_parameter_counts_for_nothing_and_leaves_the_others)
{
    for (const char *yes : { "\033[?62:1;4;22c", "\033[?1;4;62 c", "\033[?9999999999999999999;4c" })
    {
        ASSERT_TRUE(scan(yes).sixel);
    }
    for (const char *no : { "\033[?4:1c", "\033[?62;4:2;22c", "\033[?62;4 c", "\033[?9999999999999999999c" })
    {
        ASSERT_FALSE(scan(no).sixel);
    }
}

TEST(replies, a_cut_da1_is_dropped_and_the_next_reply_kept)
{
    const QueryReplies r = scan(std::string("\033[?62;4") + PNG_OK + STATUS);
    ASSERT_FALSE(r.sixel || r.attributes);
    ASSERT_TRUE(r.kitty_png);
    ASSERT_TRUE(r.status);
}

// A stale DECDSR reply in the input queue.
TEST(replies, a_private_status_reply_is_no_end_marker)
{
    ASSERT_FALSE(scan("\033[?13n").status);
}

TEST(replies, a_failed_xtsmgraphics_reply_reports_nothing)
{
    // zellij and VTE.
    const QueryReplies r = scan("\033[?2;3;0S\033[?1;3;0S\033[?2;1S\033[?1;1S");
    ASSERT_EQ(r.sixel_max_w, 0);
    ASSERT_EQ(r.sixel_max_h, 0);
    ASSERT_EQ(r.sixel_registers, 0);
}

TEST(replies, a_mode_is_usable_when_set_or_reset)
{
    // DECRPM: 0 is unknown, 3 permanently set and 4 permanently reset.
    for (const int value : { 0, 1, 2, 3, 4 })
    {
        const QueryReplies r = scan("\033[?2026;" + std::to_string(value) + "$y");
        ASSERT_EQ(r.synchronized_output, value == 1 || value == 2);
        ASSERT_FALSE(r.pixel_mouse);
    }
    for (const char *malformed :
         { "\033[?1016$y", "\033[?1016;$y", "\033[?1016;1y", "\033[?1016;1;1$y", "\033[1016;1$y" })
    {
        ASSERT_FALSE(scan(malformed).pixel_mouse);
    }
}

TEST(replies, the_keyboard_flags_count_before_da1_only)
{
    ASSERT_TRUE(scan(std::string("\033[?0u") + DA1).kitty_keyboard);
    ASSERT_FALSE(scan(std::string(DA1) + "\033[?0u").kitty_keyboard);
    ASSERT_FALSE(scan("\033[?u").kitty_keyboard);
    ASSERT_FALSE(scan("\033[?1;2u").kitty_keyboard);
}

TEST(replies, the_device_type_is_bounded)
{
    ASSERT_EQ(scan("\033[>77;30804;0c").device_type, 77);
    ASSERT_EQ(scan("\033[>c").device_type, 0);
    ASSERT_TRUE(scan("\033[>99999999999999999999;0c").device_type > 0);
}

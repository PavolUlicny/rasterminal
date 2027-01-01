#pragma once

// The viewer's loop, a link and a terminal in simulated time, for the rules in src/output/adapt.
// The numbers each run gives stand for what a user sees: how many pictures come, how late and how
// large they are.

#include <cstdint>
#include <optional>

namespace speed_simulator
{
    inline constexpr double NEVER = 1e9;

    // Times in seconds, sizes in bytes, unless the name says otherwise.
    struct Link
    {
        double rate = 1e6;
        double round_trip = 0.08;
        double jitter = 0.0;     // mean of the exponential delay added to each way
        bool ssh_steps = true;   // answers are handed over every 20 ms
        bool slow_start = false; // Linux's TCP after a pause
    };

    // The link is another one from `from` to `until`.
    struct Change
    {
        double from = NEVER;
        double until = NEVER;
        double rate = 0.0;       // 0: as before
        double round_trip = 0.0; // 0: as before
    };

    struct Span
    {
        double from = NEVER;
        double until = NEVER;
    };

    enum class Motion : uint8_t
    {
        Drags, // 2.5 s, with pauses in between that a picture can sharpen in
        Spin,  // without an end
        Stops, // drags of 0.4 to 1.5 s with pauses of 0.2 to 1.5 s, so most sharpening is cut off
    };

    struct Scenario
    {
        const char *name = "";
        Link link{};
        Change change{};
        Motion motion = Motion::Drags;
        double end = 33.4;
        double pause = 3.5; // between drags

        bool whole_first = false; // the first picture is the exact one
        double opens = 0.0;       // the first picture is a small one and nothing moves before this

        Span outage{};         // nothing gets through, then all of it
        Span silence{};        // the terminal answers nothing
        long lost_answer = 0;  // the number of the one answer that is lost
        bool only_da1 = false; // it answers no other question

        // This computer: per sample, per pixel and per frame; `load` slows it down for a while.
        double per_sample = 1e-9;
        double per_pixel = 2e-9;
        double per_frame = 0.002;
        Span busy{};
        double load = 5.0;

        // The terminal: per picture and per byte.
        double terminal_picture = 0.003;
        double terminal_byte = 5e-9;
        // Seconds it draws after the answer. It reads on, but the next picture waits for that.
        double terminal_draw = 0.0;
        double draws_until = 1e9;
        // Up to this much longer, new for each picture, and as much again in some stretches of half a second.
        double terminal_noise = 0.0;
        // Another program makes each picture take so much longer until then.
        double terminal_load = 0.0;
        double loaded_until = 0.0;

        double megapixels = 5.7;
        double bytes_per_pixel = 0.29;
        int max_factor = 3; // samples per pixel's side
        double lowest_percent = 3.0;
        double highest_percent = 100.0;
        double top_fps = 60.0;
        std::optional<double> target_fps = std::nullopt;
    };

    // Of the last third of a run, when the control has settled. Delays in milliseconds.
    struct Result
    {
        double fps = 0.0;
        double size = 0.0;    // percent of the full side, mean
        double least = 100.0; // percent of the full side, the smallest of the whole run
        double late = 0.0;    // from the start of a frame's work to its picture, mean
        double first = 0.0;   // the same for the first picture of a movement, the worst
        double gap = 0.0;     // between two pictures of a movement, the worst
        double changes = 0.0; // of the size, a second
        double rate = 0.0;    // the speed that was found against the true one
        double exact = 0.0;   // seconds from the last movement to the exact picture, the worst
        double opened = 0.0;  // seconds until the exact picture after a small first one
        double stopped = 0.0; // Stops: 95% of first pictures are on screen this fast, without the way
        double best = 0.0;    // seconds from a movement's start to its first frame at the best size, the worst
        double begun = 0.0;   // seconds from the first movement asked for to the first moving frame
    };

    // The same seed gives the same run. Each has its own jitter, and moments when things happen.
    [[nodiscard]] Result run(const Scenario &scenario, uint32_t seed);
} // namespace speed_simulator

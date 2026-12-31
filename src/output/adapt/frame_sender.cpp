#include "src/output/adapt/frame_sender.h"

#include "src/output/adapt/governor.h"
#include "src/output/presenter.h"
#include "src/output/rung.h"
#include "src/render/image.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <optional>
#include <span>
#include <string>
#include <string_view>

namespace output
{
    namespace
    {
        using Seconds = FrameSender::Seconds;

        constexpr std::string_view STATUS = "\033[5n";
        constexpr std::string_view DEVICE_ATTRIBUTES = "\033[c";
        constexpr std::string_view SECONDARY_DEVICE_ATTRIBUTES = "\033[>c";

        // Without a frame for this long the view rests.
        constexpr std::chrono::milliseconds REST(150);
        // Without a moving frame for this long the next one starts a new movement.
        constexpr Seconds PAUSE(0.4);
        // The longest a resting picture waits for the first answer.
        constexpr std::chrono::seconds UNKNOWN_SPEED(4);
        // The questions around a frame and the marks of a synchronized update, in bytes.
        constexpr size_t AROUND = 40;
        // --max-fps none, in frames a second.
        constexpr double MOST_FPS = 240.0;
        // Frames follow each other at once when they start this many times their cost apart, and this.
        constexpr double BACK_TO_BACK = 1.2;
        constexpr Seconds LOOP_TIME(0.002);
        // The time without movement after which kept memory goes back.
        constexpr std::chrono::seconds MEMORY_REST(5);
        // Rounding of a sample count, which must not cost a step.
        constexpr double SLACK = 1.001;
        // The room a link must have for all colors before a frame gets them, so that it does not go back
        // and forth.
        constexpr double MORE_ROOM = 1.3;

        // Seconds on the link. A last picture that takes at most this goes out alone.
        constexpr double SHORT_WAIT = 1.2;
        // One with exact colors, which look no different from close ones.
        constexpr double EXACT_WAIT = 0.2;
        // A step before it takes at most this.
        constexpr double STEP_WAIT = 0.6;
        // A step worth sending has this many times the bytes of what is shown.
        constexpr double WORTH = 2.0;
        // When none fits, the step after the shown one takes at most this share of the exact
        // picture's time, so all steps together delay it by about a third.
        constexpr double SMALL_SHARE = 0.25;
        // A picture that takes less goes out at once. A new movement waits for what is on its way.
        constexpr double ONE_PART = 0.06;

        // An exact picture that takes longer to draw waits for a longer rest, since a drag with short
        // pauses would pay for one at each pause.
        constexpr Seconds SLOW_DRAWING(0.05);
        constexpr double SLOW_REST = 3.0; // times what it takes
        // One with a single sample per pixel comes first where the link needs at most this for it.
        constexpr double CHEAP = 0.1;
        constexpr Seconds SLOW_REST_MOST(1.0);

        // A frame above the size limit keeps the rungs from rising for this long, or a picture that needs
        // more bytes than its rung's cost says would make them swing.
        constexpr std::chrono::seconds TOO_LARGE(1);
        // Between the parts of a picture for a terminal that limits the size of a write and tells
        // nothing about its speed.
        constexpr std::chrono::milliseconds PART_GAP(30);

        FrameSender::Clock::duration ticks(Seconds time)
        {
            return std::chrono::duration_cast<FrameSender::Clock::duration>(time);
        }

        RungRange allowed_rungs(std::span<const Rung> rungs, const FrameSender::Options &options)
        {
            const auto reaches = [](double percent)
            { return [percent](const Rung &rung) { return rung.look * 100.0 >= percent - 1e-6; }; };
            const auto above = [](double percent)
            { return [percent](const Rung &rung) { return rung.look * 100.0 > percent + 1e-6; }; };
            const int last = static_cast<int>(rungs.size()) - 1;
            RungRange range{ .lowest = 0, .highest = last };
            if (options.best)
            {
                const auto end = std::ranges::find_if(rungs, above(*options.best));
                range.highest = std::max(0, static_cast<int>(end - rungs.begin()) - 1);
            }
            if (options.worst)
            {
                const auto first = std::ranges::find_if(rungs, reaches(*options.worst));
                range.lowest = std::min(static_cast<int>(first - rungs.begin()), range.highest);
            }
            return range;
        }
    } // namespace

    FrameSender::FrameSender(Presenter &presenter, const Options &options, Clock::time_point now)
        : m_presenter(presenter), m_rungs(presenter.rungs({})), m_options(options),
          m_allowed(allowed_rungs(m_rungs, options)),
          m_budget(
              options.local && options.question != Question::None ? SampleBudget::Counts::WholeFrame
                                                                  : SampleBudget::Counts::OwnWork
          ),
          m_origin(now), m_moved(now), m_rest_at(now)
    {
        if (options.question != Question::None && options.local)
        {
            m_flight.emplace();
            m_flight->set_period(period());
        }
        else if (options.question != Question::None)
        {
            m_governor.emplace(m_rungs, presenter.traits().first_rung, now);
            m_governor->set_target(options.target_fps);
            if (options.question == Question::DeviceAttributes)
            {
                m_governor->set_only_fence(Fence::SecondaryDeviceAttributes);
            }
        }
        m_budget.set_floors(!options.target_fps);
        if (options.question != Question::None)
        {
            m_behind = options.carrier;
            m_behind += options.question == Question::Status ? STATUS : DEVICE_ATTRIBUTES;
        }
    }

    void FrameSender::set_top(std::optional<double> fps)
    {
        m_top = fps.value_or(MOST_FPS);
        if (m_governor)
        {
            m_governor->set_top(m_top);
        }
        if (m_flight)
        {
            m_flight->set_period(period());
        }
    }

    // Terminals do not tell the rate of their screen, so a higher limit alone asks for no more than 60.
    Seconds FrameSender::period() const
    {
        return Seconds(1.0 / m_options.target_fps.value_or(std::min(m_top, 60.0)));
    }

    double FrameSender::link_time(double bytes) const
    {
        return m_governor && m_governor->knows_speed() ? m_governor->link_time(bytes).count() : 0.0;
    }

    // ---- Moving frames

    FrameSender::Clock::time_point FrameSender::next_frame() const
    {
        if (m_governor)
        {
            return m_governor->next_frame();
        }
        return m_flight ? std::max(m_next, m_flight->draw_at()) : m_next;
    }

    // The list depends on the window's size. A rung in use becomes the one that looks most like it.
    void FrameSender::take_rungs(std::span<const Rung> rungs)
    {
        if (rungs.data() == m_rungs.data() && rungs.size() == m_rungs.size())
        {
            return;
        }
        m_allowed = allowed_rungs(rungs, m_options);
        for (int *index : { &m_rung, &m_motion.rung })
        {
            *index = std::clamp(same_look(m_rungs, *index, rungs), m_allowed.lowest, m_allowed.highest);
        }
        m_step.rung = same_look(m_rungs, m_step.rung, rungs); // a resting picture has no range
        m_rungs = rungs;
        if (m_governor)
        {
            m_governor->set_rungs(rungs);
        }
    }

    // Takes over the picture's size and the sample counts its frames can have.
    void FrameSender::follow(const Picture &picture)
    {
        take_rungs(m_presenter.rungs(m_presenter.render_size(picture.area, picture.cell)));
        const PixelSize full = m_presenter.motion_size(best_rung(), picture.area, picture.cell);
        const double pixels = static_cast<double>(full.width) * full.height;
        if (m_governor && m_pixels > 0 && pixels > 0 && pixels != m_pixels)
        {
            m_governor->rescale(pixels / m_pixels);
        }
        if (m_flight && pixels != m_pixels)
        {
            m_flight->resized();
        }
        if (m_pixels > 0)
        {
            m_full_bytes *= pixels / m_pixels;
        }
        m_part_limit = size_t{ m_options.most_per_cell } * picture.area.cols * picture.area.rows;
        m_frame_limit = static_cast<double>(m_part_limit);
        if (m_options.most_per_frame != 0)
        {
            const double most = m_options.most_per_frame;
            m_frame_limit = m_frame_limit > 0 ? std::min(m_frame_limit, most) : most;
        }
        m_pixels = pixels;
        const double per_pixel = picture.fixed ? static_cast<double>(picture.supersample) * picture.supersample : 1.0;
        m_samples = pixels * per_pixel;
        m_most = picture.fixed ? 1 : picture.supersample;
        m_steps.clear();
        for (uint32_t factor = 1; factor <= m_most; factor++)
        {
            m_steps.push_back(m_samples * factor * factor);
        }
        for (int index = m_allowed.lowest; index <= m_allowed.highest; index++)
        {
            if (rung(index).pixels < 1.0)
            {
                m_steps.push_back(m_samples * rung(index).pixels);
            }
        }
        m_budget.set_steps(m_steps, m_samples);
    }

    int FrameSender::fitting_rung(int most, Clock::time_point now) const
    {
        if (m_frame_limit <= 0)
        {
            return most;
        }
        int index = std::min(most, m_full_bytes > 0 ? most : m_presenter.traits().first_rung);
        if (now < m_climb_at)
        {
            index = std::min(index, m_rung);
        }
        while (index > m_allowed.lowest && m_full_bytes * rung(index).cost > m_frame_limit)
        {
            index--;
        }
        return std::max(index, m_allowed.lowest);
    }

    void FrameSender::judge_size(Clock::time_point now, size_t bytes)
    {
        if (m_frame_limit > 0)
        {
            m_full_bytes = static_cast<double>(bytes) / moving_cost();
            if (static_cast<double>(bytes) > m_frame_limit)
            {
                m_climb_at = now + TOO_LARGE;
            }
        }
    }

    // A frame on this computer is only known to be too slow when the next one follows at once. Otherwise
    // the hand was slow.
    void FrameSender::judge_local(Clock::time_point now)
    {
        const std::optional<Seconds> cost = m_flight ? m_flight->cost() : std::nullopt;
        if (cost && (*cost <= period() || Seconds(now - m_begun) <= BACK_TO_BACK * *cost + LOOP_TIME))
        {
            m_budget.took(*cost, m_drew, period(), now);
        }
    }

    double FrameSender::moving_cost() const
    {
        return m_all_colors ? rung(m_rung).all_colors : rung(m_rung).cost;
    }

    // Few colors make room for a larger picture. Where this computer or the user allows none and the link
    // carries this one as it is, they would only take time.
    void FrameSender::choose_colors(Clock::time_point now, bool largest)
    {
        const double cost = rung(m_rung).all_colors * (m_all_colors ? 1.0 : MORE_ROOM);
        m_all_colors = largest && cost > 0 && m_governor && m_governor->carries(cost, now) &&
                       (m_frame_limit <= 0 || m_full_bytes * cost <= m_frame_limit);
    }

    FrameSender::Render FrameSender::next_motion(Clock::time_point now, const Picture &picture)
    {
        follow(picture);
        if (now - m_moved > PAUSE)
        {
            m_budget.moving_again();
        }
        else
        {
            judge_local(now);
        }
        m_begun = now;
        uint32_t factor = m_most;
        if (!m_any && m_frame_limit <= 0 && !(m_options.starts_small && m_governor))
        {
            m_rung = best_rung();
            m_all_colors = false;
        }
        else
        {
            const double budget = m_budget.samples() * SLACK;
            int most = m_allowed.highest;
            while (most > m_allowed.lowest && m_samples * rung(most).pixels > budget)
            {
                most--;
            }
            most = fitting_rung(most, now);
            m_rung = m_governor ? m_governor->rung(now, { .lowest = m_allowed.lowest, .highest = most }) : most;
            choose_colors(now, m_rung == most);
            const uint32_t limit = picture.fixed ? 1 : rung(m_rung).pixels < 1.0 ? MOST_FACTOR : m_most;
            const double room = std::sqrt(budget / (m_samples * rung(m_rung).pixels));
            factor = picture.fixed || picture.any_factor
                         ? static_cast<uint32_t>(std::clamp(room, 1.0, static_cast<double>(limit)))
                         : m_most;
        }
        m_drew = m_samples * rung(m_rung).pixels * factor * factor;
        m_motion = { .rung = m_rung,
                     .supersample = picture.fixed ? picture.supersample : factor,
                     .exact = m_rung == best_rung() && factor == m_most };
        log(now, "budget", m_samples > 0 ? m_budget.samples() / m_samples : 0.0, rung(m_rung).look, factor);
        return { m_presenter.motion_size(m_rung, picture.area, picture.cell), m_motion.supersample };
    }

    std::string_view FrameSender::ask(Clock::time_point now)
    {
        m_question.clear();
        close(m_question);
        if (m_governor)
        {
            Governor &governor = *m_governor;
            append_fence(governor, now, false, m_question);
            m_question += behind();
            governor.sent_probe(now);
        }
        return m_question;
    }

    void FrameSender::encode_moving(const render::Image &image, const Picture &picture, std::string &out)
    {
        m_presenter.set_rung(m_rung, false);
        if (m_all_colors)
        {
            m_presenter.set_colors(Colors::Close);
        }
        m_presenter.encode(image, picture.area, picture.cell, out);
    }

    std::string_view FrameSender::behind() const
    {
        return m_behind;
    }

    FrameSender::Clock::time_point FrameSender::send_at() const
    {
        return m_flight ? m_flight->send_at() : Clock::time_point::min();
    }

    void
    FrameSender::sent_moving(Clock::time_point start, Clock::time_point now, size_t bytes, std::optional<Seconds> work)
    {
        const size_t load = bytes + m_presenter.stats().extra_load + AROUND + (2 * m_options.carrier.size());
        Seconds apart = period();
        if (m_governor)
        {
            apart = m_governor->period();
            if (m_governor->knows_speed())
            {
                apart = std::max(apart, m_governor->frame_time(static_cast<double>(load)));
            }
        }
        judge_size(now, bytes);
        if (work)
        {
            if (m_flight)
            {
                m_flight->drew(*work);
            }
            else
            {
                m_budget.took(*work, m_drew, apart, now);
            }
            // The first one also waits for its shaders.
            if (m_motion.exact && m_any)
            {
                m_full_work = work;
            }
        }
        if (m_governor)
        {
            m_governor->sent_frame(start, now, load, m_rung, moving_cost());
        }
        if (m_flight)
        {
            m_flight->sent(now);
        }
        const std::optional<double> held = m_options.target_fps ? m_options.target_fps : m_options.max_fps;
        if (!m_governor && held)
        {
            // On a grid, so that a late start does not delay every later frame.
            // One that did not wait for its turn, as after a resize, starts the grid anew.
            const Clock::duration step = ticks(Seconds(1.0 / *held));
            const bool on_grid = start >= m_next && start - m_next < step;
            m_next = (on_grid ? m_next : start) + step;
        }
        keep_memory(now);
        m_rest_at = !m_any && (m_options.starts_small || m_frame_limit > 0) ? now : now + REST;
        m_any = true;
        m_moved = now;
        m_waited = false;
        // m_motion.exact is about how the frame was drawn, which `m_full_work` above learns from.
        m_shown = { .cost = moving_cost(),
                    .whole = m_rung == best_rung(),
                    .close = m_motion.exact && m_rung == best_rung() && m_presenter.traits().close_colors,
                    .exact = m_motion.exact && m_presenter.traits().moving_is_exact };

        log(now, "work", work.value_or(Seconds(0)).count() * 1e3, m_drew / 1e6, 1.0 / apart.count());
        const Governor::State state = speed();
        log(now, "frame", rung(m_rung).look, static_cast<double>(bytes) / 1e3, state.queue * 1e3);
        log(now, "model", state.rate / 1e6, state.fixed * 1e3, state.round_trip * 1e3);
    }

    // ---- The resting picture

    std::optional<FrameSender::Clock::time_point> FrameSender::rest_deadline() const
    {
        if (m_open)
        {
            return m_governor ? m_governor->next_piece() : m_rest_at;
        }
        if (!m_any || m_shown.exact)
        {
            return m_free_at;
        }
        if (m_governor && !m_governor->knows_speed() && !m_governor->deaf())
        {
            return std::max(m_rest_at, m_moved + UNKNOWN_SPEED);
        }
        return m_rest_at;
    }

    // Samples along a pixel's side for a picture at a rung: no more in all than the exact one has.
    uint32_t FrameSender::step_factor(int index, const Picture &picture) const
    {
        if (picture.fixed || !picture.any_factor)
        {
            return picture.supersample;
        }
        const double most = picture.supersample / std::sqrt(rung(index).pixels);
        return static_cast<uint32_t>(
            std::clamp(most * SLACK, 1.0, static_cast<double>(std::max(MOST_FACTOR, picture.supersample)))
        );
    }

    bool FrameSender::close_will_do() const
    {
        const Traits traits = m_presenter.traits();
        return traits.close_colors && m_governor &&
               link_time(m_governor->full_bytes() * traits.exact_cost) > EXACT_WAIT;
    }

    FrameSender::Step FrameSender::rest_step(const Picture &picture) const
    {
        Step exact{ .rung = best_rung(), .supersample = picture.supersample, .exact = true, .colors = {} };
        if (!m_governor)
        {
            return exact;
        }
        const double full = m_governor->full_bytes();
        const Traits traits = m_presenter.traits();
        const bool rounded = close_will_do();
        if (rounded)
        {
            exact.colors = Colors::Close;
        }
        const double all = link_time(full * (rounded ? 1.0 : traits.exact_cost));
        if (m_shown.whole)
        {
            return exact;
        }
        if (all <= (m_governor->at_least() ? traits.rest_unsure : SHORT_WAIT))
        {
            return exact;
        }
        const auto step = [&](int index)
        { return Step{ .rung = index, .supersample = step_factor(index, picture), .colors = {} }; };
        const bool few = traits.few_colors >= WORTH * m_shown.cost;
        const Step last =
            few ? Step{ .rung = best_rung(), .supersample = picture.supersample, .colors = Colors::Few } : exact;
        if (few && link_time(full * traits.few_colors) <= STEP_WAIT)
        {
            return last;
        }
        for (int index = best_rung() - 1; index >= 0 && rung(index).cost >= WORTH * m_shown.cost; index--)
        {
            // It looks better than a smaller picture of as many bytes.
            if (few && rung(index).cost >= traits.few_colors)
            {
                continue;
            }
            if (link_time(full * rung(index).cost) <= STEP_WAIT)
            {
                return step(index);
            }
        }
        for (int index = 0; index < best_rung(); index++)
        {
            if (rung(index).cost >= traits.rest_growth * m_shown.cost)
            {
                return rung(index).cost <= SMALL_SHARE ? step(index) : last;
            }
        }
        return last;
    }

    std::optional<FrameSender::Render> FrameSender::next_rest(Clock::time_point now, const Picture &picture)
    {
        if (m_open || m_shown.exact)
        {
            return std::nullopt;
        }
        follow(picture);
        if (m_shown.close && close_will_do())
        {
            m_shown.exact = true;
            return std::nullopt;
        }
        m_step = rest_step(picture);
        if (m_step.rung == best_rung() && !m_waited && m_full_work && *m_full_work > SLOW_DRAWING)
        {
            m_waited = true;
            const Clock::duration wait = ticks(std::min(SLOW_REST * *m_full_work, SLOW_REST_MOST));
            m_rest_after = now + wait;
            const double on_link = link_time(m_governor ? m_governor->full_bytes() : 0.0);
            if (m_shown.whole || m_most == 1 || !picture.any_factor || on_link > CHEAP)
            {
                m_rest_at = m_moved + wait;
                return std::nullopt;
            }
            m_step = { .rung = best_rung(), .supersample = 1, .exact = false, .colors = {} };
        }
        return Render{ m_presenter.motion_size(m_step.rung, picture.area, picture.cell), m_step.supersample };
    }

    void FrameSender::encode_resting(const render::Image &image, const Picture &picture, std::optional<Seconds> drawing)
    {
        if ((m_step.exact || m_step.colors == Colors::Few) && drawing)
        {
            m_full_work = drawing;
        }
        m_picture.clear();
        m_sent = 0;
        m_presenter.set_rung(m_step.rung, true);
        if (m_step.colors)
        {
            m_presenter.set_colors(*m_step.colors);
        }
        m_presenter.encode(image, picture.area, picture.cell, m_picture);
        const EncodeStats &stats = m_presenter.stats();
        m_load = 1.0 + (static_cast<double>(stats.extra_load) / static_cast<double>(std::max<size_t>(stats.bytes, 1)));
        m_open = true;
    }

    FrameSender::Write FrameSender::next_part(Clock::time_point now)
    {
        if (!m_open)
        {
            return {};
        }
        size_t end = m_picture.size();
        const bool at_once =
            !m_governor || end == 0 ||
            (m_sent == 0 && m_governor->knows_speed() && link_time(m_load * static_cast<double>(end)) < ONE_PART);
        if (!at_once)
        {
            const size_t most = m_governor->piece(now);
            if (most == 0)
            {
                return {};
            }
            const auto room = static_cast<size_t>(std::ceil(static_cast<double>(most) / m_load));
            end = std::min(end, m_sent + room);
        }
        if (m_part_limit > 0)
        {
            end = std::min(end, m_sent + m_part_limit);
        }
        if (end < m_picture.size())
        {
            size_t room = end - m_sent;
            end = m_presenter.cut(m_picture, end);
            // The next place can be too far behind the limit, so look for one before it.
            while (m_part_limit > 0 && end - m_sent > m_part_limit && room > 1)
            {
                room -= std::min(room - 1, std::max(end - m_sent - m_part_limit, m_part_limit / 8));
                end = m_presenter.cut(m_picture, m_sent + room);
            }
        }
        const bool last = end == m_picture.size();
        const bool alone = m_sent == 0 && last;
        const size_t bytes = end - m_sent;
        m_part.clear();
        m_part.swap(m_closing);
        m_presenter.append_part(m_part, std::string_view(m_picture).substr(m_sent, bytes), last);
        m_sent = end;
        if (last)
        {
            m_open = false;
            const double cost = m_step.colors == Colors::Few ? m_presenter.traits().few_colors : rung(m_step.rung).cost;
            // By now the speed is known better, so after close colors exact ones may still follow.
            const bool rounded = m_step.exact && m_step.colors == Colors::Close;
            m_shown = {
                .cost = cost, .whole = m_step.rung == best_rung(), .close = rounded, .exact = m_step.exact && !rounded
            };
            m_rest_at = now;
        }
        else if (!m_governor)
        {
            m_rest_at = now + PART_GAP;
        }

        // A part of a picture is no update of its own.
        m_after.clear();
        if (m_governor && bytes > 0)
        {
            std::string &questions = alone ? m_after : m_part;
            Governor &governor = *m_governor;
            questions += behind();
            governor.sent_piece(now, static_cast<size_t>(m_load * static_cast<double>(bytes)), last);
            append_fence(governor, now, last, questions);
            if (last)
            {
                m_rest_at = governor.next_piece();
            }
            const Governor::State state = speed();
            log(now, "piece", static_cast<double>(bytes) / 1e3, state.queue * 1e3, state.rate / 1e6);
        }
        if (m_flight)
        {
            m_after += behind();
            m_flight->sent(now);
        }
        if (last)
        {
            keep_memory(now);
            m_rest_at = std::max(m_rest_at, m_rest_after);
            log(now,
                m_shown.exact                  ? "sharp"
                : m_shown.close                ? "close"
                : m_step.colors == Colors::Few ? "few"
                                               : "step",
                rung(m_step.rung).look, static_cast<double>(end) / 1e3);
        }
        return alone ? Write{ .update = m_part, .after = m_after } : Write{ .update = {}, .after = m_part };
    }

    void FrameSender::keep_memory(Clock::time_point now)
    {
        if (m_presenter.traits().keeps_memory)
        {
            m_free_at = now + MEMORY_REST;
        }
    }

    void FrameSender::free_memory(Clock::time_point now)
    {
        if (m_free_at && now >= *m_free_at)
        {
            m_presenter.release_memory();
            m_free_at.reset();
        }
    }

    void FrameSender::restart_rest(Clock::time_point now)
    {
        if (!m_any)
        {
            return;
        }
        if (m_open)
        {
            m_presenter.abandon(m_closing);
            m_open = false;
        }
        // Over a slow link the new picture starts with a rougher one again.
        m_shown.cost = std::min(m_shown.cost, SMALL_SHARE);
        m_shown.close = false;
        m_shown.exact = false;
        m_rest_at = now;
    }

    void FrameSender::close(std::string &out)
    {
        if (m_open)
        {
            m_presenter.abandon(m_closing);
            m_open = false;
        }
        out += m_closing;
        m_closing.clear();
    }

    // ---- Answers

    void
    FrameSender::append_fence(Governor &governor, Clock::time_point now, bool behind_last_piece, std::string &out) const
    {
        if (const std::optional<Fence> fence = governor.wants_fence(now, behind_last_piece))
        {
            out += m_options.carrier;
            out += *fence == Fence::DeviceAttributes ? DEVICE_ATTRIBUTES : SECONDARY_DEVICE_ATTRIBUTES;
            governor.sent_fence(now);
            log(now, "fence", governor.deaf() ? 1.0 : 0.0);
        }
    }

    void FrameSender::answered(Answer answer, Clock::time_point at)
    {
        const Answer asked =
            m_options.question == Question::DeviceAttributes ? Answer::DeviceAttributes : Answer::Status;
        if (m_flight && answer == asked)
        {
            m_flight->answered(at);
            log(at, "ack", m_flight->cost().value_or(Seconds(0)).count() * 1e3);
        }
        if (!m_governor)
        {
            return;
        }
        if (answer == asked)
        {
            m_governor->answered(at);
        }
        else if (answer != Answer::Status)
        {
            m_governor->fence_answered(
                at, answer == Answer::DeviceAttributes ? Fence::DeviceAttributes : Fence::SecondaryDeviceAttributes
            );
        }
        const Governor::State state = speed();
        log(at, "ack", state.queue * 1e3, state.rate / 1e6, state.fixed * 1e3);
    }

    void FrameSender::forget_answers()
    {
        if (m_governor)
        {
            m_governor->forget_answers();
        }
        if (m_flight)
        {
            m_flight->forget();
        }
    }

    bool FrameSender::waiting() const
    {
        return m_governor ? m_governor->waiting() : m_flight && m_flight->waiting();
    }

    FrameSender::Final FrameSender::final_question() const
    {
        const bool fenced = m_governor && m_governor->fence_open();
        if (!m_governor || m_options.question == Question::DeviceAttributes)
        {
            return { .answer = Answer::SecondaryDeviceAttributes, .count = fenced ? 2 : 1 };
        }
        const bool primary = m_governor->fence() == Fence::DeviceAttributes;
        return { .answer = primary == fenced ? Answer::SecondaryDeviceAttributes : Answer::DeviceAttributes };
    }

    Governor::State FrameSender::speed() const
    {
        return m_governor ? m_governor->state() : Governor::State{};
    }

    std::optional<int> FrameSender::quality() const
    {
        if (!m_any || m_rung == best_rung())
        {
            return std::nullopt;
        }
        return static_cast<int>(std::lround(rung(m_rung).look * 100.0));
    }

    void FrameSender::log(Clock::time_point now, const char *what, double a, double b, double c) const
    {
        if (m_options.log != nullptr)
        {
            std::fprintf(m_options.log, "%.4f %s %.4f %.4f %.4f\n", Seconds(now - m_origin).count(), what, a, b, c);
            // A write to a busy disk can hold a frame up for 50 ms, so not after every line.
            if (now - m_flushed > std::chrono::seconds(1))
            {
                std::fflush(m_options.log);
                m_flushed = now;
            }
        }
    }
} // namespace output

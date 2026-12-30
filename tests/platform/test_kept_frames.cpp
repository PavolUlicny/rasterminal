#include "src/platform/kept_frames.h"
#include "src/platform/shared_memory.h"

#include "tests/test.h"

#ifdef __linux__

#include <algorithm>
#include <cstddef>
#include <cstring>
#include <fcntl.h>
#include <filesystem>
#include <span>
#include <string>
#include <sys/file.h>
#include <sys/mman.h>
#include <sys/wait.h>
#include <unistd.h>
#include <vector>

namespace
{
    constexpr size_t SIZE = 5000;

    void require_kept_memory()
    {
        platform::KeptFrames frames;
        if (frames.acquire(SIZE).empty() || frames.publish() == nullptr)
        {
            SKIP("no kept shared memory");
        }
    }

    // What this process has in /dev/shm.
    std::vector<std::string> names()
    {
        std::vector<std::string> found;
        const std::string prefix = "rasterminal-" + std::to_string(getpid()) + "-";
        for (const auto &entry : std::filesystem::directory_iterator("/dev/shm"))
        {
            const std::string name = entry.path().filename();
            if (name.starts_with(prefix))
            {
                found.push_back(name);
            }
        }
        std::ranges::sort(found);
        return found;
    }

    // Sends a frame of one repeated byte. The memory it went into tells objects apart.
    std::string send(platform::KeptFrames &frames, char fill, size_t size = SIZE, const unsigned char **where = nullptr)
    {
        const std::span<unsigned char> memory = frames.acquire(size);
        ASSERT_EQ(memory.size(), size);
        std::memset(memory.data(), fill, memory.size());
        if (where != nullptr)
        {
            *where = memory.data();
        }
        const char *name = frames.publish();
        ASSERT_TRUE(name != nullptr);
        return name;
    }

    // Takes a frame as terminals do: open, unlink, read.
    std::string take(const std::string &name)
    {
        const int fd = shm_open(name.c_str(), O_RDONLY, 0);
        if (fd < 0)
        {
            return {};
        }
        shm_unlink(name.c_str());
        std::string got(SIZE * 2, '\0');
        const ssize_t count = read(fd, got.data(), got.size());
        close(fd);
        got.resize(static_cast<size_t>(std::max<ssize_t>(count, 0)));
        return got;
    }
} // namespace

TEST(kept_frames, memory_is_used_again_once_a_later_frame_was_opened)
{
    require_kept_memory();
    platform::KeptFrames frames;
    std::vector<const unsigned char *> seen;
    for (int i = 0; i < 20; i++)
    {
        const unsigned char *where = nullptr;
        const std::string name = send(frames, static_cast<char>('a' + i), SIZE, &where);
        // The one opened last can still be read, so it is never the next one.
        ASSERT_TRUE(seen.empty() || where != seen.back());
        seen.push_back(where);
        ASSERT_TRUE(take(name) == std::string(SIZE, static_cast<char>('a' + i)));
    }
    std::ranges::sort(seen);
    const auto repeated = std::ranges::unique(seen);
    ASSERT_TRUE(seen.size() - repeated.size() <= 3);
}

TEST(kept_frames, a_terminal_that_lags_loses_its_oldest_frame)
{
    require_kept_memory();
    platform::KeptFrames frames;
    std::vector<std::string> sent;
    sent.reserve(6);
    for (int i = 0; i < 6; i++)
    {
        sent.push_back(send(frames, static_cast<char>('a' + i)));
    }
    ASSERT_TRUE(take(sent[0]).empty());
    ASSERT_TRUE(take(sent[1]).empty());
    for (int i = 2; i < 6; i++)
    {
        ASSERT_TRUE(take(sent[static_cast<size_t>(i)]) == std::string(SIZE, static_cast<char>('a' + i)));
    }
}

// Never through the same object, whose pages the terminal may still read.
TEST(kept_frames, another_size_takes_another_object)
{
    require_kept_memory();
    platform::KeptFrames frames;
    const std::string small = send(frames, 'a', SIZE / 2);
    const int fd = shm_open(small.c_str(), O_RDONLY, 0);
    ASSERT_TRUE(fd >= 0);
    shm_unlink(small.c_str());
    for (int i = 0; i < 8; i++)
    {
        ASSERT_EQ(take(send(frames, 'b', SIZE + static_cast<size_t>(i % 2))).size(), SIZE + static_cast<size_t>(i % 2));
    }
    std::string got(SIZE, '\0');
    ASSERT_EQ(read(fd, got.data(), got.size()), static_cast<ssize_t>(SIZE / 2));
    got.resize(SIZE / 2);
    ASSERT_TRUE(got == std::string(SIZE / 2, 'a'));
    close(fd);
}

TEST(kept_frames, nothing_is_left_behind)
{
    require_kept_memory();
    {
        platform::KeptFrames frames;
        for (int i = 0; i < 11; i++)
        {
            const std::string name = send(frames, 'x');
            if (i % 3 == 0)
            {
                (void)take(name);
            }
        }
        // A frame sent and not read outlives the memory it came from.
        const std::string last = send(frames, 'y');
        frames.release();
        ASSERT_TRUE(take(last) == std::string(SIZE, 'y'));
        (void)send(frames, 'z');
        ASSERT_FALSE(names().empty());
    }
    ASSERT_TRUE(names().empty());
}

// systemd-logind removes a user's shared memory at the end of a login session.
TEST(kept_frames, a_lost_name_is_an_error_once)
{
    require_kept_memory();
    platform::KeptFrames frames;
    (void)frames.acquire(SIZE);
    for (const std::string &name : names())
    {
        shm_unlink(('/' + name).c_str());
    }
    ASSERT_TRUE(frames.publish() == nullptr);
    ASSERT_TRUE(take(send(frames, 'x')) == std::string(SIZE, 'x'));
}

TEST(kept_frames, an_exit_leaves_the_object_of_another_container)
{
    require_kept_memory();
    // A new process, since the names of this one were all used before.
    const pid_t child = fork();
    if (child == 0)
    {
        const std::string taken = "/rasterminal-" + std::to_string(getpid()) + "-k0";
        // The lock keeps it from the sweep, as it does while its viewer runs.
        const bool locked = flock(shm_open(taken.c_str(), O_CREAT | O_EXCL | O_RDWR, 0600), LOCK_EX) == 0;
        const bool failed = platform::KeptFrames().acquire(SIZE).empty();
        platform::unlink_remembered_shm();
        const bool stayed = shm_unlink(taken.c_str()) == 0;
        _exit(locked && failed && stayed ? 0 : 1);
    }
    int status = -1;
    ASSERT_EQ(waitpid(child, &status, 0), child);
    ASSERT_EQ(status, 0);
}

TEST(kept_frames, a_new_viewer_removes_what_a_killed_one_left)
{
    require_kept_memory();
    const pid_t killed = fork();
    if (killed == 0)
    {
        platform::KeptFrames frames;
        const bool sent = !frames.acquire(SIZE).empty() && frames.publish() != nullptr;
        _exit(sent ? 0 : 1); // without the destructor, as after SIGKILL
    }
    int status = -1;
    ASSERT_EQ(waitpid(killed, &status, 0), killed);
    ASSERT_EQ(status, 0);
    const std::string prefix = "/dev/shm/rasterminal-" + std::to_string(killed) + "-";
    // Frames without kept memory hold no lock, so their names say nothing about who uses them.
    const std::string other = "/rasterminal-" + std::to_string(killed) + "-0";
    const std::string named = "/rasterminal-my-k" + std::to_string(killed);
    for (const std::string &name : { other, named })
    {
        const int fd = shm_open(name.c_str(), O_CREAT | O_RDWR, 0600);
        ASSERT_TRUE(fd >= 0);
        close(fd);
    }

    // One that still runs keeps its own.
    platform::KeptFrames running;
    const std::string sent = send(running, 'x');
    const platform::KeptFrames another;
    const bool others_stay = shm_unlink(other.c_str()) == 0 && shm_unlink(named.c_str()) == 0;
    ASSERT_TRUE(others_stay);
    ASSERT_FALSE(std::filesystem::exists(prefix + "k0"));
    ASSERT_FALSE(std::filesystem::exists(prefix + "f1"));
    ASSERT_TRUE(take(sent) == std::string(SIZE, 'x'));
}

#else

// A new object for every frame then, by the caller.
TEST(kept_frames, only_linux_has_them)
{
    platform::KeptFrames frames;
    ASSERT_TRUE(frames.acquire(100).empty());
    ASSERT_TRUE(frames.publish() == nullptr);
}

#endif

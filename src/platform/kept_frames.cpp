#include "src/platform/kept_frames.h"

#ifdef __linux__

#include "src/platform/shared_memory.h"

#include <algorithm>
#include <cerrno>
#include <cstddef>
#include <cstdint>
#include <dirent.h>
#include <fcntl.h>
#include <numeric>
#include <span>
#include <string>
#include <string_view>
#include <sys/file.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <sys/types.h>
#include <unistd.h>
#include <utility>

namespace platform
{
    namespace
    {
        constexpr std::string_view PREFIX = "rasterminal-";
        constexpr char KEPT = 'k';
        constexpr char SENT = 'f';

        std::string object_name(char kind, uint64_t number)
        {
            return '/' + std::string(PREFIX) + std::to_string(process_id()) + '-' + kind + std::to_string(number);
        }

        // Where glibc and musl keep a shared-memory object.
        std::string object_path(const std::string &name)
        {
            return "/dev/shm" + name;
        }

        // Whether object_name can have made the name. The one-pixel question and the frames without
        // kept memory have no such letter, and nothing marks those as in use.
        bool ours(std::string_view name)
        {
            if (!name.starts_with(PREFIX))
            {
                return false;
            }
            name.remove_prefix(PREFIX.size());
            const auto is_number = [](std::string_view text)
            { return !text.empty() && std::ranges::all_of(text, [](char c) { return c >= '0' && c <= '9'; }); };
            const size_t dash = name.find('-');
            return dash != std::string_view::npos && dash + 1 < name.size() && is_number(name.substr(0, dash)) &&
                   (name[dash + 1] == KEPT || name[dash + 1] == SENT) && is_number(name.substr(dash + 2));
        }

        // A viewer that runs holds a lock on each of its objects, also as seen from another container that
        // shares /dev/shm.
        void sweep()
        {
            const int directory = open("/dev/shm", O_RDONLY | O_DIRECTORY | O_CLOEXEC);
            if (directory < 0)
            {
                return;
            }
            DIR *dir = fdopendir(directory); // which closes it
            if (dir == nullptr)
            {
                ::close(directory);
                return;
            }
            // NOLINTNEXTLINE(concurrency-mt-unsafe): nothing else reads this stream
            while (const dirent *entry = readdir(dir))
            {
                if (!ours(entry->d_name))
                {
                    continue;
                }
                const int fd = openat(directory, entry->d_name, O_RDWR | O_NOFOLLOW | O_CLOEXEC | O_NONBLOCK);
                if (fd < 0)
                {
                    continue;
                }
                struct stat info = {};
                if (fstat(fd, &info) == 0 && S_ISREG(info.st_mode) && info.st_uid == geteuid() &&
                    flock(fd, LOCK_EX | LOCK_NB) == 0)
                {
                    unlinkat(directory, entry->d_name, 0);
                }
                ::close(fd);
            }
            closedir(dir);
        }
    } // namespace

    KeptFrames::KeptFrames()
    {
        sweep();
    }

    std::span<unsigned char> KeptFrames::acquire(size_t size)
    {
        m_acquired = nullptr;
        // Terminals read frames in order, so one that has opened a frame is done with all older ones. Not
        // with that one: kitty 0.32 unlinks an object before it reads it.
        const uint64_t opened = std::transform_reduce(
            m_objects.begin(), m_objects.end(), uint64_t{ 0 }, [](uint64_t a, uint64_t b) { return std::max(a, b); },
            [](const Object &object) { return unread(object) ? 0 : object.frame; }
        );
        // The one unused for longest.
        Object *oldest = nullptr;
        for (Object &object : m_objects)
        {
            const bool unused = object.fd < 0;
            const bool reusable = !unused && object.frame < opened;
            if (reusable && (oldest == nullptr || object.frame < oldest->frame))
            {
                oldest = &object;
            }
        }
        if (oldest == nullptr)
        {
            // A new one, or the terminal lags and its oldest frame is given up.
            oldest = std::ranges::min_element(
                m_objects, {}, [](const Object &object) { return object.fd < 0 ? 0 : object.frame; }
            );
            drop(*oldest);
        }
        Object &object = *oldest;
        if (object.memory.size() != size)
        {
            // Never cut or grown in place: the terminal may still read the pages.
            drop(object);
            if (!make(object, object_name(KEPT, static_cast<uint64_t>(&object - m_objects.data())), size))
            {
                drop(object);
                return {};
            }
        }
        m_acquired = &object;
        return object.memory;
    }

    const char *KeptFrames::publish()
    {
        if (m_acquired == nullptr)
        {
            return nullptr;
        }
        Object &object = *std::exchange(m_acquired, nullptr);
        object.frame = ++m_frames;
        object.sent = object_name(SENT, m_frames % LINKS);
        detail::remember_shm_name(object.sent.c_str());
        const std::string path = object_path(object.sent);
        unlink(path.c_str());
        if (link(object_path(object.kept).c_str(), path.c_str()) != 0)
        {
            // Something took the private name, as systemd-logind does at the end of a login session, or
            // hard links are refused.
            drop(object);
            return nullptr;
        }
        return object.sent.c_str();
    }

    // The lock on a frame the terminal has not read yet goes too. A viewer that starts in that moment
    // removes it, and one picture is missing.
    void KeptFrames::release()
    {
        for (Object &object : m_objects)
        {
            object.sent.clear();
            drop(object);
        }
    }

    void KeptFrames::clear()
    {
        release();
        // Also those of memory that was given back before the terminal read them.
        for (uint64_t number = 0; m_frames > 0 && number < LINKS; number++)
        {
            shm_unlink(object_name(SENT, number).c_str());
        }
    }

    bool KeptFrames::unread(const Object &object)
    {
        struct stat info = {};
        return object.fd >= 0 && fstat(object.fd, &info) == 0 && info.st_nlink > 1;
    }

    bool KeptFrames::make(Object &object, std::string name, size_t size)
    {
        // The second time when another viewer's sweep took the object before it was locked.
        for (int tries = 0; tries < 3 && object.fd < 0; tries++)
        {
            // An object of that name belongs to a viewer in another container with the same process id.
            object.fd = shm_open(name.c_str(), O_CREAT | O_EXCL | O_RDWR, 0600);
            if (object.fd < 0)
            {
                return false;
            }
            detail::remember_shm_name(name.c_str()); // only now, since a signal removes what is remembered
            while (flock(object.fd, LOCK_EX) != 0 && errno == EINTR)
            {
            }
            struct stat info = {};
            if (fstat(object.fd, &info) != 0 || info.st_nlink == 0)
            {
                ::close(std::exchange(object.fd, -1));
            }
        }
        if (object.fd < 0)
        {
            return false;
        }
        object.kept = std::move(name);
        // Without this a full /dev/shm would end the process with SIGBUS at the first write.
        int full = EINTR;
        while (full == EINTR)
        {
            full = posix_fallocate(object.fd, 0, static_cast<off_t>(size));
        }
        if (full != 0)
        {
            return false;
        }
        void *memory = mmap(nullptr, size, PROT_READ | PROT_WRITE, MAP_SHARED | MAP_POPULATE, object.fd, 0);
        if (memory == MAP_FAILED)
        {
            return false;
        }
        object.memory = { static_cast<unsigned char *>(memory), size };
        return true;
    }

    void KeptFrames::unmap(Object &object)
    {
        if (!object.memory.empty())
        {
            munmap(object.memory.data(), object.memory.size());
            object.memory = {};
        }
    }

    void KeptFrames::drop(Object &object)
    {
        for (const std::string *name : { &object.sent, &object.kept })
        {
            if (!name->empty())
            {
                shm_unlink(name->c_str());
            }
        }
        unmap(object);
        if (object.fd >= 0)
        {
            ::close(object.fd);
        }
        object = {};
    }
} // namespace platform

#else

#include <cstddef>
#include <span>

namespace platform
{
    KeptFrames::KeptFrames() = default;

    std::span<unsigned char> KeptFrames::acquire(size_t /*size*/)
    {
        return {};
    }

    const char *KeptFrames::publish()
    {
        return nullptr;
    }

    void KeptFrames::release() {}
    void KeptFrames::clear() {}
} // namespace platform

#endif

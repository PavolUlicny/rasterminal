#pragma once

#include <cstdint>
#include <cstdio>

#ifdef _WIN32
#include <fcntl.h>
#include <io.h>
#endif

namespace platform
{
    // Return the stream size at EOF, or -1 on failure.
    inline int64_t file_size(std::FILE *f)
    {
#ifdef _WIN32
        if (_fseeki64(f, 0, SEEK_END) != 0)
        {
            return -1;
        }
        return _ftelli64(f);
#else
        static_assert(sizeof(off_t) == 8, "64-bit off_t required; build with -D_FILE_OFFSET_BITS=64");
        if (fseeko(f, 0, SEEK_END) != 0)
        {
            return -1;
        }
        return ftello(f);
#endif
    }

    // Move to `offset` from the start; false on failure.
    inline bool seek(std::FILE *f, uint64_t offset)
    {
#ifdef _WIN32
        return offset <= static_cast<uint64_t>(INT64_MAX) && _fseeki64(f, static_cast<int64_t>(offset), SEEK_SET) == 0;
#else
        return offset <= static_cast<uint64_t>(INT64_MAX) && fseeko(f, static_cast<off_t>(offset), SEEK_SET) == 0;
#endif
    }

    // Stops Windows from turning "\n" into "\r\n" in the bytes written to `f`. Other systems
    // have no text mode.
    inline bool set_binary_mode(std::FILE *f)
    {
#ifdef _WIN32
        return _setmode(_fileno(f), _O_BINARY) != -1;
#else
        (void)f;
        return true;
#endif
    }

    // The path that discards whatever is written to it.
    constexpr const char *null_device_path() noexcept
    {
#ifdef _WIN32
        return "NUL";
#else
        return "/dev/null";
#endif
    }

} // namespace platform

#pragma once

// Shared-memory objects that keep their memory after a terminal has read and unlinked them. Making
// fresh memory for every frame costs both sides more than the copy. Only on Linux: elsewhere an object
// that lost its name cannot get another one.

#include <array>
#include <cstddef>
#include <cstdint>
#include <span>
#include <string>

namespace platform
{
    // Each object has a private name and gets a second one, a hard link, for each frame. The terminal
    // unlinks that one, as it does for an object of its own. One per process: the names carry only the
    // process id.
    class KeptFrames
    {
      public:
        // Removes what viewers that were killed left behind.
        KeptFrames();
        ~KeptFrames() { clear(); }

        KeptFrames(const KeptFrames &) = delete;
        KeptFrames &operator=(const KeptFrames &) = delete;
        KeptFrames(KeptFrames &&) = delete;
        KeptFrames &operator=(KeptFrames &&) = delete;

        // Memory for a frame of `size` bytes which no terminal reads any more. Empty when there is none
        // to be had.
        [[nodiscard]] std::span<unsigned char> acquire(size_t size);
        // The name to send for the memory acquired last. Null when it cannot get one; then that memory
        // is gone too.
        [[nodiscard]] const char *publish();
        // Gives the memory back. A frame that was sent and not read yet stays readable.
        void release();
        // The same without that.
        void clear();

      private:
        static constexpr size_t OBJECTS = 4;
        // A terminal that lags can have as many frames to read.
        static constexpr size_t LINKS = 8;

        struct Object
        {
            std::span<unsigned char> memory;
            int fd = -1;
            uint64_t frame = 0; // the last one sent from it, 0: none
            std::string kept;   // the names
            std::string sent;
        };

        [[nodiscard]] static bool unread(const Object &object);
        [[nodiscard]] static bool make(Object &object, std::string name, size_t size);
        static void unmap(Object &object);
        static void drop(Object &object);

        std::array<Object, OBJECTS> m_objects;
        Object *m_acquired = nullptr;
        uint64_t m_frames = 0;
    };
} // namespace platform

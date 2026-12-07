#pragma once

#include <cstddef>
#include <cstdint>
#include <memory>

namespace output::detail
{
    // Grow-only staging that is left uninitialized, since every user overwrites what it reads.
    // Capacity persists across frames.
    class ByteBuffer
    {
      public:
        uint8_t *reserve(size_t need)
        {
            if (need > m_capacity)
            {
                // make_unique would zero the bytes the caller is about to overwrite.
                // NOLINTNEXTLINE(modernize-make-unique,cppcoreguidelines-owning-memory)
                m_data.reset(new uint8_t[need]);
                m_capacity = need;
            }
            return m_data.get();
        }

        [[nodiscard]] uint8_t *data() const noexcept { return m_data.get(); }

      private:
        std::unique_ptr<uint8_t[]> m_data;
        size_t m_capacity = 0;
    };
} // namespace output::detail

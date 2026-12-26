#pragma once

#include <chrono>
#include <cstddef>
#include <cstdint>
#include <string>

namespace output::detail
{
    // Decimal digits of v into buf (at least 10 bytes); returns the count.
    inline size_t write_uint(char *buf, uint32_t v) noexcept
    {
        char tmp[10];
        size_t n = 0;
        tmp[n++] = static_cast<char>('0' + (v % 10u));
        for (v /= 10u; v != 0; v /= 10u)
        {
            tmp[n++] = static_cast<char>('0' + (v % 10u));
        }
        for (size_t i = 0; i < n; i++)
        {
            buf[i] = tmp[n - 1 - i];
        }
        return n;
    }

    inline void append_uint(std::string &out, uint32_t v)
    {
        char buf[10];
        out.append(buf, write_uint(buf, v));
    }

    // CUP: moves the cursor to a 1-based row and column.
    inline void append_cursor_position(std::string &out, uint32_t row, uint32_t col)
    {
        char tmp[24];
        tmp[0] = '\033';
        tmp[1] = '[';
        size_t n = 2;
        n += write_uint(tmp + n, row);
        tmp[n++] = ';';
        n += write_uint(tmp + n, col);
        tmp[n++] = 'H';
        out.append(tmp, n);
    }

    [[nodiscard]] inline double elapsed_ms(std::chrono::steady_clock::time_point start) noexcept
    {
        return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start).count();
    }
} // namespace output::detail

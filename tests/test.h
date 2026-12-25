#pragma once

// Test registry. TEST cases self-register; assertion macros throw so run_tests() can abort one
// case, report it, and continue.

#include <cmath>
#include <cstdio>
#include <stdexcept>
#include <string>
#include <string_view>
#include <type_traits>

// Portable fd helpers (used across several test files for stdio capture)
#ifdef _WIN32
#include <fcntl.h>
#include <io.h>
static inline int test_dup(int fd)
{
    return _dup(fd);
}
static inline int test_dup2(int fd, int dst)
{
    return _dup2(fd, dst);
}
static inline void test_close(int fd)
{
    _close(fd);
}
static inline int test_devnull()
{
    return _open("nul", _O_WRONLY);
}
static inline int test_fileno(std::FILE *f)
{
    return _fileno(f);
}
static inline int test_seek(int fd, long offset, int whence)
{
    return _lseek(fd, offset, whence);
}
static const int TEST_STDOUT = 1;
static const int TEST_STDERR = 2;
#else
#include <fcntl.h>
#include <unistd.h>
static inline int test_dup(int fd)
{
    return dup(fd);
}
static inline int test_dup2(int fd, int dst)
{
    return dup2(fd, dst);
}
static inline void test_close(int fd)
{
    close(fd);
}
static inline int test_devnull()
{
    return open("/dev/null", O_WRONLY);
}
static inline int test_seek(int fd, long offset, int whence)
{
    return static_cast<int>(lseek(fd, offset, whence));
}
static inline int test_fileno(std::FILE *f)
{
    return fileno(f);
}
static const int TEST_STDOUT = STDOUT_FILENO;
static const int TEST_STDERR = STDERR_FILENO;
#endif

namespace testing
{
    struct Registrar
    {
        Registrar(const char *suite, const char *name, void (*fn)());
    };

    class AssertionError : public std::runtime_error
    {
      public:
        explicit AssertionError(const std::string &msg) : std::runtime_error(msg) {}
    };

    // Thrown by SKIP: the case cannot run on this machine, for the reason given.
    class Skipped : public std::runtime_error
    {
      public:
        explicit Skipped(const std::string &reason) : std::runtime_error(reason) {}
    };

    // Stringify a value for assertion messages; enum classes print as their
    // underlying integer (std::to_string cannot take them directly).
    template <typename T> inline std::string assert_str(const T &v)
    {
        if constexpr (std::is_convertible_v<const T &, std::string_view>)
        {
            return '"' + std::string(std::string_view(v)) + '"';
        }
        else if constexpr (std::is_enum_v<T>)
        {
            return std::to_string(static_cast<long long>(v));
        }
        else
        {
            return std::to_string(v);
        }
    }

    inline bool within_tolerance(double a, double b, double eps, double &difference)
    {
        difference = std::fabs(a - b);
        return difference <= eps;
    }

    // The failure paths stay out of line: the suite has thousands of assertions, and each would
    // otherwise compile its message's string code into the test.
    [[noreturn, gnu::cold, gnu::noinline]] void fail(const char *file, int line, const char *message);
    [[noreturn, gnu::cold, gnu::noinline]] void fail(const char *file, int line, const std::string &message);

    template <typename A, typename B>
    [[noreturn, gnu::cold, gnu::noinline]] void
    fail_equal(const char *file, int line, const char *what, const A &a, const B &b)
    {
        static_assert(!std::is_pointer_v<A> || !std::is_pointer_v<B>, "== compares two C strings by address");
        fail(file, line, std::string(what) + assert_str(a) + " != " + assert_str(b));
    }

    template <typename A, typename B>
    [[noreturn, gnu::cold, gnu::noinline]] void
    fail_near(const char *file, int line, const char *what, const A &a, const B &b, double difference)
    {
        fail(
            file, line,
            std::string(what) + std::to_string(a) + " - " + std::to_string(b) + "| = " + std::to_string(difference)
        );
    }

    // Runs the cases whose suite.name starts with one of the arguments, or every case without
    // arguments. --list prints the names instead. An argument that selects nothing is an error.
    int run_tests(int argc, char *argv[]);
} // namespace testing

#define TEST(suite, name)                                                                                              \
    static void test_##suite##_##name();                                                                               \
    static const testing::Registrar reg_##suite##_##name(#suite, #name, &test_##suite##_##name);                       \
    static void test_##suite##_##name()

#define SKIP(reason) throw testing::Skipped(reason)

#define ASSERT_FAIL(msg) testing::fail(__FILE__, __LINE__, msg)

#define ASSERT_TRUE(expr)                                                                                              \
    do                                                                                                                 \
    {                                                                                                                  \
        if (!(expr))                                                                                                   \
            ASSERT_FAIL("ASSERT_TRUE(" #expr ") failed");                                                              \
    } while (0)

#define ASSERT_FALSE(expr)                                                                                             \
    do                                                                                                                 \
    {                                                                                                                  \
        if ((expr))                                                                                                    \
            ASSERT_FAIL("ASSERT_FALSE(" #expr ") failed");                                                             \
    } while (0)

// The copies are deliberate: a reference taken from a temporary could dangle.
// NOLINTBEGIN(performance-unnecessary-copy-initialization)
#define ASSERT_EQ(a, b)                                                                                                \
    do                                                                                                                 \
    {                                                                                                                  \
        auto _va = (a);                                                                                                \
        auto _vb = (b);                                                                                                \
        if (!(_va == _vb))                                                                                             \
            testing::fail_equal(__FILE__, __LINE__, "ASSERT_EQ(" #a ", " #b ") failed: ", _va, _vb);                   \
    } while (0)
// NOLINTEND(performance-unnecessary-copy-initialization)

#define ASSERT_NEAR(a, b, eps)                                                                                         \
    do                                                                                                                 \
    {                                                                                                                  \
        auto _va = (a);                                                                                                \
        auto _vb = (b);                                                                                                \
        auto _eps = (eps);                                                                                             \
        double _d;                                                                                                     \
        if (!testing::within_tolerance(                                                                                \
                static_cast<double>(_va), static_cast<double>(_vb), static_cast<double>(_eps), _d                      \
            ))                                                                                                         \
            testing::fail_near(__FILE__, __LINE__, "ASSERT_NEAR(" #a ", " #b ", " #eps ") failed: |", _va, _vb, _d);   \
    } while (0)

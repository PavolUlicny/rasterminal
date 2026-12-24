#pragma once

// Header-only test registry. TEST cases self-register; assertion macros throw so
// run_tests() can abort one case, report it, and continue.

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <vector>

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
    struct TestCase
    {
        const char *suite;
        const char *name;
        void (*fn)();
    };

    inline std::vector<TestCase> &registry()
    {
        static std::vector<TestCase> r;
        return r;
    }

    struct Registrar
    {
        Registrar(const char *suite, const char *name, void (*fn)()) { registry().push_back({ suite, name, fn }); }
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
        if constexpr (std::is_enum_v<T>)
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

    // Runs the cases whose suite.name starts with one of the arguments, or every case without
    // arguments. --list prints the names instead. An argument that selects nothing is an error.
    // --shard=I/N in front runs only each Nth of them, from the Ith on, counted from 0. The cases of a
    // suite cost about the same, so neighbors go to different shards.
    inline int run_tests(int argc, char *argv[])
    {
        std::vector<std::string> prefixes(argv + 1, argv + argc);
        size_t shard = 0;
        size_t shards = 1;
        if (!prefixes.empty() && prefixes[0].starts_with("--shard="))
        {
            const std::string &option = prefixes[0];
            char *end = nullptr;
            shard = std::strtoul(option.c_str() + std::strlen("--shard="), &end, 10);
            shards = *end == '/' ? std::strtoul(end + 1, &end, 10) : 0;
            if (*end != '\0' || shard >= shards)
            {
                std::printf("%s names no shard\n", option.c_str());
                return 1;
            }
            prefixes.erase(prefixes.begin());
        }
        if (prefixes.size() == 1 && prefixes[0] == "--list")
        {
            for (const auto &t : registry())
            {
                std::printf("%s.%s\n", t.suite, t.name);
            }
            return 0;
        }
        std::vector<bool> used(prefixes.size(), false);
        const auto selected = [&](const TestCase &t)
        {
            const std::string name = std::string(t.suite) + "." + t.name;
            bool any = prefixes.empty();
            for (size_t i = 0; i < prefixes.size(); ++i)
            {
                if (name.starts_with(prefixes[i]))
                {
                    used[i] = true;
                    any = true;
                }
            }
            return any;
        };
        int passed = 0, failed = 0, skipped = 0;
        size_t index = 0;
        for (const auto &t : registry())
        {
            if (!selected(t) || index++ % shards != shard)
            {
                continue;
            }
            try
            {
                t.fn();
                std::printf("  \x1b[32mPASS\x1b[0m  %s.%s\n", t.suite, t.name);
                passed++;
            }
            catch (const Skipped &e)
            {
                std::printf("  \x1b[33mSKIP\x1b[0m  %s.%s\n        %s\n", t.suite, t.name, e.what());
                skipped++;
            }
            catch (const AssertionError &e)
            {
                std::printf("  \x1b[31mFAIL\x1b[0m  %s.%s\n        %s\n", t.suite, t.name, e.what());
                failed++;
            }
            catch (const std::exception &e)
            {
                std::printf(
                    "  \x1b[31mFAIL\x1b[0m  %s.%s (unexpected exception)\n        %s\n", t.suite, t.name, e.what()
                );
                failed++;
            }
            // A crash loses what stdout still buffers, and with it the name of the test that crashed.
            std::fflush(stdout);
        }
        std::printf("\n%d passed, %d failed, %d skipped (%zu total)\n", passed, failed, skipped, registry().size());
        for (size_t i = 0; i < prefixes.size(); ++i)
        {
            if (!used[i])
            {
                std::printf("no test starts with %s\n", prefixes[i].c_str());
                failed++;
            }
        }
        return failed == 0 ? 0 : 1;
    }
} // namespace testing

#define TEST(suite, name)                                                                                              \
    static void test_##suite##_##name();                                                                               \
    static const testing::Registrar reg_##suite##_##name(#suite, #name, &test_##suite##_##name);                       \
    static void test_##suite##_##name()

#define SKIP(reason) throw testing::Skipped(reason)

#define ASSERT_FAIL(msg)                                                                                               \
    do                                                                                                                 \
    {                                                                                                                  \
        throw testing::AssertionError(std::string(__FILE__) + ":" + std::to_string(__LINE__) + ": " + (msg));          \
    } while (0)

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

#define ASSERT_EQ(a, b)                                                                                                \
    do                                                                                                                 \
    {                                                                                                                  \
        auto _va = (a);                                                                                                \
        auto _vb = (b);                                                                                                \
        if (!(_va == _vb))                                                                                             \
            ASSERT_FAIL(                                                                                               \
                "ASSERT_EQ(" #a ", " #b ") failed: " + testing::assert_str(_va) + " != " + testing::assert_str(_vb)    \
            );                                                                                                         \
    } while (0)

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
            ASSERT_FAIL(                                                                                               \
                "ASSERT_NEAR(" #a ", " #b ", " #eps ") failed: |" + std::to_string(_va) + " - " +                      \
                std::to_string(_vb) + "| = " + std::to_string(_d)                                                      \
            );                                                                                                         \
    } while (0)

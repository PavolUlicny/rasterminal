#include "tests/test.h"

#include <cstddef>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <string>
#include <vector>

namespace testing
{
    namespace
    {
        struct TestCase
        {
            const char *suite;
            const char *name;
            void (*fn)();
        };

        // Local to a function, because other files' registrars can run before this file's objects exist.
        std::vector<TestCase> &registry()
        {
            static std::vector<TestCase> r;
            return r;
        }
    } // namespace

    Registrar::Registrar(const char *suite, const char *name, void (*fn)())
    {
        registry().push_back({ suite, name, fn });
    }

    void fail(const char *file, int line, const char *message)
    {
        throw AssertionError(std::string(file) + ":" + std::to_string(line) + ": " + message);
    }

    void fail(const char *file, int line, const std::string &message)
    {
        fail(file, line, message.c_str());
    }

    int run_tests(int argc, char *argv[])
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

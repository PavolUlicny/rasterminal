#include "tests/test.h"

#include <cstdlib>
#include <cstring>

#ifdef _WIN32
namespace platform_test
{
    int run_windows_console_control_helper(int argc, char *argv[]);
}
#endif

#ifdef _WIN32
int main(int argc, char *argv[])
{
    if (argc >= 2 && std::strcmp(argv[1], "--windows-console-control-helper") == 0)
    {
        return platform_test::run_windows_console_control_helper(argc, argv);
    }
    return testing::run_tests(argc, argv);
}
#else
int main(int argc, char *argv[])
{
    // The session treats tmux and screen differently, and the suite may run inside either.
    unsetenv("TMUX");                           // NOLINT(concurrency-mt-unsafe): no threads yet
    unsetenv("STY");                            // NOLINT(concurrency-mt-unsafe)
    if (const char *term = std::getenv("TERM"); // NOLINT(concurrency-mt-unsafe)
        term != nullptr && (std::strncmp(term, "screen", 6) == 0 || std::strncmp(term, "tmux", 4) == 0))
    {
        setenv("TERM", "xterm-256color", 1); // NOLINT(concurrency-mt-unsafe)
    }
    return testing::run_tests(argc, argv);
}
#endif

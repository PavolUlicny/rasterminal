#include "tests/test.h"

#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <string>
#include <system_error>

#ifdef _WIN32
#include <process.h>
#else
#include <unistd.h>
#endif

namespace
{
    // The tests use fixed names under the temporary directory, so two runs at once would share files.
    // Each process gets a directory of its own there, and TMPDIR (TMP and TEMP on Windows) names it,
    // which std::filesystem::temp_directory_path() and child processes read.
    class TemporaryDirectory
    {
      public:
        TemporaryDirectory()
        {
#ifdef _WIN32
            const int pid = _getpid();
#else
            const pid_t pid = getpid();
#endif
            const std::string name = "rasterminal_tests_" + std::to_string(pid);
            m_path = std::filesystem::temp_directory_path() / name;
            // A run that crashed may have left the name of a reused process ID.
            for (int n = 1; !std::filesystem::create_directory(m_path); ++n)
            {
                m_path.replace_filename(name + "_" + std::to_string(n));
            }
#ifdef _WIN32
            _wputenv_s(L"TMP", m_path.c_str());
            _wputenv_s(L"TEMP", m_path.c_str());
#else
            setenv("TMPDIR", m_path.c_str(), 1); // NOLINT(concurrency-mt-unsafe): no threads yet
#endif
        }
        ~TemporaryDirectory()
        {
            std::error_code ec;
            std::filesystem::remove_all(m_path, ec);
        }
        TemporaryDirectory(const TemporaryDirectory &) = delete;
        TemporaryDirectory &operator=(const TemporaryDirectory &) = delete;
        TemporaryDirectory(TemporaryDirectory &&) = delete;
        TemporaryDirectory &operator=(TemporaryDirectory &&) = delete;

      private:
        std::filesystem::path m_path;
    };
} // namespace

#ifdef _WIN32
namespace platform_test
{
    int run_windows_console_control_helper(int argc, char *argv[]);
}
#endif

int main(int argc, char *argv[])
{
#ifdef _WIN32
    if (argc >= 2 && std::strcmp(argv[1], "--windows-console-control-helper") == 0)
    {
        return platform_test::run_windows_console_control_helper(argc, argv);
    }
#else
    // The session treats tmux and screen differently, and the suite may run inside either.
    unsetenv("TMUX");                           // NOLINT(concurrency-mt-unsafe): no threads yet
    unsetenv("STY");                            // NOLINT(concurrency-mt-unsafe)
    if (const char *term = std::getenv("TERM"); // NOLINT(concurrency-mt-unsafe)
        term != nullptr && (std::strncmp(term, "screen", 6) == 0 || std::strncmp(term, "tmux", 4) == 0))
    {
        setenv("TERM", "xterm-256color", 1); // NOLINT(concurrency-mt-unsafe)
    }
#endif
    const TemporaryDirectory temporary;
    return testing::run_tests(argc, argv);
}

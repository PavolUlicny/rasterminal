#include "tests/test.h"
#include "src/platform/config_path.h"

#include <optional>
#include <string>

#ifndef _WIN32
#include <cstdlib>

namespace
{
    // The test binary is single-threaded, so environment mutation is safe.
    void set_env(const char *name, const char *value)
    {
        setenv(name, value, 1); // NOLINT(concurrency-mt-unsafe)
    }

    void unset_env(const char *name)
    {
        unsetenv(name); // NOLINT(concurrency-mt-unsafe)
    }

    // Restores the variable even after a failed assertion.
    struct ScopedEnv
    {
        const char *name;
        std::string saved;
        bool was_set;
        explicit ScopedEnv(const char *n) : name(n)
        {
            const char *v = getenv(name); // NOLINT(concurrency-mt-unsafe)
            was_set = v != nullptr;
            saved = was_set ? v : "";
        }
        ~ScopedEnv()
        {
            if (was_set)
            {
                set_env(name, saved.c_str());
            }
            else
            {
                unset_env(name);
            }
        }
        ScopedEnv(const ScopedEnv &) = delete;
        ScopedEnv &operator=(const ScopedEnv &) = delete;
        ScopedEnv(ScopedEnv &&) = delete;
        ScopedEnv &operator=(ScopedEnv &&) = delete;
    };

#ifdef __APPLE__
    constexpr const char *HOME_CONFIG = "/home/tester/Library/Application Support/rasterminal/config";
#else
    constexpr const char *HOME_CONFIG = "/home/tester/.config/rasterminal/config";
#endif
} // namespace

TEST(platform_config_path, xdg_config_home_wins_when_absolute)
{
    const ScopedEnv xdg("XDG_CONFIG_HOME");
    const ScopedEnv home("HOME");
    set_env("HOME", "/home/tester");
    set_env("XDG_CONFIG_HOME", "/srv/conf");
    ASSERT_TRUE(platform::default_config_path() == std::string("/srv/conf/rasterminal/config"));
}

// The XDG base directory specification says to ignore a relative value.
TEST(platform_config_path, relative_xdg_config_home_falls_back_to_home)
{
    const ScopedEnv xdg("XDG_CONFIG_HOME");
    const ScopedEnv home("HOME");
    set_env("HOME", "/home/tester");
    set_env("XDG_CONFIG_HOME", "conf");
    ASSERT_TRUE(platform::default_config_path() == std::string(HOME_CONFIG));
    set_env("XDG_CONFIG_HOME", "");
    ASSERT_TRUE(platform::default_config_path() == std::string(HOME_CONFIG));
}

TEST(platform_config_path, unset_xdg_config_home_uses_home)
{
    const ScopedEnv xdg("XDG_CONFIG_HOME");
    const ScopedEnv home("HOME");
    unset_env("XDG_CONFIG_HOME");
    set_env("HOME", "/home/tester");
    ASSERT_TRUE(platform::default_config_path() == std::string(HOME_CONFIG));
}

TEST(platform_config_path, no_home_means_no_file)
{
    const ScopedEnv xdg("XDG_CONFIG_HOME");
    const ScopedEnv home("HOME");
    unset_env("XDG_CONFIG_HOME");
    unset_env("HOME");
    ASSERT_FALSE(platform::default_config_path().has_value());
    set_env("HOME", "");
    ASSERT_FALSE(platform::default_config_path().has_value());
}
#else
// The Windows path comes from the shell's known folder, which a test cannot redirect.
TEST(platform_config_path, windows_path_ends_in_rasterminal_config)
{
    const auto path = platform::default_config_path();
    ASSERT_TRUE(path.has_value());
    ASSERT_TRUE(path->ends_with("\\rasterminal\\config"));
}
#endif

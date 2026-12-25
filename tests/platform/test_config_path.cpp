#include "tests/scoped_env.h"
#include "tests/test.h"
#include "src/platform/config_path.h"

#include <string>

#ifndef _WIN32

namespace
{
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
    set_env("XDG_CONFIG_HOME", nullptr);
    set_env("HOME", "/home/tester");
    ASSERT_TRUE(platform::default_config_path() == std::string(HOME_CONFIG));
}

TEST(platform_config_path, no_home_means_no_file)
{
    const ScopedEnv xdg("XDG_CONFIG_HOME");
    const ScopedEnv home("HOME");
    set_env("XDG_CONFIG_HOME", nullptr);
    set_env("HOME", nullptr);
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

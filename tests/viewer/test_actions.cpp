#include "tests/test.h"
#include "src/viewer/actions.h"

#include <set>
#include <string_view>

TEST(viewer_actions, names_are_unique_config_keys)
{
    // A name is the config file's `key.<name>`, so it must be unique and spelled the way the
    // config reader accepts keys.
    std::set<std::string_view> seen;
    for (const viewer::ActionInfo &action : viewer::ACTIONS)
    {
        ASSERT_TRUE(seen.insert(action.name).second);
        ASSERT_FALSE(action.help.empty());
        for (const char c : action.name)
        {
            ASSERT_TRUE((c >= 'a' && c <= 'z') || c == '-');
        }
        ASSERT_TRUE(action.name.front() != '-' && action.name.back() != '-');
    }
}

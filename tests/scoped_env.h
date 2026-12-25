#pragma once

// Environment variables for tests. Changing the environment is safe only while no other thread
// reads it.

#include <cstdlib>
#include <optional>
#include <string>

// Null unsets the variable. Windows has no empty variables, so there an empty value unsets it too.
inline void set_env(const char *name, const char *value)
{
#ifdef _WIN32
    _putenv_s(name, value != nullptr ? value : "");
#else
    if (value != nullptr)
    {
        setenv(name, value, 1); // NOLINT(concurrency-mt-unsafe)
    }
    else
    {
        unsetenv(name); // NOLINT(concurrency-mt-unsafe)
    }
#endif
}

// Restores the variable when it goes out of scope, even after a failed assertion.
class ScopedEnv
{
  public:
    explicit ScopedEnv(const char *name) : m_name(name)
    {
        const char *was = std::getenv(name); // NOLINT(concurrency-mt-unsafe)
        if (was != nullptr)
        {
            m_saved = was;
        }
    }
    // Sets the variable too; null unsets it.
    ScopedEnv(const char *name, const char *value) : ScopedEnv(name) { set_env(name, value); }
    ~ScopedEnv() { set_env(m_name, m_saved ? m_saved->c_str() : nullptr); }
    ScopedEnv(const ScopedEnv &) = delete;
    ScopedEnv &operator=(const ScopedEnv &) = delete;
    ScopedEnv(ScopedEnv &&) = delete;
    ScopedEnv &operator=(ScopedEnv &&) = delete;

  private:
    const char *m_name;
    std::optional<std::string> m_saved;
};

#pragma once

#include <cassert>
#include <concepts>
#include <type_traits>
#include <utility>
#include <variant>

namespace platform
{
    // The error half of an Expected. Wrapping it keeps `return Unexpected{ reason };` unambiguous
    // when the value and error types convert into each other.
    template <class E> struct Unexpected
    {
        E error;
    };

    template <class E> Unexpected(E) -> Unexpected<E>;

    // A value or the reason there is none, for the few results where failure is an ordinary
    // outcome the caller acts on (a missing GPU, an unreadable config). std::expected is C++23.
    // Reading the half that is not held is a precondition violation.
    template <class T, class E> class Expected
    {
      public:
        // Implicit, so a function returns either its value or `Unexpected{ error }` directly.
        // NOLINTBEGIN(google-explicit-constructor, hicpp-explicit-conversions)
        template <class U = T>
            requires std::constructible_from<T, U &&> && (!std::same_as<std::remove_cvref_t<U>, Expected>) &&
                     (!std::same_as<std::remove_cvref_t<U>, Unexpected<E>>)
        // cppcheck-suppress noExplicitConstructor
        Expected(U &&value) : m_state(std::in_place_index<0>, std::forward<U>(value))
        {
        }

        template <class G>
            requires std::constructible_from<E, G &&>
        // cppcheck-suppress noExplicitConstructor
        Expected(Unexpected<G> error) : m_state(std::in_place_index<1>, std::move(error.error))
        {
        }
        // NOLINTEND(google-explicit-constructor, hicpp-explicit-conversions)

        [[nodiscard]] bool has_value() const noexcept { return m_state.index() == 0; }
        explicit operator bool() const noexcept { return has_value(); }

        [[nodiscard]] T &value() & noexcept
        {
            assert(has_value());
            return *std::get_if<0>(&m_state);
        }
        [[nodiscard]] const T &value() const & noexcept
        {
            assert(has_value());
            return *std::get_if<0>(&m_state);
        }
        [[nodiscard]] T &&value() && noexcept
        {
            assert(has_value());
            return std::move(*std::get_if<0>(&m_state));
        }

        [[nodiscard]] E &error() & noexcept
        {
            assert(!has_value());
            return *std::get_if<1>(&m_state);
        }
        [[nodiscard]] const E &error() const & noexcept
        {
            assert(!has_value());
            return *std::get_if<1>(&m_state);
        }
        [[nodiscard]] E &&error() && noexcept
        {
            assert(!has_value());
            return std::move(*std::get_if<1>(&m_state));
        }

        [[nodiscard]] T &operator*() & noexcept { return value(); }
        [[nodiscard]] const T &operator*() const & noexcept { return value(); }
        [[nodiscard]] T *operator->() noexcept { return &value(); }
        [[nodiscard]] const T *operator->() const noexcept { return &value(); }

      private:
        std::variant<T, E> m_state;
    };
} // namespace platform

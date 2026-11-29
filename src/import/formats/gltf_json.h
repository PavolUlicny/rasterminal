#pragma once

#include <cstddef>
#include <cstdint>
#include <string>
#include <string_view>
#include <vector>

namespace importer::gltf
{
    // A parsed JSON value (an extension body, an extras value), queried by token. Token 0 is
    // the root. Indices of absent members or elements are -1, and every accessor returns
    // false for -1 or a token of the wrong kind.
    class JsonValue
    {
      public:
        // False with `error` set on malformed JSON (jsmn in strict mode).
        [[nodiscard]] bool parse(std::string_view text, std::string &error);

        [[nodiscard]] int member(int object, std::string_view key) const; // object member value
        [[nodiscard]] size_t size(int token) const;                       // array or object length, 0 otherwise
        [[nodiscard]] int element(int array, size_t index) const;
        // Every element of an array in order, in one pass; empty for anything else.
        [[nodiscard]] std::vector<int> elements(int array) const;

        [[nodiscard]] bool number(int token, double &out) const;   // finite JSON numbers only
        [[nodiscard]] bool integer(int token, int64_t &out) const; // whole numbers in int64 range
        [[nodiscard]] bool boolean(int token, bool &out) const;
        [[nodiscard]] bool string(int token, std::string &out) const; // escapes decoded

      private:
        struct Token
        {
            int type = 0;
            int start = 0;
            int end = 0;
        };

        [[nodiscard]] bool is(int token, int type) const noexcept;
        [[nodiscard]] std::string_view raw(int token) const noexcept;
        // First token past the subtree rooted at `token`, in document order.
        [[nodiscard]] size_t after(int token) const noexcept;

        std::string text_;
        std::vector<Token> tokens_;
    };
} // namespace importer::gltf

#pragma once

#include <cstddef>
#include <cstdint>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace importer::gltf
{
    // The text of a JSON string body (no quotes) with its escapes decoded into UTF-8. A
    // surrogate pair becomes one code point and a lone surrogate U+FFFD; a malformed \u escape,
    // which strict parsing already rejects, stays verbatim.
    [[nodiscard]] std::string decode_json_string(std::string_view raw);

    // Rewrites, in place, every JSON string whose escapes decode to text that needs none into
    // that plain text, padding with spaces after the closing quote so the length and every
    // other offset stay. cgltf compares keys and enum values ("KHR_lights_punctual",
    // "LINEAR") byte for byte, so an escaped spelling would otherwise go unrecognized.
    // Malformed JSON is left as it is for the parser to report.
    void unescape_json_strings(char *text, size_t size);

    // A parsed JSON value (an extension body, an extras value), queried by token. Token 0 is
    // the root. Indices of absent members or elements are -1, and every accessor returns
    // false for -1 or a token of the wrong kind.
    class JsonValue
    {
      public:
        // False with `error` set on JSON that jsmn's strict mode rejects.
        [[nodiscard]] bool parse(std::string_view text, std::string &error);

        [[nodiscard]] int member(int object, std::string_view key) const; // object member value
        [[nodiscard]] size_t size(int token) const;                       // array or object length, 0 otherwise
        [[nodiscard]] int element(int array, size_t index) const;
        // Every element of an array in order, in one pass; empty for anything else.
        [[nodiscard]] std::vector<int> elements(int array) const;
        // Every member value of an object in order, duplicates included; empty for anything else.
        [[nodiscard]] std::vector<int> member_values(int object) const;
        // The token's byte range in the parsed text, [first, second).
        [[nodiscard]] std::pair<size_t, size_t> span(int token) const;
        // Every object value, anywhere in the text, that a later member of the same object with
        // the same key replaces, in no particular order.
        [[nodiscard]] std::vector<int> shadowed_objects() const;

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

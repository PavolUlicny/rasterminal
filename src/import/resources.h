#pragma once

#include "src/import/diagnostics.h"

#include <cstdint>
#include <map>
#include <string>
#include <string_view>
#include <vector>

namespace importer
{
    // Paths are UTF-8 on every platform, as the command line delivers them (the Windows
    // manifest selects the UTF-8 code page).

    // The whole file. False when it cannot be opened or fully read, is larger than a vector can
    // hold on this host, or memory runs out; `out` is then left empty.
    [[nodiscard]] bool read_file(const std::string &path, std::vector<uint8_t> &out);

    // RFC 3986 percent-decoding. A '%' not followed by two hex digits stays as it is.
    [[nodiscard]] std::string percent_decode(std::string_view text);

    struct DataUri
    {
        std::string mime_type; // as authored, without parameters; empty when absent
        std::vector<uint8_t> bytes;
    };

    // RFC 2397: "data:[<mime>][;<param>]*[;base64],<payload>". The scheme matches in any case.
    [[nodiscard]] bool is_data_uri(std::string_view uri) noexcept;
    // False when `uri` is not a data URI or its payload is malformed. Base64 payloads use the
    // standard alphabet with optional padding; other payloads are percent-decoded.
    [[nodiscard]] bool decode_data_uri(std::string_view uri, DataUri &out);

    // Everything up to and including the last '/' or '\', or empty when there is none.
    [[nodiscard]] std::string directory_of(std::string_view path);
    // A POSIX root ("/x"), a drive root ("C:/x", "C:\x") or a UNC path ("\\server\x",
    // "//server/x"). Drive-relative paths ("C:x") are not absolute.
    [[nodiscard]] bool is_absolute_path(std::string_view path) noexcept;

    // Finds the files a model refers to. Not thread-safe; loaders resolve while parsing.
    class Resources
    {
      public:
        Resources() = default;
        explicit Resources(std::string_view model_path);

        [[nodiscard]] const std::string &directory() const noexcept { return directory_; }

        // The file an authored path names, or empty when none is found. `authored` is a file
        // path as the model stores it, not a URI: glTF callers percent-decode first. Both '/'
        // and '\' separate components. Tries, in order:
        // 1. the path as authored, relative to the model's directory unless absolute;
        // 2. for a relative path, the same components matched case-insensitively (ASCII);
        //    a path with a ".." component skips this step, because ".." names no directory
        //    entry, so the walk cannot follow it;
        // 3. the file name alone in the model's directory;
        // 4. the file name alone, matched case-insensitively, in the model's directory.
        // A file found by step 2 or later adds a note naming the authored path and the file
        // used. Finding nothing adds no note: the caller knows what was missing.
        [[nodiscard]] std::string resolve(std::string_view authored, Diagnostics &diagnostics);

      private:
        // The path of the entry in `directory` whose name matches `name` case-insensitively
        // (ASCII) and that is a directory when `want_directory`, else a regular file; the
        // lexically smallest such spelling, or empty.
        [[nodiscard]] std::string match(const std::string &directory, const std::string &name, bool want_directory);

        std::string directory_;
        // Directory path -> (lowercased entry name -> its spellings, sorted). Each directory is
        // listed at most once per import.
        std::map<std::string, std::map<std::string, std::vector<std::string>>> listings_;
    };
} // namespace importer

#pragma once

#include <cstddef>
#include <cstdint>
#include <functional>
#include <istream>
#include <memory>
#include <optional>
#include <string>
#include <string_view>

namespace pugi
{
    class xml_document;
} // namespace pugi

namespace importer::assimp
{
    // File, archive and XML reading shared by the prechecks and the readers that recover what
    // Assimp drops from a file. They read without building a whole document, so a large model
    // costs one pass over its text.

    // The text of a model: its file, or a document unpacked from it once for every reader.
    class Document
    {
      public:
        explicit Document(std::string path);
        Document(std::string path, std::string unpacked);

        // The model's file, also when the text came out of it.
        [[nodiscard]] const std::string &path() const noexcept { return path_; }
        [[nodiscard]] bool unpacked() const noexcept { return unpacked_; }

        // The text from its start, in a failed state when the file cannot be read. All calls share
        // one stream, so a call moves the readers of an earlier one.
        [[nodiscard]] std::istream &text();

      private:
        std::string path_;
        std::unique_ptr<std::istream> in_;
        bool unpacked_ = false;
    };

    // Whether pugixml, which Assimp's XML readers use, would read a document that starts with
    // `head` as UTF-16 or UTF-32: a byte order mark, or '<' as a wide character.
    [[nodiscard]] bool is_wide_xml(std::string_view head);

    // The scans read bytes, so this rewrites a UTF-16 or UTF-32 document as UTF-8 for them.
    // Emptied when it does not parse.
    void make_utf8(std::string &document);

    // The extension of `path`, lowercase with its dot; empty when it has none.
    [[nodiscard]] std::string lower_extension(const std::string &path);

    // The size of the file, or 0 when it cannot be read.
    [[nodiscard]] uintmax_t file_bytes(const std::string &path);

    // The first entry of a zip archive, stored or deflated, for which `wanted(name)` holds;
    // empty when the archive or the entry cannot be read, Zip64 archives included.
    [[nodiscard]] std::string
    zip_entry_where(const std::string &path, const std::function<bool(std::string_view)> &wanted);

    // The zip entry named `name`.
    [[nodiscard]] std::string zip_entry(const std::string &path, std::string_view name);

    // True when `tag` opens the named element ("<name ...>"), not when it closes it.
    [[nodiscard]] bool opens_element(const std::string &tag, std::string_view name);

    // Return one for the next XML tag, zero at EOF, and minus one for malformed markup.
    // Comments, CDATA and processing instructions are skipped. `tag` holds the text from '<'
    // to '>', quotes respected.
    int next_xml_tag(std::istream &in, std::string &tag);

    // The document element in `in`, attributes only, when it is `name`.
    bool read_document_element(std::istream &in, std::string_view name, pugi::xml_document &document);

    // The single number an XML text node holds, or nothing for anything else.
    [[nodiscard]] std::optional<double> xml_number(const std::string &text);

    // Appends the element that `open` opens, text and markup, through its matching end tag to
    // `out`. False when the markup ends first or the element outgrows `limit` bytes; the
    // stream stands after the element either way.
    bool capture_element(std::istream &in, const std::string &open, size_t limit, std::string &out);

    // A tag's element name and whether it closes an element or closes itself.
    bool xml_tag(std::string_view tag, std::string_view &name, bool &closing, bool &empty);

    // The value of attribute `name` in a start tag as pugixml reads it, references resolved
    // and line ends as spaces; nullopt when absent.
    [[nodiscard]] std::optional<std::string> xml_attribute(std::string_view tag, std::string_view name);
} // namespace importer::assimp

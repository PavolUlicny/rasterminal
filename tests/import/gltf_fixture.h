#pragma once

// glTF fixtures built byte by byte, and one loaded through importer::gltf::Document.

#include "src/import/formats/gltf_accessors.h"
#include "src/import/formats/gltf_document.h"
#include "src/platform/path.h"
#include "tests/test.h"

#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <optional>
#include <string>
#include <system_error>
#include <vector>

#include "cgltf.h"

namespace gltf_test
{
    inline void put_u32_le(std::vector<uint8_t> &out, uint32_t v)
    {
        out.push_back(static_cast<uint8_t>(v & 0xFFu));
        out.push_back(static_cast<uint8_t>((v >> 8U) & 0xFFu));
        out.push_back(static_cast<uint8_t>((v >> 16U) & 0xFFu));
        out.push_back(static_cast<uint8_t>((v >> 24U) & 0xFFu));
    }

    inline void put_u16_le(std::vector<uint8_t> &out, uint16_t v)
    {
        out.push_back(static_cast<uint8_t>(v & 0xFFu));
        out.push_back(static_cast<uint8_t>((v >> 8U) & 0xFFu));
    }

    inline void put_u8(std::vector<uint8_t> &out, uint8_t v)
    {
        out.push_back(v);
    }

    // Floats go through an integer, never memcpy'd as host bytes, so the fixture holds on
    // big-endian hosts too.
    inline void put_f32_le(std::vector<uint8_t> &out, float v)
    {
        uint32_t bits = 0;
        std::memcpy(&bits, &v, sizeof(bits));
        put_u32_le(out, bits);
    }

    inline void put_junk(std::vector<uint8_t> &out, size_t count)
    {
        out.insert(out.end(), count, 0xEEu);
    }

    inline std::vector<uint8_t> text_bytes(const std::string &text)
    {
        return { text.begin(), text.end() };
    }

    // A GLB whose single buffer is `bin`, written with explicit little-endian fields. The chunks are
    // not padded, so a read past the end of `bin` leaves the file's memory.
    inline std::vector<uint8_t> make_glb(const std::string &json, const std::vector<uint8_t> &bin)
    {
        std::vector<uint8_t> out;
        put_u32_le(out, 0x46546C67u);
        put_u32_le(out, 2u);
        put_u32_le(out, 12u + 8u + static_cast<uint32_t>(json.size()) + 8u + static_cast<uint32_t>(bin.size()));
        put_u32_le(out, static_cast<uint32_t>(json.size()));
        put_u32_le(out, 0x4E4F534Au);
        out.insert(out.end(), json.begin(), json.end());
        put_u32_le(out, static_cast<uint32_t>(bin.size()));
        put_u32_le(out, 0x004E4942u);
        out.insert(out.end(), bin.begin(), bin.end());
        return out;
    }

    // The same with both chunks padded to the 4-byte boundary the spec requires.
    inline std::vector<uint8_t> make_padded_glb(std::string json, std::vector<uint8_t> bin)
    {
        json.resize((json.size() + 3) & ~size_t{ 3 }, ' ');
        bin.resize((bin.size() + 3) & ~size_t{ 3 }, 0);
        return make_glb(json, bin);
    }

    // Writes a glTF file (GLB or JSON) to a temp path and loads it through Document, so its views and
    // accessors come from a real parse with real bounds.
    class GltfFixture
    {
      public:
        GltfFixture(const std::string &file_name, const std::vector<uint8_t> &file)
            : path_(platform::path_utf8(std::filesystem::temp_directory_path() / ("rasterminal_gltf_" + file_name)))
        {
            std::FILE *out = std::fopen(path_.c_str(), "wb");
            ASSERT_TRUE(out != nullptr);
            const size_t written = std::fwrite(file.data(), 1, file.size(), out);
            const int closed = std::fclose(out);
            if (written != file.size() || closed != 0)
            {
                std::remove(path_.c_str());
                ASSERT_FAIL("short write while building a glTF fixture");
            }
            ctx_.path = path_;
            ctx_.resources = importer::Resources(path_);
            loaded_ = document_.load(ctx_);
            if (loaded_)
            {
                budget_.emplace(*document_.data(), importer::gltf::zero_fill_limit(0));
            }
        }
        ~GltfFixture()
        {
            std::error_code ec;
            std::filesystem::remove(path_, ec);
        }
        GltfFixture(const GltfFixture &) = delete;
        GltfFixture &operator=(const GltfFixture &) = delete;
        GltfFixture(GltfFixture &&) = delete;
        GltfFixture &operator=(GltfFixture &&) = delete;

        [[nodiscard]] bool loaded() const noexcept { return loaded_; }
        [[nodiscard]] const importer::ImportContext &context() const noexcept { return ctx_; }
        [[nodiscard]] cgltf_data &data() const noexcept { return *document_.data(); }
        [[nodiscard]] cgltf_accessor &accessor(size_t index) const noexcept
        {
            return document_.data()->accessors[index];
        }
        [[nodiscard]] importer::gltf::ZeroFillBudget &budget() const
        {
            if (!budget_)
            {
                ASSERT_FAIL("the document did not load");
            }
            return *budget_;
        }

      private:
        std::string path_;
        importer::ImportContext ctx_;
        importer::gltf::Document document_;
        bool loaded_ = false;
        mutable std::optional<importer::gltf::ZeroFillBudget> budget_;
    };
} // namespace gltf_test

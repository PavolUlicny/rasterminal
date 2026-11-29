#include "src/import/formats/gltf_document.h"

#include "src/import/byte_reader.h"
#include "src/import/context.h"
#include "src/import/resources.h"

#include <cstddef>
#include <cstdint>
#include <numeric>
#include <string>
#include <utility>
#include <vector>

// cgltf's implementation is compiled here, in the file that owns its documents.
#define CGLTF_IMPLEMENTATION
#include "cgltf.h"

namespace importer::gltf
{
    namespace
    {
        constexpr uint32_t glb_magic = 0x46546C67u; // "glTF"
        constexpr uint32_t glb_version = 2;
        constexpr uint32_t chunk_json = 0x4E4F534Au; // "JSON"
        constexpr uint32_t chunk_bin = 0x004E4942u;  // "BIN" followed by a zero byte

        [[nodiscard]] bool is_glb(const std::vector<uint8_t> &file) noexcept
        {
            return file.size() >= 4 && load_le<uint32_t>(file.data()) == glb_magic;
        }

        [[nodiscard]] const char *chunk_kind(uint32_t type) noexcept
        {
            if (type == chunk_json)
            {
                return "JSON";
            }
            return type == chunk_bin ? "BIN" : "unknown";
        }

        // Where the GLB chunks sit inside the file.
        struct GlbChunks
        {
            size_t json_offset = 0;
            size_t json_size = 0;
            bool has_bin = false;
            size_t bin_offset = 0;
            size_t bin_size = 0;
        };

        // The 12-byte header and the chunks up to the container length. File bytes past
        // `length` are ignored, as the GLB format allows.
        [[nodiscard]] bool find_glb_chunks(const std::vector<uint8_t> &file, GlbChunks &chunks, std::string &error)
        {
            ByteReader reader(file.data(), file.size());
            const auto magic = reader.read<uint32_t>();
            const auto version = reader.read<uint32_t>();
            const auto length = reader.read<uint32_t>();
            if (!reader.ok() || magic != glb_magic)
            {
                error = "GLB header is malformed";
                return false;
            }
            if (version != glb_version)
            {
                error = "GLB version " + std::to_string(version) + " is not supported";
                return false;
            }
            if (length > file.size())
            {
                error = "GLB length " + std::to_string(length) + " exceeds the file size";
                return false;
            }

            bool have_json = false;
            while (reader.offset() < length)
            {
                if (length - reader.offset() < 8)
                {
                    error = "GLB chunk header is truncated";
                    return false;
                }
                const auto chunk_length = reader.read<uint32_t>();
                const auto chunk_type = reader.read<uint32_t>();
                if (chunk_length > length - reader.offset())
                {
                    error = std::string("GLB ") + chunk_kind(chunk_type) + " chunk runs past the container length";
                    return false;
                }
                const size_t data_offset = reader.offset();
                // The chunk fits before length, which fits in the file, so skip cannot fail.
                reader.skip(chunk_length);
                if (!have_json)
                {
                    if (chunk_type != chunk_json)
                    {
                        error = "GLB first chunk is not JSON";
                        return false;
                    }
                    if (chunk_length == 0)
                    {
                        error = "GLB JSON chunk is empty";
                        return false;
                    }
                    chunks.json_offset = data_offset;
                    chunks.json_size = chunk_length;
                    have_json = true;
                }
                else if (chunk_type == chunk_bin)
                {
                    if (chunks.has_bin)
                    {
                        error = "GLB has more than one BIN chunk";
                        return false;
                    }
                    chunks.has_bin = true;
                    chunks.bin_offset = data_offset;
                    chunks.bin_size = chunk_length;
                }
            }
            if (!have_json)
            {
                error = "GLB JSON chunk is missing";
                return false;
            }
            return true;
        }

        // The GLB BIN chunk, and whether the file is a GLB at all.
        struct GlbBin
        {
            bool glb = false;
            bool present = false;
            uint8_t *data = nullptr;
            size_t size = 0;
        };

        // Fills one buffer's data. The GLB BIN chunk is used only by buffer 0 of a GLB when it
        // has no URI; every other byte range lands in `owned`, which outlives the cgltf data.
        [[nodiscard]] bool load_buffer(
            ImportContext &ctx,
            cgltf_buffer &buffer,
            size_t index,
            const GlbBin &bin,
            std::vector<std::vector<uint8_t>> &owned
        )
        {
            if (buffer.uri == nullptr)
            {
                if (bin.glb && index == 0)
                {
                    if (!bin.present)
                    {
                        ctx.fail("GLB buffer 0 has no BIN chunk");
                        return false;
                    }
                    if (buffer.size > bin.size)
                    {
                        ctx.fail("GLB buffer 0 is larger than the BIN chunk");
                        return false;
                    }
                    buffer.data = bin.data;
                }
                // A URI-less buffer otherwise stays empty: an EXT_meshopt_compression fallback
                // carries no data, and decode_meshopt fills the views that need it.
                buffer.data_free_method = cgltf_data_free_method_none;
                return true;
            }
            // Writers may escape '/' even inside base64.
            const std::string uri = json_text(buffer.uri);
            if (is_data_uri(uri))
            {
                DataUri decoded;
                if (!decode_data_uri(uri, decoded))
                {
                    ctx.fail("buffer " + std::to_string(index) + " data URI is malformed");
                    return false;
                }
                if (decoded.bytes.size() < buffer.size)
                {
                    ctx.fail("buffer " + std::to_string(index) + " data URI is shorter than its byteLength");
                    return false;
                }
                owned.push_back(std::move(decoded.bytes));
                buffer.data = owned.back().data();
                buffer.data_free_method = cgltf_data_free_method_none;
                return true;
            }
            const std::string path = ctx.resources.resolve(percent_decode(uri), ctx.diagnostics);
            std::vector<uint8_t> bytes;
            if (path.empty() || !read_file(path, bytes))
            {
                ctx.fail("buffer " + std::to_string(index) + " '" + buffer.uri + "' not found");
                return false;
            }
            if (bytes.size() < buffer.size)
            {
                ctx.fail("buffer " + std::to_string(index) + " '" + buffer.uri + "' is shorter than its byteLength");
                return false;
            }
            owned.push_back(std::move(bytes));
            buffer.data = owned.back().data();
            buffer.data_free_method = cgltf_data_free_method_none;
            return true;
        }
    } // namespace

    Document::~Document()
    {
        cgltf_free(data_);
    }

    uint64_t Document::loaded_bytes() const noexcept
    {
        return std::accumulate(
            owned_.begin(), owned_.end(), uint64_t{ file_.size() },
            [](uint64_t total, const std::vector<uint8_t> &buffer) { return total + buffer.size(); }
        );
    }

    Document::Document(Document &&other) noexcept
        : data_(other.data_), file_(std::move(other.file_)), owned_(std::move(other.owned_))
    {
        other.data_ = nullptr;
    }

    Document &Document::operator=(Document &&other) noexcept
    {
        if (this != &other)
        {
            cgltf_free(data_);
            data_ = other.data_;
            file_ = std::move(other.file_);
            owned_ = std::move(other.owned_);
            other.data_ = nullptr;
        }
        return *this;
    }

    bool Document::load(ImportContext &ctx)
    {
        cgltf_free(data_);
        data_ = nullptr;
        file_.clear();
        owned_.clear();

        if (!read_file(ctx.path, file_))
        {
            ctx.fail("could not read the file");
            return false;
        }

        GlbBin bin;
        const uint8_t *json = file_.data();
        size_t json_size = file_.size();
        if (is_glb(file_))
        {
            GlbChunks chunks;
            std::string error;
            if (!find_glb_chunks(file_, chunks, error))
            {
                ctx.fail(std::move(error));
                return false;
            }
            json = file_.data() + chunks.json_offset;
            json_size = chunks.json_size;
            bin.glb = true;
            bin.present = chunks.has_bin;
            bin.data = chunks.has_bin ? file_.data() + chunks.bin_offset : nullptr;
            bin.size = chunks.bin_size;
        }

        cgltf_options options{};
        options.type = cgltf_file_type_gltf;
        const cgltf_result result = cgltf_parse(&options, json, json_size, &data_);
        if (result != cgltf_result_success)
        {
            ctx.fail("glTF JSON did not parse (cgltf result " + std::to_string(static_cast<int>(result)) + ")");
            return false;
        }

        for (cgltf_size i = 0; i < data_->buffers_count; ++i)
        {
            if (!load_buffer(ctx, data_->buffers[i], i, bin, owned_))
            {
                return false;
            }
        }
        return true;
    }

    std::string json_text(const char *text)
    {
        if (text == nullptr)
        {
            return {};
        }
        std::string decoded(text);
        decoded.resize(cgltf_decode_string(decoded.data()));
        return decoded;
    }
} // namespace importer::gltf

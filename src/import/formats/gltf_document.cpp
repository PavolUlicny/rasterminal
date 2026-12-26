#include "src/import/formats/gltf_document.h"

#include "src/import/byte_reader.h"
#include "src/import/formats/gltf_json.h"
#include "src/import/context.h"
#include "src/import/resources.h"

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <numeric>
#include <optional>
#include <set>
#include <span>
#include <string>
#include <string_view>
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

        constexpr bool json_space(uint8_t c) noexcept
        {
            return c == ' ' || c == '\t' || c == '\n' || c == '\r';
        }

        std::string parse_failure(cgltf_result result)
        {
            switch (result)
            {
            case cgltf_result_data_too_short:
                return "the data ends early";
            case cgltf_result_invalid_json:
                return "malformed JSON";
            case cgltf_result_invalid_gltf:
                return "the JSON is not a glTF document";
            case cgltf_result_legacy_gltf:
                return "glTF 1.0 is not supported";
            case cgltf_result_out_of_memory:
                return "out of memory";
            default:
                break;
            }
            return "cgltf result " + std::to_string(static_cast<int>(result));
        }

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
        // `length` are ignored, as the GLB format allows. Chunk lengths that are not multiples
        // of four, and a BIN chunk after unknown ones, break the format but leave no doubt
        // about what the chunks hold, so they are read; a second JSON or BIN chunk is not.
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
                else if (chunk_type == chunk_json)
                {
                    error = "GLB has more than one JSON chunk";
                    return false;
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
        // "<major>.<minor>" with at most nine digits each and no leading zeros (glTF lists "2.00"
        // as invalid); false for anything else.
        bool parse_version(const std::string &text, unsigned long &major, unsigned long &minor)
        {
            const size_t dot = text.find('.');
            const auto digits = [](const std::string &part)
            {
                return !part.empty() && part.size() <= 9 && (part.size() == 1 || part[0] != '0') &&
                       part.find_first_not_of("0123456789") == std::string::npos;
            };
            if (dot == std::string::npos || !digits(text.substr(0, dot)) || !digits(text.substr(dot + 1)))
            {
                return false;
            }
            major = std::stoul(text.substr(0, dot));
            minor = std::stoul(text.substr(dot + 1));
            return true;
        }

        // This loader reads glTF 2.0. A later 2.x file loads unless its minVersion says a 2.0
        // reader is not enough. A missing version is let through, as cgltf does.
        bool version_supported(const cgltf_asset &asset, std::string &error)
        {
            for (const char *const field : { asset.version, asset.min_version })
            {
                if (field == nullptr)
                {
                    continue;
                }
                const std::string text = json_text(field);
                unsigned long major = 0;
                unsigned long minor = 0;
                const bool known = parse_version(text, major, minor);
                if (!known || major != 2 || (field == asset.min_version && minor != 0))
                {
                    error = std::string(field == asset.min_version ? "glTF minVersion " : "glTF version ") + text +
                            " is not supported";
                    return false;
                }
            }
            return true;
        }

        // extensionsRequired entries are unique in valid files; keeping it so bounds every
        // later lookup by the number of supported extensions.
        void drop_repeated_required(cgltf_data &data)
        {
            std::set<std::string> seen;
            cgltf_size kept = 0;
            for (cgltf_size i = 0; i < data.extensions_required_count; ++i)
            {
                if (seen.insert(json_text(data.extensions_required[i])).second)
                {
                    data.extensions_required[kept++] = data.extensions_required[i];
                }
                else
                {
                    data.memory.free_func(data.memory.user_data, data.extensions_required[i]);
                }
            }
            data.extensions_required_count = kept;
        }

        // KHR_draco_mesh_compression's attribute values are ids inside the Draco bitstream, but
        // cgltf resolves them as accessor indices and rejects an id past the accessor count.
        // The ids are read here, in cgltf's attribute order, and each is overwritten in the
        // JSON with accessor 0 and padding spaces, so cgltf parses the extension unchanged
        // otherwise. A Draco primitive declares its attributes as accessors, so accessor 0
        // exists whenever the file is valid.
        bool take_draco_ids(const JsonValue &document, uint8_t *json, DracoIds &ids, std::string &error)
        {
            const std::vector<int> meshes = document.elements(document.member(0, "meshes"));
            ids.resize(meshes.size());
            for (size_t m = 0; m < meshes.size(); ++m)
            {
                const std::vector<int> primitives = document.elements(document.member(meshes[m], "primitives"));
                ids[m].resize(primitives.size());
                for (size_t p = 0; p < primitives.size(); ++p)
                {
                    const int extension =
                        document.member(document.member(primitives[p], "extensions"), "KHR_draco_mesh_compression");
                    for (const int value : document.member_values(document.member(extension, "attributes")))
                    {
                        int64_t id = 0;
                        if (!document.integer(value, id) || id < 0 || id > INT64_C(0xFFFFFFFF))
                        {
                            error = "mesh " + std::to_string(m) + " primitive " + std::to_string(p) +
                                    ": a Draco attribute id is not a 32-bit unsigned integer";
                            return false;
                        }
                        ids[m][p].push_back(static_cast<uint32_t>(id));
                        const auto [first, last] = document.span(value);
                        json[first] = '0';
                        std::fill(json + first + 1, json + last, ' ');
                    }
                }
            }
            return true;
        }
        // `count` numbers of a node array member, or nothing when the member is absent or not
        // exactly that many finite numbers (cgltf then keeps its default or reports the error).
        template <size_t count>
        std::optional<std::array<double, count>> numbers(const JsonValue &document, int node, const char *key)
        {
            const std::vector<int> elements = document.elements(document.member(node, key));
            if (elements.size() != count)
            {
                return std::nullopt;
            }
            std::array<double, count> out{};
            for (size_t i = 0; i < count; ++i)
            {
                if (!document.number(elements[i], out[i]))
                {
                    return std::nullopt;
                }
            }
            return out;
        }

        void read_node_transforms(const JsonValue &document, std::vector<NodeTransform> &out)
        {
            const std::vector<int> nodes = document.elements(document.member(0, "nodes"));
            out.resize(nodes.size());
            for (size_t i = 0; i < nodes.size(); ++i)
            {
                out[i].matrix = numbers<16>(document, nodes[i], "matrix");
                out[i].translation = numbers<3>(document, nodes[i], "translation");
                out[i].rotation = numbers<4>(document, nodes[i], "rotation");
                out[i].scale = numbers<3>(document, nodes[i], "scale");
            }
        }

        // A repeated key keeps its last value. cgltf parses a repeated object into the same
        // fields, merging it into the earlier one (a second KHR_texture_transform keeps the
        // first one's offset), so every earlier object becomes {} padded with spaces and the
        // last one lands on the defaults alone.
        void blank_shadowed_objects(const JsonValue &document, char *json)
        {
            const std::vector<int> tokens = document.shadowed_objects();
            std::vector<std::pair<size_t, size_t>> spans(tokens.size());
            std::ranges::transform(tokens, spans.begin(), [&](int token) { return document.span(token); });
            std::ranges::sort(spans);
            size_t blanked_to = 0;
            for (const auto &[first, last] : spans)
            {
                // A shadowed object inside one already blanked is gone with it.
                if (first < blanked_to || last - first < 2)
                {
                    continue;
                }
                json[first] = '{';
                json[first + 1] = '}';
                std::fill(json + first + 2, json + last, ' ');
                blanked_to = last;
            }
        }

        void read_camera_values(const JsonValue &document, std::vector<CameraValues> &out)
        {
            const std::vector<int> cameras = document.elements(document.member(0, "cameras"));
            out.resize(cameras.size());
            for (size_t i = 0; i < cameras.size(); ++i)
            {
                std::string type;
                if (!document.string(document.member(cameras[i], "type"), type))
                {
                    continue;
                }
                const int block = document.member(cameras[i], type);
                double value = 0.0;
                if (document.number(document.member(block, "znear"), value))
                {
                    out[i].znear = value;
                }
                if (document.number(document.member(block, "zfar"), value))
                {
                    out[i].zfar = value;
                }
            }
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
        : data_(other.data_), file_(std::move(other.file_)), owned_(std::move(other.owned_)),
          draco_ids_(std::move(other.draco_ids_)), node_transforms_(std::move(other.node_transforms_)),
          camera_values_(std::move(other.camera_values_))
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
            draco_ids_ = std::move(other.draco_ids_);
            node_transforms_ = std::move(other.node_transforms_);
            camera_values_ = std::move(other.camera_values_);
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
        draco_ids_.clear();
        node_transforms_.clear();
        camera_values_.clear();

        if (!read_file(ctx.path, file_))
        {
            ctx.fail("could not read the file");
            return false;
        }
        if (file_.empty())
        {
            ctx.fail("the file is empty");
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
            // The format pads this chunk with spaces. Some writers pad with zero bytes, which cgltf
            // accepts and our own parser does not.
            while (json_size > 0 && json[json_size - 1] == 0)
            {
                --json_size;
            }
            bin.glb = true;
            bin.present = chunks.has_bin;
            bin.data = chunks.has_bin ? file_.data() + chunks.bin_offset : nullptr;
            bin.size = chunks.bin_size;
        }

        // The spec lets importers ignore a byte order mark, which exporters must not write.
        constexpr std::array<uint8_t, 3> BOM = { 0xEF, 0xBB, 0xBF };
        if (json_size >= BOM.size() && std::equal(BOM.begin(), BOM.end(), json))
        {
            json += BOM.size();
            json_size -= BOM.size();
        }

        uint8_t *const json_bytes = file_.data() + (json - file_.data());
        // NOLINTNEXTLINE(cppcoreguidelines-pro-type-reinterpret-cast) JSON bytes are chars
        char *const json_chars = reinterpret_cast<char *>(json_bytes);
        unescape_json_strings(json_chars, json_size);
        // One parse of our own serves the values cgltf reads with too little precision or the
        // wrong meaning; malformed JSON is left to cgltf to report.
        JsonValue document;
        std::string parse_error;
        if (document.parse(std::string_view(json_chars, json_size), parse_error))
        {
            std::string draco_error;
            if (!take_draco_ids(document, json_bytes, draco_ids_, draco_error))
            {
                ctx.fail(std::move(draco_error));
                return false;
            }
            read_node_transforms(document, node_transforms_);
            read_camera_values(document, camera_values_);
            blank_shadowed_objects(document, json_chars);
        }

        cgltf_options options{};
        options.type = cgltf_file_type_gltf;
        const cgltf_result result = cgltf_parse(&options, json, json_size, &data_);
        if (result != cgltf_result_success)
        {
            const std::span<const uint8_t> text(json, json_size);
            const auto first = std::ranges::find_if_not(text, [](uint8_t c) { return json_space(c); });
            if (!bin.glb && (first == text.end() || *first != '{'))
            {
                ctx.fail("not a glTF file: it starts with neither the binary glTF header nor a JSON object");
            }
            else
            {
                ctx.fail("the glTF JSON did not parse: " + parse_failure(result));
            }
            return false;
        }

        std::string version_error;
        if (!version_supported(data_->asset, version_error))
        {
            ctx.fail(std::move(version_error));
            return false;
        }
        drop_repeated_required(*data_);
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
        return decode_json_string(text);
    }
} // namespace importer::gltf

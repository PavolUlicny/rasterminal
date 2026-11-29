#include "src/import/formats/gltf_meshopt.h"

#include "src/import/byte_reader.h"
#include "src/import/formats/gltf_json.h"

#include <algorithm>
#include <iterator>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "cgltf.h"
#include "meshoptimizer.h"

namespace importer::gltf
{
    namespace
    {
        // meshopt's index decoders write host-order elements and its filters read and write
        // host-order components, while a decoded view must hold the little-endian bytes glTF
        // defines, so every width-byte element is swapped in place around those calls. The
        // whole body compiles to nothing on little-endian hosts.
        void swap_elements(void *buffer, size_t count, size_t stride, size_t width) noexcept
        {
            if constexpr (HOST_ORDER == ByteOrder::Big)
            {
                if (width != 2 && width != 4)
                {
                    return; // byte components have no order to fix
                }
                auto *element = static_cast<uint8_t *>(buffer);
                for (size_t i = 0; i < count; ++i)
                {
                    for (size_t off = 0; off + width <= stride; off += width)
                    {
                        // The one host-typed memcpy of decoded data that is correct: the value
                        // is swapped in place, so neither side assumes a byte order.
                        if (width == 2)
                        {
                            uint16_t value = 0;
                            std::memcpy(&value, element + off, sizeof(value));
                            value = byteswap(value);
                            std::memcpy(element + off, &value, sizeof(value));
                        }
                        else
                        {
                            uint32_t value = 0;
                            std::memcpy(&value, element + off, sizeof(value));
                            value = byteswap(value);
                            std::memcpy(element + off, &value, sizeof(value));
                        }
                    }
                    element += stride;
                }
            }
        }

        // cgltf maps an unknown or escaped meshopt filter name to NONE, so the authored name is
        // read from the document JSON, where only the extension body still has it.
        bool check_meshopt_filters(const cgltf_data &data, std::string &error)
        {
            const bool compressed = std::any_of(
                data.buffer_views, data.buffer_views + data.buffer_views_count,
                [](const cgltf_buffer_view &view) { return view.has_meshopt_compression != 0; }
            );
            if (!compressed)
            {
                return true;
            }
            JsonValue json;
            std::string parse_error;
            if (data.json == nullptr || !json.parse(std::string_view(data.json, data.json_size), parse_error))
            {
                error = "the document JSON did not parse: " + parse_error;
                return false;
            }
            const std::vector<int> views = json.elements(json.member(0, "bufferViews"));
            for (size_t i = 0; i < data.buffer_views_count && i < views.size(); ++i)
            {
                if (data.buffer_views[i].has_meshopt_compression == 0)
                {
                    continue;
                }
                const int extensions = json.member(views[i], "extensions");
                for (const char *name : { "EXT_meshopt_compression", "KHR_meshopt_compression" })
                {
                    const int filter_token = json.member(json.member(extensions, name), "filter");
                    if (filter_token < 0)
                    {
                        continue;
                    }
                    std::string filter;
                    if (!json.string(filter_token, filter))
                    {
                        error = "buffer view " + std::to_string(i) + ": meshopt filter is not a string";
                        return false;
                    }
                    constexpr std::pair<std::string_view, cgltf_meshopt_compression_filter> kFilters[] = {
                        { "NONE", cgltf_meshopt_compression_filter_none },
                        { "OCTAHEDRAL", cgltf_meshopt_compression_filter_octahedral },
                        { "QUATERNION", cgltf_meshopt_compression_filter_quaternion },
                        { "EXPONENTIAL", cgltf_meshopt_compression_filter_exponential },
                        { "COLOR", cgltf_meshopt_compression_filter_color },
                    };
                    const auto *known = std::find_if(
                        std::begin(kFilters), std::end(kFilters),
                        [&](const auto &entry) { return entry.first == filter; }
                    );
                    if (known == std::end(kFilters))
                    {
                        error =
                            "buffer view " + std::to_string(i) + ": meshopt filter \"" + filter + "\" is not defined";
                        return false;
                    }
                    // cgltf compares the raw text, so an escaped spelling decodes as NONE.
                    if (known->second != data.buffer_views[i].meshopt_compression.filter)
                    {
                        error = "buffer view " + std::to_string(i) + ": meshopt filter \"" + filter +
                                "\" is written with JSON escapes, which this importer does not accept";
                        return false;
                    }
                }
            }
            return true;
        }

        // Applies one filter to a decoded vertex buffer. The swap widths follow the filters'
        // documented layouts: octahedral and color hold stride/4-byte integers (bytes at
        // stride 4), quaternion 2-byte and exponential 4-byte components.
        void apply_filter(cgltf_meshopt_compression_filter filter, void *dst, size_t count, size_t stride) noexcept
        {
            switch (filter)
            {
            case cgltf_meshopt_compression_filter_octahedral:
                swap_elements(dst, count, stride, stride / 4);
                meshopt_decodeFilterOct(dst, count, stride);
                swap_elements(dst, count, stride, stride / 4);
                break;
            case cgltf_meshopt_compression_filter_quaternion:
                swap_elements(dst, count, stride, 2);
                meshopt_decodeFilterQuat(dst, count, stride);
                swap_elements(dst, count, stride, 2);
                break;
            case cgltf_meshopt_compression_filter_exponential:
                swap_elements(dst, count, stride, 4);
                meshopt_decodeFilterExp(dst, count, stride);
                swap_elements(dst, count, stride, 4);
                break;
            case cgltf_meshopt_compression_filter_color:
                swap_elements(dst, count, stride, stride / 4);
                meshopt_decodeFilterColor(dst, count, stride);
                swap_elements(dst, count, stride, stride / 4);
                break;
            case cgltf_meshopt_compression_filter_none:
            default:
                break;
            }
        }
    } // namespace

    bool decode_meshopt(cgltf_data &data, std::string &error)
    {
        if (!check_meshopt_filters(data, error))
        {
            return false;
        }
        for (cgltf_size i = 0; i < data.buffer_views_count; ++i)
        {
            cgltf_buffer_view &view = data.buffer_views[i];
            if (!view.has_meshopt_compression)
            {
                continue;
            }
            const cgltf_meshopt_compression &mc = view.meshopt_compression;
            const auto named = [&i](const char *reason) { return "buffer view " + std::to_string(i) + ": " + reason; };
            const size_t offset = mc.offset;
            const size_t size = mc.size;
            const size_t stride = mc.stride;
            const size_t count = mc.count;
            size_t dst_size = 0;
            if (!checked_mul(count, stride, dst_size))
            {
                error = named("size overflow");
                return false;
            }
            if (dst_size == 0)
            {
                continue; // empty view: nothing to decode, leave data unset
            }
            if (mc.buffer == nullptr || mc.buffer->data == nullptr)
            {
                error = named("compressed buffer not loaded");
                return false;
            }
            void *dst = data.memory.alloc_func(data.memory.user_data, dst_size);
            if (dst == nullptr)
            {
                error = "out of memory";
                return false;
            }
            // The block must belong to the view before decoding: cgltf_free releases every
            // view's data through data.memory on any exit.
            view.data = dst;
            const auto *src = static_cast<const uint8_t *>(mc.buffer->data) + offset;
            int rc = 0;
            switch (mc.mode)
            {
            case cgltf_meshopt_compression_mode_attributes:
                rc = meshopt_decodeVertexBuffer(dst, count, stride, src, size);
                break;
            case cgltf_meshopt_compression_mode_triangles:
                rc = meshopt_decodeIndexBuffer(dst, count, stride, src, size);
                break;
            case cgltf_meshopt_compression_mode_indices:
                rc = meshopt_decodeIndexSequence(dst, count, stride, src, size);
                break;
            default:
                error = named("unsupported meshopt mode");
                return false;
            }
            if (rc != 0)
            {
                error = named("corrupt meshopt stream");
                return false;
            }
            if (mc.mode == cgltf_meshopt_compression_mode_attributes)
            {
                apply_filter(mc.filter, dst, count, stride);
            }
            else
            {
                // The index decoders write host-order elements; the view holds little-endian.
                swap_elements(dst, count, stride, stride);
            }
        }
        return true;
    }
} // namespace importer::gltf

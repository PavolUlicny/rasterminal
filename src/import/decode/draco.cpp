#include "src/import/decode/draco.h"

#include "src/import/byte_reader.h"

// Confine Draco headers and suppress their GCC LTO warnings in this translation unit.
#if defined(__GNUC__) && !defined(__clang__)
#pragma GCC diagnostic ignored "-Wmaybe-uninitialized"
#endif

#include "draco/attributes/geometry_indices.h"
#include "draco/attributes/point_attribute.h"
#include "draco/compression/config/compression_shared.h"
#include "draco/compression/decode.h"
#include "draco/core/decoder_buffer.h"
#include "draco/core/draco_types.h"
#include "draco/mesh/mesh.h"
#include "draco/point_cloud/point_cloud.h"

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <map>
#include <memory> // IWYU pragma: keep, std::unique_ptr<draco::Mesh> below; clangd can't trace it through Draco's StatusOr::value()
#include <new>
#include <string>
#include <utility>
#include <vector>

namespace importer::decode
{
    namespace
    {
        // Draco's input is char-typed; the bridge through void avoids reinterpret_cast.
        const char *draco_bytes(const uint8_t *data) noexcept
        {
            // NOLINTNEXTLINE(bugprone-casting-through-void) the check asks for reinterpret_cast, forbidden project-wide
            return static_cast<const char *>(static_cast<const void *>(data));
        }

        // Bound our output allocations to 200 times the input size. Draco may allocate before
        // exposing decoded counts, and its API offers no earlier bound.
        constexpr size_t MAX_EXPANSION = 200;

        [[nodiscard]] std::string attribute_name(uint32_t unique_id)
        {
            return "draco: attribute with unique id " + std::to_string(unique_id);
        }
    } // namespace

    bool decode_draco(
        const uint8_t *data,
        size_t size,
        std::vector<DracoAttribute> &attributes,
        DracoGeometry &out,
        std::string &error
    )
    {
        if (data == nullptr || size == 0)
        {
            error = "draco: empty input";
            return false;
        }

        // Draco reads its bitstream through host-order memcpy (DecoderBuffer::Peek), so it
        // cannot decode on a big-endian host; say so instead of reporting a corrupt stream.
        if constexpr (HOST_ORDER == ByteOrder::Big)
        {
            error = "draco: Draco-compressed meshes are not supported on big-endian hosts";
            return false;
        }

        // The geometry type is read from its own buffer view over the bytes so the decode call
        // below still starts at the beginning of the stream.
        draco::DecoderBuffer type_buffer;
        type_buffer.Init(draco_bytes(data), size);
        const auto type = draco::Decoder::GetEncodedGeometryType(&type_buffer);
        if (!type.ok() || (type.value() != draco::TRIANGULAR_MESH && type.value() != draco::POINT_CLOUD))
        {
            error = "draco: stream is not a mesh or point cloud";
            return false;
        }

        draco::DecoderBuffer decode_buffer;
        decode_buffer.Init(draco_bytes(data), size);
        draco::Decoder decoder;
        // One owner per geometry kind; `geometry` views it without RTTI, which the project
        // builds without.
        std::unique_ptr<draco::Mesh> mesh;        // set for a triangular mesh
        std::unique_ptr<draco::PointCloud> cloud; // set for a point cloud
        const draco::PointCloud *geometry = nullptr;
        if (type.value() == draco::TRIANGULAR_MESH)
        {
            auto result = decoder.DecodeMeshFromBuffer(&decode_buffer);
            if (!result.ok())
            {
                error = "draco: corrupt stream";
                return false;
            }
            mesh = std::move(result).value();
            geometry = mesh.get();
        }
        else
        {
            auto result = decoder.DecodePointCloudFromBuffer(&decode_buffer);
            if (!result.ok())
            {
                error = "draco: corrupt stream";
                return false;
            }
            cloud = std::move(result).value();
            geometry = cloud.get();
        }

        const size_t points = geometry->num_points();
        const size_t faces = mesh != nullptr ? mesh->num_faces() : 0;
        if (points / MAX_EXPANSION > size || faces / MAX_EXPANSION > size)
        {
            error = "draco: decoded geometry is too large";
            return false;
        }
        size_t index_count = 0;
        if (mesh != nullptr && !checked_mul(faces, 3, index_count))
        {
            error = "draco: decoded geometry is too large";
            return false;
        }

        // Resolve and bound every attribute before any output is resized. Draco's conversion
        // API takes the component count as int8_t, so wider requests cannot be converted.
        // Draco's own lookup by unique id scans its attributes; the first of a repeated id counts.
        std::map<uint32_t, const draco::PointAttribute *> by_id;
        for (int32_t i = 0; i < geometry->num_attributes(); ++i)
        {
            by_id.emplace(geometry->attribute(i)->unique_id(), geometry->attribute(i));
        }
        for (const DracoAttribute &request : attributes)
        {
            const auto found = by_id.find(request.unique_id);
            const draco::PointAttribute *attribute = found != by_id.end() ? found->second : nullptr;
            if (attribute == nullptr)
            {
                error = "draco: no attribute with unique id " + std::to_string(request.unique_id);
                return false;
            }
            if (attribute->num_components() != request.components)
            {
                error = attribute_name(request.unique_id) + " has " + std::to_string(attribute->num_components()) +
                        " components, not " + std::to_string(request.components);
                return false;
            }
            if (request.components > 127)
            {
                error = attribute_name(request.unique_id) + " has too many components to convert";
                return false;
            }
            size_t total = 0;
            if (!checked_mul(points, request.components, total) || total / MAX_EXPANSION > size)
            {
                error = attribute_name(request.unique_id) + " is too large to decode";
                return false;
            }
        }

        try
        {
            out.indices.clear();
            for (DracoAttribute &request : attributes)
            {
                const size_t total = points * request.components;
                if (request.integer)
                {
                    request.uints.clear();
                    request.uints.resize(total);
                }
                else
                {
                    request.floats.clear();
                    request.floats.resize(total);
                }
            }
            if (mesh != nullptr)
            {
                out.indices.resize(index_count);
            }
        }
        catch (const std::bad_alloc &)
        {
            error = "out of memory";
            return false;
        }
        out.points = points;

        std::array<int64_t, 127> whole{}; // one value; wider requests were rejected above
        for (DracoAttribute &request : attributes)
        {
            const draco::PointAttribute *attribute = by_id.at(request.unique_id);
            const auto components = static_cast<int8_t>(request.components);
            for (size_t i = 0; i < points; ++i)
            {
                const draco::PointIndex point(static_cast<uint32_t>(i));
                bool converted = false;
                if (request.integer)
                {
                    converted = attribute->ConvertValue<uint32_t>(
                        attribute->mapped_index(point), components, request.uints.data() + (i * request.components)
                    );
                }
                else if (request.normalize_by.has_value() && draco::IsDataTypeIntegral(attribute->data_type()))
                {
                    converted =
                        attribute->ConvertValue<int64_t>(attribute->mapped_index(point), components, whole.data());
                    const float divisor = request.normalize_by.value_or(0.0f);
                    std::transform(
                        whole.begin(), whole.begin() + components, request.floats.data() + (i * request.components),
                        [divisor](int64_t value)
                        {
                            const auto v = static_cast<float>(value);
                            return divisor != 0.0f ? std::max(v / divisor, -1.0f) : v;
                        }
                    );
                }
                else
                {
                    converted = attribute->ConvertValue<float>(
                        attribute->mapped_index(point), components, request.floats.data() + (i * request.components)
                    );
                }
                if (!converted)
                {
                    error = attribute_name(request.unique_id) + " could not be converted";
                    return false;
                }
            }
        }

        if (mesh != nullptr)
        {
            for (size_t f = 0; f < faces; ++f)
            {
                const draco::Mesh::Face &face = mesh->face(draco::FaceIndex(static_cast<uint32_t>(f)));
                out.indices[(f * 3) + 0] = face[0].value();
                out.indices[(f * 3) + 1] = face[1].value();
                out.indices[(f * 3) + 2] = face[2].value();
            }
        }
        return true;
    }
} // namespace importer::decode

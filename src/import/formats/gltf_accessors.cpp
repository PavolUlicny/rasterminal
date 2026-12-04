#include "src/import/formats/gltf_accessors.h"

#include "src/import/byte_reader.h"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <new>
#include <string>
#include <vector>

#include "cgltf.h"

namespace importer::gltf
{
    namespace
    {
        constexpr size_t round_up_4(size_t value) noexcept
        {
            return (value + 3) & ~static_cast<size_t>(3);
        }

        // Byte width of a component type cgltf marks valid; false for anything else.
        bool component_type_size(cgltf_component_type type, size_t &size) noexcept
        {
            switch (type)
            {
            case cgltf_component_type_r_8:
            case cgltf_component_type_r_8u:
                size = 1;
                return true;
            case cgltf_component_type_r_16:
            case cgltf_component_type_r_16u:
                size = 2;
                return true;
            case cgltf_component_type_r_32u:
            case cgltf_component_type_r_32f:
                size = 4;
                return true;
            default:
                return false;
            }
        }

        // Matrix dimension, 0 for SCALAR and VECn.
        size_t matrix_dimension(cgltf_type type) noexcept
        {
            switch (type)
            {
            case cgltf_type_mat2:
                return 2;
            case cgltf_type_mat3:
                return 3;
            case cgltf_type_mat4:
                return 4;
            default:
                return 0;
            }
        }

        // Where one element's components sit. Matrices are column-major, and with 1- or 2-byte
        // components every column is padded to a multiple of 4 bytes, so the element size is
        // not just components * component_size.
        struct Layout
        {
            size_t components = 0;     // values per element
            size_t component_size = 0; // bytes per component
            size_t matrix_dim = 0;     // 0 for SCALAR and VECn
            size_t column_stride = 0;  // bytes per padded matrix column; 0 when unpadded
            size_t elem = 0;           // bytes per element, padding included
            // Bytes the last element needs: a padded matrix's final column ends at its last
            // component, so the padding after it may lie past the buffer view.
            size_t extent = 0;
        };

        bool accessor_layout(const cgltf_accessor &accessor, Layout &layout, std::string &error)
        {
            const size_t components = component_count(accessor);
            if (components == 0)
            {
                error = "accessor type is not valid";
                return false;
            }
            size_t component_size = 0;
            if (!component_type_size(accessor.component_type, component_size))
            {
                error = "accessor component type is not valid";
                return false;
            }
            const size_t dim = matrix_dimension(accessor.type);
            layout.components = components;
            layout.component_size = component_size;
            layout.matrix_dim = dim;
            if (dim == 0)
            {
                layout.elem = components * component_size;
            }
            else if (component_size == 4)
            {
                layout.elem = dim * dim * 4;
            }
            else
            {
                layout.column_stride = round_up_4(dim * component_size);
                layout.elem = dim * layout.column_stride;
            }
            layout.extent =
                layout.column_stride == 0 ? layout.elem : ((dim - 1) * layout.column_stride) + (dim * component_size);
            return true;
        }

        // Byte offset of component c inside one element (column-major for matrices).
        size_t component_offset(const Layout &layout, size_t c) noexcept
        {
            if (layout.column_stride == 0)
            {
                return c * layout.component_size;
            }
            return ((c / layout.matrix_dim) * layout.column_stride) + ((c % layout.matrix_dim) * layout.component_size);
        }

        // The bytes of a buffer view: its own decoded data, or its slice of the buffer. The
        // buffer bound uses the declared byteLength, which Document guarantees is a lower bound
        // of the bytes it loaded.
        bool view_bytes(const cgltf_buffer_view &view, const uint8_t *&data, size_t &avail, std::string &error)
        {
            if (view.data != nullptr)
            {
                data = static_cast<const uint8_t *>(view.data);
                avail = view.size;
                return true;
            }
            if (view.buffer == nullptr || view.buffer->data == nullptr)
            {
                error = "buffer view has no data";
                return false;
            }
            size_t end = 0;
            if (!checked_add(view.offset, view.size, end) || end > view.buffer->size)
            {
                error = "buffer view does not fit in its buffer";
                return false;
            }
            data = static_cast<const uint8_t *>(view.buffer->data) + view.offset;
            avail = view.size;
            return true;
        }

        // The accessor's element bytes. Null data with zero avail means every element is zero
        // (the accessor has no buffer view), and sparse may still substitute values.
        bool accessor_bytes(
            const cgltf_accessor &accessor,
            const Layout &layout,
            const uint8_t *&data,
            size_t &avail,
            size_t &stride,
            std::string &error
        )
        {
            if (accessor.buffer_view == nullptr)
            {
                data = nullptr;
                avail = 0;
                stride = layout.elem;
                return true;
            }
            if (!view_bytes(*accessor.buffer_view, data, avail, error))
            {
                return false;
            }
            stride = accessor.buffer_view->stride != 0 ? accessor.buffer_view->stride : layout.elem;
            if (accessor.count > 0)
            {
                size_t span = 0;
                size_t last = 0;
                size_t end = 0;
                if (!checked_mul(stride, accessor.count - 1, span) || !checked_add(accessor.offset, span, last) ||
                    !checked_add(last, layout.extent, end) || end > avail)
                {
                    error = "accessor does not fit in its buffer view";
                    return false;
                }
            }
            return true;
        }

        uint32_t load_index(const uint8_t *p, size_t size) noexcept
        {
            if (size == 1)
            {
                return load_le<uint8_t>(p);
            }
            if (size == 2)
            {
                return load_le<uint16_t>(p);
            }
            return load_le<uint32_t>(p);
        }

        // The sparse index and value bytes, plus a validation pass over the indices so nothing
        // is written to the output before every index has been checked.
        struct SparseBytes
        {
            size_t count = 0;
            const uint8_t *indices = nullptr;
            size_t indices_offset = 0;
            size_t index_size = 0;
            const uint8_t *values = nullptr;
            size_t values_offset = 0;
        };

        bool sparse_bytes(const cgltf_accessor &accessor, const Layout &layout, SparseBytes &sparse, std::string &error)
        {
            const cgltf_accessor_sparse &declared = accessor.sparse;
            if (declared.indices_buffer_view == nullptr)
            {
                error = "sparse accessor has no indices buffer view";
                return false;
            }
            if (declared.values_buffer_view == nullptr)
            {
                error = "sparse accessor has no values buffer view";
                return false;
            }
            switch (declared.indices_component_type)
            {
            case cgltf_component_type_r_8u:
                sparse.index_size = 1;
                break;
            case cgltf_component_type_r_16u:
                sparse.index_size = 2;
                break;
            case cgltf_component_type_r_32u:
                sparse.index_size = 4;
                break;
            default:
                error = "sparse indices component type is not valid";
                return false;
            }
            size_t indices_avail = 0;
            if (!view_bytes(*declared.indices_buffer_view, sparse.indices, indices_avail, error))
            {
                return false;
            }
            size_t values_avail = 0;
            if (!view_bytes(*declared.values_buffer_view, sparse.values, values_avail, error))
            {
                return false;
            }
            sparse.count = declared.count;
            sparse.indices_offset = declared.indices_byte_offset;
            sparse.values_offset = declared.values_byte_offset;

            size_t indices_end = 0;
            size_t values_end = 0;
            if (!checked_mul(sparse.index_size, sparse.count, indices_end) ||
                !checked_add(sparse.indices_offset, indices_end, indices_end) || indices_end > indices_avail)
            {
                error = "sparse indices do not fit in their buffer view";
                return false;
            }
            if (sparse.count != 0 &&
                (!checked_mul(layout.elem, sparse.count - 1, values_end) ||
                 !checked_add(values_end, layout.extent, values_end) ||
                 !checked_add(sparse.values_offset, values_end, values_end) || values_end > values_avail))
            {
                error = "sparse values do not fit in their buffer view";
                return false;
            }
            uint32_t previous = 0;
            for (size_t i = 0; i < sparse.count; ++i)
            {
                const uint32_t index =
                    load_index(sparse.indices + sparse.indices_offset + (i * sparse.index_size), sparse.index_size);
                if (index >= accessor.count)
                {
                    error = "sparse index is out of range";
                    return false;
                }
                if (i > 0 && index <= previous)
                {
                    error = "sparse indices are not strictly increasing";
                    return false;
                }
                previous = index;
            }
            return true;
        }

        float as_float(const cgltf_accessor &accessor, const uint8_t *p) noexcept
        {
            switch (accessor.component_type)
            {
            case cgltf_component_type_r_8:
            {
                const auto v = static_cast<float>(load_le<int8_t>(p));
                return accessor.normalized != 0 ? std::max(v / 127.0f, -1.0f) : v;
            }
            case cgltf_component_type_r_8u:
            {
                const auto v = static_cast<float>(load_le<uint8_t>(p));
                return accessor.normalized != 0 ? v / 255.0f : v;
            }
            case cgltf_component_type_r_16:
            {
                const auto v = static_cast<float>(load_le<int16_t>(p));
                return accessor.normalized != 0 ? std::max(v / 32767.0f, -1.0f) : v;
            }
            case cgltf_component_type_r_16u:
            {
                const auto v = static_cast<float>(load_le<uint16_t>(p));
                return accessor.normalized != 0 ? v / 65535.0f : v;
            }
            case cgltf_component_type_r_32u:
                return static_cast<float>(load_le<uint32_t>(p));
            case cgltf_component_type_r_32f:
                return load_le<float>(p);
            default:
                return 0.0f; // unreachable: accessor_layout rejects the component type first
            }
        }

        uint32_t as_uint(const cgltf_accessor &accessor, const uint8_t *p) noexcept
        {
            switch (accessor.component_type)
            {
            case cgltf_component_type_r_8u:
                return load_le<uint8_t>(p);
            case cgltf_component_type_r_16u:
                return load_le<uint16_t>(p);
            case cgltf_component_type_r_32u:
                return load_le<uint32_t>(p);
            default:
                return 0; // unreachable: read_uints rejects the component type first
            }
        }

        // Shared by read_floats and read_uints: validation first, one output resize, then the
        // values. Bounds are proven before any load, so the loops need no per-element checks.
        template <typename T>
        bool read_values(
            const cgltf_accessor &accessor,
            std::vector<T> &out,
            T (*read)(const cgltf_accessor &, const uint8_t *) noexcept,
            ZeroFillBudget &budget,
            std::string &error
        )
        {
            // glTF requires count >= 1; an empty index accessor would otherwise mean "vertices
            // in order" to the scene.
            if (accessor.count == 0)
            {
                error = "accessor " + std::to_string(budget.index(accessor)) + ": count is 0";
                return false;
            }
            Layout layout;
            if (!accessor_layout(accessor, layout, error))
            {
                return false;
            }
            const uint8_t *data = nullptr;
            size_t avail = 0;
            size_t stride = 0;
            if (!accessor_bytes(accessor, layout, data, avail, stride, error))
            {
                return false;
            }
            SparseBytes sparse;
            if (accessor.is_sparse != 0 && !sparse_bytes(accessor, layout, sparse, error))
            {
                return false;
            }

            size_t total = 0;
            if (!checked_mul(accessor.count, layout.components, total))
            {
                error = "accessor is too large to read";
                return false;
            }
            if (accessor.buffer_view == nullptr)
            {
                const auto elements = static_cast<uint64_t>(total);
                if (elements > UINT64_MAX / sizeof(T) || !budget.take(elements * sizeof(T)))
                {
                    error = "accessor " + std::to_string(budget.index(accessor)) + ": " +
                            std::to_string(accessor.count) + " zero-filled elements exceed what the file can justify";
                    return false;
                }
            }
            try
            {
                out.assign(total, T{});
            }
            catch (const std::bad_alloc &)
            {
                error = "out of memory";
                return false;
            }

            if (data != nullptr)
            {
                for (size_t i = 0; i < accessor.count; ++i)
                {
                    const uint8_t *element = data + accessor.offset + (stride * i);
                    T *values = out.data() + (i * layout.components);
                    for (size_t c = 0; c < layout.components; ++c)
                    {
                        values[c] = read(accessor, element + component_offset(layout, c));
                    }
                }
            }
            if (accessor.is_sparse != 0)
            {
                for (size_t i = 0; i < sparse.count; ++i)
                {
                    const uint32_t index =
                        load_index(sparse.indices + sparse.indices_offset + (i * sparse.index_size), sparse.index_size);
                    const uint8_t *element = sparse.values + sparse.values_offset + (i * layout.elem);
                    T *values = out.data() + (index * layout.components);
                    for (size_t c = 0; c < layout.components; ++c)
                    {
                        values[c] = read(accessor, element + component_offset(layout, c));
                    }
                }
            }
            return true;
        }
    } // namespace

    ZeroFillBudget::ZeroFillBudget(const cgltf_data &data, uint64_t limit) noexcept : data_(&data), limit_(limit) {}

    size_t ZeroFillBudget::index(const cgltf_accessor &accessor) const noexcept
    {
        return cgltf_accessor_index(data_, &accessor);
    }

    bool ZeroFillBudget::take(uint64_t bytes) noexcept
    {
        if (bytes > limit_ - spent_)
        {
            return false;
        }
        spent_ += bytes;
        return true;
    }

    uint64_t zero_fill_limit(uint64_t bytes) noexcept
    {
        constexpr uint64_t minimum = UINT64_C(64) * 1024 * 1024;
        // Saturates: no file is large enough to reach it, but the product must not wrap.
        const uint64_t scaled = bytes > UINT64_MAX / 16 ? UINT64_MAX : bytes * 16;
        return std::max(minimum, scaled);
    }

    const char *component_type_name(cgltf_component_type type) noexcept
    {
        switch (type)
        {
        case cgltf_component_type_r_8:
            return "BYTE";
        case cgltf_component_type_r_8u:
            return "UNSIGNED_BYTE";
        case cgltf_component_type_r_16:
            return "SHORT";
        case cgltf_component_type_r_16u:
            return "UNSIGNED_SHORT";
        case cgltf_component_type_r_32u:
            return "UNSIGNED_INT";
        case cgltf_component_type_r_32f:
            return "FLOAT";
        case cgltf_component_type_invalid:
        case cgltf_component_type_max_enum:
            break;
        }
        return "invalid";
    }

    const char *type_name(cgltf_type type) noexcept
    {
        switch (type)
        {
        case cgltf_type_scalar:
            return "SCALAR";
        case cgltf_type_vec2:
            return "VEC2";
        case cgltf_type_vec3:
            return "VEC3";
        case cgltf_type_vec4:
            return "VEC4";
        case cgltf_type_mat2:
            return "MAT2";
        case cgltf_type_mat3:
            return "MAT3";
        case cgltf_type_mat4:
            return "MAT4";
        case cgltf_type_invalid:
        case cgltf_type_max_enum:
            break;
        }
        return "invalid";
    }

    size_t component_count(const cgltf_accessor &accessor) noexcept
    {
        switch (accessor.type)
        {
        case cgltf_type_scalar:
            return 1;
        case cgltf_type_vec2:
            return 2;
        case cgltf_type_vec3:
            return 3;
        case cgltf_type_vec4:
        case cgltf_type_mat2:
            return 4;
        case cgltf_type_mat3:
            return 9;
        case cgltf_type_mat4:
            return 16;
        default:
            return 0;
        }
    }

    bool
    read_floats(const cgltf_accessor &accessor, std::vector<float> &out, ZeroFillBudget &budget, std::string &error)
    {
        if (accessor.normalized != 0 && accessor.component_type == cgltf_component_type_r_32u)
        {
            error = "UNSIGNED_INT accessors cannot be normalized";
            return false;
        }
        return read_values(accessor, out, as_float, budget, error);
    }

    bool
    read_uints(const cgltf_accessor &accessor, std::vector<uint32_t> &out, ZeroFillBudget &budget, std::string &error)
    {
        switch (accessor.component_type)
        {
        case cgltf_component_type_r_8u:
        case cgltf_component_type_r_16u:
        case cgltf_component_type_r_32u:
            break;
        default:
            error = "accessor component type must be UNSIGNED_BYTE, UNSIGNED_SHORT or UNSIGNED_INT";
            return false;
        }
        if (accessor.normalized != 0)
        {
            error = "a normalized accessor cannot be read as integers";
            return false;
        }
        return read_values(accessor, out, as_uint, budget, error);
    }
} // namespace importer::gltf

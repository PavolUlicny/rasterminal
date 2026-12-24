#pragma once

#include <cstddef>
#include <cstdint>
#include <memory>
#include <new> // IWYU pragma: keep (placement new)
#include <string>
#include <string_view>
#include <type_traits>
#include <utility>
#include <vector>

namespace platform
{
    class ThreadPool;
} // namespace platform

// Reads the polygonal statements of a Wavefront OBJ file (FILE FORMATS 4.2, appendix B1) into
// flat arrays, without interpreting them for a scene.
namespace importer::obj
{
    inline constexpr uint32_t kAbsent = UINT32_MAX;

    // Leaves the entries a resize adds without a value unwritten, so the reader can size an
    // array once and fill it from several threads: the first write to fresh memory is most of
    // a copy's cost, and a value-initialising resize would make it on one thread.
    template <typename T> class Uninitialized : public std::allocator<T>
    {
      public:
        template <typename U> struct rebind
        {
            using other = Uninitialized<U>;
        };

        Uninitialized() noexcept = default;
        template <typename U> explicit Uninitialized(const Uninitialized<U> & /*other*/) noexcept {}

        // The standard library's containers call it.
        // cppcheck-suppress unusedFunction
        template <typename U> void construct(U *place) noexcept(std::is_nothrow_default_constructible_v<U>)
        {
            ::new (static_cast<void *>(place)) U;
        }

        template <typename U, typename... Args> void construct(U *place, Args &&...args)
        {
            ::new (static_cast<void *>(place)) U(std::forward<Args>(args)...);
        }
    };

    template <typename T> using Array = std::vector<T, Uninitialized<T>>;

    // Zero-based indices into Document's arrays; kAbsent where the corner names none. No
    // default member values, which would make Array write every entry it adds.
    struct Corner
    {
        uint32_t position;
        uint32_t texcoord;
        uint32_t normal;
    };

    enum class Kind : uint8_t
    {
        Face,  // f
        Line,  // l
        Point, // p
    };

    // The state an element was read under. Names index Document::objects, group_names and
    // material_names; kAbsent before the file's first o, g or usemtl.
    struct ElementState
    {
        uint32_t object = kAbsent;
        uint32_t groups = kAbsent;
        uint32_t material = kAbsent;
        Kind kind = Kind::Face;
        bool texcoords = false; // every corner names a texture vertex
        bool normals = false;   // every corner names a normal

        bool operator==(const ElementState &other) const noexcept
        {
            return object == other.object && groups == other.groups && material == other.material &&
                   kind == other.kind && texcoords == other.texcoords && normals == other.normals;
        }
    };

    // No default member values, as for Corner.
    struct Element
    {
        uint32_t corners;   // consecutive entries of Document::corners
        uint32_t smoothing; // `s` group; 0 is off
        uint32_t state;     // index into Document::states
    };

    // A statement the reader recognized but does not read, or does not know.
    struct Skipped
    {
        std::string keyword;
        uint64_t count = 0;
        bool known = false; // part of the format (free-form geometry, render attributes, call)
    };

    struct Document
    {
        Array<double> positions; // x y z per v
        // r g b per v, filled once any v has a color; `colored` says which do.
        Array<float> colors;
        Array<uint8_t> colored;
        Array<float> texcoords; // u v per vt
        Array<float> normals;   // x y z per vn
        Array<Corner> corners;
        Array<Element> elements;
        std::vector<ElementState> states; // distinct, in first-use order
        std::vector<std::string> objects;
        std::vector<std::string> group_names; // a g statement's names as written
        std::vector<std::string> material_names;
        std::vector<std::string> libraries; // mtllib arguments as written, in file order
        std::vector<Skipped> skipped;       // in order of first appearance
        bool smoothing = false;             // the file has an s statement
        bool weights = false;               // some v states a weight other than 1
        bool depths = false;                // some vt states a nonzero w
    };

    struct ReadOptions
    {
        platform::ThreadPool *pool = nullptr; // null reads on the caller
        // Bytes read per pass, split among the pool's slots; 0 picks a size from their count.
        size_t block_bytes = 0;
    };

    // False with `error` set when the file cannot be read or breaks the format's rules.
    [[nodiscard]] bool read_obj(const std::string &path, const ReadOptions &options, Document &out, std::string &error);

    // The same for text already in memory, split into a piece per pool slot.
    [[nodiscard]] bool parse_obj(std::string_view text, platform::ThreadPool *pool, Document &out, std::string &error);
} // namespace importer::obj

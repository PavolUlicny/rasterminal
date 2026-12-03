#include "src/import/formats/obj_reader.h"

#include "src/import/formats/obj_text.h"
#include "src/import/numbers.h"
#include "src/platform/scoped_threads.h"

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <exception>
#include <filesystem>
#include <fstream>
#include <functional>
#include <ios>
#include <string>
#include <system_error>
#include <string_view>
#include <unordered_map>
#include <utility>
#include <vector>

namespace importer::obj
{
    namespace
    {
        // A name or smoothing group a chunk has not set yet: the value at the chunk's start.
        constexpr uint32_t kInherit = UINT32_MAX;
        // Largest count of v, vt or vn: indices must stay below kAbsent and kBefore.
        constexpr uint64_t kMaxVertices = UINT32_MAX - 2;
        // A relative index that points before the file's first vertex.
        constexpr uint32_t kBefore = UINT32_MAX - 1;

        // Per-corner flags for relative (negative) indices, which a chunk resolves against its
        // own counts and the merge against the counts before the chunk.
        constexpr uint8_t kRelativePosition = 1U;
        constexpr uint8_t kRelativeTexcoord = 2U;
        constexpr uint8_t kRelativeNormal = 4U;
        // The index lies that many entries before the chunk's first one.
        constexpr uint8_t kBeforeShift = 3U;

        constexpr std::array<std::string_view, 27> kKnownSkipped = {
            "vp",       "cstype", "deg",    "bmat",   "step",       "curv",      "curv2", "surf",  "parm",
            "trim",     "hole",   "scrv",   "sp",     "end",        "con",       "mg",    "bevel", "c_interp",
            "d_interp", "lod",    "maplib", "usemap", "shadow_obj", "trace_obj", "ctech", "stech", "call",
        };

        struct LocalState
        {
            uint32_t object = kInherit;
            uint32_t groups = kInherit;
            uint32_t material = kInherit;
            Kind kind = Kind::Face;
            bool texcoords = false;
            bool normals = false;

            bool operator==(const LocalState &other) const noexcept
            {
                return object == other.object && groups == other.groups && material == other.material &&
                       kind == other.kind && texcoords == other.texcoords && normals == other.normals;
            }
        };

        template <typename State> struct StateHash
        {
            size_t operator()(const State &state) const noexcept
            {
                uint64_t hash = state.object;
                hash = (hash * 0x9E3779B97F4A7C15ULL) ^ state.groups;
                hash = (hash * 0x9E3779B97F4A7C15ULL) ^ state.material;
                hash = (hash * 0x9E3779B97F4A7C15ULL) ^ (static_cast<uint64_t>(state.kind) << 2U |
                                                         (state.texcoords ? 2U : 0U) | (state.normals ? 1U : 0U));
                const uint64_t mixed = hash ^ (hash >> 32U);
                return static_cast<size_t>(mixed);
            }
        };

        struct Names
        {
            std::vector<std::string> list;
            std::unordered_map<std::string, uint32_t> index;

            uint32_t intern(std::string_view name)
            {
                const auto [found, inserted] = index.try_emplace(std::string(name), static_cast<uint32_t>(list.size()));
                if (inserted)
                {
                    list.emplace_back(name);
                }
                return found->second;
            }
        };

        void count_skipped(std::vector<Skipped> &skipped, std::string_view keyword, uint64_t count, bool known)
        {
            const auto found = std::find_if(
                skipped.begin(), skipped.end(), [&](const Skipped &entry) { return entry.keyword == keyword; }
            );
            if (found != skipped.end())
            {
                found->count += count;
                return;
            }
            skipped.push_back(Skipped{ std::string(keyword), count, known });
        }

        // What one piece of the file holds, with indices and names local to it.
        struct Chunk
        {
            std::vector<double> positions;
            std::vector<float> colors;
            std::vector<uint8_t> colored;
            std::vector<float> texcoords;
            std::vector<float> normals;
            std::vector<Corner> corners;
            std::vector<uint8_t> relative; // per corner once any index is relative
            std::vector<Element> elements; // smoothing kInherit until the chunk's first s
            std::vector<LocalState> states;
            std::unordered_map<LocalState, uint32_t, StateHash<LocalState>> state_index;
            Names objects;
            Names groups;
            Names materials;
            std::vector<std::string> libraries;
            std::vector<Skipped> skipped;
            LocalState current; // kind and attributes unused
            uint32_t smoothing = kInherit;
            bool smoothing_stated = false;
            bool weights = false;
            bool depths = false;
            uint64_t lines = 0;
            std::string error;
            uint64_t error_line = 0;
        };

        class ChunkParser
        {
          public:
            explicit ChunkParser(Chunk &chunk) : chunk_(chunk) {}

            void parse(std::string_view text)
            {
                Statements statements(text, 1);
                std::string_view statement;
                uint64_t line = 0;
                while (statements.next(statement, line))
                {
                    if (!dispatch(statement))
                    {
                        chunk_.error_line = line;
                        break;
                    }
                }
                chunk_.lines = statements.line() - 1;
            }

          private:
            bool fail(std::string message)
            {
                chunk_.error = std::move(message);
                return false;
            }

            // The statement's numbers, up to a token starting with '#'.
            template <typename T, size_t N>
            bool numbers(std::string_view keyword, std::string_view rest, std::array<T, N> &out, size_t &count)
            {
                count = 0;
                while (true)
                {
                    const std::string_view token = take_token(rest);
                    if (token.empty() || token.front() == '#')
                    {
                        return true;
                    }
                    if (count == N)
                    {
                        return fail(std::string(keyword) + " has more than " + std::to_string(N) + " numbers");
                    }
                    const Parsed parsed = parse_decimal(token, out[count]);
                    if (parsed == Parsed::TooLarge)
                    {
                        return fail(std::string(keyword) + " value '" + std::string(token) + "' is out of range");
                    }
                    if (parsed != Parsed::Number)
                    {
                        return fail(std::string(keyword) + " value '" + std::string(token) + "' is not a number");
                    }
                    count++;
                }
            }

            bool vertex(std::string_view rest)
            {
                std::array<double, 7> values{};
                size_t count = 0;
                if (!numbers("v", rest, values, count))
                {
                    return false;
                }
                if (count != 3 && count != 4 && count != 6)
                {
                    return fail("v takes 3, 4 or 6 numbers, not " + std::to_string(count));
                }
                chunk_.positions.insert(chunk_.positions.end(), values.begin(), values.begin() + 3);
                chunk_.weights = chunk_.weights || (count == 4 && values[3] != 1.0);
                const size_t vertices = chunk_.positions.size() / 3;
                if (count == 6)
                {
                    // Colors are read as floats from the text, not rounded through the double.
                    std::array<float, 3> color{};
                    std::string_view tokens = rest;
                    for (size_t i = 0; i < 3; i++)
                    {
                        (void)take_token(tokens);
                    }
                    for (float &channel : color)
                    {
                        if (parse_decimal(take_token(tokens), channel) != Parsed::Number)
                        {
                            return fail("v color is out of range");
                        }
                    }
                    if (chunk_.colored.empty())
                    {
                        chunk_.colors.assign((vertices - 1) * 3, 1.0f);
                        chunk_.colored.assign(vertices - 1, 0);
                    }
                    chunk_.colors.insert(chunk_.colors.end(), color.begin(), color.end());
                    chunk_.colored.push_back(1);
                }
                else if (!chunk_.colored.empty())
                {
                    chunk_.colors.insert(chunk_.colors.end(), { 1.0f, 1.0f, 1.0f });
                    chunk_.colored.push_back(0);
                }
                return true;
            }

            bool texcoord(std::string_view rest)
            {
                std::array<float, 3> values{};
                size_t count = 0;
                if (!numbers("vt", rest, values, count))
                {
                    return false;
                }
                if (count == 0)
                {
                    return fail("vt takes 1 to 3 numbers, not 0");
                }
                chunk_.texcoords.push_back(values[0]);
                chunk_.texcoords.push_back(values[1]);
                chunk_.depths = chunk_.depths || values[2] != 0.0f;
                return true;
            }

            bool normal(std::string_view rest)
            {
                std::array<float, 3> values{};
                size_t count = 0;
                if (!numbers("vn", rest, values, count))
                {
                    return false;
                }
                if (count != 3)
                {
                    return fail("vn takes 3 numbers, not " + std::to_string(count));
                }
                chunk_.normals.insert(chunk_.normals.end(), values.begin(), values.end());
                return true;
            }

            // One index of a corner: a nonzero integer, negative counting back from the
            // statement. `field` receives the index; relative ones also set `flags`.
            bool index(std::string_view &text, size_t defined, uint32_t &field, uint8_t &flags, uint8_t relative_bit)
            {
                const bool negative = !text.empty() && text.front() == '-';
                size_t i = negative ? 1 : 0;
                uint64_t value = 0;
                const size_t digits_begin = i;
                while (i < text.size() && text[i] >= '0' && text[i] <= '9')
                {
                    value = (value * 10U) + static_cast<uint64_t>(text[i] - '0');
                    if (value > UINT32_MAX)
                    {
                        return fail("index '" + std::string(text) + "' is out of range");
                    }
                    i++;
                }
                if (i == digits_begin || value == 0)
                {
                    return fail("'" + std::string(text) + "' is not a vertex index");
                }
                text.remove_prefix(i);
                if (!negative)
                {
                    field = static_cast<uint32_t>(value - 1);
                    return true;
                }
                flags |= relative_bit;
                if (value <= defined)
                {
                    field = static_cast<uint32_t>(defined - value);
                }
                else
                {
                    field = static_cast<uint32_t>(value - defined);
                    flags |= static_cast<uint8_t>(relative_bit << kBeforeShift);
                }
                return true;
            }

            bool element(std::string_view keyword, Kind kind, std::string_view rest)
            {
                const size_t first = chunk_.corners.size();
                bool texcoords = false;
                bool normals = false;
                while (true)
                {
                    std::string_view token = take_token(rest);
                    if (token.empty() || token.front() == '#')
                    {
                        break;
                    }
                    const std::string_view written = token;
                    Corner corner{ kAbsent, kAbsent, kAbsent };
                    uint8_t flags = 0;
                    if (!index(token, chunk_.positions.size() / 3, corner.position, flags, kRelativePosition))
                    {
                        return false;
                    }
                    bool has_texcoord = false;
                    bool has_normal = false;
                    if (!token.empty() && token.front() == '/')
                    {
                        token.remove_prefix(1);
                        if (!token.empty() && token.front() != '/')
                        {
                            has_texcoord = true;
                            if (!index(token, chunk_.texcoords.size() / 2, corner.texcoord, flags, kRelativeTexcoord))
                            {
                                return false;
                            }
                        }
                        if (!token.empty() && token.front() == '/')
                        {
                            token.remove_prefix(1);
                            has_normal = true;
                            if (!index(token, chunk_.normals.size() / 3, corner.normal, flags, kRelativeNormal))
                            {
                                return false;
                            }
                        }
                        else if (!has_texcoord)
                        {
                            return fail("corner '" + std::string(written) + "' is malformed");
                        }
                    }
                    if (!token.empty())
                    {
                        return fail("corner '" + std::string(written) + "' is malformed");
                    }
                    if (chunk_.corners.size() == first)
                    {
                        texcoords = has_texcoord;
                        normals = has_normal;
                    }
                    else if (has_texcoord != texcoords || has_normal != normals)
                    {
                        return fail(
                            std::string(keyword) + " corners name different kinds of vertex data, as in '" +
                            std::string(written) + "'"
                        );
                    }
                    if (flags != 0 || !chunk_.relative.empty())
                    {
                        // Corners before the chunk's first relative index have no flags yet.
                        chunk_.relative.resize(chunk_.corners.size(), 0);
                        chunk_.relative.push_back(flags);
                    }
                    chunk_.corners.push_back(corner);
                }
                const size_t corners = chunk_.corners.size() - first;
                const size_t minimum = kind == Kind::Face ? 3 : kind == Kind::Line ? 2 : 1;
                if (corners < minimum)
                {
                    return fail(
                        std::string(keyword) + " needs at least " + std::to_string(minimum) + " corners, not " +
                        std::to_string(corners)
                    );
                }
                if (corners > UINT32_MAX)
                {
                    return fail(std::string(keyword) + " has too many corners");
                }
                if ((kind == Kind::Line && normals) || (kind == Kind::Point && (texcoords || normals)))
                {
                    return fail(
                        kind == Kind::Line ? "l corners take a vertex and a texture vertex only"
                                           : "p takes vertex numbers only"
                    );
                }
                LocalState state = chunk_.current;
                state.kind = kind;
                state.texcoords = texcoords;
                state.normals = normals;
                const auto [found, inserted] =
                    chunk_.state_index.try_emplace(state, static_cast<uint32_t>(chunk_.states.size()));
                if (inserted)
                {
                    chunk_.states.push_back(state);
                }
                chunk_.elements.push_back(Element{ static_cast<uint32_t>(corners), chunk_.smoothing, found->second });
                return true;
            }

            bool smoothing(std::string_view rest)
            {
                const std::string_view value = take_token(rest);
                const std::string_view after = take_token(rest);
                if (value.empty() || (!after.empty() && after.front() != '#'))
                {
                    return fail("s takes one group number or 'off'");
                }
                chunk_.smoothing_stated = true;
                if (value == "off")
                {
                    chunk_.smoothing = 0;
                    return true;
                }
                uint64_t group = 0;
                for (const char c : value)
                {
                    if (c < '0' || c > '9')
                    {
                        return fail("s group '" + std::string(value) + "' is not a number");
                    }
                    group = (group * 10U) + static_cast<uint64_t>(c - '0');
                    if (group >= kInherit)
                    {
                        return fail("s group '" + std::string(value) + "' is out of range");
                    }
                }
                chunk_.smoothing = static_cast<uint32_t>(group);
                return true;
            }

            bool dispatch(std::string_view statement)
            {
                std::string_view rest = statement;
                const std::string_view keyword = take_token(rest);
                if (keyword == "v")
                {
                    return vertex(rest);
                }
                if (keyword == "f")
                {
                    return element(keyword, Kind::Face, rest);
                }
                if (keyword == "vt")
                {
                    return texcoord(rest);
                }
                if (keyword == "vn")
                {
                    return normal(rest);
                }
                if (keyword == "l")
                {
                    return element(keyword, Kind::Line, rest);
                }
                if (keyword == "p")
                {
                    return element(keyword, Kind::Point, rest);
                }
                if (keyword == "s")
                {
                    return smoothing(rest);
                }
                if (keyword == "g")
                {
                    chunk_.current.groups = chunk_.groups.intern(trim(rest));
                    return true;
                }
                if (keyword == "o")
                {
                    chunk_.current.object = chunk_.objects.intern(trim(rest));
                    return true;
                }
                // Blender writes usemtl without a name for an empty material slot, with or
                // without a newmtl of the empty name.
                if (keyword == "usemtl")
                {
                    chunk_.current.material = chunk_.materials.intern(trim(rest));
                    return true;
                }
                if (keyword == "mtllib")
                {
                    const std::string_view name = trim(rest);
                    if (name.empty())
                    {
                        return fail("mtllib names no material library");
                    }
                    chunk_.libraries.emplace_back(name);
                    return true;
                }
                const bool known =
                    std::find(kKnownSkipped.begin(), kKnownSkipped.end(), keyword) != kKnownSkipped.end() ||
                    keyword == "csh";
                count_skipped(chunk_.skipped, keyword, 1, known);
                return true;
            }

            // The chunk being filled; the parser is never copied or stored.
            // NOLINTNEXTLINE(cppcoreguidelines-avoid-const-or-ref-data-members)
            Chunk &chunk_;
        };

        // Runs task(0) to task(count - 1), each on a thread of its own but the first, which
        // runs on the caller's. The lowest-numbered task's exception reaches the caller once
        // all have finished, as one escaping a thread would end the process.
        template <typename Task> void run(size_t count, const Task &task)
        {
            if (count == 0)
            {
                return;
            }
            std::vector<std::exception_ptr> failures(count);
            const auto guarded = [&](size_t i)
            {
                try
                {
                    task(i);
                }
                catch (...)
                {
                    failures[i] = std::current_exception();
                }
            };
            {
                platform::ScopedThreads threads(count - 1);
                for (size_t i = 1; i < count; i++)
                {
                    threads.launch(std::cref(guarded), i);
                }
                guarded(0);
            }
            for (const std::exception_ptr &failure : failures)
            {
                if (failure)
                {
                    std::rethrow_exception(failure);
                }
            }
        }

        // Copies `count` entries on up to `threads` threads, each taking at least 256 KiB.
        template <typename T> void parallel_copy(const T *from, size_t count, T *to, size_t threads)
        {
            constexpr size_t kMinRange = (size_t{ 1 } << 18U) / sizeof(T);
            const size_t ranges = std::max<size_t>(1, std::min(threads, count / kMinRange));
            run(ranges,
                [&](size_t i)
                {
                    const size_t begin = count / ranges * i;
                    const size_t end = i + 1 == ranges ? count : count / ranges * (i + 1);
                    std::copy(from + begin, from + end, to + begin);
                });
        }

        // Sizes `list` to `size` entries and leaves the new ones unwritten. Growth past the
        // capacity at least doubles it, as sizing to each block would reallocate on every block,
        // and the old entries move on `threads` threads.
        template <typename T> void fit(Array<T> &list, size_t size, size_t threads)
        {
            if (size > list.capacity())
            {
                Array<T> bigger;
                bigger.reserve(std::max(size, list.capacity() * 2));
                bigger.resize(list.size());
                parallel_copy(list.data(), list.size(), bigger.data(), threads);
                list.swap(bigger);
            }
            list.resize(size);
        }

        // Where a chunk's entries go in the Document: the counts before it, the Document's
        // states its local ones stand for, and the smoothing group it starts in.
        struct Placement
        {
            size_t positions = 0;
            size_t texcoords = 0;
            size_t normals = 0;
            size_t corners = 0;
            size_t elements = 0;
            std::vector<uint32_t> states;
            uint32_t smoothing = 0;
        };

        struct GlobalState
        {
            uint32_t object = kAbsent;
            uint32_t groups = kAbsent;
            uint32_t material = kAbsent;
            uint32_t smoothing = 0;
        };

        // Merges chunks into one Document in file order.
        class Reader
        {
          public:
            explicit Reader(Document &out) : out_(out) {}

            // Reads `text`, which ends at a statement boundary, in up to `pieces` chunks.
            bool block(std::string_view text, int pieces, std::string &error)
            {
                std::vector<size_t> cuts{ 0 };
                // Below this a piece is not worth a thread.
                constexpr size_t kMinPiece = size_t{ 1 } << 18U;
                const size_t wanted =
                    std::max<size_t>(1, std::min(static_cast<size_t>(std::max(pieces, 1)), text.size() / kMinPiece));
                for (size_t i = 1; i < wanted; i++)
                {
                    const size_t target = std::max(cuts.back(), text.size() / wanted * i);
                    const size_t cut = statement_boundary(text, target, true);
                    if (cut == std::string_view::npos || cut >= text.size())
                    {
                        break;
                    }
                    cuts.push_back(cut);
                }
                cuts.push_back(text.size());

                std::vector<Chunk> chunks(cuts.size() - 1);
                run(chunks.size(),
                    [&](size_t i) { ChunkParser(chunks[i]).parse(text.substr(cuts[i], cuts[i + 1] - cuts[i])); });
                return merge(chunks, static_cast<size_t>(std::max(pieces, 1)), error);
            }

            bool finish(std::string &error)
            {
                if (out_.elements.empty())
                {
                    error = "no faces, lines or points";
                    return false;
                }
                const size_t positions = out_.positions.size() / 3;
                const size_t texcoords = out_.texcoords.size() / 2;
                const size_t normals = out_.normals.size() / 3;
                std::array<uint64_t, 3> ordinals{};
                size_t corner = 0;
                for (const Element &element : out_.elements)
                {
                    const Kind kind = out_.states[element.state].kind;
                    const uint64_t ordinal = ++ordinals.at(static_cast<size_t>(kind));
                    for (uint32_t k = 0; k < element.corners; k++, corner++)
                    {
                        const Corner &c = out_.corners[corner];
                        const char *bad = c.position >= positions                            ? "vertex"
                                          : c.texcoord != kAbsent && c.texcoord >= texcoords ? "texture vertex"
                                          : c.normal != kAbsent && c.normal >= normals       ? "normal"
                                                                                             : nullptr;
                        if (bad != nullptr)
                        {
                            const char *name = kind == Kind::Face ? "face " : kind == Kind::Line ? "line " : "point ";
                            error = std::string("OBJ ") + name + std::to_string(ordinal) + " refers to a " + bad +
                                    " the file does not have";
                            return false;
                        }
                    }
                }
                return true;
            }

          private:
            // Places a block's chunks in file order, then sizes the arrays once for all of them
            // and writes each chunk's entries on a thread of its own.
            bool merge(std::vector<Chunk> &chunks, size_t threads, std::string &error)
            {
                const size_t first_position = out_.positions.size() / 3;
                Placement next;
                next.positions = first_position;
                next.texcoords = out_.texcoords.size() / 2;
                next.normals = out_.normals.size() / 3;
                next.corners = out_.corners.size();
                next.elements = out_.elements.size();
                bool colored = !out_.colored.empty();
                std::vector<Placement> placements(chunks.size());
                for (size_t i = 0; i < chunks.size(); i++)
                {
                    const Chunk &chunk = chunks[i];
                    if (!chunk.error.empty())
                    {
                        error = "OBJ line " + std::to_string(line_ + chunk.error_line - 1) + ": " + chunk.error;
                        return false;
                    }
                    if (next.positions + (chunk.positions.size() / 3) > kMaxVertices ||
                        next.texcoords + (chunk.texcoords.size() / 2) > kMaxVertices ||
                        next.normals + (chunk.normals.size() / 3) > kMaxVertices)
                    {
                        error = "OBJ has more than " + std::to_string(kMaxVertices) + " vertices of one kind";
                        return false;
                    }
                    Placement &at = placements[i];
                    at.positions = next.positions;
                    at.texcoords = next.texcoords;
                    at.normals = next.normals;
                    at.corners = next.corners;
                    at.elements = next.elements;
                    place(chunk, at);
                    next.positions += chunk.positions.size() / 3;
                    next.texcoords += chunk.texcoords.size() / 2;
                    next.normals += chunk.normals.size() / 3;
                    next.corners += chunk.corners.size();
                    next.elements += chunk.elements.size();
                    colored = colored || !chunk.colored.empty();
                }

                fit(out_.positions, next.positions * 3, threads);
                fit(out_.texcoords, next.texcoords * 2, threads);
                fit(out_.normals, next.normals * 3, threads);
                fit(out_.corners, next.corners, threads);
                fit(out_.elements, next.elements, threads);
                if (colored)
                {
                    // Vertices before the first color are white.
                    const size_t white = out_.colored.size();
                    fit(out_.colors, next.positions * 3, threads);
                    fit(out_.colored, next.positions, threads);
                    std::fill(out_.colors.data() + (white * 3), out_.colors.data() + (first_position * 3), 1.0f);
                    std::fill(out_.colored.data() + white, out_.colored.data() + first_position, uint8_t{ 0 });
                }
                run(chunks.size(),
                    [&](size_t i)
                    {
                        write(chunks[i], placements[i], colored);
                        chunks[i] = Chunk{};
                    });
                return true;
            }

            // Writes a chunk's entries where `at` puts them, a range no other chunk writes.
            void write(const Chunk &chunk, const Placement &at, bool colored)
            {
                std::copy(chunk.positions.begin(), chunk.positions.end(), out_.positions.data() + (at.positions * 3));
                std::copy(chunk.texcoords.begin(), chunk.texcoords.end(), out_.texcoords.data() + (at.texcoords * 2));
                std::copy(chunk.normals.begin(), chunk.normals.end(), out_.normals.data() + (at.normals * 3));
                if (colored)
                {
                    float *colors = out_.colors.data() + (at.positions * 3);
                    uint8_t *flags = out_.colored.data() + at.positions;
                    if (chunk.colored.empty())
                    {
                        std::fill_n(colors, chunk.positions.size(), 1.0f);
                        std::fill_n(flags, chunk.positions.size() / 3, uint8_t{ 0 });
                    }
                    else
                    {
                        std::copy(chunk.colors.begin(), chunk.colors.end(), colors);
                        std::copy(chunk.colored.begin(), chunk.colored.end(), flags);
                    }
                }

                Corner *corners = out_.corners.data() + at.corners;
                std::copy(chunk.corners.begin(), chunk.corners.end(), corners);
                const auto resolve = [](uint32_t &field, uint32_t flags, uint32_t bit, size_t base)
                {
                    if ((flags & bit) == 0U)
                    {
                        return;
                    }
                    if ((flags & (bit << kBeforeShift)) == 0U)
                    {
                        field = static_cast<uint32_t>(base + field);
                    }
                    else
                    {
                        field = field <= base ? static_cast<uint32_t>(base - field) : kBefore;
                    }
                };
                for (size_t i = 0; i < chunk.relative.size(); i++)
                {
                    const uint8_t flags = chunk.relative[i];
                    Corner &corner = corners[i];
                    resolve(corner.position, flags, kRelativePosition, at.positions);
                    resolve(corner.texcoord, flags, kRelativeTexcoord, at.texcoords);
                    resolve(corner.normal, flags, kRelativeNormal, at.normals);
                }

                std::transform(
                    chunk.elements.begin(), chunk.elements.end(), out_.elements.data() + at.elements,
                    [&](Element element)
                    {
                        element.state = at.states[element.state];
                        element.smoothing = element.smoothing == kInherit ? at.smoothing : element.smoothing;
                        return element;
                    }
                );
            }

            // Maps a chunk's names and states to the Document's, and carries what it changes over
            // to the next chunk.
            void place(const Chunk &chunk, Placement &at)
            {
                const std::vector<uint32_t> objects = map_names(chunk.objects, objects_, out_.objects);
                const std::vector<uint32_t> groups = map_names(chunk.groups, groups_, out_.group_names);
                const std::vector<uint32_t> materials = map_names(chunk.materials, materials_, out_.material_names);
                const auto pick = [](uint32_t local, uint32_t inherited, const std::vector<uint32_t> &map)
                { return local == kInherit ? inherited : map[local]; };
                at.states.resize(chunk.states.size());
                for (size_t i = 0; i < chunk.states.size(); i++)
                {
                    const LocalState &local = chunk.states[i];
                    ElementState state;
                    state.object = pick(local.object, current_.object, objects);
                    state.groups = pick(local.groups, current_.groups, groups);
                    state.material = pick(local.material, current_.material, materials);
                    state.kind = local.kind;
                    state.texcoords = local.texcoords;
                    state.normals = local.normals;
                    const auto [found, inserted] =
                        states_.try_emplace(state, static_cast<uint32_t>(out_.states.size()));
                    if (inserted)
                    {
                        out_.states.push_back(state);
                    }
                    at.states[i] = found->second;
                }
                at.smoothing = current_.smoothing;
                current_.object = pick(chunk.current.object, current_.object, objects);
                current_.groups = pick(chunk.current.groups, current_.groups, groups);
                current_.material = pick(chunk.current.material, current_.material, materials);
                current_.smoothing = chunk.smoothing == kInherit ? current_.smoothing : chunk.smoothing;

                out_.libraries.insert(out_.libraries.end(), chunk.libraries.begin(), chunk.libraries.end());
                for (const Skipped &skipped : chunk.skipped)
                {
                    count_skipped(out_.skipped, skipped.keyword, skipped.count, skipped.known);
                }
                out_.smoothing = out_.smoothing || chunk.smoothing_stated;
                out_.weights = out_.weights || chunk.weights;
                out_.depths = out_.depths || chunk.depths;
                line_ += chunk.lines;
            }

            static std::vector<uint32_t> map_names(
                const Names &local, std::unordered_map<std::string, uint32_t> &index, std::vector<std::string> &list
            )
            {
                std::vector<uint32_t> map(local.list.size());
                for (size_t i = 0; i < local.list.size(); i++)
                {
                    const auto [found, inserted] = index.try_emplace(local.list[i], static_cast<uint32_t>(list.size()));
                    if (inserted)
                    {
                        list.push_back(local.list[i]);
                    }
                    map[i] = found->second;
                }
                return map;
            }

            // The caller's document for the length of the read; the reader is never copied or stored.
            // NOLINTNEXTLINE(cppcoreguidelines-avoid-const-or-ref-data-members)
            Document &out_;
            GlobalState current_;
            std::unordered_map<std::string, uint32_t> objects_;
            std::unordered_map<std::string, uint32_t> groups_;
            std::unordered_map<std::string, uint32_t> materials_;
            std::unordered_map<ElementState, uint32_t, StateHash<ElementState>> states_;
            uint64_t line_ = 1;
        };

        // The UTF-8 byte order mark is skipped; UTF-16 is not OBJ text.
        bool strip_byte_order_mark(std::string_view &text, std::string &error)
        {
            if (text.size() >= 3 && text.substr(0, 3) == "\xEF\xBB\xBF")
            {
                text.remove_prefix(3);
            }
            else if (text.size() >= 2 && (text.substr(0, 2) == "\xFE\xFF" || text.substr(0, 2) == "\xFF\xFE"))
            {
                error = "OBJ is UTF-16 text; the format is ASCII";
                return false;
            }
            return true;
        }

        // The position just past the last statement boundary in `text`, or npos.
        size_t last_boundary(std::string_view text, bool complete)
        {
            for (size_t window = 4096;; window = window >= text.size() / 4 ? text.size() : window * 4)
            {
                const size_t from = text.size() > window ? text.size() - window : 0;
                size_t last = std::string_view::npos;
                for (size_t boundary = statement_boundary(text, from, complete); boundary != std::string_view::npos;
                     boundary = statement_boundary(text, boundary, complete))
                {
                    last = boundary;
                }
                if (last != std::string_view::npos || from == 0)
                {
                    return last;
                }
            }
        }
    } // namespace

    // cppcheck-suppress unusedFunction -- tests read it.
    bool parse_obj(std::string_view text, int chunks, Document &out, std::string &error)
    {
        out = Document{};
        if (!strip_byte_order_mark(text, error))
        {
            return false;
        }
        Reader reader(out);
        return reader.block(text, chunks, error) && reader.finish(error);
    }

    bool read_obj(const std::string &path, const ReadOptions &options, Document &out, std::string &error)
    {
        out = Document{};
        std::ifstream in(std::filesystem::u8path(path), std::ios::binary);
        if (!in)
        {
            error = "cannot read " + path;
            return false;
        }
        const int threads = std::max(options.threads, 1);
        // 8 MiB a thread, up to 1 GiB, which also keeps the product from wrapping on 32-bit.
        constexpr size_t kPerThread = size_t{ 8 } << 20U;
        constexpr size_t kMaxBlock = size_t{ 1 } << 30U;
        size_t block = options.block_bytes != 0
                           ? options.block_bytes
                           : std::min(static_cast<size_t>(threads), kMaxBlock / kPerThread) * kPerThread;
        // A file smaller than a block is read whole by one read one byte longer than it, which
        // also finds its end, so the buffer stays the size of the file.
        std::error_code ec;
        const uintmax_t size = std::filesystem::file_size(std::filesystem::u8path(path), ec);
        if (!ec && size < block)
        {
            block = static_cast<size_t>(size) + 1;
        }
        Reader reader(out);
        std::string buffer;
        size_t skip = 0;
        bool first = true;
        bool complete = false;
        while (!complete)
        {
            const size_t kept = buffer.size();
            buffer.resize(kept + block);
            in.read(buffer.data() + kept, static_cast<std::streamsize>(block));
            const auto got = static_cast<size_t>(in.gcount());
            buffer.resize(kept + got);
            if (in.bad())
            {
                error = "cannot read " + path;
                return false;
            }
            complete = got < block;
            if (first)
            {
                // A byte order mark is three bytes; a smaller read cannot tell.
                if (buffer.size() < 3 && !complete)
                {
                    continue;
                }
                first = false;
                std::string_view start(buffer);
                if (!strip_byte_order_mark(start, error))
                {
                    return false;
                }
                skip = buffer.size() - start.size();
            }
            const std::string_view text = std::string_view(buffer).substr(skip);
            const size_t end = complete ? text.size() : last_boundary(text, false);
            if (end == std::string_view::npos)
            {
                continue;
            }
            if (!reader.block(text.substr(0, end), threads, error))
            {
                return false;
            }
            buffer.erase(0, skip + end);
            skip = 0;
        }
        return reader.finish(error);
    }
} // namespace importer::obj

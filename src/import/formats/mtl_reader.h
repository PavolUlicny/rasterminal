#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <optional>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

// Reads Wavefront material libraries (FILE FORMATS 4.2, chapter 5) and the physically based
// statements exporters add (Pr, Pm, Ps, Pc, Pcr, Ke, aniso, anisor, norm and their maps),
// without interpreting them for a scene.
namespace importer::obj
{
    enum class Switch : uint8_t
    {
        Unstated,
        On,
        Off,
    };

    // A texture statement: map_*, bump, disp, decal, refl or norm with its options.
    struct MapStatement
    {
        std::string keyword;   // as written
        std::string arguments; // everything after the keyword, as written
        std::string file;      // may hold blanks
        Switch blendu = Switch::Unstated;
        Switch blendv = Switch::Unstated;
        Switch cc = Switch::Unstated;
        Switch clamp = Switch::Unstated;
        std::optional<double> bm;
        std::optional<double> boost;
        std::optional<double> texres;
        char imfchan = 0; // lowercase; 0 when unstated
        // -o, -s and -t with how many of u, v and w the statement gives.
        std::array<double, 3> offset = { 0.0, 0.0, 0.0 };
        std::array<double, 3> scale = { 1.0, 1.0, 1.0 };
        std::array<double, 3> turbulence = { 0.0, 0.0, 0.0 };
        size_t offsets = 0;
        size_t scales = 0;
        size_t turbulences = 0;
        // -mm base and gain, with how many the statement gives.
        std::array<double, 2> mm = { 0.0, 1.0 };
        size_t mms = 0;
        std::string type;                 // -type, refl's projection
        std::string colorspace;           // -colorspace, not in the specification
        std::vector<std::string> unknown; // options the specification does not list, without '-'
    };

    using Rgb = std::array<float, 3>;

    struct MtlMaterial
    {
        std::string name;
        uint64_t line = 0; // of its newmtl
        std::optional<Rgb> ka;
        std::optional<Rgb> kd;
        std::optional<Rgb> ks;
        std::optional<Rgb> ke;
        std::optional<Rgb> tf; // Tf, or Kt
        // Colors given as spectral curves, unread: keyword and arguments as written.
        std::vector<std::pair<std::string, std::string>> spectral;
        std::optional<float> ns;
        std::optional<float> ni;
        std::optional<float> d;
        bool halo = false; // d -halo
        std::optional<float> tr;
        std::optional<int32_t> illum;
        std::optional<float> pr;
        std::optional<float> pm;
        std::optional<float> ps;
        std::optional<float> pc;
        std::optional<float> pcr;
        std::optional<float> aniso;
        std::vector<MapStatement> maps; // in file order
        // Statements with no meaning above (anisor, sharpness, map_aat, unknown keys): keyword
        // and arguments as written, in file order.
        std::vector<std::pair<std::string, std::string>> other;
    };

    struct MtlLibrary
    {
        std::vector<MtlMaterial> materials; // in file order
        uint64_t orphans = 0;               // statements before the first newmtl
    };

    // False with `error` set ("line N: ...") when a statement breaks the format's rules.
    [[nodiscard]] bool parse_mtl(std::string_view text, MtlLibrary &out, std::string &error);
} // namespace importer::obj

#pragma once

// The formulas and lookups the CPU kernels are made of, one CPU level at a time, so that tests can
// evaluate them on their own inputs. probes_isa.cpp compiles the kernels' headers a second time, so
// these are not the shipped kernels: a test that renders covers those.

#include "src/render/cpu/data/frame.h"
#include "src/render/cpu/data/materials.h"
#include "src/render/cpu/data/scene.h"
#include "src/render/cpu/data/scratch.h"
#include "src/render/cpu/data/tile.h"

#include <array>
#include <cstddef>
#include <cstdint>

namespace render::cpu
{
    struct Kernels;
}

namespace render::cpu::checks
{
    // The shared shading functions, and the polynomial standard functions under them, that
    // Probes evaluates for the shared-math test, numbered as
    // src/render/shaders/shared_math_check.slang numbers them.
    enum class SharedFn : uint8_t
    {
        SrgbEncode,
        SrgbDecode,
        TonemapKhronosNeutral,
        TonemapAgx,
        TonemapAces,
        TonemapNone,
        Exp2,
        Log2,
        Pow,
        F0FromIor,
        GgxDistribution,
        SmithVisibility,
        FresnelSchlick,
        AlphaOf,
        BrdfDirect,
        IblRadiance,
        ShIrradiance,
        RangeWindow,
        DecayFalloff,
        AttenuationFalloff,
        SpotCone,
        BrdfDirectSpecular,
        IblRadianceSpecular,
        NormalMapped,
        OcclusionWeight,
        ResolvedOpacity,
        LightmapResult,
        SplitIrradiance,
        ShadowRow,
        ShadowFilter,
        ShadowDepthBias,
        ShadowNormalOffset,
        GroundWeight,
        GroundShadow,
        AoAcos,
        AoFalloff,
        AoHorizon,
        AoStepShare,
        AoSlice,
        AoVisibility,
        AoEdgeWeight,
        AoOctEncode,
        AoOctDecode,
        FxaaLuma,
        FxaaRange,
        FxaaOrientation,
        FxaaSubpixel,
        FxaaOffset,
        EncodeUnorm8Dithered,
        Unorm8Code,
        DitherCode,
        StudioTerms,
        MatcapNormal,
        MatcapUv,
        UvCheckerColor,
        NormalViewColor,
        EdgeDistance,
        LineCoverage,
        ApplyIorToRoughness,
        TransmissionBtdf,
        VolumeAttenuation,
        RefractionDirection,
        WorldThickness,
        Rgb9e5Pack,
        Rgb9e5Unpack,
        Unorm10x3Pack,
        Unorm10x3Unpack,
        BackdropLod,
        BackdropPosition,
        BackdropBilinear,
        TentCombine,
        DepthGuard,
        DielectricRemainder,
        NormalUsable,
        CoatWeight,
        CoatDirect,
        CoatTransmittance,
        ArcTangent2,
        EquirectUv,
        EquirectLevel,
        SpecularLobe,
        SheenDirect,
        SheenAlbedo,
        SheenTransmittance,
        SineOfHalfTurns,
        CosineOfTurns,
        FilmF0,
        FilmDielectricF0,
        StretchOf,
        StretchTangent,
        StretchedLobe,
        ArcMean,
        RoughDiffuseColor,
        RoughDiffuseEven,
        RoughShIrradiance,
        RoughDiffuseRadiance,
        DispersionSpread,
        SpectrumSampling, // count, lod and share of a span
        SpectrumColor,    // of sample i of a count
        SpectrumOffset,
    };

    // Input channels for the widest function, rough_sh_irradiance: nine coefficients and two directions.
    inline constexpr size_t SHARED_INPUTS = 33;

    // Structure of arrays, `count` elements per channel. A function reads its parameters in
    // order from channel 0 on, a vector as one channel per component and an Sh9 as its nine
    // vectors, and writes its result to channel 0, or channels 0 to 2 for a vector. An unsigned
    // parameter arrives as a float holding the integer, and a packed word as two such floats, its
    // low and high 16 bits, as a packed result leaves in channels 0 and 1.
    struct SharedArrays
    {
        std::array<const float *, SHARED_INPUTS> in{};
        std::array<float *, 3> out{};
        size_t count = 0;
    };

    // What Probes::environment evaluates.
    enum class EnvironmentProbe : uint8_t
    {
        Panorama, // in x, y, z and Background::equirect_level; out r, g, b
        Cube,     // in x, y, z and a fractional level; out r, g, b
    };

    // The lanes of the batches a tile's surfaces shade in, batch after batch.
    struct StreamLanes
    {
        // Every program may leave a vector unfilled.
        static constexpr size_t CAPACITY = size_t{ 2 } * TILE_PIXELS * MAX_LANES;

        uint32_t batch[CAPACITY] = {};
        uint32_t program[CAPACITY] = {};
        uint32_t instance[CAPACITY] = {};
        uint32_t primitive[CAPACITY] = {};
        float px[CAPACITY] = {}; // NDC
        float py[CAPACITY] = {};
        uint8_t ao[CAPACITY] = {};
        bool covered[CAPACITY] = {};
        size_t count = 0;
        // Per pixel of the tile, the covered lane whose result it takes; -1 where none has it.
        float lane_of[TILE_PIXELS] = {};
    };

    struct Probes
    {
        // Evaluate a shared function on every element: one at a time through the scalar
        // compilation of the shared math, or LANES at a time through the wide one.
        void (*shared_scalar)(SharedFn fn, const SharedArrays &arrays) noexcept = nullptr;
        void (*shared_wide)(SharedFn fn, const SharedArrays &arrays) noexcept = nullptr;
        // Evaluates the environment lookups on `arrays`.
        void (*environment)(
            const ShadeEnvironment &environment, EnvironmentProbe probe, const SharedArrays &arrays
        ) noexcept = nullptr;
        // Samples `texture` as a material slot does, decoded from sRGB with `srgb`,
        // at the coordinates in channels 0 to 5 of `arrays` (s, t, ds/dx, dt/dx, ds/dy and
        // dt/dy), and writes R, G and B to its channels 0 to 2.
        void (*texture)(const ShadeTexture &texture, bool srgb, const SharedArrays &arrays) noexcept = nullptr;
        // `channel`, R to A, of the RGBA8 `texture` at the same coordinates, as stored, written to channel 0.
        void (*texture_channel)(
            const ShadeTexture &texture, prep::Channel channel, const SharedArrays &arrays
        ) noexcept = nullptr;
        // The filtered visibility shading reads from `frame.shadow_maps[map]` at the receivers in
        // `arrays`: the camera-relative position in channels 0 to 2, the normal before normal
        // mapping in 3 to 5 and the unit direction toward the light in 6 to 8, written to channel 0.
        void (*shadow)(const FrameInputs &frame, uint32_t map, const SharedArrays &arrays) noexcept = nullptr;
        // Collects the batches in which the tile's surfaces shade for `purpose`.
        void (*stream)(
            const FrameInputs &frame,
            const TileJob &tile,
            Purpose purpose,
            const ShadeScratch &scratch,
            StreamLanes &lanes
        ) noexcept = nullptr;
    };

    // The probes at the level `kernels` belongs to, one of available_kernels().
    [[nodiscard]] const Probes &probes_at(const Kernels &kernels);
} // namespace render::cpu::checks

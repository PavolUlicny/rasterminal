#pragma once

// How a frame is drawn, apart from the scene and camera: the style, toggles and post settings
// the viewer state holds and every frame description carries.

#include "src/math/linalg.h"

#include <array>
#include <cstdint>

namespace frame
{
    enum class Style : uint8_t
    {
        Pbr,
        Solid,
        Unlit,
        Wireframe,
    };

    enum class SolidLighting : uint8_t
    {
        Studio,
        Matcap,
    };

    enum class SolidColor : uint8_t
    {
        Material,
        Neutral,
        Random,
    };

    // Inspection views replace the shaded color (PLAN 5.8.2). Later views append here.
    enum class Inspect : uint8_t
    {
        None,
        BaseColor,
        Normals,
        UvChecker,
    };

    enum class BackFaces : uint8_t
    {
        Culled, // single-sided materials only; double-sided ones are never culled
        Shown,
        Highlighted,
    };

    enum class Background : uint8_t
    {
        Color,
        Gradient,
        Environment,
    };

    enum class ToneMapper : uint8_t
    {
        KhronosNeutral,
        Agx,
        Aces,
        None,
    };

    enum class PointShape : uint8_t
    {
        Circle,
        Sphere,
    };

    // Colors here are linear display values in [0, 1], converted from the sRGB option values
    // when parsed, except background_colors. Pixel sizes are output pixels (PLAN 5.1).
    struct Look
    {
        Style style = Style::Pbr;
        SolidLighting solid_lighting = SolidLighting::Studio;
        SolidColor solid_color = SolidColor::Material;
        Inspect inspect = Inspect::None;
        BackFaces back_faces = BackFaces::Culled;
        bool flat_shading = false;
        bool edges = false;
        bool textures = true;
        bool shadows = false;
        bool ground = false;
        bool ao = false;
        vec3 edge_color = { 0.0f, 0.0f, 0.0f }; // edges over surfaces
        vec3 wire_color = { 0.0f, 0.0f, 0.0f }; // the Wireframe style's lines
        float point_size = 3.0f;
        float line_width = 1.0f;
        PointShape point_shape = PointShape::Circle;

        uint32_t environment = 0; // index into prep::PreparedScene::environments
        float environment_intensity = 1.0f;
        float environment_rotation = 0.0f; // radians around the up axis

        Background background = Background::Gradient;
        // Color: [0]; gradient: top, bottom. sRGB-encoded in [0, 1] as the user wrote them, since
        // the gradient mixes them in sRGB (PLAN 5.9).
        std::array<vec3, 2> background_colors = {};
        float exposure = 0.0f; // EV
        ToneMapper tone_mapper = ToneMapper::KhronosNeutral;
        bool fxaa = false;
        bool dither = false; // set by the app for kitty shared memory and PNG output only
        bool transparent_background = false;
    };
} // namespace frame

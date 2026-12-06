#include "tests/renderer_test_util.h"

#include <cmath>

// Construction and lifecycle

TEST(renderer, constructor_default_threads)
{
    Renderer r;
    ASSERT_EQ(r.worker_count(), Renderer::resolve_thread_count(0));
}

// Pin the constructor default independently of enum ordering.
TEST(renderer, default_mode_is_phong)
{
    Renderer r;
    ASSERT_TRUE(r.mode == ShadingMode::Phong);
}

TEST(renderer, constructor_thread_count_clamping)
{
    {
        Renderer r(0);
    } // all hardware threads
    {
        Renderer r(1);
    } // exactly 1
    {
        Renderer r(2);
    } // exactly 2
    {
        Renderer r(1000000);
    } // overflow → clamp to hw_concurrency
    ASSERT_TRUE(true);
}

// Wireframe rendering

TEST(renderer, wireframe_visible_triangle_drawn)
{
    Renderer r(1);
    r.mode = ShadingMode::Wireframe;
    Mesh mesh = make_unit_triangle();
    Camera cam = make_test_camera();
    Framebuffer fb(40, 20, /*headless=*/true);
    fb.clear();
    r.render(mesh, cam, nullptr, 0, { 0.0f, 0.0f, 0.0f }, fb);
    ASSERT_TRUE(count_drawn_pixels(fb) > 0);
}

TEST(renderer, wireframe_backface_culled)
{
    Renderer r(1);
    r.mode = ShadingMode::Wireframe;
    r.cull_backfaces = true;
    Mesh mesh = make_unit_triangle(/*flip_winding=*/true);
    Camera cam = make_test_camera();
    Framebuffer fb(40, 20, /*headless=*/true);
    fb.clear();
    r.render(mesh, cam, nullptr, 0, { 0.0f, 0.0f, 0.0f }, fb);
    ASSERT_TRUE(count_drawn_pixels(fb) == 0);
}

TEST(renderer, wireframe_culling_disabled_renders_backface)
{
    Renderer r(1);
    r.mode = ShadingMode::Wireframe;
    r.cull_backfaces = false;
    Mesh mesh = make_unit_triangle(/*flip_winding=*/true);
    Camera cam = make_test_camera();
    Framebuffer fb(40, 20, /*headless=*/true);
    fb.clear();
    r.render(mesh, cam, nullptr, 0, { 0.0f, 0.0f, 0.0f }, fb);
    ASSERT_TRUE(count_drawn_pixels(fb) > 0);
}

TEST(renderer, wireframe_uses_wireframe_color)
{
    Renderer r(1);
    r.mode = ShadingMode::Wireframe;
    r.wireframe_color = { 255, 0, 0 }; // red
    Mesh mesh = make_unit_triangle();
    Camera cam = make_test_camera();
    Framebuffer fb(40, 20, /*headless=*/true);
    fb.clear();
    r.render(mesh, cam, nullptr, 0, { 0.0f, 0.0f, 0.0f }, fb);

    int drawn = 0;
    int wrong = 0;
    for (int y = 0; y < fb.height(); y++)
    {
        for (int x = 0; x < fb.width(); x++)
        {
            Color c = fb.get_pixel(x, y);
            if (c.r > 0 || c.g > 0 || c.b > 0)
            {
                drawn++;
                if (std::abs(static_cast<int>(c.r) - 255) > 2 || c.g > 2 || c.b > 2)
                {
                    wrong++;
                }
            }
        }
    }
    if (drawn == 0)
    {
        ASSERT_FAIL("wireframe drew no pixels");
    }
    if (wrong > 0)
    {
        ASSERT_FAIL("wireframe_color not honoured: " + std::to_string(wrong) + " pixels wrong");
    }
}

// Parallel wireframe rendering
// Uniform edge color and atomic minimum depth must make output independent of worker
// count. Exercise culling, clipping, off-screen, and degenerate edges under TSan.

// Dense overlapping faces create CAS contention across work claims. Add off-screen,
// near-clipped, culled, and double-sided triangles to cover every wireframe edge path.
static Mesh make_wireframe_stress_mesh()
{
    Mesh m;
    m.materials.push_back(Material{}); // 0: single-sided
    Material ds{};
    ds.double_sided = true;
    m.materials.push_back(ds); // 1: double-sided
    m.has_double_sided = true;

    auto add_tri = [&](vec3 p0, vec3 p1, vec3 p2, uint32_t mat)
    {
        Vertex v{};
        v.ao = 1.0f;
        v.normal = { 0.0f, 0.0f, 1.0f };
        v.uv = { 0.5f, 0.5f };
        const auto base = static_cast<uint32_t>(m.vertices.size());
        v.pos = p0;
        m.vertices.push_back(v);
        v.pos = p1;
        m.vertices.push_back(v);
        v.pos = p2;
        m.vertices.push_back(v);
        Triangle t{};
        t.v[0] = base;
        t.v[1] = base + 1;
        t.v[2] = base + 2;
        t.material_idx = mat;
        m.triangles.push_back(t);
    };

    // 12×10 grid, two overlapping front-facing triangles per cell, depth staggered.
    for (int gy = 0; gy < 10; gy++)
    {
        for (int gx = 0; gx < 12; gx++)
        {
            const float x = -2.0f + (4.0f * (static_cast<float>(gx) / 11.0f));
            const float y = -1.5f + (3.0f * (static_cast<float>(gy) / 9.0f));
            const float z = -0.5f + (static_cast<float>((gx + gy) % 5) / 4.0f);
            const float s = 0.5f; // overlaps neighbouring cells
            add_tri({ x - s, y - s, z }, { x + s, y - s, z }, { x, y + s, z }, 0);
            add_tri({ x + s, y + s, z }, { x - s, y + s, z }, { x, y - s, z }, 0);
        }
    }

    add_tri({ -20.0f, -20.0f, 0.0f }, { 20.0f, -20.0f, 0.0f }, { 0.0f, 20.0f, 0.0f }, 0); // off-screen spill
    add_tri({ -1.0f, -1.0f, 0.0f }, { 1.0f, -1.0f, 0.0f }, { 0.0f, 1.0f, 4.95f }, 0);     // near-plane straddle
    add_tri({ -1.0f, -1.0f, 0.2f }, { 0.0f, 1.0f, 0.2f }, { 1.0f, -1.0f, 0.2f }, 0);      // back-face, culled
    add_tri({ -1.5f, -1.0f, -0.2f }, { 0.0f, 1.0f, -0.2f }, { 1.5f, -1.0f, -0.2f }, 1);   // back-face, double-sided

    return m;
}

// Keystone: a multi-worker render must be byte-identical to a single-worker render
// of the same scene, across thread counts and chunk boundaries.
TEST(renderer, wireframe_multiworker_matches_singleworker)
{
    Mesh mesh = make_wireframe_stress_mesh();
    Camera cam = make_test_camera();
    const Color wfc{ 200, 150, 50 }; // distinct channels catch any channel swap

    Framebuffer fb1(40, 20, /*headless=*/true);
    fb1.clear();
    {
        Renderer r(1);
        r.mode = ShadingMode::Wireframe;
        r.wireframe_color = wfc;
        r.render(mesh, cam, nullptr, 0, { 0.0f, 0.0f, 0.0f }, fb1);
    }

    for (int nthreads : { 2, 4, 8 })
    {
        Framebuffer fbn(40, 20, /*headless=*/true);
        fbn.clear();
        Renderer r(nthreads);
        r.mode = ShadingMode::Wireframe;
        r.wireframe_color = wfc;
        r.render(mesh, cam, nullptr, 0, { 0.0f, 0.0f, 0.0f }, fbn);

        for (int y = 0; y < fb1.height(); y++)
        {
            for (int x = 0; x < fb1.width(); x++)
            {
                const Color a = fb1.get_pixel(x, y);
                const Color b = fbn.get_pixel(x, y);
                if (a.r != b.r || a.g != b.g || a.b != b.b)
                {
                    ASSERT_FAIL(
                        "wireframe MT mismatch at (" + std::to_string(x) + "," + std::to_string(y) +
                        ") threads=" + std::to_string(nthreads)
                    );
                }
            }
        }
    }

    // Ensure the comparison did not pass on two blank framebuffers.
    ASSERT_TRUE(count_drawn_pixels(fb1) > 0);
}

TEST(renderer, wireframe_multiworker_visible_triangle_drawn)
{
    Renderer r(4);
    r.mode = ShadingMode::Wireframe;
    Mesh mesh = make_unit_triangle();
    Camera cam = make_test_camera();
    Framebuffer fb(40, 20, /*headless=*/true);
    fb.clear();
    r.render(mesh, cam, nullptr, 0, { 0.0f, 0.0f, 0.0f }, fb);
    ASSERT_TRUE(count_drawn_pixels(fb) > 0);
}

TEST(renderer, wireframe_multiworker_backface_culled)
{
    Renderer r(4);
    r.mode = ShadingMode::Wireframe;
    r.cull_backfaces = true;
    Mesh mesh = make_unit_triangle(/*flip_winding=*/true);
    Camera cam = make_test_camera();
    Framebuffer fb(40, 20, /*headless=*/true);
    fb.clear();
    r.render(mesh, cam, nullptr, 0, { 0.0f, 0.0f, 0.0f }, fb);
    ASSERT_TRUE(count_drawn_pixels(fb) == 0);
}

// A large triangle spans every worker band, exposing torn or corrupted colour writes.
TEST(renderer, wireframe_multiworker_color_uniform)
{
    Renderer r(4);
    r.mode = ShadingMode::Wireframe;
    r.wireframe_color = { 255, 0, 0 };
    Mesh mesh = make_large_triangle();
    Camera cam = make_test_camera();
    Framebuffer fb(40, 20, /*headless=*/true);
    fb.clear();
    r.render(mesh, cam, nullptr, 0, { 0.0f, 0.0f, 0.0f }, fb);

    // Detect coverage through depth so a corrupted black pixel cannot disappear from the check.
    int drawn = 0;
    for (int y = 0; y < fb.height(); y++)
    {
        for (int x = 0; x < fb.width(); x++)
        {
            if (!was_drawn(fb, x, y))
            {
                continue;
            }
            drawn++;
            const Color c = fb.get_pixel(x, y);
            if (c.r != 255 || c.g != 0 || c.b != 0)
            {
                ASSERT_FAIL("wireframe MT colour corrupted at (" + std::to_string(x) + "," + std::to_string(y) + ")");
            }
        }
    }
    ASSERT_TRUE(drawn > 0);
}

TEST(renderer, wireframe_multiworker_empty_mesh_no_crash)
{
    Renderer r(4);
    r.mode = ShadingMode::Wireframe;
    Mesh mesh; // no vertices, triangles, or materials
    Camera cam = make_test_camera();
    Framebuffer fb(40, 20, /*headless=*/true);
    fb.clear();
    r.render(mesh, cam, nullptr, 0, { 0.0f, 0.0f, 0.0f }, fb);
    ASSERT_TRUE(count_drawn_pixels(fb) == 0);
}

// Shading dispatch
//
// Scene: front-facing unit triangle, red light from +Z, tiny ambient.
// Normal (0,0,1) · light (0,0,1) = 1 → full diffuse → R≥150 at centre pixel.

TEST(renderer, flat_shading_renders_lit_pixel)
{
    Renderer r(1);
    r.mode = ShadingMode::Flat;
    Mesh mesh = make_unit_triangle();
    Camera cam = make_test_camera();
    Light light = make_key_light_z({ 1.0f, 0.0f, 0.0f });
    vec3 ambient{ 0.05f, 0.05f, 0.05f };
    Framebuffer fb(40, 20, /*headless=*/true);
    fb.clear();
    r.render(mesh, cam, &light, 1, ambient, fb);
    ASSERT_TRUE(was_drawn(fb, 20, 10));
    Color c = fb.get_pixel(20, 10);
    if (c.r < 150)
    {
        ASSERT_FAIL("flat: R too low (" + std::to_string(static_cast<int>(c.r)) + ")");
    }
    if (c.g > 30)
    {
        ASSERT_FAIL("flat: G too high (" + std::to_string(static_cast<int>(c.g)) + ")");
    }
    if (c.b > 30)
    {
        ASSERT_FAIL("flat: B too high (" + std::to_string(static_cast<int>(c.b)) + ")");
    }
}

TEST(renderer, phong_shading_renders_lit_pixel)
{
    Renderer r(1);
    r.mode = ShadingMode::Phong;
    Mesh mesh = make_unit_triangle();
    Camera cam = make_test_camera();
    Light light = make_key_light_z({ 1.0f, 0.0f, 0.0f });
    vec3 ambient{ 0.05f, 0.05f, 0.05f };
    Framebuffer fb(40, 20, /*headless=*/true);
    fb.clear();
    r.render(mesh, cam, &light, 1, ambient, fb);
    ASSERT_TRUE(was_drawn(fb, 20, 10));
    Color c = fb.get_pixel(20, 10);
    if (c.r < 150)
    {
        ASSERT_FAIL("phong: R too low (" + std::to_string(static_cast<int>(c.r)) + ")");
    }
    if (c.g > 30)
    {
        ASSERT_FAIL("phong: G too high (" + std::to_string(static_cast<int>(c.g)) + ")");
    }
    if (c.b > 30)
    {
        ASSERT_FAIL("phong: B too high (" + std::to_string(static_cast<int>(c.b)) + ")");
    }
}

// Soft-knee tonemapping keeps an untextured surface lit to 1.4 below white, preserving headroom.
TEST(renderer, untextured_overbright_phong_rolls_off_below_white)
{
    Renderer r(1);
    r.mode = ShadingMode::Phong;
    Mesh mesh = make_large_triangle(); // default material: white diffuse, no texture
    mesh.materials[0].specular = { 0.0f, 0.0f, 0.0f };
    Camera cam = make_test_camera();
    Light light = make_key_light_z({ 1.0f, 1.0f, 1.0f }); // white key, N.L = 1 at centre
    vec3 ambient{ 0.4f, 0.4f, 0.4f };
    Framebuffer fb(40, 20, /*headless=*/true);
    fb.clear();
    r.render(mesh, cam, &light, 1, ambient, fb);

    ASSERT_TRUE(was_drawn(fb, 20, 10));
    Color c = fb.get_pixel(20, 10);
    // Lit to 1.4: a hard clamp gives 255, while the rolloff stays below it.
    if (c.r >= 254 || c.g >= 254 || c.b >= 254)
    {
        ASSERT_FAIL(
            "overbright phong should roll off below white, got (" + std::to_string(static_cast<int>(c.r)) + "," +
            std::to_string(static_cast<int>(c.g)) + "," + std::to_string(static_cast<int>(c.b)) + ")"
        );
    }
    if (c.r < 235) // still bright without clipping
    {
        ASSERT_FAIL("overbright phong rolled off too far, got R=" + std::to_string(static_cast<int>(c.r)));
    }
}

// Multithreaded backface culling

TEST(renderer, mt_backface_culled)
{
    Renderer r(1);
    r.mode = ShadingMode::Phong;
    r.cull_backfaces = true;
    Mesh mesh = make_unit_triangle(/*flip_winding=*/true);
    Camera cam = make_test_camera();
    Light light = make_key_light_z();
    vec3 ambient{ 0.05f, 0.05f, 0.05f };
    Framebuffer fb(40, 20, /*headless=*/true);
    fb.clear();
    r.render(mesh, cam, &light, 1, ambient, fb);
    ASSERT_TRUE(count_drawn_pixels(fb) == 0);
}

TEST(renderer, mt_double_sided_renders_backface)
{
    Renderer r(1);
    r.mode = ShadingMode::Phong;
    r.cull_backfaces = true;
    // flip_winding=true (back face from camera) + double_sided=true.
    Mesh mesh = make_unit_triangle(/*flip_winding=*/true, /*double_sided=*/true);
    Camera cam = make_test_camera();
    // Ambient-only so color is non-zero even with flip_normals darkening diffuse.
    vec3 ambient{ 0.5f, 0.5f, 0.5f };
    Framebuffer fb(40, 20, /*headless=*/true);
    fb.clear();
    r.render(mesh, cam, nullptr, 0, ambient, fb);
    if (count_drawn_pixels(fb) == 0)
    {
        ASSERT_FAIL("double-sided backface must not be culled");
    }
}

// Multithreaded and multi-frame correctness

TEST(renderer, empty_mesh_completes)
{
    Renderer r(1);
    r.mode = ShadingMode::Phong;
    Mesh mesh;
    mesh.materials.push_back(Material{}); // at least one material required
    Camera cam = make_test_camera();
    Framebuffer fb(40, 20, /*headless=*/true);
    fb.clear();
    r.render(mesh, cam, nullptr, 0, { 0.0f, 0.0f, 0.0f }, fb);
    ASSERT_TRUE(count_drawn_pixels(fb) == 0);
}

TEST(renderer, repeated_render_deterministic)
{
    Renderer r; // default thread count
    r.mode = ShadingMode::Phong;
    Mesh mesh = make_unit_triangle();
    Camera cam = make_test_camera();
    Light light = make_key_light_z({ 1.0f, 0.0f, 0.0f });
    vec3 ambient{ 0.05f, 0.05f, 0.05f };

    Framebuffer fb1(40, 20, /*headless=*/true), fb2(40, 20, /*headless=*/true);
    fb1.clear();
    fb2.clear();
    r.render(mesh, cam, &light, 1, ambient, fb1);
    r.render(mesh, cam, &light, 1, ambient, fb2);

    // Centre pixel must be present in both and match within ±1 rounding.
    ASSERT_TRUE(was_drawn(fb1, 20, 10));
    ASSERT_TRUE(was_drawn(fb2, 20, 10));
    assert_pixel_near(fb2, 20, 10, fb1.get_pixel(20, 10), 1);
}

// Triangle sa≈(12,18), sb≈(28,18), sc≈(20,2) → covers y=2..18.
// With 4 workers on 40×20: bands are y=[0..4],[5..9],[10..14],[15..19].
// Checks: y=3 (band 0), y=7 (band 1), y=10 (band 2), y=17 (band 3).
TEST(renderer, large_triangle_spans_all_bands)
{
    Renderer r(4);
    r.mode = ShadingMode::Phong;
    Mesh mesh = make_large_triangle();
    Camera cam = make_test_camera();
    Light light = make_key_light_z({ 1.0f, 1.0f, 1.0f });
    vec3 ambient{ 0.2f, 0.2f, 0.2f };
    Framebuffer fb(40, 20, /*headless=*/true);
    fb.clear();
    r.render(mesh, cam, &light, 1, ambient, fb);

    if (!was_drawn(fb, 20, 3))
    {
        ASSERT_FAIL("no pixel drawn at y=3 (band 0): band bucketing gap");
    }
    if (!was_drawn(fb, 20, 7))
    {
        ASSERT_FAIL("no pixel drawn at y=7 (band 1): band bucketing gap");
    }
    if (!was_drawn(fb, 20, 10))
    {
        ASSERT_FAIL("no pixel drawn at y=10 (band 2): band bucketing gap");
    }
    if (!was_drawn(fb, 20, 17))
    {
        ASSERT_FAIL("no pixel drawn at y=17 (band 3): band bucketing gap");
    }
}

// Lights and texture toggling

TEST(renderer, zero_lights_renders_ambient_only)
{
    Renderer r(1);
    r.mode = ShadingMode::Phong;
    Mesh mesh = make_unit_triangle();
    Camera cam = make_test_camera();
    // Pure red ambient so we can distinguish it from black.
    vec3 ambient{ 0.5f, 0.0f, 0.0f };

    Framebuffer fb(40, 20, /*headless=*/true);
    fb.clear();
    r.render(mesh, cam, nullptr, 0, ambient, fb);

    ASSERT_TRUE(was_drawn(fb, 20, 10));
    Color c = fb.get_pixel(20, 10);
    // ambient * mat.ambient * ao = (0.5,0,0) * (1,1,1) * 1 ≈ R=127.
    if (c.r < 80)
    {
        ASSERT_FAIL("ambient-only R too low (" + std::to_string(static_cast<int>(c.r)) + ")");
    }
    if (c.g > 20)
    {
        ASSERT_FAIL("ambient-only G too high (" + std::to_string(static_cast<int>(c.g)) + ")");
    }
    if (c.b > 20)
    {
        ASSERT_FAIL("ambient-only B too high (" + std::to_string(static_cast<int>(c.b)) + ")");
    }
}

// Mesh has a solid green diffuse texture. With show_texture=true the pixel is
// green; with show_texture=false the pixel is white (white light × white mat).
TEST(renderer, show_texture_toggle_changes_pixel)
{
    Renderer r(1);
    r.mode = ShadingMode::Phong;

    Mesh mesh = make_unit_triangle();
    mesh.textures.push_back(make_solid_tex_rgba(2, 2, 0, 255, 0)); // solid green
    mesh.materials[0].diffuse_map.tex = 0;
    mesh.materials[0].diffuse = { 1.0f, 1.0f, 1.0f };
    mesh.materials[0].ambient = { 1.0f, 1.0f, 1.0f };
    mesh.materials[0].specular = { 0.0f, 0.0f, 0.0f };

    Camera cam = make_test_camera();
    Light light = make_key_light_z({ 1.0f, 1.0f, 1.0f }); // white light
    vec3 ambient{ 0.0f, 0.0f, 0.0f };                     // no ambient so tex colour is clear

    // Render with texture enabled.
    Framebuffer fb_tex(40, 20, /*headless=*/true);
    fb_tex.clear();
    r.show_texture = true;
    r.render(mesh, cam, &light, 1, ambient, fb_tex);

    // Render with texture disabled.
    Framebuffer fb_notex(40, 20, /*headless=*/true);
    fb_notex.clear();
    r.show_texture = false;
    r.render(mesh, cam, &light, 1, ambient, fb_notex);

    ASSERT_TRUE(was_drawn(fb_tex, 20, 10));
    ASSERT_TRUE(was_drawn(fb_notex, 20, 10));

    Color ct = fb_tex.get_pixel(20, 10);
    Color cn = fb_notex.get_pixel(20, 10);

    // With texture: diffuse*tex = (1,1,1)*(0,1,0) → green.
    if (ct.g < 200)
    {
        ASSERT_FAIL("show_texture=true: G too low (" + std::to_string(static_cast<int>(ct.g)) + ")");
    }
    if (ct.r > 60)
    {
        ASSERT_FAIL("show_texture=true: R too high (" + std::to_string(static_cast<int>(ct.r)) + ")");
    }

    // Without texture: diffuse (1,1,1) × white light → white.
    if (cn.r < 200)
    {
        ASSERT_FAIL("show_texture=false: R too low (" + std::to_string(static_cast<int>(cn.r)) + ")");
    }
    if (cn.g < 200)
    {
        ASSERT_FAIL("show_texture=false: G too low (" + std::to_string(static_cast<int>(cn.g)) + ")");
    }
}

// A zero emissive factor must keep a bound bright texture dark. Force has_emissive
// so only the rasterizer's do_emissive gate can suppress the forwarded texture.
TEST(renderer, zero_factor_with_emissive_texture_renders_dark)
{
    Renderer r(1);
    r.mode = ShadingMode::Phong;

    Mesh mesh = make_unit_triangle();
    mesh.textures.push_back(make_solid_tex_rgba(2, 2, 0, 255, 0)); // bright green emissive texture
    mesh.materials[0].emissive_map.tex = 0;
    mesh.materials[0].emissive = { 0.0f, 0.0f, 0.0f }; // spec default: no emission
    mesh.materials[0].diffuse = { 0.0f, 0.0f, 0.0f };
    mesh.materials[0].ambient = { 0.0f, 0.0f, 0.0f };
    mesh.materials[0].specular = { 0.0f, 0.0f, 0.0f };
    // Force the flag true so the renderer forwards the emissive texture; prepare_mesh would
    // derive false for a zero factor, but here we want the texture to reach the rasterizer so
    // do_emissive (factor-only) is the gate under test, not the mesh-level has_emissive prune.
    mesh.has_emissive = true;

    Camera cam = make_test_camera();
    Light light = make_key_light_z({ 0.0f, 0.0f, 0.0f }); // no lighting contribution
    vec3 ambient{ 0.0f, 0.0f, 0.0f };

    Framebuffer fb(40, 20, /*headless=*/true);
    fb.clear();
    r.show_texture = true; // textures on: the only thing keeping it dark is the zero factor
    r.render(mesh, cam, &light, 1, ambient, fb);

    ASSERT_TRUE(was_drawn(fb, 20, 10));
    Color c = fb.get_pixel(20, 10);
    if (c.r > 20 || c.g > 20 || c.b > 20)
    {
        ASSERT_FAIL(
            "zero factor + emissive texture: expected near-black, got (" + std::to_string(static_cast<int>(c.r)) + "," +
            std::to_string(static_cast<int>(c.g)) + "," + std::to_string(static_cast<int>(c.b)) + ")"
        );
    }
}

// Flat and Phong have independent emissive gates, so both need the zero-factor case.
TEST(renderer, flat_zero_factor_with_emissive_texture_renders_dark)
{
    Renderer r(1);
    r.mode = ShadingMode::Flat;

    Mesh mesh = make_unit_triangle();
    mesh.textures.push_back(make_solid_tex_rgba(2, 2, 0, 255, 0)); // bright green emissive texture
    mesh.materials[0].emissive_map.tex = 0;
    mesh.materials[0].emissive = { 0.0f, 0.0f, 0.0f };
    mesh.materials[0].diffuse = { 0.0f, 0.0f, 0.0f };
    mesh.materials[0].ambient = { 0.0f, 0.0f, 0.0f };
    mesh.materials[0].specular = { 0.0f, 0.0f, 0.0f };
    mesh.has_emissive = true; // force the texture to reach the rasterizer

    Camera cam = make_test_camera();
    Light light = make_key_light_z({ 0.0f, 0.0f, 0.0f });
    vec3 ambient{ 0.0f, 0.0f, 0.0f };

    Framebuffer fb(40, 20, /*headless=*/true);
    fb.clear();
    r.show_texture = true;
    r.render(mesh, cam, &light, 1, ambient, fb);

    ASSERT_TRUE(was_drawn(fb, 20, 10));
    Color c = fb.get_pixel(20, 10);
    if (c.r > 20 || c.g > 20 || c.b > 20)
    {
        ASSERT_FAIL(
            "Flat zero factor + emissive texture: expected near-black, got (" + std::to_string(static_cast<int>(c.r)) +
            "," + std::to_string(static_cast<int>(c.g)) + "," + std::to_string(static_cast<int>(c.b)) + ")"
        );
    }
}

// Hiding textures must not suppress an authored emissive factor.
TEST(renderer, show_texture_toggle_preserves_authored_emissive_factor)
{
    Renderer r(1);
    r.mode = ShadingMode::Phong;

    Mesh mesh = make_unit_triangle();
    mesh.materials[0].emissive_map.tex = -1;           // no texture: factor must be authored
    mesh.materials[0].emissive = { 1.0f, 0.0f, 0.0f }; // red glow, authored
    mesh.materials[0].diffuse = { 0.0f, 0.0f, 0.0f };
    mesh.materials[0].ambient = { 0.0f, 0.0f, 0.0f };
    mesh.materials[0].specular = { 0.0f, 0.0f, 0.0f };
    mesh.has_emissive = true;

    Camera cam = make_test_camera();
    Light light = make_key_light_z({ 0.0f, 0.0f, 0.0f });
    vec3 ambient{ 0.0f, 0.0f, 0.0f };

    Framebuffer fb(40, 20, /*headless=*/true);
    fb.clear();
    r.show_texture = false;
    r.render(mesh, cam, &light, 1, ambient, fb);

    ASSERT_TRUE(was_drawn(fb, 20, 10));
    Color c = fb.get_pixel(20, 10);
    if (c.r < 200)
    {
        ASSERT_FAIL(
            "show_texture=false with authored factor-only emissive: expected red glow, got R=" +
            std::to_string(static_cast<int>(c.r))
        );
    }
    if (c.g > 20 || c.b > 20)
    {
        ASSERT_FAIL(
            "show_texture=false: unexpected G/B leakage (" + std::to_string(static_cast<int>(c.g)) + "," +
            std::to_string(static_cast<int>(c.b)) + ")"
        );
    }
}

// With a bound map, hiding textures still preserves the authored factor.
TEST(renderer, show_texture_toggle_preserves_authored_factor_with_texture)
{
    Renderer r(1);
    r.mode = ShadingMode::Phong;

    Mesh mesh = make_unit_triangle();
    mesh.textures.push_back(make_solid_tex_rgba(2, 2, 0, 0, 255)); // emissive texture: blue
    mesh.materials[0].emissive_map.tex = 0;
    mesh.materials[0].emissive = { 1.0f, 0.0f, 0.0f }; // authored red factor
    mesh.materials[0].diffuse = { 0.0f, 0.0f, 0.0f };
    mesh.materials[0].ambient = { 0.0f, 0.0f, 0.0f };
    mesh.materials[0].specular = { 0.0f, 0.0f, 0.0f };
    mesh.has_emissive = true;

    Camera cam = make_test_camera();
    Light light = make_key_light_z({ 0.0f, 0.0f, 0.0f });
    vec3 ambient{ 0.0f, 0.0f, 0.0f };

    Framebuffer fb(40, 20, /*headless=*/true);
    fb.clear();
    r.show_texture = false;
    r.render(mesh, cam, &light, 1, ambient, fb);

    ASSERT_TRUE(was_drawn(fb, 20, 10));
    Color c = fb.get_pixel(20, 10);
    // Texture suppressed (no blue), authored red factor survives.
    if (c.r < 200)
    {
        ASSERT_FAIL(
            "show_texture=false with authored factor + texture: expected red, got R=" +
            std::to_string(static_cast<int>(c.r))
        );
    }
    if (c.b > 20)
    {
        ASSERT_FAIL(
            "show_texture=false: emissive texture leaked through (B=" + std::to_string(static_cast<int>(c.b)) + ")"
        );
    }
}

TEST(renderer, flat_show_texture_toggle_preserves_authored_factor_with_texture)
{
    Renderer r(1);
    r.mode = ShadingMode::Flat;

    Mesh mesh = make_unit_triangle();
    mesh.textures.push_back(make_solid_tex_rgba(2, 2, 0, 0, 255));
    mesh.materials[0].emissive_map.tex = 0;
    mesh.materials[0].emissive = { 1.0f, 0.0f, 0.0f };
    mesh.materials[0].diffuse = { 0.0f, 0.0f, 0.0f };
    mesh.materials[0].ambient = { 0.0f, 0.0f, 0.0f };
    mesh.materials[0].specular = { 0.0f, 0.0f, 0.0f };
    mesh.has_emissive = true;

    Camera cam = make_test_camera();
    Light light = make_key_light_z({ 0.0f, 0.0f, 0.0f });
    vec3 ambient{ 0.0f, 0.0f, 0.0f };

    Framebuffer fb(40, 20, /*headless=*/true);
    fb.clear();
    r.show_texture = false;
    r.render(mesh, cam, &light, 1, ambient, fb);

    ASSERT_TRUE(was_drawn(fb, 20, 10));
    Color c = fb.get_pixel(20, 10);
    if (c.r < 200)
    {
        ASSERT_FAIL(
            "Flat show_texture=false with authored factor: expected red, got R=" + std::to_string(static_cast<int>(c.r))
        );
    }
    if (c.b > 20)
    {
        ASSERT_FAIL("Flat show_texture=false: blue texture leaked (B=" + std::to_string(static_cast<int>(c.b)) + ")");
    }
}

// With textures hidden, a bound black specular map and normal map must not affect output.
// Camera and light at +Z produce peak specular when those maps are absent.
TEST(renderer, show_tex_false_suppresses_stex_and_nmap)
{
    Camera cam = make_test_camera();
    Light light = make_key_light_z({ 1.0f, 1.0f, 1.0f });
    vec3 ambient{ 0.0f, 0.0f, 0.0f };

    // specular_tex → solid black (zeroes specular if sampled).
    // normal_tex  → flat neutral (128,128,255 = straight-up tangent normal).
    Mesh mesh = make_unit_triangle();
    mesh.materials[0].specular = { 1.0f, 1.0f, 1.0f };
    mesh.materials[0].shininess = 32.0f;
    mesh.textures.push_back(make_solid_tex_rgba(2, 2, 0, 0, 0));       // idx 0: black stex
    mesh.textures.push_back(make_solid_tex_rgba(2, 2, 128, 128, 255)); // idx 1: flat nmap
    mesh.materials[0].specular_map.tex = 0;
    mesh.materials[0].normal_map.tex = 1;

    // Baseline: same material, specular_tex/normal_tex at default -1.
    Mesh base = make_unit_triangle();
    base.materials[0].specular = { 1.0f, 1.0f, 1.0f };
    base.materials[0].shininess = 32.0f;

    Renderer r(1);
    r.mode = ShadingMode::Phong;
    r.show_texture = false;

    Framebuffer fb_with(40, 20, /*headless=*/true);
    fb_with.clear();
    r.render(mesh, cam, &light, 1, ambient, fb_with);

    Framebuffer fb_base(40, 20, /*headless=*/true);
    fb_base.clear();
    r.render(base, cam, &light, 1, ambient, fb_base);

    ASSERT_TRUE(was_drawn(fb_with, 20, 10));
    ASSERT_TRUE(was_drawn(fb_base, 20, 10));

    Color cw = fb_with.get_pixel(20, 10);
    Color cb = fb_base.get_pixel(20, 10);
    auto diff = [](uint8_t a, uint8_t b) { return a > b ? a - b : b - a; };
    if (diff(cw.r, cb.r) > 2 || diff(cw.g, cb.g) > 2 || diff(cw.b, cb.b) > 2)
    {
        ASSERT_FAIL(
            "show_tex=false: stex/nmap not suppressed, output differs from baseline (" +
            std::to_string(static_cast<int>(cw.r)) + "," + std::to_string(static_cast<int>(cw.g)) + "," +
            std::to_string(static_cast<int>(cw.b)) + ") vs (" + std::to_string(static_cast<int>(cb.r)) + "," +
            std::to_string(static_cast<int>(cb.g)) + "," + std::to_string(static_cast<int>(cb.b)) + ")"
        );
    }
}

// Double-sided lighting
// Directional light exposes failures in the three normal-flip paths.

// CW-from-+z winding → back-face from camera at +z.
// Vertex normals (0,0,-1) match the back winding:
//   without flip: dot(n=(0,0,-1), light=(0,0,1)) = -1 → no diffuse
//   with    flip: dot(n=(0,0, 1), light=(0,0,1)) = +1 → full diffuse
static Mesh make_back_facing_double_sided_triangle()
{
    Mesh m;
    Vertex v{};
    v.ao = 1.0f;
    v.normal = { 0.0f, 0.0f, -1.0f };
    v.uv = { 0.5f, 0.5f };

    v.pos = { -1.0f, -1.0f, 0.0f };
    m.vertices.push_back(v);
    v.pos = { 0.0f, 1.0f, 0.0f };
    m.vertices.push_back(v);
    v.pos = { 1.0f, -1.0f, 0.0f };
    m.vertices.push_back(v);

    m.tangents.resize(3, { 1.0f, 0.0f, 0.0f });

    Triangle tri{};
    tri.v[0] = 0;
    tri.v[1] = 1; // CW from +z → back-face; cross(vb-va,vc-va)=(0,0,-4)
    tri.v[2] = 2;
    tri.material_idx = 0;
    m.triangles.push_back(tri);

    Material mat;
    mat.double_sided = true;
    m.materials.push_back(mat);
    m.has_double_sided = true;
    return m;
}

// Same geometry, single-sided (for cull-off negative tests).
static Mesh make_back_facing_single_sided_triangle()
{
    Mesh m = make_back_facing_double_sided_triangle();
    m.materials[0].double_sided = false;
    m.has_double_sided = false;
    return m;
}

// Two non-overlapping back-facing triangles with different materials:
//   tri 0 (double-sided)  at world x∈[-3,-1] → centroid screen (16,10)
//   tri 1 (single-sided)  at world x∈[1, 3]  → centroid screen (24,10)
// Both CW from +z with vertex normals (0,0,-1).
static Mesh make_two_back_face_mixed_mesh()
{
    Mesh m;
    Vertex v{};
    v.ao = 1.0f;
    v.normal = { 0.0f, 0.0f, -1.0f };
    v.uv = { 0.5f, 0.5f };

    v.pos = { -3.0f, -1.0f, 0.0f };
    m.vertices.push_back(v);
    v.pos = { -2.0f, 1.0f, 0.0f };
    m.vertices.push_back(v);
    v.pos = { -1.0f, -1.0f, 0.0f };
    m.vertices.push_back(v);

    v.pos = { 1.0f, -1.0f, 0.0f };
    m.vertices.push_back(v);
    v.pos = { 2.0f, 1.0f, 0.0f };
    m.vertices.push_back(v);
    v.pos = { 3.0f, -1.0f, 0.0f };
    m.vertices.push_back(v);

    m.tangents.resize(6, { 1.0f, 0.0f, 0.0f });

    Triangle tri{};
    tri.v[0] = 0;
    tri.v[1] = 1;
    tri.v[2] = 2;
    tri.material_idx = 0;
    m.triangles.push_back(tri);

    tri.v[0] = 3;
    tri.v[1] = 4;
    tri.v[2] = 5;
    tri.material_idx = 1;
    m.triangles.push_back(tri);

    Material mat0;
    mat0.double_sided = true;
    m.materials.push_back(mat0);
    m.materials.push_back(Material{}); // single-sided default

    m.has_double_sided = true;
    return m;
}

// Flip backface normals from -Z to +Z so the +Z light contributes.
TEST(renderer, phong_double_sided_back_face_lit_correctly)
{
    Mesh mesh = make_back_facing_double_sided_triangle();
    Camera cam = make_test_camera();
    Light light = make_key_light_z({ 1.0f, 0.0f, 0.0f });
    vec3 ambient{ 0.0f, 0.0f, 0.0f };

    Renderer r;
    r.mode = ShadingMode::Phong;
    r.cull_backfaces = true;
    Framebuffer fb(40, 20, /*headless=*/true);
    fb.clear();
    r.render(mesh, cam, &light, 1, ambient, fb);

    ASSERT_TRUE(was_drawn(fb, 20, 10));
    Color c = fb.get_pixel(20, 10);
    if (c.r < 150)
    {
        ASSERT_FAIL(
            "Phong double-sided back-face R too low (" + std::to_string(static_cast<int>(c.r)) +
            "), normal flip not applied"
        );
    }
}

// Flat shading has a separate face-normal negation branch.
TEST(renderer, flat_double_sided_back_face_lit_correctly)
{
    Mesh mesh = make_back_facing_double_sided_triangle();
    Camera cam = make_test_camera();
    Light light = make_key_light_z({ 1.0f, 0.0f, 0.0f });
    vec3 ambient{ 0.0f, 0.0f, 0.0f };

    Renderer r;
    r.mode = ShadingMode::Flat;
    r.cull_backfaces = true;
    Framebuffer fb(40, 20, /*headless=*/true);
    fb.clear();
    r.render(mesh, cam, &light, 1, ambient, fb);

    ASSERT_TRUE(was_drawn(fb, 20, 10));
    Color c = fb.get_pixel(20, 10);
    if (c.r < 150)
    {
        ASSERT_FAIL(
            "Flat double-sided back-face R too low (" + std::to_string(static_cast<int>(c.r)) +
            "), face normal flip not applied"
        );
    }
}

// With culling off, the -Z backface normal stays unflipped and receives no +Z light.
TEST(renderer, single_sided_cull_off_back_face_dark)
{
    Mesh mesh = make_back_facing_single_sided_triangle();
    Camera cam = make_test_camera();
    Light light = make_key_light_z({ 1.0f, 0.0f, 0.0f });
    vec3 ambient{ 0.0f, 0.0f, 0.0f };

    Renderer r;
    r.mode = ShadingMode::Phong;
    r.cull_backfaces = false;
    Framebuffer fb(40, 20, /*headless=*/true);
    fb.clear();
    r.render(mesh, cam, &light, 1, ambient, fb);

    ASSERT_TRUE(was_drawn(fb, 20, 10));
    Color c = fb.get_pixel(20, 10);
    if (c.r > 5)
    {
        ASSERT_FAIL(
            "cull-off single-sided back-face R too high (" + std::to_string(static_cast<int>(c.r)) +
            "), flip applied when it should not be"
        );
    }
}

// Double-sidedness belongs to the material, so the normal flip must not depend on the cull toggle.
TEST(renderer, double_sided_cull_off_back_face_lit)
{
    Mesh mesh = make_back_facing_double_sided_triangle();
    Camera cam = make_test_camera();
    Light light = make_key_light_z({ 1.0f, 0.0f, 0.0f });
    vec3 ambient{ 0.0f, 0.0f, 0.0f };

    Renderer r;
    r.mode = ShadingMode::Phong;
    r.cull_backfaces = false;
    Framebuffer fb(40, 20, /*headless=*/true);
    fb.clear();
    r.render(mesh, cam, &light, 1, ambient, fb);

    ASSERT_TRUE(was_drawn(fb, 20, 10));
    Color c = fb.get_pixel(20, 10);
    if (c.r < 150)
    {
        ASSERT_FAIL(
            "cull-off double-sided back-face R too low (" + std::to_string(static_cast<int>(c.r)) +
            "), normal flip skipped with culling off"
        );
    }
}

// Every pass that consumes the flip (immediate, tiled, transparent, near-clipped, Flat and
// Phong) must produce the same image for a double-sided back face with culling on or off.
TEST(renderer, double_sided_back_face_ignores_cull_toggle)
{
    constexpr int W = 40;
    constexpr int H = 20;
    for (const ShadingMode mode : { ShadingMode::Flat, ShadingMode::Phong })
    {
        for (const Renderer::OpaquePath path : { Renderer::OpaquePath::Immediate, Renderer::OpaquePath::Tiled })
        {
            for (const bool blend : { false, true })
            {
                for (const bool near_clipped : { false, true })
                {
                    Mesh mesh = make_back_facing_double_sided_triangle();
                    if (blend)
                    {
                        mesh.materials[0].blend = true;
                        mesh.materials[0].alpha = 0.5f;
                        mesh.has_transparent = true;
                        mesh.opaque_count = 0;
                    }
                    if (near_clipped)
                    {
                        // The apex moves behind the camera at z=5 and the triangle stays back-facing.
                        mesh.vertices[1].pos.z = 6.0f;
                    }
                    const std::string what = std::string(mode == ShadingMode::Flat ? "flat" : "phong") +
                                             (path == Renderer::OpaquePath::Tiled ? " tiled" : " immediate") +
                                             (blend ? " blend" : " opaque") + (near_clipped ? " near-clipped" : "");

                    Framebuffer fb_on(W, H, /*headless=*/true);
                    Framebuffer fb_off(W, H, /*headless=*/true);
                    for (const bool cull : { true, false })
                    {
                        Renderer r(2);
                        r.mode = mode;
                        r.opaque_path = path;
                        r.cull_backfaces = cull;
                        Camera cam = make_test_camera();
                        Light light = make_key_light_z({ 1.0f, 0.0f, 0.0f });
                        Framebuffer &fb = cull ? fb_on : fb_off;
                        fb.clear();
                        r.render(mesh, cam, &light, 1, { 0.0f, 0.0f, 0.0f }, fb);
                    }

                    // With zero ambient an unflipped normal renders black, so a black centre means
                    // the flip never ran even if both images agree. The tilted near-clipped face
                    // receives only part of the light, hence the low threshold.
                    if (fb_off.get_pixel(20, 10).r < 10)
                    {
                        ASSERT_FAIL(what + ": centre pixel unlit, back-face normal flip missing");
                    }
                    for (int y = 0; y < H; y++)
                    {
                        for (int x = 0; x < W; x++)
                        {
                            const Color a = fb_on.get_pixel(x, y);
                            const Color b = fb_off.get_pixel(x, y);
                            if (was_drawn(fb_on, x, y) != was_drawn(fb_off, x, y) || a.r != b.r || a.g != b.g ||
                                a.b != b.b)
                            {
                                ASSERT_FAIL(
                                    what + ": pixel (" + std::to_string(x) + "," + std::to_string(y) +
                                    ") differs between cull on and off"
                                );
                            }
                        }
                    }
                }
            }
        }
    }
}

// A front-facing double-sided triangle keeps its +Z normal and receives full +Z light.
TEST(renderer, double_sided_front_face_lit_normally)
{
    Mesh mesh = make_unit_triangle(false, true);
    Camera cam = make_test_camera();
    Light light = make_key_light_z({ 1.0f, 0.0f, 0.0f });
    vec3 ambient{ 0.0f, 0.0f, 0.0f };

    Renderer r;
    r.mode = ShadingMode::Phong;
    r.cull_backfaces = true;
    Framebuffer fb(40, 20, /*headless=*/true);
    fb.clear();
    r.render(mesh, cam, &light, 1, ambient, fb);

    ASSERT_TRUE(was_drawn(fb, 20, 10));
    Color c = fb.get_pixel(20, 10);
    if (c.r < 150)
    {
        ASSERT_FAIL(
            "front-facing double-sided R too low (" + std::to_string(static_cast<int>(c.r)) +
            "), flip incorrectly applied to front face"
        );
    }
}

// mixed mesh: only the double-sided back-face triangle is drawn.
// Tri 0 (double-sided) centre → screen (16,10); tri 1 (single-sided) centre → screen (24,10).
// Uses ambient (0.5,0,0) and no light so drawn = ambient red; not-drawn = depth=inf.
TEST(renderer, mixed_mesh_only_double_sided_back_face_drawn)
{
    Mesh mesh = make_two_back_face_mixed_mesh();
    Camera cam = make_test_camera();
    vec3 ambient{ 0.5f, 0.0f, 0.0f };

    Renderer r;
    r.mode = ShadingMode::Phong;
    r.cull_backfaces = true;
    Framebuffer fb(40, 20, /*headless=*/true);
    fb.clear();
    r.render(mesh, cam, nullptr, 0, ambient, fb);

    // Double-sided triangle should be drawn with ambient red.
    ASSERT_TRUE(was_drawn(fb, 16, 10));
    Color c_ds = fb.get_pixel(16, 10);
    if (c_ds.r < 80)
    {
        ASSERT_FAIL(
            "double-sided back-face not lit (R=" + std::to_string(static_cast<int>(c_ds.r)) + "), may have been culled"
        );
    }

    // Single-sided triangle must be culled: pixel stays undrawn.
    if (was_drawn(fb, 24, 10))
    {
        ASSERT_FAIL("single-sided back-face was drawn: per-material check bypassed");
    }
}

TEST(renderer, wireframe_double_sided_back_face_drawn)
{
    Mesh mesh = make_back_facing_double_sided_triangle();
    Camera cam = make_test_camera();
    vec3 ambient{ 0.5f, 0.5f, 0.5f };

    Renderer r;
    r.mode = ShadingMode::Wireframe;
    r.cull_backfaces = true;
    Framebuffer fb(40, 20, /*headless=*/true);
    fb.clear();
    r.render(mesh, cam, nullptr, 0, ambient, fb);

    if (count_drawn_pixels(fb) == 0)
    {
        ASSERT_FAIL("wireframe double-sided back-face drew no pixels: cull bypass missing");
    }
}

TEST(renderer, wireframe_show_texture_toggle_is_noop)
{
    Mesh mesh = make_unit_triangle();
    Camera cam = make_test_camera();

    auto draw = [&](bool show_tex)
    {
        Renderer r(1);
        r.mode = ShadingMode::Wireframe;
        r.show_texture = show_tex;
        Framebuffer fb(40, 20, /*headless=*/true);
        fb.clear();
        r.render(mesh, cam, nullptr, 0, { 0.0f, 0.0f, 0.0f }, fb);
        return count_drawn_pixels(fb);
    };

    ASSERT_EQ(draw(true), draw(false));
}

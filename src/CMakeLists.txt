# The modules, one library per directory, and the viewer.

# Modules, one per directory under src/. Each is a library that links only the modules it may
# use, so a wrong dependency fails to link; tools/check_layers.py checks includes against the same
# USES lists, since header-only use links nothing. A module without sources yet is an interface
# library and becomes static when its first source lands.
function(rasterminal_module name)
  cmake_parse_arguments(PARSE_ARGV 1 M "" "" "SOURCES;USES;LIBS")
  set(target rasterminal_${name})
  list(TRANSFORM M_USES PREPEND rasterminal_)
  if(M_SOURCES)
    add_library(${target} STATIC ${M_SOURCES})
    target_include_directories(${target} PUBLIC ${PROJECT_SOURCE_DIR})
    target_link_libraries(${target}
      PUBLIC ${M_USES} ${M_LIBS}
      PRIVATE rasterminal_warnings rasterminal_release_opts)
    rasterminal_enable_ipo(${target})
  else()
    add_library(${target} INTERFACE)
    target_include_directories(${target} INTERFACE ${PROJECT_SOURCE_DIR})
    target_link_libraries(${target} INTERFACE ${M_USES} ${M_LIBS})
  endif()
endfunction()

rasterminal_module(math)
rasterminal_module(platform
  SOURCES platform/thread_pool.cpp platform/config_path.cpp platform/memory.cpp
    platform/kept_frames.cpp
    platform/limits.cpp
    platform/stack_thread.cpp platform/tmux.cpp platform/wait_event.cpp
  LIBS rasterminal_threads ${RASTERMINAL_SHM_LIB} ${RASTERMINAL_FOLDER_LIBS})
rasterminal_module(simd SOURCES simd/levels.cpp)
target_link_libraries(rasterminal_simd PRIVATE rasterminal_hwy)
rasterminal_module(scene
  SOURCES scene/animation_target.cpp scene/validate.cpp
  USES math)
rasterminal_module(import
  SOURCES
    import/resources.cpp
    import/triangulate.cpp
    import/numbers.cpp
    import/registry.cpp
    import/import.cpp
    import/images.cpp
    import/formats/obj.cpp
    import/formats/obj_reader.cpp
    import/formats/obj_text.cpp
    import/formats/mtl_reader.cpp
    import/formats/ply.cpp
    import/formats/off.cpp
    import/formats/stl.cpp
    import/formats/ply_reader.cpp
    import/formats/gltf_document.cpp
    import/formats/gltf_accessors.cpp
    import/formats/gltf_validate.cpp
    import/formats/gltf_meshopt.cpp
    import/formats/gltf.cpp
    import/formats/gltf_geometry.cpp
    import/formats/gltf_materials.cpp
    import/formats/gltf_objects.cpp
    import/formats/gltf_animation.cpp
    import/formats/gltf_json.cpp
    import/formats/gltf_extensions.cpp
    import/formats/fbx.cpp
    import/formats/fbx_props.cpp
    import/formats/fbx_geometry.cpp
    import/formats/fbx_materials.cpp
    import/formats/fbx_deformers.cpp
    import/formats/fbx_objects.cpp
    import/formats/fbx_animation.cpp
    import/formats/assimp_scan.cpp
    import/formats/assimp_io.cpp
    import/formats/assimp_prechecks.cpp
    import/formats/assimp_3mf_scan.cpp
    import/formats/assimp_ac3d_scan.cpp
    import/formats/assimp_amf_scan.cpp
    import/formats/assimp_collada_scan.cpp
    import/formats/assimp_ifc_scan.cpp
    import/formats/assimp_ogex_scan.cpp
    import/formats/assimp_x3d_scan.cpp
    import/formats/assimp.cpp
    import/formats/assimp_geometry.cpp
    import/formats/assimp_materials.cpp
    import/formats/assimp_objects.cpp
    import/formats/assimp_animation.cpp
    import/decode/draco.cpp
    import/decode/ktx2.cpp
    import/decode/webp.cpp
    import/decode/image_decode.cpp
    import/decode/dds.cpp
    import/decode/exr.cpp
    import/environment.cpp
    ${PROJECT_SOURCE_DIR}/vendor/glue/draco_impl.cpp
    ${PROJECT_SOURCE_DIR}/vendor/glue/basisu_impl.cpp
    ${PROJECT_SOURCE_DIR}/vendor/glue/tinyexr_impl.cpp
  USES scene platform math
  LIBS assimp::assimp rasterminal_vendor rasterminal_c rasterminal_meshoptimizer)
# Suppress warnings for the vendored Draco, basisu and tinyexr implementations as a unit.
set_source_files_properties(
  ${PROJECT_SOURCE_DIR}/vendor/glue/draco_impl.cpp
  ${PROJECT_SOURCE_DIR}/vendor/glue/basisu_impl.cpp
  ${PROJECT_SOURCE_DIR}/vendor/glue/tinyexr_impl.cpp
  PROPERTIES COMPILE_OPTIONS $<IF:$<BOOL:${RASTERMINAL_MSVC_STYLE}>,/w,-w>)
# basisu's headers ask for it: the transcoder reads blocks through pointers to other types. clang-cl
# never assumes strict aliasing.
set_property(SOURCE ${PROJECT_SOURCE_DIR}/vendor/glue/basisu_impl.cpp APPEND PROPERTY
  COMPILE_OPTIONS "$<$<BOOL:${RASTERMINAL_GNU_STYLE}>:-fno-strict-aliasing>")
# Its headers refuse fast math, and its start-up check prints a warning about fused multiply-adds.
rasterminal_strict_fp(import/decode/ktx2.cpp ../vendor/glue/basisu_impl.cpp)
# The polygon triangulator decides by exact orientation signs which corners are collinear or
# touch an ear. Fast math and fused multiply-adds change those signs and admit wrong ears in
# polygons whose outlines touch themselves. The decimal parser's fast path is exact only as one
# IEEE multiplication or division, which reciprocal math would replace.
rasterminal_strict_fp(import/triangulate.cpp import/numbers.cpp)
rasterminal_module(prep
  SOURCES
    prep/animated_materials.cpp
    prep/material_conversion.cpp
    prep/materials.cpp
    prep/geometry.cpp
    prep/closure.cpp
    prep/mikktspace.cpp
    prep/texture_mips.cpp
    prep/textures.cpp
    prep/cube_map.cpp
    prep/panorama.cpp
    prep/spherical_harmonics.cpp
    prep/environment.cpp
    prep/brdf_table.cpp
    prep/prepare.cpp
  USES scene platform math
  LIBS rasterminal_meshoptimizer)
# Environment preparation gives the same bytes for any pool size. Fast math lets each inlined
# copy of a range body reassociate its sample sums differently (GCC 15 does), so the serial and
# pooled paths disagree. The BRDF table shares inline GGX sampling with the environment, and the
# linker keeps one out-of-line copy, so both files need the same flags. The spherical harmonics
# projection gives other bits out of line with fast math than inlined into environment.cpp, which
# LTO decides.
rasterminal_strict_fp(prep/environment.cpp prep/cube_map.cpp prep/panorama.cpp
  prep/brdf_table.cpp prep/spherical_harmonics.cpp)
# The default environment, read by src/import/environment.cpp.
rasterminal_embed(rasterminal_import NAME assets NAMESPACE assets
  ITEMS "default_environment_hdr|${PROJECT_SOURCE_DIR}/assets/studio_kontrast_04_1k.hdr|u8")
# Only src/prep/mikktspace.cpp includes the MikkTSpace port.
target_include_directories(rasterminal_prep SYSTEM PRIVATE ${PROJECT_SOURCE_DIR}/vendor/mikktspace)
rasterminal_module(frame
  SOURCES
    frame/animation.cpp
    frame/deform.cpp
    frame/hierarchy.cpp
    frame/runtime.cpp
    frame/shadows.cpp
  USES prep scene platform math)
set(RASTERMINAL_RENDER_SOURCES
  render/ao.cpp
  render/backdrop.cpp
  render/background.cpp
  render/queries.cpp
  render/styles.cpp
  render/cpu/levels.cpp
  render/cpu/frame/cpu_backend.cpp
  render/cpu/frame/frame_plan.cpp
  render/cpu/frame/matcap.cpp
  render/cpu/frame/scratch.cpp
  render/cpu/frame/targets.cpp
  render/cpu/frame/tile_runner.cpp
  render/cpu/front/front_end.cpp
  render/cpu/front/shadows.cpp
  render/cpu/scene/programs.cpp
  render/cpu/scene/shade_inputs.cpp
  render/cpu/scene/streams.cpp
  render/gpu/gpu_backend.cpp)
set(RASTERMINAL_RENDER_LIBS "")
if(RASTERMINAL_GPU)
  list(APPEND RASTERMINAL_RENDER_SOURCES
    render/gpu/vulkan/vma.cpp
    render/gpu/vulkan/instance.cpp
    render/gpu/vulkan/physical.cpp
    render/gpu/vulkan/barriers.cpp
    render/gpu/vulkan/device.cpp
    render/gpu/vulkan/passes.cpp
    render/gpu/vulkan/pipelines.cpp
    render/gpu/ao.cpp
    render/gpu/environments.cpp
    render/gpu/post.cpp
    render/gpu/refraction.cpp
    render/gpu/scene_geometry.cpp
    render/gpu/scene_materials.cpp
    render/gpu/memory_plan.cpp
    render/gpu/selection.cpp
    render/gpu/shading.cpp
    render/gpu/shadows.cpp
    render/gpu/transparency.cpp
    render/gpu/visibility.cpp
    render/gpu/wire_lines.cpp)
  list(APPEND RASTERMINAL_RENDER_LIBS rasterminal_vulkan rasterminal_c)
  if(RASTERMINAL_METAL)
    list(APPEND RASTERMINAL_RENDER_SOURCES
      render/gpu/metal/device.mm
      render/gpu/metal/formats.mm
      render/gpu/metal/passes.mm
      render/gpu/metal/pipelines.mm)
    list(APPEND RASTERMINAL_RENDER_LIBS "-framework Metal" "-framework Foundation")
  else()
    list(APPEND RASTERMINAL_RENDER_SOURCES render/gpu/metal/stub.cpp)
  endif()
  # VMA's implementation is vendored code: its warnings are not ours.
  set_source_files_properties(render/gpu/vulkan/vma.cpp
    PROPERTIES COMPILE_OPTIONS $<IF:$<BOOL:${RASTERMINAL_MSVC_STYLE}>,/w,-w>)
  # Without it, create_gpu_backend reports that the build has no GPU backend.
  set_property(SOURCE render/gpu/gpu_backend.cpp APPEND PROPERTY COMPILE_DEFINITIONS RASTERMINAL_GPU)
endif()
rasterminal_module(render
  SOURCES ${RASTERMINAL_RENDER_SOURCES}
  USES frame prep scene platform math simd
  LIBS ${RASTERMINAL_RENDER_LIBS})
# CMake has no property for automatic reference counting.
target_compile_options(rasterminal_render PRIVATE $<$<COMPILE_LANGUAGE:OBJCXX>:-fobjc-arc>)
# The dithering noise, which each backend keeps its own copy of.
rasterminal_embed(rasterminal_render NAME assets NAMESPACE assets
  ITEMS "blue_noise_rgba|${PROJECT_SOURCE_DIR}/assets/blue_noise_64_rgba.bin|u8")
rasterminal_cpu_isa(rasterminal_render SOURCES
  render/cpu/kernels_isa.cpp
  render/cpu/ao/ao_isa.cpp
  render/cpu/post/composite_isa.cpp
  render/cpu/post/post_isa.cpp
  render/cpu/raster/raster_isa.cpp
  render/cpu/setup/setup_isa.cpp
  render/cpu/shade/fragments_isa.cpp
  render/cpu/shade/pbr_isa.cpp
  render/cpu/shade/styles_isa.cpp
  render/cpu/shade/views_isa.cpp
  render/cpu/transparency/refraction_isa.cpp
  render/cpu/transparency/resolve_isa.cpp)
# The front end's clip matrices and the ground's corners feed the snapped vertices, which must not
# depend on the build's math flags. Outside LTO, since GCC's would inline the files' functions into
# fast-math callers and contract them there.
rasterminal_strict_fp(render/cpu/front/front_end.cpp render/cpu/scene/streams.cpp NO_LTO)
# The shared shading math compiles as Slang too; its C++ half is in kernels_isa.cpp.
if(RASTERMINAL_GPU)
  rasterminal_check_shaders(rasterminal_render SHADERS shared_math_check.slang evaluate compute)
  # post_transparent's variants are the supersample factors 1 to gpu::MAX_SUPERSAMPLE
  # (src/render/gpu/post.h); the list follows that constant.
  rasterminal_embed_shaders(rasterminal_render NAMESPACE shaders
    VARIANT post_transparent 0 FIXED_SUPERSAMPLE 1 2 3 4
    SHADERS
      ao_prepass ao.slang ao_prepass compute
      ao_main ao.slang ao_main compute
      ao_denoise ao.slang ao_denoise compute
      shade shade.slang shade compute
      matcap_fill matcap.slang matcap_fill compute
      post post.slang post compute
      post_transparent post.slang post_transparent compute
      fxaa fxaa.slang fxaa compute
      backdrop_resolve refraction.slang backdrop_resolve compute
      backdrop_mip refraction.slang backdrop_mip compute
      visibility_vertex visibility.slang visibility_vertex vertex
      visibility_vertex_pulled visibility.slang visibility_vertex_pulled vertex
      visibility_fragment visibility.slang visibility_fragment fragment
      visibility_fragment_pulled visibility.slang visibility_fragment_pulled fragment
      visibility_masked visibility.slang visibility_masked fragment
      visibility_masked_pulled visibility.slang visibility_masked_pulled fragment
      visibility_points visibility.slang visibility_points vertex
      visibility_lines visibility.slang visibility_lines vertex
      visibility_impostor visibility.slang visibility_impostor fragment
      visibility_circle visibility.slang visibility_circle fragment
      visibility_sphere visibility.slang visibility_sphere fragment
      visibility_ground visibility.slang visibility_ground vertex
      visibility_ground_pulled visibility.slang visibility_ground_pulled vertex
      visibility_probe visibility.slang visibility_probe compute
      shadow_map_vertex visibility.slang shadow_map_vertex vertex
      shadow_map_vertex_pulled visibility.slang shadow_map_vertex_pulled vertex
      shadow_map_masked visibility.slang shadow_map_masked fragment
      shadow_map_masked_pulled visibility.slang shadow_map_masked_pulled fragment
      transparent_fragment transparent.slang transparent_fragment fragment
      transparent_fragment_pulled transparent.slang transparent_fragment_pulled fragment
      wire_vertex wire_lines.slang wire_vertex vertex
      wire_count wire_lines.slang wire_count compute
      wire_write wire_lines.slang wire_write compute
      wire_fragment wire_lines.slang wire_fragment fragment)
endif()
rasterminal_module(terminal
  SOURCES
    terminal/capabilities.cpp
    terminal/color.cpp
    terminal/input_feed.cpp
    terminal/input_queue.cpp
    terminal/input_reader.cpp
    terminal/kitty_query.cpp
    terminal/query.cpp
    terminal/replies.cpp
    terminal/session.cpp
    terminal/terminals.cpp
    terminal/viewport.cpp
  USES platform)
rasterminal_module(output
  SOURCES
    output/adapt/frame_sender.cpp
    output/adapt/frame_time.cpp
    output/adapt/governor.cpp
    output/adapt/in_flight.cpp
    output/adapt/sample_budget.cpp
    output/blocks/area_search.cpp
    output/blocks/blocks.cpp
    output/blocks/cell_encoder.cpp
    output/blocks/cell_painter.cpp
    output/blocks/cell_writer.cpp
    output/kitty/checksums.cpp
    output/kitty/deflate.cpp
    output/kitty/few_colors.cpp
    output/kitty/kitty.cpp
    output/kitty/kitty_png_presenter.cpp
    output/kitty/kitty_presenter.cpp
    output/kitty/png_encoder.cpp
    output/kitty/png_matchers.cpp
    output/palette/candidates.cpp
    output/palette/fit.cpp
    output/palette/map.cpp
    output/palette/palette.cpp
    output/palette/sample.cpp
    output/palette/tracker.cpp
    output/png/png.cpp
    output/protocol.cpp
    output/sixel/bands.cpp
    output/sixel/changed_box.cpp
    output/sixel/encoder.cpp
    output/sixel/flat_areas.cpp
    output/sixel/sixel.cpp
    output/sixel/sixel_presenter.cpp
    output/sixel/sixel_rungs.cpp
    output/sixel/strips.cpp
  USES terminal platform simd
  LIBS rasterminal_vendor rasterminal_c)
# The noise of the exact pictures. The renderer has a copy of its own, since neither module uses the
# other.
rasterminal_embed(rasterminal_output NAME assets NAMESPACE output_assets
  ITEMS "blue_noise_rgba|${PROJECT_SOURCE_DIR}/assets/blue_noise_64_rgba.bin|u8")
rasterminal_cpu_isa(rasterminal_output SOURCES
  output/blocks/cell_fit_isa.cpp
  output/kitty/base64_isa.cpp
  output/kitty/png_filter_isa.cpp
  output/kitty/png_rounding_isa.cpp
  output/palette/map_isa.cpp
  output/palette/nearest_isa.cpp)
rasterminal_module(ui
  SOURCES
    ui/help.cpp
    ui/hud.cpp
    ui/terminal_cells.cpp
  USES terminal)
rasterminal_module(input
  SOURCES
    input/bindings.cpp
    input/mapper.cpp
  USES terminal platform)
rasterminal_module(viewer
  SOURCES
    viewer/options.cpp
    viewer/command_line.cpp
    viewer/config.cpp
    viewer/drag_smoother.cpp
    viewer/filename_template.cpp
    viewer/files.cpp
    viewer/formats.cpp
    viewer/info.cpp
    viewer/hud_content.cpp
    viewer/launch.cpp
    viewer/state.cpp
  USES ui frame prep import scene platform math)

# The app without main, which the viewer and the tests share. Each folder of src/app is a module
# named app_<folder>. app_common links the output module for the PNG writer alone, and
# tools/check_layers.py keeps every terminal header out of it.
rasterminal_module(app_common
  SOURCES
    app/common/bindings.cpp
    app/common/help.cpp
    app/common/progress_line.cpp
    app/common/gpu_messages.cpp
    app/common/supersample.cpp
    app/common/startup.cpp
    app/common/launch.cpp
    app/common/fps_counter.cpp
    app/common/pacing.cpp
    app/common/scene_view.cpp
  USES viewer input ui render frame prep import scene platform math
  LIBS rasterminal_output)
rasterminal_module(app_terminal
  SOURCES
    app/terminal/presentation.cpp
    app/terminal/interactive.cpp
  USES app_common viewer input ui output render terminal frame prep import scene platform math)
rasterminal_module(app_headless
  SOURCES
    app/headless/headless.cpp
  USES app_common viewer render frame prep import scene platform math)
rasterminal_module(app_bench
  SOURCES
    app/bench/bench.cpp
  USES app_common app_terminal viewer output render terminal frame prep import scene platform math)
add_library(rasterminal_app INTERFACE)
target_link_libraries(rasterminal_app INTERFACE
  rasterminal_app_terminal rasterminal_app_headless rasterminal_app_bench)
add_executable(rasterminal app/main.cpp)
rasterminal_executable(rasterminal)
target_link_libraries(rasterminal PRIVATE rasterminal_app rasterminal_release_opts)
if(RASTERMINAL_STATIC_LIBSTDCXX AND RASTERMINAL_GNU_STYLE AND NOT APPLE)
  target_link_options(rasterminal PRIVATE -static-libstdc++ -static-libgcc)
endif()

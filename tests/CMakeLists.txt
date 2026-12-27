# The test programs and the tests ctest runs.

# The modules keep the release options; the test sources get the shared ones, with stack protection
# and, outside fortify-headers, fortified libc calls.
set(test_opts ${RASTERMINAL_COMMON_OPTS})
if(RASTERMINAL_MSVC_STYLE)
  list(APPEND test_opts /GS)
else()
  list(APPEND test_opts -fstack-protector-strong)
  if(NOT RASTERMINAL_HAS_FORTIFY_HEADERS)
    list(APPEND test_opts -D_FORTIFY_SOURCE=2)
  endif()
endif()
rasterminal_optimization(rasterminal_test_opts ${test_opts})
if(RASTERMINAL_HAS_FORTIFY_HEADERS)
  target_compile_options(rasterminal_test_opts INTERFACE -U_FORTIFY_SOURCE)
endif()

add_executable(rasterminal_tests
  allocations.cpp
  guarded_array.cpp
  test.cpp
  test_main.cpp
  test_assertions.cpp
  platform/test_console.cpp
  platform/test_terminal_session.cpp
  platform/test_file.cpp
  terminal/test_input_reader.cpp
  platform/test_limits.cpp
  platform/test_thread_pool.cpp
  platform/test_stack_thread.cpp
  platform/test_expected.cpp
  platform/test_progress.cpp
  platform/test_float_mode.cpp
  platform/test_config_path.cpp
  terminal/test_color.cpp
  terminal/test_graphics.cpp
  terminal/test_input.cpp
  terminal/test_input_kitty.cpp
  terminal/test_input_mouse.cpp
  terminal/test_session.cpp
  terminal/test_text.cpp
  terminal/test_viewport.cpp
  ui/test_help.cpp
  ui/test_hud.cpp
  ui/test_terminal_cells.cpp
  output/test_blocks.cpp
  output/test_kitty.cpp
  output/test_kitty_encoder.cpp
  output/test_png.cpp
  output/test_protocol.cpp
  output/test_sixel.cpp
  output/test_sixel_encoder.cpp
  output/test_sixel_palette.cpp
  import/test_byte_reader.cpp
  import/test_resources.cpp
  import/test_import.cpp
  import/test_triangulate.cpp
  import/test_numbers.cpp
  import/test_images.cpp
  import/test_image_decode.cpp
  import/test_dds.cpp
  import/test_exr.cpp
  import/test_fixtures.cpp
  import/test_model_paths.cpp
  import/test_format_off.cpp
  import/test_format_stl.cpp
  import/test_ply_reader.cpp
  import/test_format_ply.cpp
  import/test_obj_reader.cpp
  import/test_mtl_reader.cpp
  import/test_format_obj.cpp
  import/test_gltf_document.cpp
  import/test_gltf_accessors.cpp
  import/test_gltf_validate.cpp
  import/test_gltf_meshopt.cpp
  import/test_draco.cpp
  import/test_format_gltf.cpp
  import/test_gltf_json.cpp
  import/test_format_fbx.cpp
  import/test_assimp_prechecks.cpp
  import/test_assimp_scans.cpp
  import/test_format_assimp.cpp
  scene/test_validate.cpp
  import/test_ktx2.cpp
  import/test_webp.cpp
  math/test_linalg.cpp
  math/test_dlinalg.cpp
  math/test_bounds.cpp
  math/test_projection.cpp
  math/test_camera.cpp
  prep/test_material.cpp
  prep/test_materials.cpp
  prep/test_closure.cpp
  prep/test_geometry.cpp
  prep/test_textures.cpp
  prep/test_environment.cpp
  prep/test_prepare.cpp
  frame/test_animation.cpp
  frame/test_deform.cpp
  frame/test_runtime.cpp
  frame/test_shadows.cpp
  render/test_ao.cpp
  render/test_interfaces.cpp
  render/test_backends.cpp
  render/test_cpu_aa.cpp
  render/test_cpu_ao.cpp
  render/test_cpu_deformed.cpp
  render/test_cpu_frame.cpp
  render/test_cpu_material_layers.cpp
  render/test_cpu_overlay.cpp
  render/test_cpu_points_lines.cpp
  render/test_cpu_refraction.cpp
  render/test_cpu_shading.cpp
  render/test_cpu_shadows.cpp
  render/test_cpu_styles.cpp
  render/test_cpu_transparency.cpp
  render/test_cpu_visibility.cpp
  render/cpu/test_frame_plan.cpp
  render/test_queries.cpp
  render/test_styles.cpp
  render/test_texture_sampling.cpp
  render/cpu/reference_front_end.cpp
  render/cpu/test_backdrop.cpp
  render/cpu/test_programs.cpp
  render/cpu/test_runs.cpp
  render/cpu/test_levels.cpp
  render/cpu/test_shared_math.cpp
  render/cpu/test_simd.cpp
  render/cpu/test_stream.cpp
  render/cpu/test_texture.cpp
  viewer/test_actions.cpp
  viewer/test_options.cpp
  viewer/test_command_line.cpp
  viewer/test_config.cpp
  viewer/test_filename_template.cpp
  viewer/test_files.cpp
  viewer/test_formats.cpp
  viewer/test_info.cpp
  viewer/test_hud_content.cpp
  viewer/test_launch.cpp
  viewer/test_state.cpp
  app/test_progress_line.cpp
  app/test_gpu_messages.cpp
  app/test_supersample.cpp
  app/test_launch.cpp
  app/test_output_sequence.cpp
  app/test_bench.cpp
  app/test_fps_counter.cpp
  app/test_pacing.cpp
  app/test_startup.cpp
  input/test_bindings.cpp
  input/test_mapper.cpp
  parity/image_diff.cpp
  parity/test_image_diff.cpp)
rasterminal_executable(rasterminal_tests)
target_link_libraries(rasterminal_tests PRIVATE rasterminal_app rasterminal_test_opts)
# tests/allocations.cpp replaces operator new and delete with malloc and free. Inlined by
# LTO into other tests' vectors, GCC 13 loses track of the allocation: it warns that free gets an
# offset into it, and that a push_back after a reallocation writes past the old block. A pragma
# does not reach the link.
target_link_options(rasterminal_tests PRIVATE
  "$<$<CXX_COMPILER_ID:GNU>:-Wno-free-nonheap-object;-Wno-stringop-overflow>")
rasterminal_cpu_isa(rasterminal_tests SOURCES
  render/cpu/backdrop_checks_isa.cpp render/cpu/probes_isa.cpp render/cpu/simd_checks_isa.cpp)
# What cpu_levels.expected cannot see: a build that takes one level of several.
if(NOT RASTERMINAL_PORTABLE)
  set_property(SOURCE render/cpu/test_levels.cpp APPEND PROPERTY COMPILE_DEFINITIONS
    $<$<OR:$<BOOL:${RASTERMINAL_NATIVE_OPT}>,$<CONFIG:Debug>>:RASTERMINAL_TEST_DEVELOPER_BUILD>)
endif()
# Their references and comparisons need IEEE results, NaN and signed zeros included.
rasterminal_strict_fp(
  render/cpu/test_simd.cpp render/cpu/test_shared_math.cpp render/cpu/test_backdrop.cpp
  render/cpu/test_runs.cpp
  render/test_backends.cpp render/test_cpu_aa.cpp render/test_cpu_ao.cpp
  render/test_cpu_material_layers.cpp render/test_cpu_overlay.cpp render/test_cpu_points_lines.cpp
  render/test_cpu_refraction.cpp
  render/test_cpu_shading.cpp render/test_cpu_shadows.cpp render/test_cpu_styles.cpp
  render/test_cpu_transparency.cpp render/test_texture_sampling.cpp)
# The reference front end must compute what front_end.cpp does, so it compiles as that file does.
rasterminal_strict_fp(render/cpu/reference_front_end.cpp NO_LTO)
if(RASTERMINAL_GPU)
  target_sources(rasterminal_tests PRIVATE
    render/gpu_test.cpp
    render/test_gpu_aa.cpp
    render/test_gpu_ao.cpp
    render/test_gpu_deformed.cpp
    render/test_gpu_selection.cpp
    render/test_gpu_layer.cpp
    render/test_gpu_material_layers.cpp
    render/test_gpu_memory.cpp
    render/test_gpu_overlay.cpp
    render/test_gpu_points_lines.cpp
    render/test_gpu_shading.cpp
    render/test_gpu_shadows.cpp
    render/test_gpu_shared_math.cpp
    render/test_gpu_styles.cpp
    render/test_gpu_transparency.cpp
    render/test_gpu_visibility.cpp)
  # It reads the driver through gpu_test.cpp.
  set_property(SOURCE render/test_texture_sampling.cpp APPEND PROPERTY COMPILE_DEFINITIONS RASTERMINAL_GPU)
  rasterminal_strict_fp(
    render/test_gpu_aa.cpp render/test_gpu_ao.cpp render/test_gpu_material_layers.cpp
    render/test_gpu_overlay.cpp render/test_gpu_points_lines.cpp render/test_gpu_shading.cpp
    render/test_gpu_shadows.cpp
    render/test_gpu_shared_math.cpp render/test_gpu_styles.cpp render/test_gpu_transparency.cpp)
  rasterminal_embed_shaders(rasterminal_tests NAMESPACE test_shaders DIR tests/render/shaders
    MSL_COPIES shared_math_check
    SHADERS
      shared_math_check ../../../src/render/shaders/shared_math_check.slang evaluate compute
      matcap_fill ../../../src/render/shaders/matcap.slang matcap_fill compute
      layer_fill layer_test.slang fill compute
      layer_sample_row layer_test.slang sample_row compute
      layer_read_depth layer_test.slang read_depth compute
      layer_upper_half layer_test.slang upper_half vertex
      layer_solid layer_test.slang solid fragment
      layer_cell layer_test.slang cell vertex
      layer_cell_id layer_test.slang cell_id fragment
      shadow_probe shadow_probe.slang probe compute
      backdrop_downsample backdrop_test.slang downsample_level compute
      backdrop_sample backdrop_test.slang sample_chain compute)
endif()

# The parity image comparison, run by tools/parity.py. It builds with the tests so the parity
# runner's test finds it.
add_executable(rasterminal_compare
  parity/compare_main.cpp
  parity/image_diff.cpp)
rasterminal_executable(rasterminal_compare)
target_link_libraries(rasterminal_compare PRIVATE rasterminal_import rasterminal_output rasterminal_test_opts)
add_dependencies(rasterminal_tests rasterminal_compare)
add_dependencies(rasterminal_tests rasterminal)

# The tests run from the source directory, where relative paths find the test files.
add_test(NAME rasterminal_tests COMMAND rasterminal_tests WORKING_DIRECTORY ${PROJECT_SOURCE_DIR})
# Shaders that the Metal table script (cmake/shader_tables.cmake) must reject, and one it must
# accept, compiled with the build's flags.
if(RASTERMINAL_GPU)
  string(REPLACE ";" "\\;" spirv_flags "${RASTERMINAL_SLANGC_SPIRV};${RASTERMINAL_SLANGC_FLAGS}")
  string(REPLACE ";" "\\;" metal_flags "${RASTERMINAL_SLANGC_METAL};${RASTERMINAL_SLANGC_FLAGS}")
  add_test(NAME metal_tables
           COMMAND ${CMAKE_COMMAND} "-DSLANGC=${RASTERMINAL_SLANGC_EXE}" "-DSPIRV_FLAGS=${spirv_flags}"
                   "-DMETAL_FLAGS=${metal_flags}" "-DWORK_DIR=${PROJECT_BINARY_DIR}/metal_tables"
                   -P "${PROJECT_SOURCE_DIR}/tests/render/shaders/metal_tables/check.cmake")
endif()

find_package(Python3 3.10 COMPONENTS Interpreter)
if(Python3_FOUND)
  # rasterminal_python_test(<name> <script> [OPTIMIZED_ONLY] [ARGS <arg>...])
  function(rasterminal_python_test name script)
    cmake_parse_arguments(PARSE_ARGV 2 T "OPTIMIZED_ONLY" "" "ARGS")
    set(configurations "")
    if(T_OPTIMIZED_ONLY)
      if(CMAKE_CONFIGURATION_TYPES)
        set(configurations CONFIGURATIONS Release RelWithDebInfo MinSizeRel)
      elseif(RASTERMINAL_BUILD_TYPE STREQUAL "DEBUG")
        return()
      endif()
    endif()
    add_test(NAME ${name} COMMAND Python3::Interpreter ${script} ${T_ARGS}
             WORKING_DIRECTORY ${PROJECT_SOURCE_DIR} ${configurations})
  endfunction()

  set(binary --rasterminal $<TARGET_FILE:rasterminal>)
  # The runner's test checks its variant flags against the real binary's --help.
  rasterminal_python_test(parity_runner tests/parity/test_parity.py
    ARGS --compare $<TARGET_FILE:rasterminal_compare> ${binary})
  rasterminal_python_test(headless tests/app/test_headless.py ARGS ${binary})
  rasterminal_python_test(launch_flags tests/app/test_launch_flags.py ARGS ${binary})
  # It drives a pseudo-terminal.
  if(NOT WIN32)
    rasterminal_python_test(interactive tests/app/test_interactive.py ARGS ${binary})
  endif()

  # The checks of the per-ISA objects read them with binutils or LLVM tools. CMake looks for these
  # two itself except beside MSVC-style compilers. Visual Studio's own copy of LLVM may lack them
  # where a separate LLVM install has them.
  if(RASTERMINAL_MSVC_STYLE)
    get_filename_component(compiler_dir "${CMAKE_CXX_COMPILER}" DIRECTORY)
    foreach(tool IN ITEMS nm objdump)
      string(TOUPPER "${tool}" tool_var)
      find_program(CMAKE_${tool_var} llvm-${tool} HINTS "${compiler_dir}" PATHS "$ENV{ProgramFiles}/LLVM/bin")
    endforeach()
  endif()
  if(CMAKE_NM AND CMAKE_OBJDUMP)
    set(objects "${PROJECT_BINARY_DIR}/cpu_isa_objects_$<CONFIG>.txt")
    file(GENERATE OUTPUT "${objects}" CONTENT
      "$<JOIN:$<TARGET_OBJECTS:rasterminal_render_isa>;$<TARGET_OBJECTS:rasterminal_tests_isa>,\n>\n")
    set(tools --nm "${CMAKE_NM}" --objdump "${CMAKE_OBJDUMP}")
    # The objects of both binaries must hold no raised code that baseline code could reach and no
    # static initializers. Unoptimized ones keep std:: helpers out of line in every object.
    rasterminal_python_test(cpu_isa_objects_self_test tools/check_isa_objects.py
      ARGS --self-test --cxx "${CMAKE_CXX_COMPILER}" ${tools})
    rasterminal_python_test(cpu_isa_objects tools/check_isa_objects.py OPTIMIZED_ONLY ARGS ${tools} "${objects}")
    # The SIMD operations at the x86-64 baseline and arm64 NEON levels must stay in vector registers.
    # The script reads ELF and Mach-O.
    if(NOT WIN32 AND (RASTERMINAL_TARGET_ARM64 OR (RASTERMINAL_TARGET_X86_64 AND NOT RASTERMINAL_NATIVE_OPT)))
      rasterminal_python_test(cpu_simd_codegen_self_test tools/check_simd_codegen.py ARGS --self-test)
      rasterminal_python_test(cpu_simd_codegen tools/check_simd_codegen.py OPTIMIZED_ONLY
        ARGS --objdump "${CMAKE_OBJDUMP}" "${objects}")
    endif()
  endif()
else()
  message(WARNING "No Python 3.10 or newer: ctest leaves out the CPU ISA object checks and the "
                  "parity, headless, launch flag and interactive suites.")
endif()

# $<CONFIG> makes the check target work with single-config and multi-config generators.
add_custom_target(check
  COMMAND ${CMAKE_CTEST_COMMAND} --output-on-failure -C $<CONFIG>
  WORKING_DIRECTORY ${PROJECT_BINARY_DIR}
  USES_TERMINAL)
add_dependencies(check rasterminal_tests)

# A plain build leaves the tests out. EXCLUDE_FROM_ALL on the directory would also take them out of the
# Visual Studio solution, where `cmake --build --target` looks for them.
get_directory_property(targets BUILDSYSTEM_TARGETS)
set_target_properties(${targets} PROPERTIES EXCLUDE_FROM_ALL ON)

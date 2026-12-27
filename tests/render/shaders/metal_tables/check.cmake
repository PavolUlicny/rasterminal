# Runs cmake/shader_tables.cmake on the shaders next to this file, compiled as the build compiles
# its own, and checks what it accepts and rejects. tests/CMakeLists.txt registers it with ctest:
#   cmake -DSLANGC=<slangc> -DSPIRV_FLAGS=<flags> -DMETAL_FLAGS=<flags> -DWORK_DIR=<dir> -P check.cmake

cmake_minimum_required(VERSION 3.22)

set(script "${CMAKE_CURRENT_LIST_DIR}/../../../../cmake/shader_tables.cmake")
set(failures 0)

# Compiles <name>.slang's entry <name> for both targets and runs the table script on it.
function(run_tables name result_var output_var)
  set(src "${CMAKE_CURRENT_LIST_DIR}/${name}.slang")
  set(base "${WORK_DIR}/${name}")
  foreach(target spirv metal)
    if(target STREQUAL "spirv")
      set(out "${base}.spv")
      set(flags ${SPIRV_FLAGS})
    else()
      set(out "${base}.metal")
      set(flags ${METAL_FLAGS})
    endif()
    execute_process(
      COMMAND "${SLANGC}" "${src}" ${flags} -entry ${name} -stage compute -o "${out}" -reflection-json "${out}.json"
      RESULT_VARIABLE result OUTPUT_VARIABLE output ERROR_VARIABLE output)
    if(NOT result EQUAL 0)
      message(FATAL_ERROR "${name}: slangc for ${target} failed:\n${output}")
    endif()
  endforeach()
  file(WRITE "${base}_records.txt" "entry|${name}||${base}.spv.json\nmetal|${base}.metal.json||msl\n")
  execute_process(
    COMMAND "${CMAKE_COMMAND}" "-DOUT_CPP=${base}.cpp" -DNAMESPACE=fixtures "-DRECORDS_FILE=${base}_records.txt"
            -P "${script}"
    RESULT_VARIABLE result OUTPUT_VARIABLE output ERROR_VARIABLE output)
  set(${result_var} "${result}" PARENT_SCOPE)
  set(${output_var} "${output}" PARENT_SCOPE)
endfunction()

function(report message)
  message(SEND_ERROR "${message}")
  math(EXPR failures "${failures} + 1")
  set(failures ${failures} PARENT_SCOPE)
endfunction()

function(expect_rejected name expected)
  run_tables(${name} result output)
  if(result EQUAL 0)
    report("${name}: accepted, expected a failure containing \"${expected}\"")
  else()
    # CMake wraps long messages.
    string(REGEX REPLACE "[ \n]+" " " output "${output}")
    string(FIND "${output}" "${expected}" at)
    if(at EQUAL -1)
      report("${name}: failed without \"${expected}\":\n${output}")
    endif()
  endif()
  set(failures ${failures} PARENT_SCOPE)
endfunction()

file(MAKE_DIRECTORY "${WORK_DIR}")

run_tables(accepted result output)
if(NOT result EQUAL 0)
  report("accepted: rejected:\n${output}")
else()
  file(READ "${WORK_DIR}/accepted.cpp" source)
  # Slang numbers Metal buffers in declaration order, and bindless.slang declares a texture table
  # buffer per texture kind before the sampler table.
  string(CONCAT rows
    "{ render::gpu::MetalRole::TextureTable, 0, 0 }, "
    "{ render::gpu::MetalRole::SamplerTable, 1, 4 }, "
    "{ render::gpu::MetalRole::PushConstants, 0, 5 }, "
    "{ render::gpu::MetalRole::StorageBuffer, 1, 6 }, "
    "{ render::gpu::MetalRole::StorageBuffer, 2, 7 }, "
    "{ render::gpu::MetalRole::StorageImage, 32, 0 }, ")
  foreach(expected
      "accepted_bindings[] = { ${rows}}"
      "accepted_constants[] = { { 3, render::gpu::MetalConstantType::Bool }, }"
      "\"accepted\", accepted_bindings, { 4, 2, 1 }, accepted_constants, std::nullopt")
    string(FIND "${source}" "${expected}" at)
    if(at EQUAL -1)
      report("accepted: the tables lack ${expected}:\n${source}")
    endif()
  endforeach()
endif()

expect_rejected(stride_differs "clips size 64")
expect_rejected(no_vulkan_binding "elsewhere is used but has no Vulkan binding")
expect_rejected(too_many_buffers "buffer31 is at Metal buffer index 31")

if(failures GREATER 0)
  message(FATAL_ERROR "${failures} table script checks failed")
endif()

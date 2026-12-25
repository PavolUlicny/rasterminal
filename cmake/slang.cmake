# slangc, pinned, and the rules that compile shaders to SPIR-V and Metal and embed them.
#
# Shader output depends on the compiler version, so the build accepts exactly one release. CI and
# the release workflow install it from the same URL with a checked SHA-256 (tools/install_slangc.sh).

set(RASTERMINAL_SLANG_VERSION 2026.22.1)
set(RASTERMINAL_SLANG_URL "https://github.com/shader-slang/slang/releases/tag/v${RASTERMINAL_SLANG_VERSION}")

# PowerShell and cmd have no HOME, and Git Bash's ~ is USERPROFILE.
set(slangc_hints "")
foreach(home IN ITEMS "$ENV{HOME}" "$ENV{USERPROFILE}")
  if(home)
    list(APPEND slangc_hints "${home}/.local/opt/slang-${RASTERMINAL_SLANG_VERSION}")
  endif()
endforeach()
find_program(RASTERMINAL_SLANGC slangc
  HINTS
    ENV SLANG_DIR
    ${slangc_hints}
  PATH_SUFFIXES bin
  DOC "slangc ${RASTERMINAL_SLANG_VERSION}")
string(CONCAT slangc_help
  "The GPU backend needs slangc ${RASTERMINAL_SLANG_VERSION} from ${RASTERMINAL_SLANG_URL} "
  "(tools/install_slangc.sh downloads and checks it). Put its bin directory on PATH, set SLANG_DIR, "
  "or pass -DRASTERMINAL_SLANGC=/path/to/slangc. -DRASTERMINAL_GPU=OFF builds without the GPU "
  "backend and needs no slangc.")
if(NOT RASTERMINAL_SLANGC)
  message(FATAL_ERROR "slangc not found. ${slangc_help}")
endif()
execute_process(COMMAND "${RASTERMINAL_SLANGC}" -v
  OUTPUT_VARIABLE slangc_version ERROR_VARIABLE slangc_version
  OUTPUT_STRIP_TRAILING_WHITESPACE ERROR_STRIP_TRAILING_WHITESPACE
  RESULT_VARIABLE slangc_result)
if(NOT slangc_result EQUAL 0 OR NOT slangc_version STREQUAL RASTERMINAL_SLANG_VERSION)
  # A cached path is never searched again, so the next configure would find the same slangc.
  set(slangc_found "${RASTERMINAL_SLANGC}")
  unset(RASTERMINAL_SLANGC CACHE)
  message(FATAL_ERROR
    "${slangc_found} reports version \"${slangc_version}\", not ${RASTERMINAL_SLANG_VERSION}. "
    "${slangc_help}")
endif()
message(STATUS "slangc ${slangc_version}: ${RASTERMINAL_SLANGC}")

# Vulkan 1.2 consumes SPIR-V 1.5. Warnings are errors, as for C++, except 41012: the profile names
# only the SPIR-V version, so every capability a shader uses beyond it (texture sampling included)
# "upgrades" the profile. The device features the backend requires cover them. The MSL compiles
# share every flag but the target.
set(RASTERMINAL_SLANGC_SPIRV -target spirv -profile spirv_1_5)
set(RASTERMINAL_SLANGC_FLAGS
  -warnings-disable 41012 -warnings-as-errors all -I "${PROJECT_SOURCE_DIR}/src/render/shaders")
# Without -line-directive-mode none, the MSL holds a #line with the builder's absolute path for every
# included line, which would put build paths in the binary and give every checkout its own entries
# in the device's shader cache.
set(RASTERMINAL_SLANGC_METAL -target metal -DRASTERMINAL_METAL -line-directive-mode none)
# Relaxed math with fast functions in place of Apple's default fast math, which may also assume
# no infinity or NaN. The device's run-time compile of MSL asks for the same on macOS 15 and later
# (src/render/gpu/metal/pipelines.mm).
set(RASTERMINAL_METAL_FLAGS
  -std=metal3.0 -mmacosx-version-min=${CMAKE_OSX_DEPLOYMENT_TARGET}
  -fmetal-math-mode=relaxed -fmetal-math-fp32-functions=fast)

# rasterminal_check_metallib(): sets the cache entry RASTERMINAL_METALLIB to whether Apple's Metal
# compiler builds a metallib. Xcode 26 installs the compiler as a separate component that xcrun
# can find without it, so the check compiles and links a one-line shader with the build's flags.
function(rasterminal_check_metallib)
  option(RASTERMINAL_REQUIRE_METALLIB "Fail configure unless Apple's Metal compiler works" OFF)
  if(NOT DEFINED RASTERMINAL_METALLIB)
    set(dir "${CMAKE_BINARY_DIR}/CMakeFiles/metallib_check")
    file(WRITE "${dir}/check.metal" "kernel void check() {}\n")
    set(works OFF)
    execute_process(COMMAND xcrun -sdk macosx metal ${RASTERMINAL_METAL_FLAGS} -c check.metal -o check.air
      WORKING_DIRECTORY "${dir}" RESULT_VARIABLE result OUTPUT_VARIABLE output ERROR_VARIABLE output)
    if(result EQUAL 0)
      execute_process(COMMAND xcrun -sdk macosx metallib check.air -o check.metallib
        WORKING_DIRECTORY "${dir}" RESULT_VARIABLE result OUTPUT_VARIABLE output ERROR_VARIABLE output)
      if(result EQUAL 0)
        set(works ON)
      endif()
    endif()
    if(works)
      message(STATUS "Metal compiler works: embedding metallibs")
    else()
      message(STATUS "Metal compiler unusable (xcrun: ${result}), embedding MSL for the device to compile\n${output}")
    endif()
    set(RASTERMINAL_METALLIB ${works} CACHE BOOL
      "Compile the Metal shaders to metallibs at build time; off embeds MSL, which the device compiles on first use")
  endif()
  if(RASTERMINAL_REQUIRE_METALLIB AND NOT RASTERMINAL_METALLIB)
    message(FATAL_ERROR
      "RASTERMINAL_REQUIRE_METALLIB is on, but RASTERMINAL_METALLIB is off: Apple's Metal compiler "
      "failed to compile and link a test shader. Xcode 26 and later install it with "
      "`xcodebuild -downloadComponent MetalToolchain`. The check's result is cached, so after "
      "installing or removing the component delete it (`cmake -U RASTERMINAL_METALLIB <build dir>`) "
      "and configure again.")
  endif()
endfunction()

# rasterminal_slangc(<source> <entry> <stage> <spv>): the command that compiles one entry point to
# SPIR-V, with its reflection in <spv>.json.
function(rasterminal_slangc src entry stage spv)
  get_filename_component(dir "${spv}" DIRECTORY)
  get_filename_component(file "${src}" NAME)
  add_custom_command(
    OUTPUT "${spv}" "${spv}.json"
    BYPRODUCTS "${spv}.d"
    COMMAND "${CMAKE_COMMAND}" -E make_directory "${dir}"
    COMMAND "${RASTERMINAL_SLANGC}" "${src}" ${RASTERMINAL_SLANGC_SPIRV} ${RASTERMINAL_SLANGC_FLAGS}
            -entry ${entry} -stage ${stage} -o "${spv}" -reflection-json "${spv}.json" -depfile "${spv}.d"
    DEPENDS "${src}"
    DEPFILE "${spv}.d"
    COMMENT "slangc ${file}:${entry}"
    VERBATIM)
endfunction()

# rasterminal_slangc_metal(<source> <entry> <stage> <metal> [<define>...]): the command that compiles
# one entry point to MSL, with its reflection in <metal>.json, and in metallib builds the commands
# that compile the MSL to <metal>lib.
function(rasterminal_slangc_metal src entry stage metal)
  get_filename_component(dir "${metal}" DIRECTORY)
  get_filename_component(file "${src}" NAME)
  get_filename_component(name "${metal}" NAME_WE)
  set(defines ${ARGN})
  list(TRANSFORM defines PREPEND -D)
  list(JOIN ARGN " -D" shown)
  if(shown)
    set(shown " -D${shown}")
  endif()
  add_custom_command(
    OUTPUT "${metal}" "${metal}.json"
    BYPRODUCTS "${metal}.d"
    COMMAND "${CMAKE_COMMAND}" -E make_directory "${dir}"
    COMMAND "${RASTERMINAL_SLANGC}" "${src}" ${RASTERMINAL_SLANGC_METAL} ${defines} ${RASTERMINAL_SLANGC_FLAGS}
            -entry ${entry} -stage ${stage} -o "${metal}" -reflection-json "${metal}.json" -depfile "${metal}.d"
    DEPENDS "${src}"
    DEPFILE "${metal}.d"
    COMMENT "slangc ${file}:${entry}${shown} to MSL"
    VERBATIM)
  if(RASTERMINAL_METAL AND RASTERMINAL_METALLIB)
    string(REGEX REPLACE "\\.metal$" ".air" air "${metal}")
    add_custom_command(
      OUTPUT "${metal}lib"
      BYPRODUCTS "${air}"
      COMMAND xcrun -sdk macosx metal ${RASTERMINAL_METAL_FLAGS} -c "${metal}" -o "${air}"
      COMMAND xcrun -sdk macosx metallib "${air}" -o "${metal}lib"
      DEPENDS "${metal}"
      COMMENT "metal ${name}"
      VERBATIM)
  endif()
endfunction()

# rasterminal_shader_tables(<target> <name> <ns> <out.cpp> <out.h or ""> RECORDS <record>...
#                           DEPENDS <file>...): the command that runs cmake/shader_tables.cmake over
# the records, and the target <target>_<name> that owns it, as in rasterminal_embed.
function(rasterminal_shader_tables target name namespace cpp h)
  cmake_parse_arguments(PARSE_ARGV 5 T "" "" "RECORDS;DEPENDS")
  get_filename_component(dir "${cpp}" DIRECTORY)
  set(records "${dir}/${name}_records.txt")
  list(JOIN T_RECORDS "\n" text)
  file(GENERATE OUTPUT "${records}" CONTENT "${text}\n")
  set(outputs "${cpp}")
  set(header_arg "")
  if(h)
    list(APPEND outputs "${h}")
    set(header_arg "-DOUT_H=${h}")
  endif()
  add_custom_command(
    OUTPUT ${outputs}
    COMMAND "${CMAKE_COMMAND}" "-DOUT_CPP=${cpp}" ${header_arg} "-DNAMESPACE=${namespace}"
            "-DRECORDS_FILE=${records}" -P "${PROJECT_SOURCE_DIR}/cmake/shader_tables.cmake"
    DEPENDS ${T_DEPENDS} "${records}" "${PROJECT_SOURCE_DIR}/cmake/shader_tables.cmake"
            "${PROJECT_SOURCE_DIR}/cmake/embed.cmake"
    COMMENT "Generating ${name} for ${target}"
    VERBATIM)
  add_custom_target(${target}_${name} DEPENDS ${outputs})
  if(NOT TARGET rasterminal_generated)
    add_custom_target(rasterminal_generated)
  endif()
  add_dependencies(rasterminal_generated ${target}_${name})
endfunction()

# rasterminal_embed_shaders(<target> NAMESPACE <ns> [DIR <dir>] SHADERS <symbol> <file> <entry> <stage> ...
#                           [VARIANT <symbol> <constant id> <define> <value>...] [MSL_COPIES <symbol>...])
#
# Compiles each entry point to SPIR-V and MSL and adds a generated source to <target> that defines
# `const render::gpu::Shader <symbol>` in <ns>; the generated header is <target>_shaders.h on the
# target's include path. Files are relative to <dir>, src/render/shaders by default. slangc names
# the one entry point of each SPIR-V blob "main".
#
# Metal builds embed each entry's metallib, or its MSL where Apple's compiler is missing, with the
# tables cmake/shader_tables.cmake makes from the reflection. Other builds embed only SPIR-V, and
# check the Metal tables by compiling them into an object library nothing links.
#
# VARIANT names an entry whose MSL is compiled once per value, with <define> set to it, in place of
# the specialization constant <constant id>. MSL_COPIES names entries whose MSL metallib builds also
# embed as <symbol>_msl; the header says whether they exist (HAS_MSL_COPIES).
function(rasterminal_embed_shaders target)
  cmake_parse_arguments(PARSE_ARGV 1 E "" "NAMESPACE;DIR" "SHADERS;VARIANT;MSL_COPIES")
  if(NOT E_DIR)
    set(E_DIR src/render/shaders)
  endif()
  list(LENGTH E_SHADERS n)
  math(EXPR rem "${n} % 4")
  if(n EQUAL 0 OR NOT rem EQUAL 0)
    message(FATAL_ERROR "rasterminal_embed_shaders: SHADERS takes groups of symbol, file, entry, stage")
  endif()
  set(variant_symbol "")
  if(E_VARIANT)
    list(FIND ARGN VARIANT first)
    list(SUBLIST ARGN ${first} -1 rest)
    list(POP_FRONT rest)
    list(FIND rest VARIANT second)
    list(LENGTH E_VARIANT nv)
    if(NOT second EQUAL -1 OR nv LESS 4)
      message(FATAL_ERROR
        "rasterminal_embed_shaders: VARIANT takes one group of symbol, constant id, define and values")
    endif()
    list(POP_FRONT E_VARIANT variant_symbol variant_constant variant_define)
  endif()

  math(EXPR last "${n} - 1")
  set(symbols "")
  foreach(i RANGE 0 ${last} 4)
    list(GET E_SHADERS ${i} symbol)
    list(APPEND symbols ${symbol})
  endforeach()
  foreach(symbol IN LISTS variant_symbol E_MSL_COPIES)
    if(NOT symbol IN_LIST symbols)
      message(FATAL_ERROR "rasterminal_embed_shaders: ${symbol} is not in SHADERS")
    endif()
  endforeach()
  if(variant_symbol AND variant_symbol IN_LIST E_MSL_COPIES)
    message(FATAL_ERROR "rasterminal_embed_shaders: ${variant_symbol} has variants, so it has no one MSL to copy")
  endif()

  set(out_dir "${CMAKE_CURRENT_BINARY_DIR}/generated/${target}")
  set(embed "")
  set(check "")
  set(embed_files "")
  set(check_files "")
  foreach(i RANGE 0 ${last} 4)
    list(SUBLIST E_SHADERS ${i} 4 group)
    list(POP_FRONT group symbol file entry stage)
    set(src "${PROJECT_SOURCE_DIR}/${E_DIR}/${file}")
    set(spv "${out_dir}/spv/${symbol}.spv")
    rasterminal_slangc("${src}" ${entry} ${stage} "${spv}")
    list(APPEND embed "entry|${symbol}|${spv}|${spv}.json")
    list(APPEND check "entry|${symbol}||${spv}.json")
    list(APPEND embed_files "${spv}")
    list(APPEND check_files "${spv}.json")

    # An entry without variants is one MSL compile, "-" here.
    set(values -)
    if(symbol STREQUAL variant_symbol)
      set(values ${E_VARIANT})
    endif()
    foreach(value IN LISTS values)
      if(value STREQUAL "-")
        set(metal "${out_dir}/metal/${symbol}.metal")
        rasterminal_slangc_metal("${src}" ${entry} ${stage} "${metal}")
        set(record "metal|${metal}.json")
      else()
        set(metal "${out_dir}/metal/${symbol}_${value}.metal")
        rasterminal_slangc_metal("${src}" ${entry} ${stage} "${metal}" "${variant_define}=${value}")
        set(record "variant|${variant_constant}|${value}|${metal}.json")
      endif()
      list(APPEND check "${record}||msl")
      list(APPEND check_files "${metal}" "${metal}.json")
      if(RASTERMINAL_METAL AND RASTERMINAL_METALLIB)
        list(APPEND embed "${record}|${metal}lib|metallib")
        list(APPEND embed_files "${metal}lib")
      elseif(RASTERMINAL_METAL)
        list(APPEND embed "${record}|${metal}|msl")
      endif()
    endforeach()

    if(symbol IN_LIST E_MSL_COPIES)
      if(RASTERMINAL_METAL AND RASTERMINAL_METALLIB)
        list(APPEND embed "copy|${metal}")
      else()
        list(APPEND embed "copy|")
      endif()
    endif()
  endforeach()

  set(cpp "${out_dir}/${target}_shaders.cpp")
  set(h "${out_dir}/${target}_shaders.h")
  if(RASTERMINAL_METAL)
    list(APPEND embed_files ${check_files})
  else()
    set(tables "${out_dir}/${target}_metal_tables.cpp")
    rasterminal_shader_tables(${target} metal_tables ${E_NAMESPACE} "${tables}" ""
      RECORDS ${check} DEPENDS ${check_files})
    add_library(${target}_metal_check OBJECT "${tables}")
    target_include_directories(${target}_metal_check PRIVATE "${PROJECT_SOURCE_DIR}")
    target_link_libraries(${target}_metal_check PRIVATE rasterminal_warnings)
    add_dependencies(${target}_metal_check ${target}_metal_tables)
    add_dependencies(${target} ${target}_metal_check)
  endif()
  rasterminal_shader_tables(${target} shaders ${E_NAMESPACE} "${cpp}" "${h}" RECORDS ${embed} DEPENDS ${embed_files})
  if(NOT RASTERMINAL_METAL)
    # Both targets read the reflection of the SPIR-V. Makefiles would run its slangc once for each,
    # possibly at the same time over the same files.
    add_dependencies(${target}_shaders ${target}_metal_tables)
  endif()
  add_dependencies(${target} ${target}_shaders)
  target_sources(${target} PRIVATE "${cpp}")
  target_include_directories(${target} PUBLIC "${out_dir}")
endfunction()

# rasterminal_check_shaders(<target> [DIR <dir>] SHADERS <file> <entry> <stage> ...)
#
# Compiles each entry point as rasterminal_embed_shaders does and keeps the SPIR-V out of the
# binary: <target> depends on it, so a file slangc rejects fails the build.
function(rasterminal_check_shaders target)
  cmake_parse_arguments(PARSE_ARGV 1 C "" "DIR" "SHADERS")
  if(NOT C_DIR)
    set(C_DIR src/render/shaders)
  endif()
  list(LENGTH C_SHADERS n)
  math(EXPR rem "${n} % 3")
  if(n EQUAL 0 OR NOT rem EQUAL 0)
    message(FATAL_ERROR "rasterminal_check_shaders: SHADERS takes groups of file, entry, stage")
  endif()
  set(spvs "")
  math(EXPR last "${n} - 1")
  foreach(i RANGE 0 ${last} 3)
    math(EXPR i1 "${i} + 1")
    math(EXPR i2 "${i} + 2")
    list(GET C_SHADERS ${i} file)
    list(GET C_SHADERS ${i1} entry)
    list(GET C_SHADERS ${i2} stage)
    get_filename_component(name "${file}" NAME_WE)
    set(spv "${CMAKE_CURRENT_BINARY_DIR}/generated/${target}/check/${name}_${entry}.spv")
    rasterminal_slangc("${PROJECT_SOURCE_DIR}/${C_DIR}/${file}" ${entry} ${stage} "${spv}")
    list(APPEND spvs "${spv}")
  endforeach()
  add_custom_target(${target}_shader_check DEPENDS ${spvs})
  add_dependencies(${target} ${target}_shader_check)
endfunction()

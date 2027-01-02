# slangc, pinned, and the rules that compile shaders to SPIR-V and Metal and embed them.

# Shader output depends on the compiler version, so the build accepts exactly one release. To move
# to another, change the version and every hash (the release page lists them).
set(RASTERMINAL_SLANG_VERSION 2026.24.2)

# rasterminal_slangc_version(<out> <slangc>): what <slangc> says its version is, or why it did not run.
function(rasterminal_slangc_version out slangc)
  execute_process(COMMAND "${slangc}" -v
    OUTPUT_VARIABLE text ERROR_VARIABLE text RESULT_VARIABLE result
    OUTPUT_STRIP_TRAILING_WHITESPACE ERROR_STRIP_TRAILING_WHITESPACE)
  if(NOT result EQUAL 0)
    set(text "does not run (${result}) ${text}")
  endif()
  set(${out} "${text}" PARENT_SCOPE)
endfunction()

# rasterminal_download_slang(<out>): downloads the release for the build machine into the build
# directory, once, and sets <out> to its slangc. FetchContent checks the hash and tries again when a
# download fails.
function(rasterminal_download_slang out)
  set(host "${CMAKE_HOST_SYSTEM_NAME}-${CMAKE_HOST_SYSTEM_PROCESSOR}")
  if(host MATCHES "^Linux-(x86_64|AMD64|amd64)$")
    set(asset linux-x86_64-glibc-2.28)
    set(hash 043e3a4e6ad9a22354e4eb7f4ee4738557f65c49bf6174d22b5369d45707c633)
  elseif(host MATCHES "^Linux-(aarch64|arm64)$")
    set(asset linux-aarch64-glibc-2.28)
    set(hash fd9cd662183037efcd58c477d2d72c946c9063faaff35d5f06c6ab8acb7a39ee)
  elseif(host STREQUAL "Darwin-arm64")
    set(asset macos-aarch64)
    set(hash e32ec16326f23a1fe707d8006c185497f74e85075645ecf87c628d7d7b1f362f)
  elseif(host STREQUAL "Darwin-x86_64")
    set(asset macos-x86_64)
    set(hash dab1be5481d2cba650f731d48a93b25d3aee818393504a2be705a413465f90e0)
  elseif(host MATCHES "^(Windows|MSYS|MINGW|CYGWIN).*-(AMD64|x86_64)$")
    set(asset windows-x86_64)
    set(hash b02d0ed88d9268734266d41f42b9b813aa55df7aef0d7356bce8f27eaf14bf60)
  elseif(host MATCHES "^(Windows|MSYS|MINGW|CYGWIN).*-(ARM64|aarch64)$")
    set(asset windows-aarch64)
    set(hash e401dedf5f610581bd14c14dafc4f423e4d6212dead834a8afe2aad5ad1b4eb7)
  else()
    message(FATAL_ERROR
      "The GPU backend needs slangc ${RASTERMINAL_SLANG_VERSION}, and there is no release of it for this "
      "machine (${host}). Build it from https://github.com/shader-slang/slang and pass "
      "-DRASTERMINAL_SLANGC=/path/to/slangc, or build without the GPU backend with -DRASTERMINAL_GPU=OFF.")
  endif()

  if(POLICY CMP0135)
    cmake_policy(SET CMP0135 NEW)
  endif()
  include(FetchContent)
  if(NOT EXISTS "${FETCHCONTENT_BASE_DIR}/slang-src/bin")
    message(STATUS "Downloading slangc ${RASTERMINAL_SLANG_VERSION} (${asset}). To build offline, set SLANG_DIR to "
                   "an unpacked release, or leave out the GPU backend with -DRASTERMINAL_GPU=OFF")
  endif()
  set(release "https://github.com/shader-slang/slang/releases/download/v${RASTERMINAL_SLANG_VERSION}")
  FetchContent_Declare(slang
    URL "${release}/slang-${RASTERMINAL_SLANG_VERSION}-${asset}.tar.gz"
    URL_HASH SHA256=${hash})
  FetchContent_MakeAvailable(slang)
  set(suffix "")
  if(asset MATCHES "^windows")
    set(suffix .exe)
  endif()
  set(${out} "${slang_SOURCE_DIR}/bin/slangc${suffix}" PARENT_SCOPE)
endfunction()

# The pinned slangc: the one RASTERMINAL_SLANGC names, else one of the right version under SLANG_DIR
# or on PATH, else a download. A slangc of another version on PATH is common, because the Vulkan SDK
# installs one, so it is passed over.
set(RASTERMINAL_SLANGC "" CACHE FILEPATH
  "slangc ${RASTERMINAL_SLANG_VERSION} to use. Empty: the one under SLANG_DIR or on PATH, or a download")
set(RASTERMINAL_SLANGC_EXE "${RASTERMINAL_SLANGC}")
if(NOT RASTERMINAL_SLANGC_EXE)
  find_program(slangc_in_dir slangc PATHS ENV SLANG_DIR PATH_SUFFIXES bin NO_DEFAULT_PATH NO_CACHE)
  find_program(slangc_on_path slangc NO_CACHE)
  # The last one found is remembered, for a later configure in a shell without SLANG_DIR.
  foreach(candidate IN ITEMS "${slangc_in_dir}" "${RASTERMINAL_SLANGC_FOUND}" "${slangc_on_path}")
    if(EXISTS "${candidate}")
      rasterminal_slangc_version(version "${candidate}")
      if(version STREQUAL RASTERMINAL_SLANG_VERSION)
        set(RASTERMINAL_SLANGC_EXE "${candidate}")
        set(RASTERMINAL_SLANGC_FOUND "${candidate}" CACHE INTERNAL "")
        break()
      endif()
      message(STATUS "Passing over ${candidate}, which reports: ${version}")
    endif()
  endforeach()
endif()
if(NOT RASTERMINAL_SLANGC_EXE)
  rasterminal_download_slang(RASTERMINAL_SLANGC_EXE)
endif()
rasterminal_slangc_version(version "${RASTERMINAL_SLANGC_EXE}")
if(NOT version STREQUAL RASTERMINAL_SLANG_VERSION)
  message(FATAL_ERROR
    "The GPU backend needs slangc ${RASTERMINAL_SLANG_VERSION}, but ${RASTERMINAL_SLANGC_EXE} reports: ${version}\n"
    "On a musl system such as Alpine, slangc needs the gcompat and libstdc++ packages. "
    "-DRASTERMINAL_GPU=OFF builds without the GPU backend and needs no slangc.")
endif()
message(STATUS "slangc ${version}: ${RASTERMINAL_SLANGC_EXE}")
# The shaders depend on this file. A new slangc itself can be older than them, because unpacking a
# release keeps the times in its archive.
set(RASTERMINAL_SLANGC_STAMP "${PROJECT_BINARY_DIR}/slangc_version.txt")
file(CONFIGURE OUTPUT "${RASTERMINAL_SLANGC_STAMP}" CONTENT "${version}\n")

# Vulkan 1.2 consumes SPIR-V 1.5. Warnings are errors, as for C++, except 41012: the profile names
# only the SPIR-V version, so every capability a shader uses beyond it (texture sampling included)
# "upgrades" the profile. The device features the backend requires cover them. 39001 is off for the
# bindless table: one array of sampled images that holds flat and cube textures, so shaders declare
# it once per texture kind at the same binding, which Vulkan allows for one descriptor type. The MSL
# compiles share every flag but the target.
set(RASTERMINAL_SLANGC_SPIRV -target spirv -profile spirv_1_5)
set(RASTERMINAL_SLANGC_FLAGS
  -warnings-disable 41012,39001 -warnings-as-errors all -I "${PROJECT_SOURCE_DIR}/src/render/shaders")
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
    COMMAND "${RASTERMINAL_SLANGC_EXE}" "${src}" ${RASTERMINAL_SLANGC_SPIRV} ${RASTERMINAL_SLANGC_FLAGS}
            -entry ${entry} -stage ${stage} -o "${spv}" -reflection-json "${spv}.json" -depfile "${spv}.d"
    DEPENDS "${src}" "${RASTERMINAL_SLANGC_STAMP}"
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
    COMMAND "${RASTERMINAL_SLANGC_EXE}" "${src}" ${RASTERMINAL_SLANGC_METAL} ${defines} ${RASTERMINAL_SLANGC_FLAGS}
            -entry ${entry} -stage ${stage} -o "${metal}" -reflection-json "${metal}.json" -depfile "${metal}.d"
    DEPENDS "${src}" "${RASTERMINAL_SLANGC_STAMP}"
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

  set(out_dir "${PROJECT_BINARY_DIR}/generated/${target}")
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
    set(spv "${PROJECT_BINARY_DIR}/generated/${target}/check/${name}_${entry}.spv")
    rasterminal_slangc("${PROJECT_SOURCE_DIR}/${C_DIR}/${file}" ${entry} ${stage} "${spv}")
    list(APPEND spvs "${spv}")
  endforeach()
  add_custom_target(${target}_shader_check DEPENDS ${spvs})
  add_dependencies(${target} ${target}_shader_check)
endfunction()

# slangc, pinned, and the rules that compile shaders to SPIR-V and embed them.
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
# "upgrades" the profile. The device features the backend requires cover them.
set(RASTERMINAL_SLANGC_FLAGS
  -target spirv -profile spirv_1_5 -warnings-disable 41012 -warnings-as-errors all
  -I "${PROJECT_SOURCE_DIR}/src/render/shaders")

# rasterminal_slangc(<source> <entry> <stage> <spv>): the command that compiles one entry point.
function(rasterminal_slangc src entry stage spv)
  get_filename_component(dir "${spv}" DIRECTORY)
  get_filename_component(file "${src}" NAME)
  add_custom_command(
    OUTPUT "${spv}"
    COMMAND "${CMAKE_COMMAND}" -E make_directory "${dir}"
    COMMAND "${RASTERMINAL_SLANGC}" "${src}" ${RASTERMINAL_SLANGC_FLAGS}
            -entry ${entry} -stage ${stage} -o "${spv}" -depfile "${spv}.d"
    DEPENDS "${src}"
    DEPFILE "${spv}.d"
    COMMENT "slangc ${file}:${entry}"
    VERBATIM)
endfunction()

# rasterminal_embed_shaders(<target> NAMESPACE <ns> [DIR <dir>] SHADERS <symbol> <file> <entry> <stage> ...)
#
# Compiles each entry point to SPIR-V and adds a generated source to <target> that defines
# `const std::uint32_t <symbol>[]` in <ns>; the generated header is <target>_shaders.h on the
# target's include path. Files are relative to <dir>, src/render/shaders by default. slangc names
# the one entry point of each blob "main".
function(rasterminal_embed_shaders target)
  cmake_parse_arguments(PARSE_ARGV 1 E "" "NAMESPACE;DIR" "SHADERS")
  if(NOT E_DIR)
    set(E_DIR src/render/shaders)
  endif()
  list(LENGTH E_SHADERS n)
  math(EXPR rem "${n} % 4")
  if(n EQUAL 0 OR NOT rem EQUAL 0)
    message(FATAL_ERROR "rasterminal_embed_shaders: SHADERS takes groups of symbol, file, entry, stage")
  endif()
  set(out_dir "${CMAKE_CURRENT_BINARY_DIR}/generated/${target}")
  set(items "")
  math(EXPR last "${n} - 1")
  foreach(i RANGE 0 ${last} 4)
    math(EXPR i1 "${i} + 1")
    math(EXPR i2 "${i} + 2")
    math(EXPR i3 "${i} + 3")
    list(GET E_SHADERS ${i} symbol)
    list(GET E_SHADERS ${i1} file)
    list(GET E_SHADERS ${i2} entry)
    list(GET E_SHADERS ${i3} stage)
    set(spv "${out_dir}/spv/${symbol}.spv")
    rasterminal_slangc("${PROJECT_SOURCE_DIR}/${E_DIR}/${file}" ${entry} ${stage} "${spv}")
    list(APPEND items "${symbol}|${spv}|u32")
  endforeach()
  rasterminal_embed(${target} NAME shaders NAMESPACE ${E_NAMESPACE} ITEMS ${items})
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

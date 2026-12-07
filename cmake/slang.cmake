# slangc, pinned, and the rules that compile shaders to SPIR-V and embed them.
#
# Shader output depends on the compiler version, so the build accepts exactly one release. CI and
# the release workflow install it from the same URL with a checked SHA-256 (tools/install_slangc.sh).

set(RASTERMINAL_SLANG_VERSION 2026.22.1)
set(RASTERMINAL_SLANG_URL "https://github.com/shader-slang/slang/releases/tag/v${RASTERMINAL_SLANG_VERSION}")

find_program(RASTERMINAL_SLANGC slangc
  HINTS
    ENV SLANG_DIR
    "$ENV{HOME}/.local/opt/slang-${RASTERMINAL_SLANG_VERSION}"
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
  message(FATAL_ERROR
    "${RASTERMINAL_SLANGC} reports version \"${slangc_version}\", not ${RASTERMINAL_SLANG_VERSION}. "
    "${slangc_help}")
endif()
message(STATUS "slangc ${slangc_version}: ${RASTERMINAL_SLANGC}")

# Vulkan 1.2 consumes SPIR-V 1.5. Warnings are errors, as for C++, except 41012: the profile names
# only the SPIR-V version, so every capability a shader uses beyond it (texture sampling included)
# "upgrades" the profile. The device features the backend requires cover them.
set(RASTERMINAL_SLANGC_FLAGS
  -target spirv -profile spirv_1_5 -warnings-disable 41012 -warnings-as-errors all
  -I "${PROJECT_SOURCE_DIR}/src/render/shaders")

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
  set(spvs "")
  math(EXPR last "${n} - 1")
  foreach(i RANGE 0 ${last} 4)
    math(EXPR i1 "${i} + 1")
    math(EXPR i2 "${i} + 2")
    math(EXPR i3 "${i} + 3")
    list(GET E_SHADERS ${i} symbol)
    list(GET E_SHADERS ${i1} file)
    list(GET E_SHADERS ${i2} entry)
    list(GET E_SHADERS ${i3} stage)
    set(src "${PROJECT_SOURCE_DIR}/${E_DIR}/${file}")
    set(spv "${out_dir}/spv/${symbol}.spv")
    add_custom_command(
      OUTPUT "${spv}"
      COMMAND "${CMAKE_COMMAND}" -E make_directory "${out_dir}/spv"
      COMMAND "${RASTERMINAL_SLANGC}" "${src}" ${RASTERMINAL_SLANGC_FLAGS}
              -entry ${entry} -stage ${stage} -o "${spv}" -depfile "${spv}.d"
      DEPENDS "${src}"
      DEPFILE "${spv}.d"
      COMMENT "slangc ${file}:${entry}"
      VERBATIM)
    list(APPEND items "${symbol}|${spv}|u32")
    list(APPEND spvs "${spv}")
  endforeach()
  set(cpp "${out_dir}/${target}_shaders.cpp")
  set(h "${out_dir}/${target}_shaders.h")
  # One item per line in a file: a list passed through -D on the command line loses its
  # separators.
  list(JOIN items "\n" items_text)
  file(GENERATE OUTPUT "${out_dir}/items.txt" CONTENT "${items_text}\n")
  add_custom_command(
    OUTPUT "${cpp}" "${h}"
    COMMAND "${CMAKE_COMMAND}" "-DOUT_CPP=${cpp}" "-DOUT_H=${h}" "-DNAMESPACE=${E_NAMESPACE}"
            "-DITEMS_FILE=${out_dir}/items.txt" -P "${PROJECT_SOURCE_DIR}/cmake/embed.cmake"
    DEPENDS ${spvs} "${out_dir}/items.txt" "${PROJECT_SOURCE_DIR}/cmake/embed.cmake"
    COMMENT "Embedding SPIR-V for ${target}"
    VERBATIM)
  # One target owns the generation, so the consumer and rasterminal_generated never run the
  # commands twice. rasterminal_generated builds every generated source without compiling
  # anything, for tools that read the compilation database (clang-tidy in CI).
  add_custom_target(${target}_shaders DEPENDS "${cpp}" "${h}")
  add_dependencies(${target} ${target}_shaders)
  if(NOT TARGET rasterminal_generated)
    add_custom_target(rasterminal_generated)
  endif()
  add_dependencies(rasterminal_generated ${target}_shaders)
  target_sources(${target} PRIVATE "${cpp}")
  target_include_directories(${target} PUBLIC "${out_dir}")
endfunction()

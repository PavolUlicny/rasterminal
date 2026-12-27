# Script mode: write a C++ source and header holding files as constant arrays.
#   cmake -DOUT_CPP=... -DOUT_H=... -DNAMESPACE=a::b -DITEMS_FILE=<file> -P embed.cmake
# ITEMS_FILE holds one <symbol>|<file>|<u8 or u32> per line.
# u32 items (SPIR-V) must be a multiple of four bytes and are read little-endian, the byte order
# slangc writes. The header declares each array with its element count.
#
# Included without ITEMS_FILE, it only defines its functions: rasterminal_embed for the build, which
# runs the script, and rasterminal_embed_array for other scripts.


# rasterminal_embed_array(<symbol> <file> <u8 or u32> <type var> <count var> <body var>): the
# element type, the element count and the initializer of `<file>` as an array.
function(rasterminal_embed_array symbol file kind type_var count_var body_var)
  file(READ "${file}" hex HEX)
  string(LENGTH "${hex}" nhex)
  math(EXPR nbytes "${nhex} / 2")
  if(kind STREQUAL "u32")
    math(EXPR rem "${nbytes} % 4")
    if(NOT rem EQUAL 0)
      message(FATAL_ERROR "${file}: ${nbytes} bytes is not a whole number of 32-bit words")
    endif()
    math(EXPR count "${nbytes} / 4")
    # Little-endian words: reverse the byte order inside each group of eight hex digits.
    string(REGEX REPLACE "(..)(..)(..)(..)" "0x\\4\\3\\2\\1u," body "${hex}")
    set(type "std::uint32_t")
  elseif(kind STREQUAL "u8")
    set(count ${nbytes})
    string(REGEX REPLACE "(..)" "0x\\1," body "${hex}")
    set(type "std::uint8_t")
  else()
    message(FATAL_ERROR "unknown element kind ${kind} for ${symbol}")
  endif()
  if(count EQUAL 0)
    message(FATAL_ERROR "${file} is empty")
  endif()
  # Break the initializer into lines of 16 so compilers and editors do not meet one huge line.
  # CMake regular expressions have no {n} repetition, so the pattern spells it out.
  string(REPEAT "0x[0-9a-f]+u?," 16 sixteen)
  string(REGEX REPLACE "(${sixteen})" "\\1\n" body "${body}")
  set(${type_var} "${type}" PARENT_SCOPE)
  set(${count_var} "${count}" PARENT_SCOPE)
  set(${body_var} "${body}" PARENT_SCOPE)
endfunction()

# rasterminal_embed(<target> NAME <name> NAMESPACE <ns> ITEMS <symbol>|<file>|<u8 or u32> ...)
#
# Adds a generated source to <target> that defines each file as `const std::uint8_t` or
# `const std::uint32_t <symbol>[]` in <ns> (cmake/embed.cmake); the generated header is
# <target>_<name>.h on the target's include path. Files may be outputs of custom commands.
function(rasterminal_embed target)
  cmake_parse_arguments(PARSE_ARGV 1 E "" "NAME;NAMESPACE" "ITEMS")
  set(out_dir "${PROJECT_BINARY_DIR}/generated/${target}")
  set(files "")
  foreach(item IN LISTS E_ITEMS)
    string(REPLACE "|" ";" parts "${item}")
    list(GET parts 1 file)
    list(APPEND files "${file}")
  endforeach()
  set(cpp "${out_dir}/${target}_${E_NAME}.cpp")
  set(h "${out_dir}/${target}_${E_NAME}.h")
  # One item per line in a file: a list passed through -D on the command line loses its
  # separators.
  list(JOIN E_ITEMS "\n" items_text)
  file(GENERATE OUTPUT "${out_dir}/${E_NAME}_items.txt" CONTENT "${items_text}\n")
  add_custom_command(
    OUTPUT "${cpp}" "${h}"
    COMMAND "${CMAKE_COMMAND}" "-DOUT_CPP=${cpp}" "-DOUT_H=${h}" "-DNAMESPACE=${E_NAMESPACE}"
            "-DITEMS_FILE=${out_dir}/${E_NAME}_items.txt" -P "${PROJECT_SOURCE_DIR}/cmake/embed.cmake"
    DEPENDS ${files} "${out_dir}/${E_NAME}_items.txt" "${PROJECT_SOURCE_DIR}/cmake/embed.cmake"
    COMMENT "Embedding ${E_NAME} for ${target}"
    VERBATIM)
  # One target owns the generation, so the consumer and rasterminal_generated never run the
  # commands twice. rasterminal_generated builds every generated source without compiling
  # anything, for tools that read the compilation database (clang-tidy in CI).
  add_custom_target(${target}_${E_NAME} DEPENDS "${cpp}" "${h}")
  add_dependencies(${target} ${target}_${E_NAME})
  if(NOT TARGET rasterminal_generated)
    add_custom_target(rasterminal_generated)
  endif()
  add_dependencies(rasterminal_generated ${target}_${E_NAME})
  target_sources(${target} PRIVATE "${cpp}")
  target_include_directories(${target} PUBLIC "${out_dir}")
endfunction()

if(NOT DEFINED ITEMS_FILE)
  return()
endif()
cmake_minimum_required(VERSION 3.22)

set(decls "")
set(defs "")
file(STRINGS "${ITEMS_FILE}" items)
foreach(item IN LISTS items)
  string(REPLACE "|" ";" parts "${item}")
  list(GET parts 0 symbol)
  list(GET parts 1 file)
  list(GET parts 2 kind)
  rasterminal_embed_array(${symbol} "${file}" ${kind} type count body)
  string(APPEND decls "    extern const ${type} ${symbol}[${count}];\n")
  string(APPEND defs "    alignas(16) const ${type} ${symbol}[${count}] = {\n${body}\n    };\n")
endforeach()

set(header "#pragma once\n\n#include <cstdint>\n\nnamespace ${NAMESPACE}\n{\n${decls}} // namespace ${NAMESPACE}\n")
get_filename_component(header_name "${OUT_H}" NAME)
set(source "#include \"${header_name}\"\n\nnamespace ${NAMESPACE}\n{\n${defs}} // namespace ${NAMESPACE}\n")

file(WRITE "${OUT_H}" "${header}")
file(WRITE "${OUT_CPP}" "${source}")

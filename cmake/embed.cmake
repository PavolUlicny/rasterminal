# Script mode: write a C++ source and header holding files as constant arrays.
#   cmake -DOUT_CPP=... -DOUT_H=... -DNAMESPACE=a::b -DITEMS_FILE=<file> -P embed.cmake
# ITEMS_FILE holds one <symbol>|<file>|<u8 or u32> per line.
# u32 items (SPIR-V) must be a multiple of four bytes and are read little-endian, the byte order
# slangc writes. The header declares each array with its element count.

cmake_minimum_required(VERSION 3.22)

set(decls "")
set(defs "")
file(STRINGS "${ITEMS_FILE}" items)
foreach(item IN LISTS items)
  string(REPLACE "|" ";" parts "${item}")
  list(GET parts 0 symbol)
  list(GET parts 1 file)
  list(GET parts 2 kind)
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
  string(APPEND decls "    extern const ${type} ${symbol}[${count}];\n")
  string(APPEND defs "    alignas(16) const ${type} ${symbol}[${count}] = {\n${body}\n    };\n")
endforeach()

set(header "#pragma once\n\n#include <cstdint>\n\nnamespace ${NAMESPACE}\n{\n${decls}} // namespace ${NAMESPACE}\n")
get_filename_component(header_name "${OUT_H}" NAME)
set(source "#include \"${header_name}\"\n\nnamespace ${NAMESPACE}\n{\n${defs}} // namespace ${NAMESPACE}\n")

file(WRITE "${OUT_H}" "${header}")
file(WRITE "${OUT_CPP}" "${source}")

# What the compiler and the target are, and the flags the project's C++ builds with.

include(CheckCXXCompilerFlag)
include(CheckCXXSourceCompiles)
include(CheckIPOSupported)
include(CMakePushCheckState)

# Checks keep their results in the cache, and some depend on the flags, so other flags in the same
# build directory drop them.
set(check_key "${CMAKE_CXX_FLAGS}|${CMAKE_BUILD_TYPE}|${RASTERMINAL_PORTABLE}|${CMAKE_OSX_ARCHITECTURES}")
if(NOT check_key STREQUAL "${RASTERMINAL_CHECK_KEY}")
  get_cmake_property(cached CACHE_VARIABLES)
  list(FILTER cached INCLUDE REGEX "^RASTERMINAL_(TARGET|HAS)_")
  foreach(name IN LISTS cached)
    unset(${name} CACHE)
  endforeach()
  set(RASTERMINAL_CHECK_KEY "${check_key}" CACHE INTERNAL "The flags the cached checks ran with")
endif()

# rasterminal_check_macro(<out> <condition>): whether the preprocessor condition holds for the target.
function(rasterminal_check_macro out condition)
  check_cxx_source_compiles("#if !(${condition})\n#error\n#endif\nint main() { return 0; }" ${out})
endfunction()

# Target processors
rasterminal_check_macro(RASTERMINAL_TARGET_X86_64
  "(defined(__x86_64__) || defined(_M_X64)) && !defined(_M_ARM64EC)")
rasterminal_check_macro(RASTERMINAL_TARGET_ARM64 "defined(__aarch64__) || defined(_M_ARM64)")
rasterminal_check_macro(RASTERMINAL_TARGET_S390X "defined(__s390x__)")
rasterminal_check_macro(RASTERMINAL_TARGET_POWER "defined(__powerpc__)")
rasterminal_check_macro(RASTERMINAL_TARGET_LOONGARCH "defined(__loongarch__)")
rasterminal_check_macro(RASTERMINAL_TARGET_RISCV "defined(__riscv)")
# x86-32 defaults to x87 arithmetic, whose extended precision changes renderer results. clang-cl
# already uses SSE2.
if(RASTERMINAL_GNU_STYLE AND CMAKE_SIZEOF_VOID_P EQUAL 4)
  rasterminal_check_macro(RASTERMINAL_TARGET_X86_32 "defined(__i386__)")
  if(RASTERMINAL_TARGET_X86_32)
    add_compile_options(-msse2 -mfpmath=sse)
  endif()
endif()

string(TOUPPER "${CMAKE_BUILD_TYPE}" RASTERMINAL_BUILD_TYPE)
# A portable build runs on every x86-64 CPU, but some GCC packages need newer ones by default: AVX2 in
# Ubuntu's amd64v3, SSE3 in MSYS2. Flags the user passes win.
if(RASTERMINAL_PORTABLE AND RASTERMINAL_GNU_STYLE AND RASTERMINAL_TARGET_X86_64 AND NOT APPLE)
  foreach(lang IN ITEMS C CXX)
    if(NOT "${CMAKE_${lang}_FLAGS} ${CMAKE_${lang}_FLAGS_${RASTERMINAL_BUILD_TYPE}}" MATCHES "-march=")
      add_compile_options($<$<COMPILE_LANGUAGE:${lang}>:-march=x86-64>)
    endif()
  endforeach()
endif()

# Developer builds target the machine they run on. clang-cl rejects the flag when it compiles for
# another processor family, which CMake does not count as cross-compiling (-A ARM64 on an x64 PC),
# so such a build gets the portable levels.
set(RASTERMINAL_NATIVE_OPT "")
if(NOT RASTERMINAL_PORTABLE)
  set(host_is_arm64 OFF)
  if(CMAKE_HOST_SYSTEM_PROCESSOR MATCHES "^([Aa][Rr][Mm]64|aarch64)$")
    set(host_is_arm64 ON)
  endif()
  if(RASTERMINAL_GNU_STYLE)
    # Compilers for Power take only -mcpu, and those for some other processors neither.
    check_cxx_compiler_flag(-march=native RASTERMINAL_HAS_MARCH_NATIVE)
    if(RASTERMINAL_HAS_MARCH_NATIVE)
      set(RASTERMINAL_NATIVE_OPT -march=native)
    else()
      check_cxx_compiler_flag(-mcpu=native RASTERMINAL_HAS_MCPU_NATIVE)
      if(RASTERMINAL_HAS_MCPU_NATIVE)
        set(RASTERMINAL_NATIVE_OPT -mcpu=native)
      endif()
    endif()
  elseif((RASTERMINAL_TARGET_ARM64 AND host_is_arm64) OR NOT (RASTERMINAL_TARGET_ARM64 OR host_is_arm64))
    set(RASTERMINAL_NATIVE_OPT /clang:-march=native)
  else()
    message(STATUS "Compiling for another processor, so the CPU backend picks its level at run time")
  endif()
endif()

# Alpine's GCC fortifies by default through fortify-headers, whose checked libc wrappers are
# always_inline functions. Through them a memcpy of a SIMD vector keeps GCC from holding the vector
# in registers, and an LTO link cannot inline them where libstdc++ calls them (vsnprintf in
# std::to_string). The headers act only in optimized code.
cmake_push_check_state(RESET)
set(CMAKE_REQUIRED_FLAGS -O2)
check_cxx_source_compiles(
  "#include <cstring>\n#ifndef _FORTIFY_HEADERS_H\n#error\n#endif\nint main() { return 0; }"
  RASTERMINAL_HAS_FORTIFY_HEADERS)
cmake_pop_check_state()

# Warnings, for C++ targets only
add_library(rasterminal_warnings INTERFACE)
if(RASTERMINAL_GNU_STYLE)
  target_compile_options(rasterminal_warnings INTERFACE
    -Wall -Wextra -Wpedantic -Wshadow -Wconversion -Wsign-conversion
    -Wold-style-cast -Wcast-align -Wunused -Woverloaded-virtual
    -Wnon-virtual-dtor -Wnull-dereference -Wdouble-promotion
    -Wformat=2 -Wimplicit-fallthrough -Wmisleading-indentation -Werror)
else()
  # clang-cl's /W4 is Clang's -Wall -Wextra. assimp's headers mark themselves system headers only
  # for compilers that define __GNUC__, which clang-cl does not.
  target_compile_options(rasterminal_warnings INTERFACE
    /W4 /WX /permissive- /D_CRT_SECURE_NO_WARNINGS -Wno-deprecated-copy)
endif()
if(CMAKE_CXX_COMPILER_ID STREQUAL "GNU")
  target_compile_options(rasterminal_warnings INTERFACE -Wlogical-op -Wduplicated-cond -Wduplicated-branches)
  # The same cast can be meaningful on LP64 and redundant on ILP32. GCC before 13 also warns
  # where only this platform or template instantiation makes the two types equal.
  if(NOT CMAKE_SIZEOF_VOID_P EQUAL 4 AND CMAKE_CXX_COMPILER_VERSION VERSION_GREATER_EQUAL 13)
    target_compile_options(rasterminal_warnings INTERFACE -Wuseless-cast)
  endif()
elseif(CMAKE_CXX_COMPILER_ID MATCHES "Clang")
  # AVX10-capable hosts trigger a benign feature-promotion warning under -march=native. Clang before
  # 18 does not know the option, and an unknown one is fatal under -Werror.
  check_cxx_compiler_flag(-Wno-invalid-feature-combination RASTERMINAL_HAS_WNO_IFC)
  if(RASTERMINAL_HAS_WNO_IFC)
    target_compile_options(rasterminal_warnings INTERFACE -Wno-invalid-feature-combination)
  endif()
endif()

# A designated initializer leaves the fields it omits at their defaults on purpose: the idiom for
# Vulkan structs and the GPU layer's descriptions.
target_compile_options(rasterminal_warnings INTERFACE -Wno-missing-field-initializers)

# IEEE arithmetic, for the files whose results must not depend on the math flags or on inlining.
# They override clang-cl's /fp: options on purpose: its /fp:precise still contracts a*b+c within an
# expression.
if(RASTERMINAL_GNU_STYLE)
  set(RASTERMINAL_STRICT_FP -fno-fast-math -ffp-contract=off)
else()
  set(RASTERMINAL_STRICT_FP /clang:-fno-fast-math /clang:-ffp-contract=off /clang:-Wno-overriding-option)
endif()

# Optimization. Every configuration but Debug uses the same flags: they override the -O2 and -Os of
# RelWithDebInfo and MinSizeRel.
#
# RASTERMINAL_COMMON_OPTS is for all of the project's C++, tests included. Its fast math still keeps
# infinities, NaN and subnormals. RASTERMINAL_RELEASE_OPTS adds what only the program gets.
set(RASTERMINAL_OPTIMIZED $<NOT:$<CONFIG:Debug>>)
if(RASTERMINAL_GNU_STYLE)
  # On x86-64 Apple targets, AppleClang 17 gives a frameless function whose frame needs a stack
  # probe compact unwind info that reads its frame size from the wrong bytes, and libunwind then
  # crashes unwinding an exception through it. With a frame pointer it unwinds through RBP instead.
  if(APPLE AND RASTERMINAL_TARGET_X86_64)
    set(frame_pointer -fno-omit-frame-pointer)
  else()
    set(frame_pointer -fomit-frame-pointer)
  endif()
  set(RASTERMINAL_COMMON_OPTS
    -O3 -funroll-loops -ffast-math -fno-finite-math-only -ffunction-sections -fdata-sections
    ${frame_pointer} -fstrict-aliasing -pipe)
  if(CMAKE_CXX_COMPILER_ID MATCHES "Clang")
    # Clang's fast math also lets the optimizer treat subnormals as zero, which holds only when
    # crtfastmath.o flushes them at run time. The link step below leaves that out.
    list(APPEND RASTERMINAL_COMMON_OPTS -fdenormal-fp-math=ieee)
  elseif(CMAKE_CXX_COMPILER_ID STREQUAL "GNU" AND RASTERMINAL_TARGET_RISCV)
    # In RISC-V functions that keep vectors on the stack, GCC 15 can load the address of a tail call
    # into the register it then restores the stack pointer with.
    list(APPEND RASTERMINAL_COMMON_OPTS -fno-optimize-sibling-calls)
  endif()
  # RTTI stays on: under -fno-rtti Clang gives each catch of a standard type its own hidden type_info,
  # which libc++ on Apple arm64 compares by address, so exceptions libc++ throws itself (bad_alloc,
  # length_error) miss `catch (const std::exception &)`.
  set(RASTERMINAL_RELEASE_OPTS ${RASTERMINAL_COMMON_OPTS}
    -fmerge-all-constants -fvisibility=hidden -fvisibility-inlines-hidden)
  # 64-bit Windows exceptions are SEH, which reads the unwind tables. Without them GCC falls back
  # to setjmp/longjmp exceptions, which the MinGW and Cygwin runtimes do not provide.
  if(NOT CMAKE_SYSTEM_NAME MATCHES "^(Windows|CYGWIN|MSYS)$")
    list(APPEND RASTERMINAL_RELEASE_OPTS -fno-asynchronous-unwind-tables)
  endif()
  if(CMAKE_CXX_COMPILER_ID STREQUAL "GNU")
    list(APPEND RASTERMINAL_RELEASE_OPTS
      -fno-semantic-interposition -fgcse-sm -fgcse-las -fipa-pta -Wno-alloc-size-larger-than)
    # On Power10, GCC 15 leaves the relocation off the jump of a tail call without a PLT. The linker
    # then removes the load of the address and keeps the jump.
    if(NOT RASTERMINAL_TARGET_POWER)
      list(APPEND RASTERMINAL_RELEASE_OPTS -fno-plt)
    endif()
  endif()
else()
  set(RASTERMINAL_COMMON_OPTS
    /O2 /fp:fast /Gy /clang:-fno-finite-math-only /clang:-fdenormal-fp-math=ieee)
  set(RASTERMINAL_RELEASE_OPTS ${RASTERMINAL_COMMON_OPTS} /GR-)
endif()
list(APPEND RASTERMINAL_COMMON_OPTS ${RASTERMINAL_NATIVE_OPT})
list(APPEND RASTERMINAL_RELEASE_OPTS ${RASTERMINAL_NATIVE_OPT})

# rasterminal_optimization(<library> <flag>...): makes the interface library that gives a target the
# flags in optimized configurations, at compile time and at link time.
function(rasterminal_optimization library)
  add_library(${library} INTERFACE)
  target_compile_options(${library} INTERFACE "$<${RASTERMINAL_OPTIMIZED}:${ARGN}>")
  if(RASTERMINAL_MSVC_STYLE)
    # lld-link takes no compile options: it reads each as an input file.
    set(link /OPT:REF /OPT:ICF)
  else()
    target_compile_options(${library} INTERFACE $<$<CONFIG:Debug>:-O0>)
    # LTO generates code at link time, so the flags must reach the linker, all but fast math. Each
    # object keeps that from its compilation, and at link time the flag only adds crtfastmath.o,
    # startup code that makes every thread flush subnormals to zero. Loaders need subnormals: ufbx
    # samples a stepped key one double past its time.
    set(link ${ARGN})
    list(REMOVE_ITEM link -ffast-math)
    if(APPLE)
      list(APPEND link -Wl,-dead_strip)
    else()
      list(APPEND link -Wl,--gc-sections)
    endif()
    if(CMAKE_CXX_COMPILER_ID MATCHES "Clang")
      list(APPEND link -Wno-unused-command-line-argument)
    endif()
  endif()
  target_link_options(${library} INTERFACE "$<${RASTERMINAL_OPTIMIZED}:${link}>")
endfunction()
rasterminal_optimization(rasterminal_release_opts ${RASTERMINAL_RELEASE_OPTS})

# rasterminal_strict_fp(<source>... [NO_LTO])
#
# Compiles sources of the current directory to IEEE rules whatever the build's math flags, and
# outside LTO with NO_LTO.
function(rasterminal_strict_fp)
  cmake_parse_arguments(PARSE_ARGV 0 S "NO_LTO" "" "")
  set(options ${RASTERMINAL_STRICT_FP})
  if(S_NO_LTO AND RASTERMINAL_GNU_STYLE)
    list(APPEND options -fno-lto)
  endif()
  foreach(source IN LISTS S_UNPARSED_ARGUMENTS)
    # Setting a property of a path that names no source does nothing.
    if(NOT EXISTS ${CMAKE_CURRENT_SOURCE_DIR}/${source})
      message(FATAL_ERROR "rasterminal_strict_fp: ${source} does not exist")
    endif()
  endforeach()
  set_property(SOURCE ${S_UNPARSED_ARGUMENTS} APPEND PROPERTY COMPILE_OPTIONS ${options})
endfunction()

# Link-time optimization, which C code stays out of.
check_ipo_supported(RESULT RASTERMINAL_IPO OUTPUT ipo_message LANGUAGES CXX)
if(NOT RASTERMINAL_IPO)
  message(STATUS "IPO/LTO not supported: ${ipo_message}")
endif()

function(rasterminal_enable_ipo target)
  if(RASTERMINAL_IPO)
    foreach(config IN ITEMS RELEASE RELWITHDEBINFO MINSIZEREL)
      set_property(TARGET ${target} PROPERTY INTERPROCEDURAL_OPTIMIZATION_${config} TRUE)
    endforeach()
  endif()
endfunction()

# Keeps a target out of LTO. The per-configuration properties are cleared too, because
# CMAKE_INTERPROCEDURAL_OPTIMIZATION_<CONFIG> on the command line sets them and they override the
# generic one.
function(rasterminal_disable_ipo target)
  set_property(TARGET ${target} PROPERTY INTERPROCEDURAL_OPTIMIZATION FALSE)
  foreach(config Debug Release RelWithDebInfo MinSizeRel ${CMAKE_BUILD_TYPE} ${CMAKE_CONFIGURATION_TYPES})
    string(TOUPPER "${config}" config)
    set_property(TARGET ${target} PROPERTY INTERPROCEDURAL_OPTIMIZATION_${config} FALSE)
  endforeach()
endfunction()

# Link options of every executable. When GCC compiles at link time, it loses Draco's suppression of
# -Wmaybe-uninitialized, and GCC 13 takes the free of an inlined vector for one of a pointer into it.
# The project's own compilation still checks both.
set(RASTERMINAL_EXE_LINK_OPTS "")
if(CMAKE_CXX_COMPILER_ID STREQUAL "GNU")
  list(APPEND RASTERMINAL_EXE_LINK_OPTS "$<${RASTERMINAL_OPTIMIZED}:-Wno-maybe-uninitialized;-Wno-free-nonheap-object>")
endif()
# A 32-bit Windows process gets 4 GiB of address space under WOW64 instead of 2 GiB.
if(WIN32 AND CMAKE_SIZEOF_VOID_P EQUAL 4)
  if(RASTERMINAL_MSVC_STYLE)
    list(APPEND RASTERMINAL_EXE_LINK_OPTS /LARGEADDRESSAWARE)
  else()
    list(APPEND RASTERMINAL_EXE_LINK_OPTS -Wl,--large-address-aware)
  endif()
endif()

# rasterminal_executable(<target>): what every executable of the project gets, once its sources are set.
function(rasterminal_executable target)
  # The binaries land in the build directory itself, not in the subdirectory that defines them.
  set_target_properties(${target} PROPERTIES RUNTIME_OUTPUT_DIRECTORY ${PROJECT_BINARY_DIR})
  target_sources(${target} PRIVATE ${RASTERMINAL_WINDOWS_MANIFEST})
  if(MINGW)
    # Dependency scanning follows only #include, not files named in resource statements.
    set_property(SOURCE ${RASTERMINAL_WINDOWS_MANIFEST} PROPERTY
      OBJECT_DEPENDS ${PROJECT_SOURCE_DIR}/src/platform/rasterminal.manifest)
  endif()
  target_link_libraries(${target} PRIVATE rasterminal_warnings)
  target_link_options(${target} PRIVATE ${RASTERMINAL_EXE_LINK_OPTS})
  rasterminal_enable_ipo(${target})
endfunction()

# CPU levels. Highway (vendor/highway) compiles the CPU backend's hot sources, *_isa.cpp, once per
# level inside each object, every copy at the baseline flags: a level raises the ISA only inside its
# namespace (src/render/cpu/simd/begin.h). Highway also picks the level at run time.
#
# Highway knows which levels each processor family and compiler has. What the build says:
# - The levels left out. AVX-512 is no faster with vectors of 8 lanes. Nearly every CPU with SSSE3 has
#   SSE4. The NEON variants would be the same code again. SVE and RISC-V vectors have no size, so a
#   struct cannot hold them.
# - Highway wants AES for SSE4, and BMI2 and FMA for AVX2. The renderer uses none of them, and some CPUs
#   and virtual machines lack them.
# - Highway takes AVX2 for broken on 32-bit x86 with Clang and older GCC. The renderer's tests pass there.
option(RASTERMINAL_CPU_ALL_LEVELS
       "For tests: compile every CPU level, plain arrays included, and check what they are given" OFF)
set(RASTERMINAL_HWY_DEFS
  "HWY_DISABLED_TARGETS=(HWY_SSSE3|HWY_AVX3|HWY_AVX3_DL|HWY_AVX3_ZEN4|HWY_AVX3_SPR|HWY_AVX10_2|HWY_NEON|HWY_NEON_BF16|HWY_ALL_SVE|HWY_RVV)"
  HWY_DISABLE_PCLMUL_AES HWY_DISABLE_BMI2_FMA HWY_BROKEN_32BIT=0)
# The checks below see this machine's instructions where the build will use them.
cmake_push_check_state()
if(NOT RASTERMINAL_BUILD_TYPE STREQUAL "DEBUG")
  string(APPEND CMAKE_REQUIRED_FLAGS " ${RASTERMINAL_NATIVE_OPT}")
endif()
# IBM Z compiles vector code from z14 on, and only with this flag, which changes how vectors pass
# between functions, so every file that sees Highway's types needs it.
set(RASTERMINAL_HWY_OPTS "")
if(RASTERMINAL_TARGET_S390X)
  rasterminal_check_macro(RASTERMINAL_TARGET_Z14 "__ARCH__ >= 12")
  rasterminal_check_macro(RASTERMINAL_TARGET_Z15 "__ARCH__ >= 13")
  if(RASTERMINAL_TARGET_Z14)
    set(RASTERMINAL_HWY_OPTS -mzvector)
  endif()
endif()
# One level where the compiler's flags already allow the best one the build could have: arm64, where
# every CPU has NEON; developer builds, which target this machine; Debug builds that are not portable,
# to compile faster; IBM Z from z15 on; and Power outside Linux, where Highway cannot ask the CPU.
# Highway's attributes would lower the target below such flags, and GCC then refuses to inline memcpy
# into its functions.
set(RASTERMINAL_ONE_LEVEL OFF)
if(RASTERMINAL_TARGET_ARM64 OR RASTERMINAL_TARGET_Z15 OR
   (RASTERMINAL_TARGET_POWER AND NOT CMAKE_SYSTEM_NAME STREQUAL "Linux"))
  set(RASTERMINAL_ONE_LEVEL ON)
endif()
# These families have vectors only in machines newer than some compilers' default, and without them
# the renderer computes on plain arrays.
set(RASTERMINAL_VECTOR_FLAG "")
if(RASTERMINAL_TARGET_S390X)
  set(RASTERMINAL_VECTOR_FLAG "-march=z14")
elseif(RASTERMINAL_TARGET_POWER)
  set(RASTERMINAL_VECTOR_FLAG "-mcpu=power8")
elseif(RASTERMINAL_TARGET_LOONGARCH)
  set(RASTERMINAL_VECTOR_FLAG "-mlsx")
endif()
if(RASTERMINAL_VECTOR_FLAG)
  string(APPEND CMAKE_REQUIRED_FLAGS " ${RASTERMINAL_HWY_OPTS}")
  set(CMAKE_REQUIRED_INCLUDES ${PROJECT_SOURCE_DIR}/vendor/highway)
  set(CMAKE_REQUIRED_DEFINITIONS "")
  if(RASTERMINAL_ONE_LEVEL)
    set(CMAKE_REQUIRED_DEFINITIONS -DHWY_COMPILE_ONLY_STATIC)
  endif()
  check_cxx_source_compiles(
    "#include \"hwy/detect_targets.h\"\n#if (HWY_TARGETS & ~(HWY_SCALAR | HWY_EMU128)) == 0\n#error\n#endif\nint main() { return 0; }"
    RASTERMINAL_TARGET_HAS_VECTORS)
  if(NOT RASTERMINAL_TARGET_HAS_VECTORS)
    message(WARNING "This build's CPU renderer has no vector code: the compiler targets a machine without the "
                    "instructions it needs. Pass ${RASTERMINAL_VECTOR_FLAG} or newer in CMAKE_CXX_FLAGS for a "
                    "build that needs no older machine.")
  endif()
endif()
cmake_pop_check_state()
if(RASTERMINAL_CPU_ALL_LEVELS)
  if(NOT RASTERMINAL_PORTABLE)
    message(FATAL_ERROR "RASTERMINAL_CPU_ALL_LEVELS=ON needs RASTERMINAL_PORTABLE=ON: the compiler would "
                        "use this machine's instructions in every level.")
  endif()
  # HWY_COMPILE_ONLY_STATIC would override the first without an error.
  list(APPEND RASTERMINAL_HWY_DEFS HWY_COMPILE_ALL_ATTAINABLE RASTERMINAL_CPU_ALL_LEVELS)
  if(RASTERMINAL_TARGET_ARM64)
    list(APPEND RASTERMINAL_HWY_DEFS HWY_DISABLE_ATTR)
  endif()
elseif(RASTERMINAL_ONE_LEVEL)
  list(APPEND RASTERMINAL_HWY_DEFS HWY_COMPILE_ONLY_STATIC HWY_DISABLE_ATTR)
elseif(NOT RASTERMINAL_PORTABLE)
  # Debug builds leave RASTERMINAL_NATIVE_OPT out. A release build without it, for another processor
  # family than this machine's or with a compiler that has no such flag, gets the portable levels.
  if(RASTERMINAL_NATIVE_OPT)
    list(APPEND RASTERMINAL_HWY_DEFS HWY_COMPILE_ONLY_STATIC HWY_DISABLE_ATTR)
  else()
    list(APPEND RASTERMINAL_HWY_DEFS $<$<CONFIG:Debug>:HWY_COMPILE_ONLY_STATIC> $<$<CONFIG:Debug>:HWY_DISABLE_ATTR>)
  endif()
endif()

# Highway's headers. Everything that includes one links this, so all of them agree on the levels. For
# C++ alone: MinGW's resource compiler passes definitions through a shell, which stops at the mask's `|`.
add_library(rasterminal_hwy_headers INTERFACE)
target_include_directories(rasterminal_hwy_headers SYSTEM INTERFACE ${PROJECT_SOURCE_DIR}/vendor/highway)
target_compile_definitions(rasterminal_hwy_headers INTERFACE "$<$<COMPILE_LANGUAGE:CXX>:${RASTERMINAL_HWY_DEFS}>")
target_compile_options(rasterminal_hwy_headers INTERFACE "$<$<COMPILE_LANGUAGE:CXX>:${RASTERMINAL_HWY_OPTS}>")
# Highway's run-time half, which the render module links. The tests get it from there: naming it for
# them too puts it on their link line twice, which Apple's linker warns about.
add_library(rasterminal_hwy STATIC
  vendor/highway/hwy/abort.cc vendor/highway/hwy/per_target.cc vendor/highway/hwy/targets.cc)
target_link_libraries(rasterminal_hwy PUBLIC rasterminal_hwy_headers PRIVATE rasterminal_release_opts)

# Per-ISA objects take the release options without fast math and with contraction off. Within a
# level, the wide and the scalar evaluation of a shared formula must give identical bits, and
# reassociation, reciprocal rewrites or fused multiply-adds would be applied to the scalar code and
# the vector code differently. -fno-math-errno changes no result and keeps sqrt inline. They throw
# nothing. -Wno-psabi: 256-bit vector
# arguments change the calling convention without AVX, but those functions are called only from
# the same object. Debug builds optimize them too: Highway's wrappers and ours are several calls
# deep, and without inlining the tests take three times as long.
set(RASTERMINAL_ISA_OPTS ${RASTERMINAL_RELEASE_OPTS})
list(REMOVE_ITEM RASTERMINAL_ISA_OPTS -ffast-math /fp:fast)
set(RASTERMINAL_ISA_OPTS "$<${RASTERMINAL_OPTIMIZED}:${RASTERMINAL_ISA_OPTS}>" ${RASTERMINAL_STRICT_FP})
if(RASTERMINAL_GNU_STYLE)
  list(APPEND RASTERMINAL_ISA_OPTS -fno-math-errno -fno-exceptions -Wno-psabi $<$<CONFIG:Debug>:-O1>)
else()
  list(APPEND RASTERMINAL_ISA_OPTS "$<$<CONFIG:Debug>:/Ob2;/clang:-O1>")
endif()
# An initializer that runs at program start would run raised code before the level is chosen.
if(CMAKE_CXX_COMPILER_ID MATCHES "Clang")
  list(APPEND RASTERMINAL_ISA_OPTS -Wglobal-constructors)
endif()
if(RASTERMINAL_HAS_FORTIFY_HEADERS)
  list(APPEND RASTERMINAL_ISA_OPTS -U_FORTIFY_SOURCE)
endif()
# GCC 15 fuses the multiply-adds it vectorizes for RISC-V in spite of -ffp-contract=off, and negates a
# masked float as an integer.
if(CMAKE_CXX_COMPILER_ID STREQUAL "GNU" AND RASTERMINAL_TARGET_RISCV)
  list(APPEND RASTERMINAL_ISA_OPTS -fno-tree-vectorize -fno-tree-slp-vectorize)
endif()

# rasterminal_cpu_isa(<target> SOURCES <file>...)
#
# Compiles per-ISA sources (src/render/cpu/simd/begin.h) into an object library <target>_isa and adds
# its objects to <target>. They stay out of LTO: dispatch reaches them through function pointers, which
# it could not inline anyway.
function(rasterminal_cpu_isa target)
  cmake_parse_arguments(PARSE_ARGV 1 I "" "" "SOURCES")
  set(lib ${target}_isa)
  add_library(${lib} OBJECT ${I_SOURCES})
  target_include_directories(${lib} PRIVATE ${PROJECT_SOURCE_DIR})
  target_compile_options(${lib} PRIVATE ${RASTERMINAL_ISA_OPTS})
  target_link_libraries(${lib} PRIVATE rasterminal_warnings rasterminal_hwy_headers)
  rasterminal_disable_ipo(${lib})
  target_sources(${target} PRIVATE $<TARGET_OBJECTS:${lib}>)
  target_link_libraries(${target} PRIVATE rasterminal_hwy_headers)
endfunction()

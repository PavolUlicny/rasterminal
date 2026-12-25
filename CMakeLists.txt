cmake_minimum_required(VERSION 3.22)
# Floating-point std::to_chars needs macOS 13.3. Without a target AppleClang builds for the SDK's
# own version, so the binary would not start on any older macOS.
if(NOT DEFINED CMAKE_OSX_DEPLOYMENT_TARGET AND NOT DEFINED ENV{MACOSX_DEPLOYMENT_TARGET})
  set(CMAKE_OSX_DEPLOYMENT_TARGET 13.3 CACHE STRING "Minimum macOS version")
endif()
project(rasterminal CXX C)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

option(RASTERMINAL_PORTABLE
       "Build for distribution: omit machine-specific opts (-march=native)"
       OFF)
option(RASTERMINAL_BUILD_TESTS "Build the test suite" ON)
# Static libstdc++ and libgcc remove their host ABI requirements, but glibc stays dynamic.
# The dist preset combines this option with portable code generation.
option(RASTERMINAL_STATIC_LIBSTDCXX
       "Statically link libstdc++/libgcc into the binary (Linux release artifacts)"
       OFF)

if(NOT CMAKE_BUILD_TYPE AND NOT CMAKE_CONFIGURATION_TYPES)
  set(CMAKE_BUILD_TYPE Release CACHE STRING "" FORCE)
endif()

# clang-cl reports the Clang compiler id but takes MSVC's options, so options are chosen by the
# command-line style, not the compiler id.
if(CMAKE_CXX_COMPILER_FRONTEND_VARIANT STREQUAL "MSVC")
  set(RASTERMINAL_GNU_STYLE OFF)
  set(RASTERMINAL_MSVC_STYLE ON)
else()
  set(RASTERMINAL_GNU_STYLE ON)
  set(RASTERMINAL_MSVC_STYLE OFF)
endif()
foreach(lang IN ITEMS C CXX)
  if(CMAKE_${lang}_COMPILER_ID STREQUAL "MSVC")
    message(FATAL_ERROR
      "rasterminal does not build with MSVC's cl.exe. Use clang-cl, which keeps Microsoft's headers, "
      "libraries and linker. In the Visual Studio Installer, add the components \"C++ Clang Compiler for "
      "Windows\" and \"MSBuild support for LLVM (clang-cl) toolset\". Then configure a new build "
      "directory with `cmake -B build -T ClangCL`, or for Ninja with "
      "`cmake -B build -G Ninja -DCMAKE_C_COMPILER=clang-cl -DCMAKE_CXX_COMPILER=clang-cl`.")
  endif()
endforeach()
include(CheckCXXCompilerFlag)
include(CheckCXXSourceCompiles)
check_cxx_source_compiles(
  "#if !(defined(__x86_64__) || defined(_M_X64)) || defined(_M_ARM64EC)\n#error\n#endif\nint main() { return 0; }"
  RASTERMINAL_TARGET_X86_64)
check_cxx_source_compiles(
  "#if !(defined(__aarch64__) || defined(_M_ARM64))\n#error\n#endif\nint main() { return 0; }"
  RASTERMINAL_TARGET_ARM64)
check_cxx_source_compiles(
  "#if !defined(__s390x__)\n#error\n#endif\nint main() { return 0; }" RASTERMINAL_TARGET_S390X)
check_cxx_source_compiles(
  "#if !defined(__powerpc__)\n#error\n#endif\nint main() { return 0; }" RASTERMINAL_TARGET_POWER)
check_cxx_source_compiles(
  "#if !defined(__loongarch__)\n#error\n#endif\nint main() { return 0; }" RASTERMINAL_TARGET_LOONGARCH)
check_cxx_source_compiles(
  "#if !defined(__riscv)\n#error\n#endif\nint main() { return 0; }" RASTERMINAL_TARGET_RISCV)
# A portable build runs on every x86-64 CPU, but some GCC packages need newer ones by default: AVX2 in
# Ubuntu's amd64v3, SSE3 in MSYS2. Flags the user passes win.
if(RASTERMINAL_PORTABLE AND RASTERMINAL_GNU_STYLE AND RASTERMINAL_TARGET_X86_64 AND NOT APPLE)
  foreach(lang IN ITEMS C CXX)
    if(NOT CMAKE_${lang}_FLAGS MATCHES "-march=")
      add_compile_options($<$<COMPILE_LANGUAGE:${lang}>:-march=x86-64>)
    endif()
  endforeach()
endif()
# IEEE arithmetic, for the files whose results must not depend on the math flags or on inlining.
# They override clang-cl's /fp: options on purpose: its /fp:precise still contracts a*b+c within an
# expression.
if(RASTERMINAL_GNU_STYLE)
  set(RASTERMINAL_STRICT_FP -fno-fast-math -ffp-contract=off)
else()
  set(RASTERMINAL_STRICT_FP /clang:-fno-fast-math /clang:-ffp-contract=off /clang:-Wno-overriding-option)
endif()

# Visual Studio compiles the files of a target one after another without these, whatever -j says.
set(CMAKE_VS_GLOBALS "UseMultiToolTask=true" "EnforceProcessCountAcrossBuilds=true")

set(THREADS_PREFER_PTHREAD_FLAG ON)
find_package(Threads REQUIRED)
# Modern glibc may make Threads::Threads empty. Pass -pthread explicitly so its compile and
# link semantics remain paired on GNU-compatible compilers.
add_library(rasterminal_threads INTERFACE)
target_link_libraries(rasterminal_threads INTERFACE Threads::Threads)
target_compile_options(rasterminal_threads INTERFACE
  $<$<BOOL:${RASTERMINAL_GNU_STYLE}>:-pthread>)
target_link_options(rasterminal_threads INTERFACE
  $<$<BOOL:${RASTERMINAL_GNU_STYLE}>:-pthread>)

# shm_open may live in libc or librt. Link-test both forms because macOS and musl have no librt.
set(RASTERMINAL_SHM_LIB "")
if(NOT WIN32)
  set(RASTERMINAL_SHM_PROBE_SRC
      "#include <sys/mman.h>\n#include <fcntl.h>\nint main() { return shm_open(\"/rasterminal-probe\", O_RDONLY, 0) == -1; }")
  check_cxx_source_compiles("${RASTERMINAL_SHM_PROBE_SRC}" RASTERMINAL_SHM_PLAIN)
  if(NOT RASTERMINAL_SHM_PLAIN)
    set(CMAKE_REQUIRED_LIBRARIES rt)
    check_cxx_source_compiles("${RASTERMINAL_SHM_PROBE_SRC}" RASTERMINAL_SHM_NEEDS_RT)
    unset(CMAKE_REQUIRED_LIBRARIES)
    if(RASTERMINAL_SHM_NEEDS_RT)
      set(RASTERMINAL_SHM_LIB rt)
    else()
      message(FATAL_ERROR "shm_open could not be linked from libc or librt")
    endif()
  endif()
endif()

# The config file lookup: SHGetKnownFolderPath (shell32), the folder IDs (uuid) and CoTaskMemFree
# (ole32).
set(RASTERMINAL_FOLDER_LIBS "")
if(WIN32)
  set(RASTERMINAL_FOLDER_LIBS shell32 ole32 uuid)
endif()

# 32-bit targets
# CMAKE_SIZEOF_VOID_P reflects native and cross-compiled target width.
if(CMAKE_SIZEOF_VOID_P EQUAL 4)
  set(RASTERMINAL_ILP32 ON) # gates -Wuseless-cast off below (word-size-dependent warning)
  # x86-32 defaults to x87 arithmetic, whose extended precision changes renderer results.
  # Gate SSE2 on __i386__ because ARM ILP32 rejects these flags. clang-cl already uses SSE2.
  if(CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang|AppleClang")
    check_cxx_source_compiles("#ifndef __i386__\n#error not i386\n#endif\nint main(){return 0;}"
                              RASTERMINAL_X86_32)
    if(RASTERMINAL_X86_32)
      add_compile_options(-msse2 -mfpmath=sse)
    endif()
  endif()
endif()

# rasterminal_embed(<target> NAME <name> NAMESPACE <ns> ITEMS <symbol>|<file>|<u8 or u32> ...)
#
# Adds a generated source to <target> that defines each file as `const std::uint8_t` or
# `const std::uint32_t <symbol>[]` in <ns> (cmake/embed.cmake); the generated header is
# <target>_<name>.h on the target's include path. Files may be outputs of custom commands.
function(rasterminal_embed target)
  cmake_parse_arguments(PARSE_ARGV 1 E "" "NAME;NAMESPACE" "ITEMS")
  set(out_dir "${CMAKE_CURRENT_BINARY_DIR}/generated/${target}")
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

# The GPU backend (Vulkan) needs slangc at build time and exists only on 64-bit targets.
if(CMAKE_SIZEOF_VOID_P EQUAL 8)
  option(RASTERMINAL_GPU "Build the GPU backend (needs slangc)" ON)
else()
  set(RASTERMINAL_GPU OFF CACHE BOOL "Build the GPU backend (needs slangc)" FORCE)
endif()
if(RASTERMINAL_GPU)
  include(cmake/slang.cmake)
endif()

# Use one off_t ABI across every translation unit. This also permits files of 2 GB or more on
# 32-bit glibc. The define is inert where off_t is already 64-bit and on Windows.
add_compile_definitions(_FILE_OFFSET_BITS=64)

# Vendored libraries
add_library(rasterminal_vendor INTERFACE)
# pugixml is compiled into Assimp; the AMF, 3MF, Collada and X3D scans read XML with it.
foreach(lib cgltf stb meshoptimizer/src draco/src
            basisu/transcoder basisu/zstd libwebp miniz ufbx jsmn bcdec assimp/contrib/pugixml/src
            tinyexr)
  target_include_directories(rasterminal_vendor SYSTEM INTERFACE
    ${CMAKE_CURRENT_SOURCE_DIR}/vendor/${lib})
endforeach()

# Suppress warnings for the vendored basisu and tinyexr implementations as a unit.
set_source_files_properties(
  vendor/basisu/basisu_impl.cpp
  vendor/tinyexr/tinyexr_impl.cpp
  PROPERTIES COMPILE_OPTIONS "$<IF:$<BOOL:${RASTERMINAL_MSVC_STYLE}>,/w,-w>")

# Compiles sources to IEEE rules whatever the build's math flags, and outside LTO with NO_LTO.
# Setting a property of a path that names no source does nothing, so a wrong path stops here.
function(rasterminal_strict_fp)
  cmake_parse_arguments(PARSE_ARGV 0 S "NO_LTO" "" "")
  foreach(source IN LISTS S_UNPARSED_ARGUMENTS)
    if(NOT EXISTS ${PROJECT_SOURCE_DIR}/${source})
      message(FATAL_ERROR "rasterminal_strict_fp: ${source} does not exist")
    endif()
  endforeach()
  set_property(SOURCE ${S_UNPARSED_ARGUMENTS} APPEND PROPERTY COMPILE_OPTIONS
    ${RASTERMINAL_STRICT_FP} $<$<AND:$<BOOL:${S_NO_LTO}>,$<BOOL:${RASTERMINAL_GNU_STYLE}>>:-fno-lto>)
endfunction()

# Optimizes sources in Debug builds too, for loops that take most of the test suite's time without it.
# GCC 15's libstdc++ checks container accesses by default only in unoptimized code, so these files
# ask for the checks. At -O1 GCC reports null dereferences inside std::string that it can rule out in
# release builds, which keep the warning.
function(rasterminal_debug_optimize)
  foreach(source IN LISTS ARGN)
    if(NOT EXISTS ${PROJECT_SOURCE_DIR}/${source})
      message(FATAL_ERROR "rasterminal_debug_optimize: ${source} does not exist")
    endif()
  endforeach()
  set_property(SOURCE ${ARGN} APPEND PROPERTY COMPILE_OPTIONS
    $<$<AND:$<CONFIG:Debug>,$<BOOL:${RASTERMINAL_GNU_STYLE}>>:-O1;-Wno-null-dereference>
    $<$<AND:$<CONFIG:Debug>,$<BOOL:${RASTERMINAL_MSVC_STYLE}>>:/Ob2;/clang:-O1>)
  set_property(SOURCE ${ARGN} APPEND PROPERTY COMPILE_DEFINITIONS
    $<$<CONFIG:Debug>:_GLIBCXX_ASSERTIONS>)
endfunction()

# Keeps a vendored target out of LTO. The per-configuration properties are cleared too,
# because CMAKE_INTERPROCEDURAL_OPTIMIZATION_<CONFIG> on the command line sets them and they
# override the generic one.
function(rasterminal_disable_ipo target)
  set_property(TARGET ${target} PROPERTY INTERPROCEDURAL_OPTIMIZATION FALSE)
  foreach(config Debug Release RelWithDebInfo MinSizeRel ${CMAKE_BUILD_TYPE} ${CMAKE_CONFIGURATION_TYPES})
    string(TOUPPER "${config}" config)
    set_property(TARGET ${target} PROPERTY INTERPROCEDURAL_OPTIMIZATION_${config} FALSE)
  endforeach()
endfunction()

# Assimp is static and import-only. Native formats remain exclusive to their loaders.
# Function scope contains Assimp's variables and must precede the global miniz definitions.
function(rasterminal_add_assimp)
  set(BUILD_SHARED_LIBS OFF)
  set(ASSIMP_HUNTER_ENABLED OFF)
  set(ASSIMP_BUILD_ALL_IMPORTERS_BY_DEFAULT ON)
  set(ASSIMP_BUILD_ALL_EXPORTERS_BY_DEFAULT OFF)
  set(ASSIMP_DOUBLE_PRECISION OFF)
  set(ASSIMP_NO_EXPORT ON)
  set(ASSIMP_BUILD_ASSIMP_TOOLS OFF)
  set(ASSIMP_BUILD_SAMPLES OFF)
  set(ASSIMP_BUILD_TESTS OFF)
  set(ASSIMP_BUILD_DOCS OFF)
  set(ASSIMP_INSTALL OFF)
  set(ASSIMP_WARNINGS_AS_ERRORS OFF)
  set(ASSIMP_BUILD_USE_CCACHE OFF)
  set(ASSIMP_INJECT_DEBUG_POSTFIX OFF)
  set(ASSIMP_IGNORE_GIT_HASH ON)
  set(ASSIMP_BUILD_ZLIB ON)
  set(ZLIB_FOUND FALSE)
  set(ASSIMP_BUILD_DRACO OFF)
  set(ASSIMP_BUILD_NONFREE_C4D_IMPORTER OFF)
  set(ASSIMP_BUILD_M3D_IMPORTER OFF)
  set(ASSIMP_BUILD_USD_IMPORTER OFF)
  set(ASSIMP_BUILD_VRML_IMPORTER OFF)
  set(ASSIMP_BUILD_OBJ_IMPORTER OFF)
  set(ASSIMP_BUILD_PLY_IMPORTER OFF)
  set(ASSIMP_BUILD_STL_IMPORTER OFF)
  set(ASSIMP_BUILD_GLTF_IMPORTER OFF)
  set(ASSIMP_BUILD_FBX_IMPORTER OFF)
  add_subdirectory(vendor/assimp EXCLUDE_FROM_ALL)
  rasterminal_disable_ipo(assimp)
  rasterminal_disable_ipo(zlibstatic)
  # zlib undefines _FILE_OFFSET_BITS, and glibc rejects the _TIME_BITS=64 that Ubuntu's 32-bit
  # Arm compiler defines by default without it. No time_t crosses into zlib.
  if(NOT RASTERMINAL_MSVC_STYLE)
    target_compile_options(zlibstatic PRIVATE -U_TIME_BITS)
  endif()
  # zlib 1.2.13 mistakes Clang's TARGET_OS_MAC builtin for legacy Mac OS and breaks fdopen.
  if(APPLE AND CMAKE_C_COMPILER_ID MATCHES "Clang")
    include(CheckCCompilerFlag)
    check_c_compiler_flag(-fno-define-target-os-macros RASTERMINAL_HAS_NO_TARGET_OS_MACROS)
    if(RASTERMINAL_HAS_NO_TARGET_OS_MACROS)
      target_compile_options(zlibstatic PRIVATE -fno-define-target-os-macros)
    endif()
  endif()
endfunction()
rasterminal_add_assimp()
# A 64-bit time_t on 32-bit glibc 2.34 and later, for dates after January 2038; inert elsewhere.
# glibc accepts it only with _FILE_OFFSET_BITS=64, which Assimp's zlib undefines, so it starts
# after Assimp. No time_t crosses into Assimp.
add_compile_definitions(_TIME_BITS=64)
# Every miniz consumer must see the same API configuration. The project uses only direct
# deflate and inflate, including mz_uncompress in tests.
add_compile_definitions(MINIZ_NO_ZLIB_COMPATIBLE_NAMES MINIZ_NO_STDIO MINIZ_NO_ARCHIVE_APIS)
# The precise BC4 and BC5 decoders add the signed-format argument to their declarations, so
# bcdec's implementation and every caller must agree on this define.
add_compile_definitions(BCDEC_BC4BC5_PRECISE)

# List libwebp sources separately because a unity include collides on file-local symbols.
# SIMD implementations self-gate on architecture macros. Portable builds keep the SSE2
# baseline and omit per-file SSE4.1 or AVX2 flags to preserve CPU-independent code generation.
set(WEBP_DEC_SRCS
  vendor/libwebp/src/dec/alpha_dec.c
  vendor/libwebp/src/dec/buffer_dec.c
  vendor/libwebp/src/dec/frame_dec.c
  vendor/libwebp/src/dec/idec_dec.c
  vendor/libwebp/src/dec/io_dec.c
  vendor/libwebp/src/dec/quant_dec.c
  vendor/libwebp/src/dec/tree_dec.c
  vendor/libwebp/src/dec/vp8_dec.c
  vendor/libwebp/src/dec/vp8l_dec.c
  vendor/libwebp/src/dec/webp_dec.c
  vendor/libwebp/src/dsp/alpha_processing.c
  vendor/libwebp/src/dsp/cpu.c
  vendor/libwebp/src/dsp/dec.c
  vendor/libwebp/src/dsp/dec_clip_tables.c
  vendor/libwebp/src/dsp/filters.c
  vendor/libwebp/src/dsp/lossless.c
  vendor/libwebp/src/dsp/rescaler.c
  vendor/libwebp/src/dsp/upsampling.c
  vendor/libwebp/src/dsp/yuv.c
  vendor/libwebp/src/dsp/alpha_processing_sse2.c
  vendor/libwebp/src/dsp/dec_sse2.c
  vendor/libwebp/src/dsp/filters_sse2.c
  vendor/libwebp/src/dsp/lossless_sse2.c
  vendor/libwebp/src/dsp/rescaler_sse2.c
  vendor/libwebp/src/dsp/upsampling_sse2.c
  vendor/libwebp/src/dsp/yuv_sse2.c
  vendor/libwebp/src/dsp/alpha_processing_sse41.c
  vendor/libwebp/src/dsp/dec_sse41.c
  vendor/libwebp/src/dsp/lossless_sse41.c
  vendor/libwebp/src/dsp/upsampling_sse41.c
  vendor/libwebp/src/dsp/yuv_sse41.c
  vendor/libwebp/src/dsp/lossless_avx2.c
  vendor/libwebp/src/dsp/alpha_processing_neon.c
  vendor/libwebp/src/dsp/dec_neon.c
  vendor/libwebp/src/dsp/filters_neon.c
  vendor/libwebp/src/dsp/lossless_neon.c
  vendor/libwebp/src/dsp/rescaler_neon.c
  vendor/libwebp/src/dsp/upsampling_neon.c
  vendor/libwebp/src/dsp/yuv_neon.c
  vendor/libwebp/src/utils/bit_reader_utils.c
  vendor/libwebp/src/utils/color_cache_utils.c
  vendor/libwebp/src/utils/filters_utils.c
  vendor/libwebp/src/utils/huffman_utils.c
  vendor/libwebp/src/utils/palette.c
  vendor/libwebp/src/utils/quant_levels_dec_utils.c
  vendor/libwebp/src/utils/rescaler_utils.c
  vendor/libwebp/src/utils/random_utils.c
  vendor/libwebp/src/utils/thread_utils.c
  vendor/libwebp/src/utils/utils.c)

# Vendored C sources
# Build these once with C-only flags and no LTO. Mixed GCC C and Clang C++ builds cannot link
# GCC LTO objects.
add_library(rasterminal_c STATIC
  vendor/basisu/zstd/zstddeclib.c
  vendor/miniz/miniz.c
  vendor/ufbx/ufbx.c
  vendor/bcdec/bcdec_impl.c
  ${WEBP_DEC_SRCS})
rasterminal_disable_ipo(rasterminal_c)
rasterminal_debug_optimize(vendor/miniz/miniz.c)
set_target_properties(rasterminal_c PROPERTIES
  C_STANDARD 11 C_STANDARD_REQUIRED ON C_EXTENSIONS OFF)
# libwebp resolves internal includes from its own root.
target_include_directories(rasterminal_c SYSTEM PRIVATE
  ${CMAKE_CURRENT_SOURCE_DIR}/vendor/libwebp)
# WEBP_USE_THREAD guards libwebp's lazy DSP initialization on POSIX. cpu.h excludes Windows,
# where src/import/decode/webp.cpp serializes decoding instead.
target_compile_definitions(rasterminal_c PRIVATE WEBP_USE_THREAD)
# clang-cl defines _MSC_VER, for which libwebp always compiles its SSE4.1 and AVX2 code, but Clang
# emits an intrinsic only where the target allows it. libwebp runs that code after a CPUID check.
if(RASTERMINAL_MSVC_STYLE AND CMAKE_C_COMPILER_ARCHITECTURE_ID MATCHES "^(x64|X86)$")
  set_source_files_properties(
    vendor/libwebp/src/dsp/alpha_processing_sse41.c vendor/libwebp/src/dsp/dec_sse41.c
    vendor/libwebp/src/dsp/lossless_sse41.c vendor/libwebp/src/dsp/upsampling_sse41.c
    vendor/libwebp/src/dsp/yuv_sse41.c
    PROPERTIES COMPILE_OPTIONS /clang:-msse4.1)
  set_source_files_properties(vendor/libwebp/src/dsp/lossless_avx2.c PROPERTIES COMPILE_OPTIONS /clang:-mavx2)
endif()
# ufbx reads its configuration only in ufbx.c, so these do not have to reach ufbx.h users.
# UFBX_UBSAN selects masked shifts and byte-wise loads instead of the x86-64 shift wrap the
# default relies on, which is undefined in C. The cost was within measurement noise. OBJ
# has its own reader, and subdivision and scene and skinning evaluation are renderer work
# with no caller here.
set_property(SOURCE vendor/ufbx/ufbx.c APPEND PROPERTY COMPILE_DEFINITIONS
  UFBX_UBSAN UFBX_NO_FORMAT_OBJ UFBX_NO_SUBDIVISION UFBX_NO_SCENE_EVALUATION
  UFBX_NO_SKINNING_EVALUATION)
# The GPU backend reaches Vulkan through volk, which opens the loader at run time, so a machine
# without Vulkan still runs the CPU backend. Only src/render/gpu/vulkan/ includes these headers
# (tools/check_layers.py).
if(RASTERMINAL_GPU)
  add_library(rasterminal_vulkan INTERFACE)
  target_include_directories(rasterminal_vulkan SYSTEM INTERFACE
    ${CMAKE_CURRENT_SOURCE_DIR}/vendor/vulkan-headers/include
    ${CMAKE_CURRENT_SOURCE_DIR}/vendor/volk
    ${CMAKE_CURRENT_SOURCE_DIR}/vendor/vma)
  target_compile_definitions(rasterminal_vulkan INTERFACE VK_NO_PROTOTYPES)
  target_link_libraries(rasterminal_vulkan INTERFACE ${CMAKE_DL_LIBS})
  target_sources(rasterminal_c PRIVATE vendor/volk/volk.c)
  set_property(SOURCE vendor/volk/volk.c APPEND PROPERTY INCLUDE_DIRECTORIES
    ${CMAKE_CURRENT_SOURCE_DIR}/vendor/vulkan-headers/include)
  set_property(SOURCE vendor/volk/volk.c APPEND PROPERTY COMPILE_DEFINITIONS VK_NO_PROTOTYPES)
endif()
# Signed BC4 and BC5 sign-extend through plain char, which is unsigned on ARM, PowerPC and
# s390x Linux. On Windows it is signed.
set_property(SOURCE vendor/bcdec/bcdec_impl.c APPEND PROPERTY COMPILE_OPTIONS
  $<$<BOOL:${RASTERMINAL_GNU_STYLE}>:-fsigned-char>)
# The polygon triangulator decides by exact orientation signs which corners are collinear or
# touch an ear. Fast math and fused multiply-adds change those signs and admit wrong ears in
# polygons whose outlines touch themselves. The decimal parser's fast path is exact only as one
# IEEE multiplication or division, which reciprocal math would replace.
rasterminal_strict_fp(src/import/triangulate.cpp src/import/numbers.cpp)
rasterminal_debug_optimize(src/import/triangulate.cpp)
# Environment preparation gives the same bytes for any pool size. Fast math lets each inlined
# copy of a range body reassociate its sample sums differently (GCC 15 does), so the serial and
# pooled paths disagree. The BRDF table shares inline GGX sampling with the environment, and the
# linker keeps one out-of-line copy, so both files need the same flags. The spherical harmonics
# projection gives other bits out of line with fast math than inlined into environment.cpp, which
# LTO decides.
rasterminal_strict_fp(src/prep/environment.cpp src/prep/cube_map.cpp src/prep/panorama.cpp
  src/prep/brdf_table.cpp src/prep/spherical_harmonics.cpp)

# The GPU backend has a Metal implementation in macOS arm64 builds. The checks above see neither
# architecture in a universal build, which would leave its arm64 half without Metal.
set(RASTERMINAL_METAL OFF)
if(RASTERMINAL_GPU AND APPLE)
  list(LENGTH CMAKE_OSX_ARCHITECTURES architectures)
  if(architectures GREATER 1)
    message(FATAL_ERROR
      "Universal builds (CMAKE_OSX_ARCHITECTURES=${CMAKE_OSX_ARCHITECTURES}) cannot build the GPU "
      "backend, whose Metal half is arm64 only. Build each architecture separately, or pass "
      "-DRASTERMINAL_GPU=OFF.")
  endif()
  if(RASTERMINAL_TARGET_ARM64)
    set(RASTERMINAL_METAL ON)
    rasterminal_check_metallib()
  endif()
endif()
# The Metal layer is Objective-C++. CMake gives that language only CMAKE_OBJCXX_FLAGS, not the C++
# flags, so sanitizer and other flags for the whole build need both.
if(RASTERMINAL_METAL)
  enable_language(OBJCXX)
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

# Vendored C code gets the common speed flags but none of the aggressive C++ flags. ufbx needs
# exact IEEE arithmetic for animation key times, so fast math is left out. The integer codecs
# compile to identical code either way.
target_compile_options(rasterminal_c PRIVATE
  $<IF:$<BOOL:${RASTERMINAL_MSVC_STYLE}>,/w,-w>
  $<$<AND:$<NOT:$<CONFIG:Debug>>,$<BOOL:${RASTERMINAL_GNU_STYLE}>>:
    -O3;-funroll-loops;-ffunction-sections;-fdata-sections;-pipe>
  $<$<AND:$<CONFIG:Debug>,$<BOOL:${RASTERMINAL_GNU_STYLE}>>:-O0;-pipe>
  $<$<AND:$<NOT:$<CONFIG:Debug>>,$<BOOL:${RASTERMINAL_MSVC_STYLE}>>:/O2;/Gy>
  $<$<NOT:$<CONFIG:Debug>>:${RASTERMINAL_NATIVE_OPT}>)

# Warning flags
# Clang added -Wno-invalid-feature-combination in version 18. Probe it before use.
if(CMAKE_CXX_COMPILER_ID MATCHES "Clang")
  check_cxx_compiler_flag(-Wno-invalid-feature-combination RASTERMINAL_HAS_WNO_IFC)
endif()

add_library(rasterminal_warnings INTERFACE)
# Only C++ targets consume these flags.
target_compile_options(rasterminal_warnings INTERFACE
  $<$<BOOL:${RASTERMINAL_GNU_STYLE}>:
    -Wall;-Wextra;-Wpedantic;-Wshadow;-Wconversion;-Wsign-conversion;
    -Wold-style-cast;-Wcast-align;-Wunused;-Woverloaded-virtual;
    -Wnon-virtual-dtor;-Wnull-dereference;-Wdouble-promotion;
    -Wformat=2;-Wimplicit-fallthrough;-Wmisleading-indentation;-Werror;
    # A designated initializer leaves the fields it omits at their defaults on purpose: the
    # idiom for Vulkan structs and the GPU layer's descriptions.
    -Wno-missing-field-initializers>
  $<$<CXX_COMPILER_ID:GNU>:
    -Wlogical-op;-Wduplicated-cond;-Wduplicated-branches>
  # AVX10-capable hosts trigger a benign feature-promotion warning under -march=native.
  # An unknown warning option is itself fatal under -Werror, so use the probed flag.
  $<$<BOOL:${RASTERMINAL_HAS_WNO_IFC}>:-Wno-invalid-feature-combination>
  # The same cast can be meaningful on LP64 and redundant on ILP32.
  $<$<AND:$<CXX_COMPILER_ID:GNU>,$<NOT:$<BOOL:${RASTERMINAL_ILP32}>>>:-Wuseless-cast>
  $<$<BOOL:${RASTERMINAL_MSVC_STYLE}>:/W4;/WX;/permissive->
  $<$<BOOL:${RASTERMINAL_MSVC_STYLE}>:/D_CRT_SECURE_NO_WARNINGS>
  # clang-cl's /W4 is Clang's -Wall -Wextra. assimp's headers mark themselves system headers only
  # for compilers that define __GNUC__, which clang-cl does not.
  $<$<BOOL:${RASTERMINAL_MSVC_STYLE}>:-Wno-missing-field-initializers;-Wno-deprecated-copy>)

# On x86-64 Apple targets, AppleClang 17 gives a frameless function whose frame needs a stack
# probe compact unwind info that reads its frame size from the wrong bytes, and libunwind then
# crashes unwinding an exception through it. With a frame pointer it unwinds through RBP instead.
if(APPLE AND RASTERMINAL_TARGET_X86_64)
  set(RASTERMINAL_FRAME_POINTER_OPT -fno-omit-frame-pointer)
else()
  set(RASTERMINAL_FRAME_POINTER_OPT -fomit-frame-pointer)
endif()

# Release optimization flags
# Every non-Debug configuration uses the same CPU-independent speed tier. Explicit -O3
# overrides the RelWithDebInfo and MinSizeRel defaults.
# Release builds retain the compiler's hardening defaults. Any exception requires a repeatable
# end-to-end benchmark and a documented security tradeoff.
# RTTI stays on: under -fno-rtti Clang gives each catch of a standard type its own hidden
# type_info, which libc++ on Apple arm64 compares by address, so exceptions libc++ throws itself
# (bad_alloc, length_error) miss `catch (const std::exception &)`.
set(RASTERMINAL_RELEASE_OPTS
  $<$<AND:$<NOT:$<CONFIG:Debug>>,$<BOOL:${RASTERMINAL_GNU_STYLE}>>:
    -O3;-funroll-loops;-ffast-math;-fno-finite-math-only;
    -ffunction-sections;-fdata-sections;
    ${RASTERMINAL_FRAME_POINTER_OPT};-fstrict-aliasing;
    -fmerge-all-constants;-fvisibility=hidden;-fvisibility-inlines-hidden;-pipe>
  # 64-bit Windows exceptions are SEH, which reads the unwind tables. Without them GCC falls back
  # to setjmp/longjmp exceptions, which the MinGW and Cygwin runtimes do not provide.
  $<$<AND:$<NOT:$<CONFIG:Debug>>,$<BOOL:${RASTERMINAL_GNU_STYLE}>,$<NOT:$<PLATFORM_ID:Windows,CYGWIN,MSYS>>>:
    -fno-asynchronous-unwind-tables>
  $<$<AND:$<NOT:$<CONFIG:Debug>>,$<CXX_COMPILER_ID:GNU>>:
    -fno-semantic-interposition;
    -fgcse-sm;-fgcse-las;-fipa-pta;-Wno-alloc-size-larger-than>
  # On Power10, GCC 15 leaves the relocation off the jump of a tail call without a PLT. The linker then
  # removes the load of the address and keeps the jump.
  $<$<AND:$<NOT:$<CONFIG:Debug>>,$<CXX_COMPILER_ID:GNU>,$<NOT:$<BOOL:${RASTERMINAL_TARGET_POWER}>>>:-fno-plt>
  # In RISC-V functions that keep vectors on the stack, GCC 15 can load the address of a tail call into
  # the register it then restores the stack pointer with.
  $<$<AND:$<NOT:$<CONFIG:Debug>>,$<CXX_COMPILER_ID:GNU>,$<BOOL:${RASTERMINAL_TARGET_RISCV}>>:-fno-optimize-sibling-calls>
  # Clang's fast math also lets the optimizer treat subnormals as zero, which holds only when
  # crtfastmath.o flushes them at run time. The link step leaves it out (see below), so the
  # optimizer keeps IEEE subnormals too.
  $<$<AND:$<NOT:$<CONFIG:Debug>>,$<AND:$<CXX_COMPILER_ID:Clang,AppleClang>,$<BOOL:${RASTERMINAL_GNU_STYLE}>>>:-fdenormal-fp-math=ieee>
  $<$<AND:$<NOT:$<CONFIG:Debug>>,$<BOOL:${RASTERMINAL_MSVC_STYLE}>>:/O2;/fp:fast;/GR-;/Gy>
  # clang-cl's /fp:fast is Clang's fast math, which assumes no infinity or NaN. These opt out of
  # that, and of treating subnormals as zero, as the GNU-style options above do.
  $<$<AND:$<NOT:$<CONFIG:Debug>>,$<BOOL:${RASTERMINAL_MSVC_STYLE}>>:/clang:-fno-finite-math-only;/clang:-fdenormal-fp-math=ieee>
  # Portable builds omit the machine-specific tier.
  $<$<NOT:$<CONFIG:Debug>>:${RASTERMINAL_NATIVE_OPT}>
  $<$<AND:$<CONFIG:Debug>,$<BOOL:${RASTERMINAL_GNU_STYLE}>>:-O0>)

add_library(rasterminal_release_opts INTERFACE)
target_compile_options(rasterminal_release_opts INTERFACE ${RASTERMINAL_RELEASE_OPTS})

# Drop unused sections, especially from the non-LTO decoder objects.
set(RASTERMINAL_GC_LINK_OPTS
  $<$<AND:$<NOT:$<CONFIG:Debug>>,$<BOOL:${RASTERMINAL_GNU_STYLE}>,$<NOT:$<PLATFORM_ID:Darwin>>>:-Wl,--gc-sections>
  $<$<AND:$<NOT:$<CONFIG:Debug>>,$<PLATFORM_ID:Darwin>>:-Wl,-dead_strip>
  $<$<AND:$<NOT:$<CONFIG:Debug>>,$<BOOL:${RASTERMINAL_MSVC_STYLE}>>:/OPT:REF;/OPT:ICF>)

# LTO performs code generation at link time, so the optimization tier must reach the linker.
# Clang warns about compile-only members there; suppress that warning at link time.
set(RASTERMINAL_LTO_LINK_OPTS
  $<$<AND:$<NOT:$<CONFIG:Debug>>,$<AND:$<CXX_COMPILER_ID:Clang,AppleClang>,$<BOOL:${RASTERMINAL_GNU_STYLE}>>>:-Wno-unused-command-line-argument>)
# Fast math is the exception. Each object, LTO included, keeps it from compilation, and at link
# time the flag only adds crtfastmath.o, startup code that makes every thread flush subnormals to
# zero. Loaders need subnormals: ufbx samples a stepped key one double past its time. MSVC-style
# linkers take none of the compile options: lld-link reads each as an input file.
set(RASTERMINAL_RELEASE_LINK_OPTS)
if(RASTERMINAL_GNU_STYLE)
  set(RASTERMINAL_RELEASE_LINK_OPTS ${RASTERMINAL_RELEASE_OPTS})
  list(REMOVE_ITEM RASTERMINAL_RELEASE_LINK_OPTS -ffast-math)
endif()
target_link_options(rasterminal_release_opts INTERFACE
  ${RASTERMINAL_GC_LINK_OPTS} ${RASTERMINAL_RELEASE_LINK_OPTS} ${RASTERMINAL_LTO_LINK_OPTS})

include(CheckIPOSupported)
check_ipo_supported(RESULT ipo_ok OUTPUT ipo_msg)
if(NOT ipo_ok)
  message(STATUS "IPO/LTO not supported: ${ipo_msg}")
endif()

# Windows binaries embed a manifest that sets the process code page to UTF-8 and opts into long
# paths. CMake merges .manifest sources only with MSVC-style linkers, so MinGW compiles a resource
# script instead.
set(RASTERMINAL_WINDOWS_MANIFEST "")
if(MINGW)
  set(RASTERMINAL_WINDOWS_MANIFEST src/platform/rasterminal.rc)
  # Dependency scanning follows only #include, not files named in resource statements.
  set_source_files_properties(src/platform/rasterminal.rc PROPERTIES
    OBJECT_DEPENDS ${PROJECT_SOURCE_DIR}/src/platform/rasterminal.manifest)
elseif(WIN32)
  set(RASTERMINAL_WINDOWS_MANIFEST src/platform/rasterminal.manifest)
endif()

function(rasterminal_enable_ipo target)
  if(ipo_ok)
    set_property(TARGET ${target} PROPERTY INTERPROCEDURAL_OPTIMIZATION_RELEASE TRUE)
    set_property(TARGET ${target} PROPERTY INTERPROCEDURAL_OPTIMIZATION_RELWITHDEBINFO TRUE)
    set_property(TARGET ${target} PROPERTY INTERPROCEDURAL_OPTIMIZATION_MINSIZEREL TRUE)
  endif()
endfunction()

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
include(CMakePushCheckState)
cmake_push_check_state()
if(NOT CMAKE_BUILD_TYPE STREQUAL "Debug")
  string(APPEND CMAKE_REQUIRED_FLAGS " ${RASTERMINAL_NATIVE_OPT}")
endif()
# IBM Z compiles vector code from z14 on, and only with this flag, which changes how vectors pass
# between functions, so every file that sees Highway's types needs it.
set(RASTERMINAL_HWY_OPTS "")
if(RASTERMINAL_TARGET_S390X)
  check_cxx_source_compiles("#if __ARCH__ < 12\n#error\n#endif\nint main() { return 0; }" RASTERMINAL_TARGET_Z14)
  check_cxx_source_compiles("#if __ARCH__ < 13\n#error\n#endif\nint main() { return 0; }" RASTERMINAL_TARGET_Z15)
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
  set(CMAKE_REQUIRED_INCLUDES ${CMAKE_CURRENT_SOURCE_DIR}/vendor/highway)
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

# Highway's run-time half. Everything that includes a Highway header links it, so all of them agree
# on the levels. For C++ alone: MinGW's resource compiler passes definitions through a shell, which
# stops at the mask's `|`.
add_library(rasterminal_hwy STATIC
  vendor/highway/hwy/abort.cc vendor/highway/hwy/per_target.cc vendor/highway/hwy/targets.cc)
target_include_directories(rasterminal_hwy SYSTEM PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/vendor/highway)
target_compile_definitions(rasterminal_hwy PUBLIC "$<$<COMPILE_LANGUAGE:CXX>:${RASTERMINAL_HWY_DEFS}>")
target_compile_options(rasterminal_hwy PUBLIC "$<$<COMPILE_LANGUAGE:CXX>:${RASTERMINAL_HWY_OPTS}>")
target_link_libraries(rasterminal_hwy PRIVATE rasterminal_release_opts)

# Alpine's GCC fortifies by default through fortify-headers, whose checked libc wrappers are
# always_inline functions. Through them a memcpy of a SIMD vector keeps GCC from holding the vector
# in registers, and an LTO link cannot inline them where libstdc++ calls them (vsnprintf in
# std::to_string). The headers act only in optimized code.
cmake_push_check_state(RESET)
set(CMAKE_REQUIRED_FLAGS -O2)
check_cxx_source_compiles(
  "#include <cstring>\n#ifndef _FORTIFY_HEADERS_H\n#error\n#endif\nint main() { return 0; }"
  RASTERMINAL_FORTIFY_HEADERS)
cmake_pop_check_state()

# Per-ISA objects take the release options without fast math and with contraction off. Within a
# level, the wide and the scalar evaluation of a shared formula must give identical bits, and
# reassociation, reciprocal rewrites or fused multiply-adds would be applied to the scalar code and
# the vector code differently. -fno-math-errno changes no result and keeps sqrt inline. They throw
# nothing, and without exceptions they carry no personality or terminate helpers, so every weak
# symbol in them is their own code (tools/check_isa_objects.py). -Wno-psabi: 256-bit vector
# arguments change the calling convention without AVX, but those functions are called only from
# the same object. Debug builds optimize them too: Highway's wrappers and ours are several calls
# deep, and without inlining the tests take three times as long.
set(RASTERMINAL_ISA_OPTS ${RASTERMINAL_RELEASE_OPTS})
list(REMOVE_ITEM RASTERMINAL_ISA_OPTS -ffast-math /fp:fast)
list(APPEND RASTERMINAL_ISA_OPTS
  ${RASTERMINAL_STRICT_FP}
  $<$<BOOL:${RASTERMINAL_GNU_STYLE}>:-fno-math-errno;-fno-exceptions;-Wno-psabi>
  $<$<BOOL:${RASTERMINAL_FORTIFY_HEADERS}>:-U_FORTIFY_SOURCE>
  $<$<AND:$<CONFIG:Debug>,$<BOOL:${RASTERMINAL_GNU_STYLE}>>:-O1>
  $<$<AND:$<CONFIG:Debug>,$<BOOL:${RASTERMINAL_MSVC_STYLE}>>:/Ob2;/clang:-O1>)

# ASan makes these functions so large that GCC spends most of their compile time in regional register
# allocation, points-to analysis and variable tracking. Without them the checks and the tests' speed
# stay the same, and a debugger shows fewer of these files' variables.
if(CMAKE_CXX_COMPILER_ID STREQUAL "GNU" AND CMAKE_CXX_FLAGS MATCHES "-fsanitize=[^ ]*address")
  list(APPEND RASTERMINAL_ISA_OPTS $<$<CONFIG:Debug>:-fira-region=one;-fno-tree-pta;-fno-var-tracking>)
endif()

# GCC 15 fuses the multiply-adds it vectorizes for RISC-V in spite of -ffp-contract=off, and negates a
# masked float as an integer.
if(CMAKE_CXX_COMPILER_ID STREQUAL "GNU" AND RASTERMINAL_TARGET_RISCV)
  list(APPEND RASTERMINAL_ISA_OPTS -fno-tree-vectorize -fno-tree-slp-vectorize)
endif()

# rasterminal_cpu_isa(<target> SOURCES <file>...)
#
# Compiles per-ISA sources (src/render/cpu/simd/begin.h) into an object library <target>_isa and adds
# its objects to <target>. They stay out of LTO so the leak check reads machine code; dispatch reaches
# them through function pointers, which LTO could not inline anyway.
function(rasterminal_cpu_isa target)
  cmake_parse_arguments(PARSE_ARGV 1 I "" "" "SOURCES")
  set(lib ${target}_isa)
  add_library(${lib} OBJECT ${I_SOURCES})
  target_include_directories(${lib} PRIVATE ${PROJECT_SOURCE_DIR})
  target_compile_options(${lib} PRIVATE ${RASTERMINAL_ISA_OPTS})
  target_link_libraries(${lib} PRIVATE rasterminal_warnings rasterminal_hwy)
  rasterminal_disable_ipo(${lib})
  target_sources(${target} PRIVATE $<TARGET_OBJECTS:${lib}>)
  target_link_libraries(${target} PRIVATE rasterminal_hwy)
endfunction()

# meshoptimizer serves import (glTF meshopt decoding) and prep (vertex cache order), so it is one
# library both link rather than a source of either module.
add_library(rasterminal_meshoptimizer STATIC vendor/meshoptimizer/meshoptimizer_impl.cpp)
target_include_directories(rasterminal_meshoptimizer SYSTEM PUBLIC
  ${CMAKE_CURRENT_SOURCE_DIR}/vendor/meshoptimizer/src)
if(RASTERMINAL_MSVC_STYLE AND RASTERMINAL_TARGET_ARM64)
  target_include_directories(rasterminal_meshoptimizer SYSTEM BEFORE PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/vendor/meshoptimizer/clang_cl_arm64)
endif()
target_link_libraries(rasterminal_meshoptimizer PRIVATE rasterminal_warnings rasterminal_release_opts)
rasterminal_enable_ipo(rasterminal_meshoptimizer)

# Modules, one per directory under src/. Each is a library that links only the modules it may
# use, so a wrong dependency fails to link; tools/check_layers.py checks includes against the same
# USES lists, since header-only use links nothing. A module without sources yet is an interface
# library and becomes static when its first source lands.
function(rasterminal_module name)
  cmake_parse_arguments(PARSE_ARGV 1 M "" "" "SOURCES;USES;LIBS")
  set(target rasterminal_${name})
  list(TRANSFORM M_USES PREPEND rasterminal_)
  if(M_SOURCES)
    add_library(${target} STATIC ${M_SOURCES})
    target_include_directories(${target} PUBLIC ${PROJECT_SOURCE_DIR})
    target_link_libraries(${target}
      PUBLIC ${M_USES} ${M_LIBS}
      PRIVATE rasterminal_warnings rasterminal_release_opts)
    rasterminal_enable_ipo(${target})
  else()
    add_library(${target} INTERFACE)
    target_include_directories(${target} INTERFACE ${PROJECT_SOURCE_DIR})
    target_link_libraries(${target} INTERFACE ${M_USES} ${M_LIBS})
  endif()
endfunction()

rasterminal_module(math)
rasterminal_module(platform
  SOURCES src/platform/thread_pool.cpp src/platform/config_path.cpp src/platform/memory.cpp
    src/platform/limits.cpp
    src/platform/stack_thread.cpp
  USES math
  LIBS rasterminal_threads ${RASTERMINAL_SHM_LIB} ${RASTERMINAL_FOLDER_LIBS})
rasterminal_module(scene
  SOURCES src/scene/validate.cpp
  USES math)
rasterminal_module(import
  SOURCES
    src/import/resources.cpp
    src/import/triangulate.cpp
    src/import/numbers.cpp
    src/import/registry.cpp
    src/import/import.cpp
    src/import/images.cpp
    src/import/formats/obj.cpp
    src/import/formats/obj_reader.cpp
    src/import/formats/obj_text.cpp
    src/import/formats/mtl_reader.cpp
    src/import/formats/ply.cpp
    src/import/formats/stl.cpp
    src/import/formats/ply_reader.cpp
    src/import/formats/gltf_document.cpp
    src/import/formats/gltf_accessors.cpp
    src/import/formats/gltf_validate.cpp
    src/import/formats/gltf_meshopt.cpp
    src/import/formats/gltf.cpp
    src/import/formats/gltf_geometry.cpp
    src/import/formats/gltf_materials.cpp
    src/import/formats/gltf_objects.cpp
    src/import/formats/gltf_animation.cpp
    src/import/formats/gltf_json.cpp
    src/import/formats/gltf_extensions.cpp
    src/import/formats/fbx.cpp
    src/import/formats/fbx_props.cpp
    src/import/formats/fbx_geometry.cpp
    src/import/formats/fbx_materials.cpp
    src/import/formats/fbx_deformers.cpp
    src/import/formats/fbx_objects.cpp
    src/import/formats/fbx_animation.cpp
    src/import/formats/assimp_scan.cpp
    src/import/formats/assimp_prechecks.cpp
    src/import/formats/assimp_3mf_scan.cpp
    src/import/formats/assimp_ac3d_scan.cpp
    src/import/formats/assimp_amf_scan.cpp
    src/import/formats/assimp_collada_scan.cpp
    src/import/formats/assimp_ifc_scan.cpp
    src/import/formats/assimp_off_scan.cpp
    src/import/formats/assimp_ogex_scan.cpp
    src/import/formats/assimp_x3d_scan.cpp
    src/import/formats/assimp.cpp
    src/import/formats/assimp_geometry.cpp
    src/import/formats/assimp_materials.cpp
    src/import/formats/assimp_objects.cpp
    src/import/formats/assimp_animation.cpp
    src/import/decode/draco.cpp
    src/import/decode/ktx2.cpp
    src/import/decode/webp.cpp
    src/import/decode/image_decode.cpp
    src/import/decode/dds.cpp
    src/import/decode/exr.cpp
    src/import/environment.cpp
    vendor/draco/draco_impl.cpp
    vendor/basisu/basisu_impl.cpp
    vendor/tinyexr/tinyexr_impl.cpp
  USES scene platform math
  LIBS assimp::assimp rasterminal_vendor rasterminal_c rasterminal_meshoptimizer)
rasterminal_module(prep
  SOURCES
    src/prep/materials.cpp
    src/prep/geometry.cpp
    src/prep/mikktspace.cpp
    src/prep/texture_mips.cpp
    src/prep/textures.cpp
    src/prep/cube_map.cpp
    src/prep/panorama.cpp
    src/prep/spherical_harmonics.cpp
    src/prep/environment.cpp
    src/prep/brdf_table.cpp
    src/prep/prepare.cpp
  USES scene platform math
  LIBS rasterminal_meshoptimizer)
rasterminal_debug_optimize(
  src/prep/cube_map.cpp src/prep/panorama.cpp src/prep/spherical_harmonics.cpp src/prep/environment.cpp
  src/prep/brdf_table.cpp)
# The default environment, read by src/import/environment.cpp.
rasterminal_embed(rasterminal_import NAME assets NAMESPACE assets
  ITEMS "default_environment_hdr|${PROJECT_SOURCE_DIR}/assets/studio_kontrast_04_1k.hdr|u8")
# Only src/prep/mikktspace.cpp includes the MikkTSpace port.
target_include_directories(rasterminal_prep SYSTEM PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/vendor/mikktspace)
rasterminal_module(frame
  SOURCES
    src/frame/animation.cpp
    src/frame/deform.cpp
    src/frame/hierarchy.cpp
    src/frame/runtime.cpp
    src/frame/shadows.cpp
  USES prep scene platform math)
set(RASTERMINAL_RENDER_SOURCES
  src/render/ao.cpp
  src/render/backdrop.cpp
  src/render/background.cpp
  src/render/queries.cpp
  src/render/styles.cpp
  src/render/cpu/levels.cpp
  src/render/cpu/frame/cpu_backend.cpp
  src/render/cpu/frame/frame_plan.cpp
  src/render/cpu/frame/matcap.cpp
  src/render/cpu/frame/scratch.cpp
  src/render/cpu/frame/targets.cpp
  src/render/cpu/frame/tile_runner.cpp
  src/render/cpu/front/front_end.cpp
  src/render/cpu/front/shadows.cpp
  src/render/cpu/scene/programs.cpp
  src/render/cpu/scene/shade_inputs.cpp
  src/render/cpu/scene/streams.cpp
  src/render/gpu/gpu_backend.cpp)
set(RASTERMINAL_RENDER_LIBS "")
if(RASTERMINAL_GPU)
  list(APPEND RASTERMINAL_RENDER_SOURCES
    src/render/gpu/vulkan/vma.cpp
    src/render/gpu/vulkan/instance.cpp
    src/render/gpu/vulkan/physical.cpp
    src/render/gpu/vulkan/barriers.cpp
    src/render/gpu/vulkan/device.cpp
    src/render/gpu/vulkan/passes.cpp
    src/render/gpu/vulkan/pipelines.cpp
    src/render/gpu/ao.cpp
    src/render/gpu/environments.cpp
    src/render/gpu/post.cpp
    src/render/gpu/refraction.cpp
    src/render/gpu/scene_geometry.cpp
    src/render/gpu/scene_materials.cpp
    src/render/gpu/memory_plan.cpp
    src/render/gpu/selection.cpp
    src/render/gpu/shading.cpp
    src/render/gpu/shadows.cpp
    src/render/gpu/transparency.cpp
    src/render/gpu/visibility.cpp
    src/render/gpu/wire_lines.cpp)
  list(APPEND RASTERMINAL_RENDER_LIBS rasterminal_vulkan rasterminal_c)
  if(RASTERMINAL_METAL)
    list(APPEND RASTERMINAL_RENDER_SOURCES
      src/render/gpu/metal/device.mm
      src/render/gpu/metal/formats.mm
      src/render/gpu/metal/passes.mm
      src/render/gpu/metal/pipelines.mm)
    list(APPEND RASTERMINAL_RENDER_LIBS "-framework Metal" "-framework Foundation")
  else()
    list(APPEND RASTERMINAL_RENDER_SOURCES src/render/gpu/metal/stub.cpp)
  endif()
  # VMA's implementation is vendored code: its warnings are not ours.
  set_source_files_properties(src/render/gpu/vulkan/vma.cpp
    PROPERTIES COMPILE_OPTIONS "$<IF:$<BOOL:${RASTERMINAL_MSVC_STYLE}>,/w,-w>")
  # Without it, create_gpu_backend reports that the build has no GPU backend.
  set_property(SOURCE src/render/gpu/gpu_backend.cpp APPEND PROPERTY COMPILE_DEFINITIONS RASTERMINAL_GPU)
endif()
rasterminal_module(render
  SOURCES ${RASTERMINAL_RENDER_SOURCES}
  USES frame prep scene platform math
  LIBS ${RASTERMINAL_RENDER_LIBS})
# CMake has no property for automatic reference counting.
target_compile_options(rasterminal_render PRIVATE $<$<COMPILE_LANGUAGE:OBJCXX>:-fobjc-arc>)
# The dithering noise, which each backend keeps its own copy of.
rasterminal_embed(rasterminal_render NAME assets NAMESPACE assets
  ITEMS "blue_noise_rgba|${PROJECT_SOURCE_DIR}/assets/blue_noise_64_rgba.bin|u8")
rasterminal_cpu_isa(rasterminal_render SOURCES
  src/render/cpu/kernels_isa.cpp
  src/render/cpu/ao/ao_isa.cpp
  src/render/cpu/post/composite_isa.cpp
  src/render/cpu/post/post_isa.cpp
  src/render/cpu/raster/raster_isa.cpp
  src/render/cpu/setup/setup_isa.cpp
  src/render/cpu/shade/fragments_isa.cpp
  src/render/cpu/shade/pbr_isa.cpp
  src/render/cpu/shade/styles_isa.cpp
  src/render/cpu/shade/views_isa.cpp
  src/render/cpu/transparency/refraction_isa.cpp
  src/render/cpu/transparency/resolve_isa.cpp)
# The front end's clip matrices and the ground's corners feed the snapped vertices, which must not
# depend on the build's math flags. Outside LTO, since GCC's would inline the files' functions into
# fast-math callers and contract them there.
rasterminal_strict_fp(src/render/cpu/front/front_end.cpp src/render/cpu/scene/streams.cpp NO_LTO)
# The shared shading math compiles as Slang too; its C++ half is in kernels_isa.cpp.
if(RASTERMINAL_GPU)
  rasterminal_check_shaders(rasterminal_render SHADERS shared_math_check.slang evaluate compute)
  # The bindless table is one array of sampled images holding flat and cube textures, so shaders
  # declare it once per texture kind at the same binding, which Vulkan allows for one descriptor
  # type and slangc warns about (39001).
  list(APPEND RASTERMINAL_SLANGC_FLAGS -warnings-disable 39001)
  # post_transparent's variants are the supersample factors 1 to gpu::MAX_SUPERSAMPLE
  # (src/render/gpu/post.h); the list follows that constant.
  rasterminal_embed_shaders(rasterminal_render NAMESPACE shaders
    VARIANT post_transparent 0 FIXED_SUPERSAMPLE 1 2 3 4
    SHADERS
      ao_prepass ao.slang ao_prepass compute
      ao_main ao.slang ao_main compute
      ao_denoise ao.slang ao_denoise compute
      shade shade.slang shade compute
      matcap_fill matcap.slang matcap_fill compute
      post post.slang post compute
      post_transparent post.slang post_transparent compute
      fxaa fxaa.slang fxaa compute
      backdrop_resolve refraction.slang backdrop_resolve compute
      backdrop_mip refraction.slang backdrop_mip compute
      visibility_vertex visibility.slang visibility_vertex vertex
      visibility_vertex_pulled visibility.slang visibility_vertex_pulled vertex
      visibility_fragment visibility.slang visibility_fragment fragment
      visibility_fragment_pulled visibility.slang visibility_fragment_pulled fragment
      visibility_masked visibility.slang visibility_masked fragment
      visibility_masked_pulled visibility.slang visibility_masked_pulled fragment
      visibility_points visibility.slang visibility_points vertex
      visibility_lines visibility.slang visibility_lines vertex
      visibility_impostor visibility.slang visibility_impostor fragment
      visibility_circle visibility.slang visibility_circle fragment
      visibility_sphere visibility.slang visibility_sphere fragment
      visibility_ground visibility.slang visibility_ground vertex
      visibility_ground_pulled visibility.slang visibility_ground_pulled vertex
      visibility_probe visibility.slang visibility_probe compute
      shadow_map_vertex visibility.slang shadow_map_vertex vertex
      shadow_map_vertex_pulled visibility.slang shadow_map_vertex_pulled vertex
      shadow_map_masked visibility.slang shadow_map_masked fragment
      shadow_map_masked_pulled visibility.slang shadow_map_masked_pulled fragment
      transparent_fragment transparent.slang transparent_fragment fragment
      transparent_fragment_pulled transparent.slang transparent_fragment_pulled fragment
      wire_vertex wire_lines.slang wire_vertex vertex
      wire_count wire_lines.slang wire_count compute
      wire_write wire_lines.slang wire_write compute
      wire_fragment wire_lines.slang wire_fragment fragment)
endif()
rasterminal_module(terminal
  SOURCES
    src/terminal/color.cpp
    src/terminal/graphics.cpp
    src/terminal/input_reader.cpp
    src/terminal/kitty_query.cpp
    src/terminal/session.cpp
    src/terminal/viewport.cpp
  USES platform math
  LIBS rasterminal_vendor rasterminal_c)
rasterminal_module(output
  SOURCES
    src/output/blocks/blocks.cpp
    src/output/kitty/kitty.cpp
    src/output/kitty/kitty_presenter.cpp
    src/output/png/png.cpp
    src/output/protocol.cpp
    src/output/sixel/sixel.cpp
    src/output/sixel/sixel_palette.cpp
    src/output/sixel/sixel_presenter.cpp
  USES terminal platform math
  LIBS rasterminal_vendor rasterminal_c)
rasterminal_debug_optimize(src/output/sixel/sixel_palette.cpp)
rasterminal_module(ui
  SOURCES
    src/ui/help.cpp
    src/ui/hud.cpp
    src/ui/terminal_cells.cpp
  USES terminal platform math)
rasterminal_module(input
  SOURCES
    src/input/bindings.cpp
    src/input/mapper.cpp
  USES terminal platform math)
rasterminal_module(viewer
  SOURCES
    src/viewer/options.cpp
    src/viewer/command_line.cpp
    src/viewer/config.cpp
    src/viewer/filename_template.cpp
    src/viewer/files.cpp
    src/viewer/formats.cpp
    src/viewer/info.cpp
    src/viewer/hud_content.cpp
    src/viewer/launch.cpp
    src/viewer/state.cpp
  USES ui terminal frame prep import scene platform math)

# GCC LTO loses Draco's per-file suppression during link-time recompilation. Keep the
# suppression on the link step so project compilation still checks -Wmaybe-uninitialized.
set(RASTERMINAL_EXE_LINK_OPTS
  $<$<AND:$<NOT:$<CONFIG:Debug>>,$<CXX_COMPILER_ID:GNU>>:-Wno-maybe-uninitialized>)
# A 32-bit Windows process gets 4 GiB of address space under WOW64 instead of 2 GiB.
if(WIN32 AND CMAKE_SIZEOF_VOID_P EQUAL 4 AND RASTERMINAL_MSVC_STYLE)
  list(APPEND RASTERMINAL_EXE_LINK_OPTS /LARGEADDRESSAWARE)
elseif(WIN32 AND CMAKE_SIZEOF_VOID_P EQUAL 4)
  list(APPEND RASTERMINAL_EXE_LINK_OPTS -Wl,--large-address-aware)
endif()

# The app module without main, which the viewer and the tests share.
rasterminal_module(app
  SOURCES
    src/app/terminal/bindings.cpp
    src/app/terminal/help.cpp
    src/app/terminal/progress_line.cpp
    src/app/terminal/gpu_messages.cpp
    src/app/terminal/supersample.cpp
    src/app/terminal/startup.cpp
    src/app/terminal/launch.cpp
    src/app/terminal/headless.cpp
    src/app/terminal/bench.cpp
    src/app/terminal/fps_counter.cpp
    src/app/terminal/pacing.cpp
    src/app/terminal/interactive.cpp
  USES viewer input ui output render terminal frame prep import scene platform math)
add_executable(rasterminal
  src/app/terminal/main.cpp
  ${RASTERMINAL_WINDOWS_MANIFEST})
target_link_libraries(rasterminal PRIVATE
  rasterminal_app
  rasterminal_warnings
  rasterminal_release_opts)
target_link_options(rasterminal PRIVATE
  ${RASTERMINAL_EXE_LINK_OPTS}
  $<$<AND:$<BOOL:${RASTERMINAL_STATIC_LIBSTDCXX}>,$<AND:$<CXX_COMPILER_ID:GNU,Clang>,$<BOOL:${RASTERMINAL_GNU_STYLE}>>,$<NOT:$<PLATFORM_ID:Darwin>>>:-static-libstdc++;-static-libgcc>)
rasterminal_enable_ipo(rasterminal)

# Test binary
if(RASTERMINAL_BUILD_TESTS)
  # Test sources add stack protection and, outside fortify-headers, fortified libc calls; the
  # modules they link keep the release options.
  set(RASTERMINAL_TEST_OPTS
    $<$<AND:$<NOT:$<CONFIG:Debug>>,$<BOOL:${RASTERMINAL_GNU_STYLE}>>:
      -O3;-funroll-loops;-ffast-math;-fno-finite-math-only;
      -ffunction-sections;-fdata-sections;
      ${RASTERMINAL_FRAME_POINTER_OPT};-fstrict-aliasing;
      -fstack-protector-strong;-pipe>
    $<$<AND:$<NOT:$<CONFIG:Debug>>,$<BOOL:${RASTERMINAL_GNU_STYLE}>,$<NOT:$<BOOL:${RASTERMINAL_FORTIFY_HEADERS}>>>:-D_FORTIFY_SOURCE=2>
    $<$<BOOL:${RASTERMINAL_FORTIFY_HEADERS}>:-U_FORTIFY_SOURCE>
    # Keeps Clang's optimizer on IEEE subnormals, as in the release options.
    $<$<AND:$<NOT:$<CONFIG:Debug>>,$<AND:$<CXX_COMPILER_ID:Clang,AppleClang>,$<BOOL:${RASTERMINAL_GNU_STYLE}>>>:-fdenormal-fp-math=ieee>
    $<$<AND:$<NOT:$<CONFIG:Debug>>,$<BOOL:${RASTERMINAL_MSVC_STYLE}>>:/O2;/fp:fast;/GS;/Gy>
    # As in the release options: clang-cl's fast math would otherwise assume no infinity or NaN.
    $<$<AND:$<NOT:$<CONFIG:Debug>>,$<BOOL:${RASTERMINAL_MSVC_STYLE}>>:/clang:-fno-finite-math-only;/clang:-fdenormal-fp-math=ieee>
    $<$<NOT:$<CONFIG:Debug>>:${RASTERMINAL_NATIVE_OPT}>
    $<$<AND:$<CONFIG:Debug>,$<BOOL:${RASTERMINAL_GNU_STYLE}>>:-O0>)

  add_library(rasterminal_test_opts INTERFACE)
  target_compile_options(rasterminal_test_opts INTERFACE ${RASTERMINAL_TEST_OPTS})
  set(RASTERMINAL_TEST_LINK_OPTS)
  if(RASTERMINAL_GNU_STYLE)
    set(RASTERMINAL_TEST_LINK_OPTS ${RASTERMINAL_TEST_OPTS})
    list(REMOVE_ITEM RASTERMINAL_TEST_LINK_OPTS -ffast-math)
  endif()
  target_link_options(rasterminal_test_opts INTERFACE
    ${RASTERMINAL_GC_LINK_OPTS} ${RASTERMINAL_TEST_LINK_OPTS} ${RASTERMINAL_LTO_LINK_OPTS})

  add_executable(rasterminal_tests EXCLUDE_FROM_ALL
    tests/allocations.cpp
    tests/guarded_array.cpp
    tests/test.cpp
    tests/test_main.cpp
    tests/test_assertions.cpp
    tests/platform/test_console.cpp
    tests/platform/test_terminal_session.cpp
    tests/platform/test_file.cpp
    tests/terminal/test_input_reader.cpp
    tests/platform/test_limits.cpp
    tests/platform/test_thread_pool.cpp
    tests/platform/test_stack_thread.cpp
    tests/platform/test_expected.cpp
    tests/platform/test_progress.cpp
    tests/platform/test_float_mode.cpp
    tests/platform/test_config_path.cpp
    tests/terminal/test_color.cpp
    tests/terminal/test_graphics.cpp
    tests/terminal/test_input.cpp
    tests/terminal/test_input_kitty.cpp
    tests/terminal/test_input_mouse.cpp
    tests/terminal/test_session.cpp
    tests/terminal/test_text.cpp
    tests/terminal/test_viewport.cpp
    tests/ui/test_help.cpp
    tests/ui/test_hud.cpp
    tests/ui/test_terminal_cells.cpp
    tests/output/test_blocks.cpp
    tests/output/test_kitty.cpp
    tests/output/test_kitty_encoder.cpp
    tests/output/test_png.cpp
    tests/output/test_protocol.cpp
    tests/output/test_sixel.cpp
    tests/output/test_sixel_encoder.cpp
    tests/output/test_sixel_palette.cpp
    tests/import/test_byte_reader.cpp
    tests/import/test_resources.cpp
    tests/import/test_import.cpp
    tests/import/test_triangulate.cpp
    tests/import/test_numbers.cpp
    tests/import/test_images.cpp
    tests/import/test_image_decode.cpp
    tests/import/test_dds.cpp
    tests/import/test_exr.cpp
    tests/import/test_fixtures.cpp
    tests/import/test_model_paths.cpp
    tests/import/test_format_stl.cpp
    tests/import/test_ply_reader.cpp
    tests/import/test_format_ply.cpp
    tests/import/test_obj_reader.cpp
    tests/import/test_mtl_reader.cpp
    tests/import/test_format_obj.cpp
    tests/import/test_gltf_document.cpp
    tests/import/test_gltf_accessors.cpp
    tests/import/test_gltf_validate.cpp
    tests/import/test_gltf_meshopt.cpp
    tests/import/test_draco.cpp
    tests/import/test_format_gltf.cpp
    tests/import/test_gltf_json.cpp
    tests/import/test_format_fbx.cpp
    tests/import/test_assimp_prechecks.cpp
    tests/import/test_assimp_scans.cpp
    tests/import/test_format_assimp.cpp
    tests/scene/test_validate.cpp
    tests/import/test_ktx2.cpp
    tests/import/test_webp.cpp
    tests/math/test_fastmath.cpp
    tests/math/test_linalg.cpp
    tests/math/test_dlinalg.cpp
    tests/math/test_bounds.cpp
    tests/math/test_projection.cpp
    tests/math/test_camera.cpp
    tests/prep/test_material.cpp
    tests/prep/test_materials.cpp
    tests/prep/test_geometry.cpp
    tests/prep/test_textures.cpp
    tests/prep/test_environment.cpp
    tests/prep/test_prepare.cpp
    tests/frame/test_animation.cpp
    tests/frame/test_deform.cpp
    tests/frame/test_runtime.cpp
    tests/frame/test_shadows.cpp
    tests/render/test_ao.cpp
    tests/render/test_interfaces.cpp
    tests/render/test_backends.cpp
    tests/render/test_cpu_aa.cpp
    tests/render/test_cpu_ao.cpp
    tests/render/test_cpu_deformed.cpp
    tests/render/test_cpu_frame.cpp
    tests/render/test_cpu_material_layers.cpp
    tests/render/test_cpu_overlay.cpp
    tests/render/test_cpu_points_lines.cpp
    tests/render/test_cpu_refraction.cpp
    tests/render/test_cpu_shading.cpp
    tests/render/test_cpu_shadows.cpp
    tests/render/test_cpu_styles.cpp
    tests/render/test_cpu_transparency.cpp
    tests/render/test_cpu_visibility.cpp
    tests/render/cpu/test_frame_plan.cpp
    tests/render/test_queries.cpp
    tests/render/test_styles.cpp
    tests/render/test_texture_sampling.cpp
    tests/render/cpu/reference_front_end.cpp
    tests/render/cpu/test_backdrop.cpp
    tests/render/cpu/test_programs.cpp
    tests/render/cpu/test_runs.cpp
    tests/render/cpu/test_levels.cpp
    tests/render/cpu/test_shared_math.cpp
    tests/render/cpu/test_simd.cpp
    tests/render/cpu/test_stream.cpp
    tests/render/cpu/test_texture.cpp
    tests/viewer/test_actions.cpp
    tests/viewer/test_options.cpp
    tests/viewer/test_command_line.cpp
    tests/viewer/test_config.cpp
    tests/viewer/test_filename_template.cpp
    tests/viewer/test_files.cpp
    tests/viewer/test_formats.cpp
    tests/viewer/test_info.cpp
    tests/viewer/test_hud_content.cpp
    tests/viewer/test_launch.cpp
    tests/viewer/test_state.cpp
    tests/app/test_progress_line.cpp
    tests/app/test_gpu_messages.cpp
    tests/app/test_supersample.cpp
    tests/app/test_launch.cpp
    tests/app/test_output_sequence.cpp
    tests/app/test_bench.cpp
    tests/app/test_fps_counter.cpp
    tests/app/test_pacing.cpp
    tests/app/test_startup.cpp
    tests/input/test_bindings.cpp
    tests/input/test_mapper.cpp
    tests/parity/image_diff.cpp
    tests/parity/test_image_diff.cpp
    ${RASTERMINAL_WINDOWS_MANIFEST})
  target_link_libraries(rasterminal_tests PRIVATE
    rasterminal_app
    rasterminal_warnings
    rasterminal_test_opts)
  # tests/allocations.cpp replaces operator new and delete with malloc and free. Inlined by
  # LTO into other tests' vectors, GCC 13 loses track of the allocation: it warns that free gets an
  # offset into it, and that a push_back after a reallocation writes past the old block. A pragma
  # does not reach the link.
  target_link_options(rasterminal_tests PRIVATE ${RASTERMINAL_EXE_LINK_OPTS}
    "$<$<CXX_COMPILER_ID:GNU>:-Wno-free-nonheap-object;-Wno-stringop-overflow>")
  rasterminal_enable_ipo(rasterminal_tests)
  rasterminal_cpu_isa(rasterminal_tests SOURCES
    tests/render/cpu/backdrop_checks_isa.cpp tests/render/cpu/probes_isa.cpp tests/render/cpu/simd_checks_isa.cpp)
  # What cpu_levels.expected cannot see: a build that takes one level of several.
  if(NOT RASTERMINAL_PORTABLE)
    set_property(SOURCE tests/render/cpu/test_levels.cpp APPEND PROPERTY COMPILE_DEFINITIONS
      $<$<OR:$<BOOL:${RASTERMINAL_NATIVE_OPT}>,$<CONFIG:Debug>>:RASTERMINAL_TEST_DEVELOPER_BUILD>)
  endif()
  # allocations.cpp replaces operator new, which the GPU drivers and the validation layer call too.
  rasterminal_debug_optimize(
    tests/allocations.cpp tests/import/test_triangulate.cpp tests/parity/image_diff.cpp
    tests/render/cpu/reference_front_end.cpp tests/render/cpu/test_texture.cpp)
  # Their references and comparisons need IEEE results, NaN and signed zeros included.
  rasterminal_strict_fp(
    tests/render/cpu/test_simd.cpp tests/render/cpu/test_shared_math.cpp tests/render/cpu/test_backdrop.cpp
    tests/render/cpu/test_runs.cpp
    tests/render/test_backends.cpp tests/render/test_cpu_aa.cpp tests/render/test_cpu_ao.cpp
    tests/render/test_cpu_material_layers.cpp tests/render/test_cpu_overlay.cpp tests/render/test_cpu_points_lines.cpp
    tests/render/test_cpu_refraction.cpp
    tests/render/test_cpu_shading.cpp tests/render/test_cpu_shadows.cpp tests/render/test_cpu_styles.cpp
    tests/render/test_cpu_transparency.cpp tests/render/test_texture_sampling.cpp)
  # The reference front end must compute what front_end.cpp does, so it compiles as that file does.
  rasterminal_strict_fp(tests/render/cpu/reference_front_end.cpp NO_LTO)
  if(RASTERMINAL_GPU)
    target_sources(rasterminal_tests PRIVATE
      tests/render/gpu_test.cpp
      tests/render/test_gpu_aa.cpp
      tests/render/test_gpu_ao.cpp
      tests/render/test_gpu_deformed.cpp
      tests/render/test_gpu_selection.cpp
      tests/render/test_gpu_layer.cpp
      tests/render/test_gpu_material_layers.cpp
      tests/render/test_gpu_memory.cpp
      tests/render/test_gpu_overlay.cpp
      tests/render/test_gpu_points_lines.cpp
      tests/render/test_gpu_shading.cpp
      tests/render/test_gpu_shadows.cpp
      tests/render/test_gpu_shared_math.cpp
      tests/render/test_gpu_styles.cpp
      tests/render/test_gpu_transparency.cpp
      tests/render/test_gpu_visibility.cpp)
    rasterminal_strict_fp(
      tests/render/test_gpu_aa.cpp tests/render/test_gpu_ao.cpp tests/render/test_gpu_material_layers.cpp
      tests/render/test_gpu_overlay.cpp tests/render/test_gpu_points_lines.cpp tests/render/test_gpu_shading.cpp
      tests/render/test_gpu_shadows.cpp
      tests/render/test_gpu_shared_math.cpp tests/render/test_gpu_styles.cpp tests/render/test_gpu_transparency.cpp)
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
  add_executable(rasterminal_compare EXCLUDE_FROM_ALL
    tests/parity/compare_main.cpp
    tests/parity/image_diff.cpp
    ${RASTERMINAL_WINDOWS_MANIFEST})
  target_link_libraries(rasterminal_compare PRIVATE
    rasterminal_import
    rasterminal_output
    rasterminal_warnings
    rasterminal_test_opts)
  target_link_options(rasterminal_compare PRIVATE ${RASTERMINAL_EXE_LINK_OPTS})
  rasterminal_enable_ipo(rasterminal_compare)
  add_dependencies(rasterminal_tests rasterminal_compare)

  enable_testing()
  # A fixed working directory keeps relative test files independent of the build tree.
  # Shards let ctest -j run the suite on every core. The cases name their temporary files after
  # themselves or their suite, so each shard has a directory of its own.
  set(shards 16)
  math(EXPR last_shard "${shards} - 1")
  foreach(shard RANGE ${last_shard})
    set(shard_dir "${CMAKE_CURRENT_BINARY_DIR}/test-tmp/${shard}")
    file(MAKE_DIRECTORY "${shard_dir}")
    add_test(NAME rasterminal_tests_${shard}
             COMMAND rasterminal_tests --shard=${shard}/${shards}
             WORKING_DIRECTORY ${CMAKE_SOURCE_DIR})
    set_tests_properties(rasterminal_tests_${shard} PROPERTIES
      ENVIRONMENT "TMPDIR=${shard_dir};TMP=${shard_dir};TEMP=${shard_dir}")
  endforeach()
  # Shaders that the Metal table script (cmake/shader_tables.cmake) must reject, and one it must
  # accept, compiled with the build's flags.
  if(RASTERMINAL_GPU)
    string(REPLACE ";" "\\;" spirv_flags "${RASTERMINAL_SLANGC_SPIRV};${RASTERMINAL_SLANGC_FLAGS}")
    string(REPLACE ";" "\\;" metal_flags "${RASTERMINAL_SLANGC_METAL};${RASTERMINAL_SLANGC_FLAGS}")
    add_test(NAME metal_tables
             COMMAND ${CMAKE_COMMAND} "-DSLANGC=${RASTERMINAL_SLANGC}" "-DSPIRV_FLAGS=${spirv_flags}"
                     "-DMETAL_FLAGS=${metal_flags}" "-DWORK_DIR=${CMAKE_CURRENT_BINARY_DIR}/metal_tables"
                     -P "${PROJECT_SOURCE_DIR}/tests/render/shaders/metal_tables/check.cmake")
  endif()

  # The per-ISA objects of both binaries must hold no raised code that baseline code could reach
  # and no static initializers (tools/check_isa_objects.py). Optimized builds only: unoptimized ones
  # keep std:: helpers out of line in every object. The check reads the objects with binutils or
  # LLVM tools.
  find_package(Python3 3.10 COMPONENTS Interpreter)
  if(NOT Python3_FOUND)
    message(WARNING "No Python 3.10 or newer: ctest leaves out the CPU ISA object checks and the "
                    "parity, headless, launch flag and interactive suites.")
  endif()
  # CMake looks for these two itself except beside MSVC-style compilers. Visual Studio's own copy of
  # LLVM may lack them where a separate LLVM install has them.
  if(RASTERMINAL_MSVC_STYLE)
    get_filename_component(compiler_dir "${CMAKE_CXX_COMPILER}" DIRECTORY)
    foreach(tool IN ITEMS nm objdump)
      string(TOUPPER "${tool}" tool_var)
      find_program(CMAKE_${tool_var} llvm-${tool} HINTS "${compiler_dir}" PATHS "$ENV{ProgramFiles}/LLVM/bin")
    endforeach()
  endif()
  if(Python3_FOUND AND CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang" AND CMAKE_NM AND CMAKE_OBJDUMP)
    set(isa_manifest "$<JOIN:$<TARGET_OBJECTS:rasterminal_render_isa>;$<TARGET_OBJECTS:rasterminal_tests_isa>,\n>\n")
    file(GENERATE OUTPUT "${CMAKE_BINARY_DIR}/cpu_isa_objects_$<CONFIG>.txt" CONTENT "${isa_manifest}")
    set(isa_tools --nm "${CMAKE_NM}" --objdump "${CMAKE_OBJDUMP}")
    add_test(NAME cpu_isa_objects_self_test
             COMMAND Python3::Interpreter tools/check_isa_objects.py --self-test --cxx "${CMAKE_CXX_COMPILER}"
                     ${isa_tools}
             WORKING_DIRECTORY ${CMAKE_SOURCE_DIR})
    set(isa_check COMMAND Python3::Interpreter tools/check_isa_objects.py ${isa_tools}
                  "${CMAKE_BINARY_DIR}/cpu_isa_objects_$<CONFIG>.txt"
                  WORKING_DIRECTORY ${CMAKE_SOURCE_DIR})
    if(CMAKE_CONFIGURATION_TYPES)
      add_test(NAME cpu_isa_objects ${isa_check} CONFIGURATIONS Release RelWithDebInfo MinSizeRel)
    elseif(CMAKE_BUILD_TYPE MATCHES "^(Release|RelWithDebInfo|MinSizeRel)$")
      add_test(NAME cpu_isa_objects ${isa_check})
    endif()
    # The SIMD operations at the x86-64 baseline and arm64 NEON levels must stay in vector
    # registers (tools/check_simd_codegen.py, which reads ELF and Mach-O).
    if(NOT WIN32 AND
       (RASTERMINAL_TARGET_ARM64 OR (RASTERMINAL_TARGET_X86_64 AND NOT RASTERMINAL_NATIVE_OPT)))
      add_test(NAME cpu_simd_codegen_self_test
               COMMAND Python3::Interpreter tools/check_simd_codegen.py --self-test
               WORKING_DIRECTORY ${CMAKE_SOURCE_DIR})
      set(simd_check COMMAND Python3::Interpreter tools/check_simd_codegen.py --objdump "${CMAKE_OBJDUMP}"
                     "${CMAKE_BINARY_DIR}/cpu_isa_objects_$<CONFIG>.txt"
                     WORKING_DIRECTORY ${CMAKE_SOURCE_DIR})
      if(CMAKE_CONFIGURATION_TYPES)
        add_test(NAME cpu_simd_codegen ${simd_check} CONFIGURATIONS Release RelWithDebInfo MinSizeRel)
      elseif(CMAKE_BUILD_TYPE MATCHES "^(Release|RelWithDebInfo|MinSizeRel)$")
        add_test(NAME cpu_simd_codegen ${simd_check})
      endif()
    endif()
  endif()

  # The runner's test checks its variant flags against the real binary's --help.
  if(Python3_FOUND)
    add_test(NAME parity_runner
             COMMAND Python3::Interpreter tests/parity/test_parity.py
                     --compare $<TARGET_FILE:rasterminal_compare> --rasterminal $<TARGET_FILE:rasterminal>
             WORKING_DIRECTORY ${CMAKE_SOURCE_DIR})
    # The headless modes end to end, through the real binary.
    add_test(NAME headless
             COMMAND Python3::Interpreter tests/app/test_headless.py --rasterminal $<TARGET_FILE:rasterminal>
             WORKING_DIRECTORY ${CMAKE_SOURCE_DIR})
    # The camera launch flags each reach the first frame.
    add_test(NAME launch_flags
             COMMAND Python3::Interpreter tests/app/test_launch_flags.py --rasterminal $<TARGET_FILE:rasterminal>
             WORKING_DIRECTORY ${CMAKE_SOURCE_DIR})
    # The interactive loop on a pseudo-terminal; POSIX only, since it drives a pty.
    if(NOT WIN32)
      foreach(shard RANGE 3)
        add_test(NAME interactive_${shard}
                 COMMAND Python3::Interpreter tests/app/test_interactive.py
                         --rasterminal $<TARGET_FILE:rasterminal> --shard=${shard}/4
                 WORKING_DIRECTORY ${CMAKE_SOURCE_DIR})
        # The longest tests, so ctest -j starts them first.
        set_tests_properties(interactive_${shard} PROPERTIES COST 100)
      endforeach()
    endif()
  endif()
  add_dependencies(rasterminal_tests rasterminal)

  # $<CONFIG> makes the check target work with single-config and multi-config generators.
  cmake_host_system_information(RESULT cores QUERY NUMBER_OF_LOGICAL_CORES)
  add_custom_target(check
    COMMAND ${CMAKE_CTEST_COMMAND} --output-on-failure -C $<CONFIG> -j${cores} --timeout 3600
    WORKING_DIRECTORY ${CMAKE_BINARY_DIR}
    USES_TERMINAL)
  add_dependencies(check rasterminal_tests)
endif()

# Install
include(GNUInstallDirs)
install(TARGETS rasterminal RUNTIME DESTINATION ${CMAKE_INSTALL_BINDIR})
install(FILES man/rasterminal.1 DESTINATION ${CMAKE_INSTALL_MANDIR}/man1)
install(FILES THIRD_PARTY_NOTICES LICENSE README.md DESTINATION ${CMAKE_INSTALL_DOCDIR})

# The uninstall script follows install_manifest.txt and reads DESTDIR from the environment.
# Pass only the docdir name because --prefix may replace the configured install prefix.
get_filename_component(RASTERMINAL_DOCDIR_NAME "${CMAKE_INSTALL_DOCDIR}" NAME)
add_custom_target(uninstall
  COMMAND ${CMAKE_COMMAND}
          -DRASTERMINAL_DOCDIR_NAME=${RASTERMINAL_DOCDIR_NAME}
          -P ${CMAKE_CURRENT_SOURCE_DIR}/cmake/uninstall.cmake
  WORKING_DIRECTORY ${CMAKE_BINARY_DIR}
  USES_TERMINAL)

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

# Visual Studio compiles the files of a target one after another without these, whatever -j says.
set(CMAKE_VS_GLOBALS "UseMultiToolTask=true" "EnforceProcessCountAcrossBuilds=true")

include(cmake/compiler.cmake)
include(cmake/embed.cmake)

set(THREADS_PREFER_PTHREAD_FLAG ON)
find_package(Threads REQUIRED)
# Modern glibc may make Threads::Threads empty. Pass -pthread explicitly so its compile and
# link semantics remain paired on GNU-compatible compilers.
add_library(rasterminal_threads INTERFACE)
target_link_libraries(rasterminal_threads INTERFACE Threads::Threads)
if(RASTERMINAL_GNU_STYLE)
  target_compile_options(rasterminal_threads INTERFACE -pthread)
  target_link_options(rasterminal_threads INTERFACE -pthread)
endif()

# shm_open may live in libc or librt. Link-test both forms because macOS and musl have no librt.
set(RASTERMINAL_SHM_LIB "")
if(NOT WIN32)
  set(shm_source
    "#include <sys/mman.h>\n#include <fcntl.h>\nint main() { return shm_open(\"/rasterminal-probe\", O_RDONLY, 0) == -1; }")
  check_cxx_source_compiles("${shm_source}" RASTERMINAL_HAS_SHM_IN_LIBC)
  if(NOT RASTERMINAL_HAS_SHM_IN_LIBC)
    cmake_push_check_state()
    list(APPEND CMAKE_REQUIRED_LIBRARIES rt)
    check_cxx_source_compiles("${shm_source}" RASTERMINAL_HAS_SHM_IN_LIBRT)
    cmake_pop_check_state()
    if(NOT RASTERMINAL_HAS_SHM_IN_LIBRT)
      message(FATAL_ERROR "shm_open could not be linked from libc or librt")
    endif()
    set(RASTERMINAL_SHM_LIB rt)
  endif()
endif()

# The config file lookup: SHGetKnownFolderPath (shell32), the folder IDs (uuid) and CoTaskMemFree
# (ole32).
set(RASTERMINAL_FOLDER_LIBS "")
if(WIN32)
  set(RASTERMINAL_FOLDER_LIBS shell32 ole32 uuid)
endif()

# The GPU backend needs slangc at build time and exists only on 64-bit targets.
if(CMAKE_SIZEOF_VOID_P EQUAL 8)
  option(RASTERMINAL_GPU "Build the GPU backend (needs slangc)" ON)
else()
  set(RASTERMINAL_GPU OFF CACHE BOOL "Build the GPU backend (needs slangc)" FORCE)
endif()
if(RASTERMINAL_GPU)
  include(cmake/slang.cmake)
endif()

# The GPU backend has a Metal implementation in macOS arm64 builds. The target checks see neither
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

include(cmake/vendor.cmake)
include(cmake/cpu_levels.cmake)

# Windows binaries embed a manifest that sets the process code page to UTF-8 and opts into long
# paths. CMake merges .manifest sources only with MSVC-style linkers, so MinGW compiles a resource
# script instead.
set(RASTERMINAL_WINDOWS_MANIFEST "")
if(MINGW)
  set(RASTERMINAL_WINDOWS_MANIFEST ${PROJECT_SOURCE_DIR}/src/platform/rasterminal.rc)
elseif(WIN32)
  set(RASTERMINAL_WINDOWS_MANIFEST ${PROJECT_SOURCE_DIR}/src/platform/rasterminal.manifest)
endif()

add_subdirectory(src)
if(RASTERMINAL_BUILD_TESTS)
  # ctest reads the tests of the directory it runs in, which is this one's.
  enable_testing()
  add_subdirectory(tests)
endif()

include(GNUInstallDirs)
install(TARGETS rasterminal RUNTIME DESTINATION ${CMAKE_INSTALL_BINDIR})
install(FILES man/rasterminal.1 DESTINATION ${CMAKE_INSTALL_MANDIR}/man1)
install(FILES THIRD_PARTY_NOTICES LICENSE README.md DESTINATION ${CMAKE_INSTALL_DOCDIR})
install(DIRECTORY docs DESTINATION ${CMAKE_INSTALL_DOCDIR})

# The uninstall script follows install_manifest.txt and reads DESTDIR from the environment.
# Pass only the docdir name because --prefix may replace the configured install prefix.
get_filename_component(RASTERMINAL_DOCDIR_NAME "${CMAKE_INSTALL_DOCDIR}" NAME)
add_custom_target(uninstall
  COMMAND ${CMAKE_COMMAND}
          -DRASTERMINAL_DOCDIR_NAME=${RASTERMINAL_DOCDIR_NAME}
          -P ${PROJECT_SOURCE_DIR}/cmake/uninstall.cmake
  WORKING_DIRECTORY ${PROJECT_BINARY_DIR}
  USES_TERMINAL)

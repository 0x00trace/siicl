# Builds the C interface to dynarmic that siicl.dynarmic loads: libsiicl_dynarmic.so on Linux,
# siicl_dynarmic.dll on Windows.
#
#   git submodule update --init native/dynarmic
#   cmake -S native -B build/native -G Ninja -DCMAKE_BUILD_TYPE=Release
#   cmake --build build/native
#
# dynarmic's own libraries come with its source (native/dynarmic/externals); Boost's headers come
# from the system (pacman package boost).
#
# For Windows, cross-compile on Linux with MinGW-w64 (cmake/mingw-w64.cmake says how). That build
# also makes lz4.dll from the submodule native/lz4, since Windows has no system liblz4 for
# siicl.lz4 to load (git submodule update --init native/lz4).
#
# With -DSIICL_STATIC=ON, siicl_dynarmic is a static library instead, which the Rust crate
# siicl-cpu links into the siicl program (crates/siicl-cpu/build.rs runs this build).

cmake_minimum_required(VERSION 3.16)
project(siicl_native LANGUAGES C CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_POSITION_INDEPENDENT_CODE ON)
if (NOT CMAKE_BUILD_TYPE)
    set(CMAKE_BUILD_TYPE Release)
endif()

if (CMAKE_CROSSCOMPILING AND WIN32)
    # dynarmic needs only Boost's headers. Hand it the build host's through a folder that holds
    # nothing else (cmake/boost-headers), so that the host's other system headers stay out.
    find_path(SIICL_BOOST_HEADERS boost/version.hpp PATHS /usr/include /usr/local/include
        NO_DEFAULT_PATH NO_CMAKE_FIND_ROOT_PATH)
    if (NOT SIICL_BOOST_HEADERS)
        message(FATAL_ERROR "Boost's headers not found on the build host; install them (pacman package boost)")
    endif()
    set(SIICL_BOOST_INCLUDE "${CMAKE_BINARY_DIR}/boost-include")
    file(MAKE_DIRECTORY "${SIICL_BOOST_INCLUDE}")
    file(CREATE_LINK "${SIICL_BOOST_HEADERS}/boost" "${SIICL_BOOST_INCLUDE}/boost" SYMBOLIC)
    set(Boost_DIR "${CMAKE_CURRENT_SOURCE_DIR}/cmake/boost-headers" CACHE PATH "" FORCE)
endif()

# Some of dynarmic's bundled libraries declare a CMake version older than CMake 4 accepts.
set(CMAKE_POLICY_VERSION_MINIMUM 3.5)
set(DYNARMIC_FRONTENDS "A64" CACHE STRING "" FORCE)
set(DYNARMIC_TESTS OFF CACHE BOOL "" FORCE)
set(DYNARMIC_USE_BUNDLED_EXTERNALS ON CACHE BOOL "" FORCE)
set(DYNARMIC_WARNINGS_AS_ERRORS OFF CACHE BOOL "" FORCE)
set(DYNARMIC_USE_PRECOMPILED_HEADERS OFF CACHE BOOL "" FORCE)
add_subdirectory(dynarmic EXCLUDE_FROM_ALL)

option(SIICL_STATIC "Build siicl_dynarmic as a static library, for crates/siicl-cpu" OFF)
if (SIICL_STATIC)
    add_library(siicl_dynarmic STATIC siicl_dynarmic.cpp)
    target_compile_definitions(siicl_dynarmic PUBLIC SD_STATIC)
else()
    add_library(siicl_dynarmic SHARED siicl_dynarmic.cpp)
endif()
target_link_libraries(siicl_dynarmic PRIVATE dynarmic)
if (NOT MSVC)
    target_link_libraries(siicl_dynarmic PRIVATE atomic)
endif()
set_target_properties(siicl_dynarmic PROPERTIES C_VISIBILITY_PRESET hidden CXX_VISIBILITY_PRESET hidden)

# The static library of the Rust build needs neither DLL name: the Rust siicl links siicl_dynarmic
# into the program and decodes LZ4 itself.
if (WIN32 AND NOT SIICL_STATIC)
    # siicl loads siicl_dynarmic.dll and lz4.dll by these names, without the "lib" MinGW adds.
    set_target_properties(siicl_dynarmic PROPERTIES PREFIX "")
    add_library(siicl_lz4 SHARED lz4/lib/lz4.c)
    target_compile_definitions(siicl_lz4 PRIVATE LZ4_DLL_EXPORT=1)
    set_target_properties(siicl_lz4 PROPERTIES PREFIX "" OUTPUT_NAME lz4)
    if (MINGW)
        # Link MinGW's C and C++ runtimes and its threads into each DLL, so that it imports only
        # Windows' own DLLs and needs none beside it.
        target_link_options(siicl_dynarmic PRIVATE -static -static-libgcc -static-libstdc++ $<$<CONFIG:Release>:-s>)
        target_link_options(siicl_lz4 PRIVATE -static -static-libgcc $<$<CONFIG:Release>:-s>)
    endif()
endif()

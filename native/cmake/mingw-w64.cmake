# Cross-compiles native/ for 64-bit Windows on Linux with MinGW-w64 (pacman package mingw-w64-gcc):
#
#   cmake -S native -B build/native-windows -DCMAKE_TOOLCHAIN_FILE=cmake/mingw-w64.cmake -DCMAKE_BUILD_TYPE=Release
#   cmake --build build/native-windows
#
# The build writes siicl_dynarmic.dll and lz4.dll, which import only Windows' own DLLs.

set(CMAKE_SYSTEM_NAME Windows)
set(CMAKE_SYSTEM_PROCESSOR x86_64)

set(SIICL_MINGW x86_64-w64-mingw32)
set(CMAKE_C_COMPILER ${SIICL_MINGW}-gcc)
set(CMAKE_CXX_COMPILER ${SIICL_MINGW}-g++)
set(CMAKE_RC_COMPILER ${SIICL_MINGW}-windres)

set(CMAKE_FIND_ROOT_PATH /usr/${SIICL_MINGW})
set(CMAKE_FIND_ROOT_PATH_MODE_PROGRAM NEVER)
set(CMAKE_FIND_ROOT_PATH_MODE_LIBRARY ONLY)
set(CMAKE_FIND_ROOT_PATH_MODE_INCLUDE ONLY)
set(CMAKE_FIND_ROOT_PATH_MODE_PACKAGE ONLY)

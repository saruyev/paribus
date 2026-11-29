# ws-sidecar: the paribus whisper.cpp sidecar, built from YOUR whisper.cpp checkout with
# YOUR flags, so what the bench measures is the whisper.cpp you deploy.
#
#   cmake -S native/whisper_shim -B build/whisper-shim -DWHISPER_CPP_DIR=~/src/whisper.cpp \
#         -DCMAKE_BUILD_TYPE=Release -DGGML_CUDA=ON      # or Metal (default on macOS)
#   cmake --build build/whisper-shim --config Release
#
# Every GGML_* / WHISPER_* switch you pass goes to whisper.cpp unchanged, and the ones
# that end up on are reported in the sidecar's `hello` with the checkout's commit.

cmake_minimum_required(VERSION 3.20)
project(paribus_whisper_shim LANGUAGES C CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

set(WHISPER_CPP_DIR "" CACHE PATH "Your whisper.cpp checkout (v1.9.6 or newer)")
option(WS_STUB "Link a stub libwhisper instead of building whisper.cpp (protocol tests)" OFF)

if(NOT EXISTS "${WHISPER_CPP_DIR}/include/whisper.h")
    message(FATAL_ERROR "set -DWHISPER_CPP_DIR to a whisper.cpp checkout, got '${WHISPER_CPP_DIR}'")
endif()

# The checkout's commit, marked -dirty when it has local changes.
execute_process(
    COMMAND git -C "${WHISPER_CPP_DIR}" rev-parse HEAD
    OUTPUT_VARIABLE WS_WHISPER_COMMIT OUTPUT_STRIP_TRAILING_WHITESPACE ERROR_QUIET)
execute_process(
    COMMAND git -C "${WHISPER_CPP_DIR}" diff-index --quiet HEAD --
    RESULT_VARIABLE WS_WHISPER_DIRTY ERROR_QUIET)
if(NOT WS_WHISPER_COMMIT)
    set(WS_WHISPER_COMMIT "unknown")
elseif(WS_WHISPER_DIRTY)
    string(APPEND WS_WHISPER_COMMIT "-dirty")
endif()

if(WS_STUB)
    add_library(whisper_stub STATIC tests/stub_whisper.cpp)
    target_include_directories(whisper_stub PUBLIC
        "${WHISPER_CPP_DIR}/include" "${WHISPER_CPP_DIR}/ggml/include")
    set(WS_WHISPER whisper_stub)
    set(WS_BUILD_FLAGS "STUB=ON")
else()
    add_subdirectory("${WHISPER_CPP_DIR}" whisper.cpp EXCLUDE_FROM_ALL)
    set(WS_WHISPER whisper)
    # The whisper.cpp / ggml switches that are on in this build, and the build type.
    # A sub-switch (GGML_CUDA_FA) counts only when its parent (GGML_CUDA) is on: many
    # default to ON for backends that are not built at all.
    set(WS_BUILD_FLAGS "CMAKE_BUILD_TYPE=${CMAKE_BUILD_TYPE}")
    get_cmake_property(cache_vars CACHE_VARIABLES)
    foreach(var IN LISTS cache_vars)
        get_property(type CACHE "${var}" PROPERTY TYPE)
        if(NOT var MATCHES "^(GGML|WHISPER)_([A-Z0-9]+)(_.*)?$" OR NOT type STREQUAL "BOOL"
           OR NOT ${var})
            continue()
        endif()
        set(parent "${CMAKE_MATCH_1}_${CMAKE_MATCH_2}")
        if(CMAKE_MATCH_3 AND NOT ${parent})
            continue()
        endif()
        string(APPEND WS_BUILD_FLAGS ",${var}=ON")
    endforeach()
endif()

add_executable(ws-sidecar ws.cpp sidecar.cpp)
target_include_directories(ws-sidecar PRIVATE "${WHISPER_CPP_DIR}/examples")  # json.hpp
target_link_libraries(ws-sidecar PRIVATE ${WS_WHISPER})
target_compile_definitions(ws-sidecar PRIVATE
    WS_WHISPER_COMMIT="${WS_WHISPER_COMMIT}"
    WS_BUILD_FLAGS="${WS_BUILD_FLAGS}")
find_package(Threads REQUIRED)
target_link_libraries(ws-sidecar PRIVATE Threads::Threads)

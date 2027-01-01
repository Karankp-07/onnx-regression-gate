cmake_minimum_required(VERSION 3.16)
project(ov_ort_gate LANGUAGES CXX)

# Enforce C++17 across all targets
set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

# Optional Execution Provider flags.
# Keep both OFF by default so CPU-only GitHub Actions CI builds cleanly.
option(ENABLE_CUDA "Build with CUDA Execution Provider support" OFF)
option(ENABLE_OPENVINO "Build with OpenVINO Execution Provider support" OFF)

# Allow passing -DONNXRUNTIME_ROOT=/path/to/onnxruntime or exporting the env var.
set(ONNXRUNTIME_ROOT "" CACHE PATH "Root directory of the ONNX Runtime C++ SDK")
if(NOT ONNXRUNTIME_ROOT AND DEFINED ENV{ONNXRUNTIME_ROOT})
    set(ONNXRUNTIME_ROOT "$ENV{ONNXRUNTIME_ROOT}")
endif()

set(_ORT_HINTS
    ${ONNXRUNTIME_ROOT}
    /usr
    /usr/local
    /opt/onnxruntime
)

find_path(ONNXRUNTIME_INCLUDE_DIR
    NAMES onnxruntime_cxx_api.h
    HINTS ${_ORT_HINTS}
    PATH_SUFFIXES include include/onnxruntime include/onnxruntime/core/session
)

find_library(ONNXRUNTIME_LIB
    NAMES onnxruntime
    HINTS ${_ORT_HINTS}
    PATH_SUFFIXES lib lib64
)

if(NOT ONNXRUNTIME_INCLUDE_DIR OR NOT ONNXRUNTIME_LIB)
    message(FATAL_ERROR
        "ONNX Runtime C++ SDK not found.\n"
        "Set -DONNXRUNTIME_ROOT=/path/to/onnxruntime-linux-x64-<ver> "
        "or install libonnxruntime development headers."
    )
endif()

message(STATUS "ONNX Runtime include: ${ONNXRUNTIME_INCLUDE_DIR}")
message(STATUS "ONNX Runtime library: ${ONNXRUNTIME_LIB}")
message(STATUS "ENABLE_CUDA:          ${ENABLE_CUDA}")
message(STATUS "ENABLE_OPENVINO:      ${ENABLE_OPENVINO}")

get_filename_component(ONNXRUNTIME_LIB_DIR "${ONNXRUNTIME_LIB}" DIRECTORY)

add_executable(ov_ort_runner
    runner/main.cpp
)

target_include_directories(ov_ort_runner PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/runner
    ${ONNXRUNTIME_INCLUDE_DIR}
)

target_link_libraries(ov_ort_runner PRIVATE
    ${ONNXRUNTIME_LIB}
)

# Embed rpath so ./build/ov_ort_runner finds libonnxruntime.so at runtime.
set_target_properties(ov_ort_runner PROPERTIES
    BUILD_RPATH "${ONNXRUNTIME_LIB_DIR}"
    INSTALL_RPATH "${ONNXRUNTIME_LIB_DIR}"
)

if(MSVC)
    target_compile_options(ov_ort_runner PRIVATE /W4)
else()
    target_compile_options(ov_ort_runner PRIVATE -Wall -Wextra -Wpedantic)
endif()

# Gate optional Execution Providers at compile time.
if(ENABLE_CUDA)
    target_compile_definitions(ov_ort_runner PRIVATE OV_ORT_ENABLE_CUDA=1)
endif()

if(ENABLE_OPENVINO)
    target_compile_definitions(ov_ort_runner PRIVATE OV_ORT_ENABLE_OPENVINO=1)
endif()

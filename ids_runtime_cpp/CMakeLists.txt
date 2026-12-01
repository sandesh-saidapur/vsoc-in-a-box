cmake_minimum_required(VERSION 3.20)
project(ids_runtime LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
if(NOT CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE Release)
endif()

# ONNX Runtime install prefix. Homebrew default on Apple Silicon; override with -DORT_ROOT=...
set(ORT_ROOT "/opt/homebrew/opt/onnxruntime" CACHE PATH "ONNX Runtime install prefix")
find_path(ORT_INCLUDE_DIR onnxruntime_cxx_api.h
          HINTS ${ORT_ROOT}/include/onnxruntime ${ORT_ROOT}/include REQUIRED)
find_library(ORT_LIBRARY onnxruntime HINTS ${ORT_ROOT}/lib REQUIRED)
set(CMAKE_BUILD_RPATH "${ORT_ROOT}/lib")

add_library(ids_core STATIC src/features.cpp src/detector.cpp)
target_include_directories(ids_core PUBLIC include ${ORT_INCLUDE_DIR})
target_link_libraries(ids_core PUBLIC ${ORT_LIBRARY})
target_compile_options(ids_core PRIVATE -Wall -Wextra)

add_executable(ids_runtime src/main.cpp)
target_link_libraries(ids_runtime PRIVATE ids_core)

add_executable(ids_bench src/bench.cpp)
target_link_libraries(ids_bench PRIVATE ids_core)

enable_testing()
set(IDS_MODEL_PATH "${CMAKE_SOURCE_DIR}/../models/ids_cnn.onnx" CACHE FILEPATH "ONNX model for tests")
add_executable(ids_parity_test tests/parity_test.cpp)
target_link_libraries(ids_parity_test PRIVATE ids_core)
add_test(NAME parity
         COMMAND ids_parity_test ${IDS_MODEL_PATH} ${CMAKE_SOURCE_DIR}/tests/data)

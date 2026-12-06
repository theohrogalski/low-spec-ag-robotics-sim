# AgSim native ray caster. Usually built automatically by
# agsim/native/build.py (plain g++); this CMake file is equivalent:
#   cmake -S agsim/native -B agsim/native/build -DCMAKE_BUILD_TYPE=Release
#   cmake --build agsim/native/build -j4
cmake_minimum_required(VERSION 3.16)
project(agsim_native CXX)
set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
if(NOT CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE Release)
endif()
find_package(OpenMP)
add_library(agsim_raycast SHARED raycast.cpp)
# exactness: no fast-math, no FMA contraction (must match the numpy oracle)
target_compile_options(agsim_raycast PRIVATE -O3 -ffp-contract=off -fno-fast-math)
include(CheckCXXCompilerFlag)
check_cxx_compiler_flag(-march=native HAS_MARCH_NATIVE)
if(HAS_MARCH_NATIVE)
  target_compile_options(agsim_raycast PRIVATE -march=native)
endif()
if(OpenMP_CXX_FOUND)
  target_link_libraries(agsim_raycast PRIVATE OpenMP::OpenMP_CXX)
endif()
set_target_properties(agsim_raycast PROPERTIES
  LIBRARY_OUTPUT_DIRECTORY ${CMAKE_CURRENT_SOURCE_DIR}/build
  PREFIX "lib")

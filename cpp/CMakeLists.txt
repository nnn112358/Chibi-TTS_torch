# Author: @nnn112358
# LibTorch は pip の torch（CPU 版）に入っているものを使う:
#   cmake -S cpp -B build -DCMAKE_PREFIX_PATH=$(.venv/bin/python -c 'import torch; print(torch.utils.cmake_prefix_path)')
#   cmake --build build -j   -> build/chibi
# 公式配布の LibTorch を使う場合は、-DCMAKE_PREFIX_PATH=/path/to/libtorch
cmake_minimum_required(VERSION 3.18)
project(chibi_torch_cpp CXX)

if(NOT CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE Release)
endif()

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

find_package(Torch REQUIRED)
find_package(OpenMP REQUIRED)
add_executable(chibi src/chibi.cpp src/text.cpp src/vocoder.cpp src/main.cpp)
target_include_directories(chibi PRIVATE include)
target_link_libraries(chibi PRIVATE ${TORCH_LIBRARIES} OpenMP::OpenMP_CXX)
if(NOT MSVC)
  target_compile_options(chibi PRIVATE -O3)
  set_source_files_properties(src/vocoder.cpp PROPERTIES COMPILE_OPTIONS -ffast-math)
endif()

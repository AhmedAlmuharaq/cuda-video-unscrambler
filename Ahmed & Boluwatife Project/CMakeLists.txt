cmake_minimum_required(VERSION 3.10)

project(VideoUnscrambler LANGUAGES CXX CUDA)

# Use C++14 / CUDA C++14
set(CMAKE_CXX_STANDARD 14)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CUDA_STANDARD 14)
set(CMAKE_CUDA_STANDARD_REQUIRED ON)

# Jetson Nano GPU (Maxwell, sm_53)
set(CMAKE_CUDA_FLAGS "${CMAKE_CUDA_FLAGS} -arch=sm_53")

# Find OpenCV
find_package(OpenCV REQUIRED)

# Your CUDA source file (rename if needed)
add_executable(unscrambler
    main.cu
)

# Include OpenCV headers
target_include_directories(unscrambler PRIVATE
    ${OpenCV_INCLUDE_DIRS}
)

# Link OpenCV and CUDA runtime
target_link_libraries(unscrambler PRIVATE
    ${OpenCV_LIBS}
    cuda
    cudart
)

# Optional warnings (can be removed)
target_compile_options(unscrambler PRIVATE
    $<$<COMPILE_LANGUAGE:CXX>:-Wall -Wextra -Wno-unused-parameter>
    $<$<COMPILE_LANGUAGE:CUDA>:-Xcompiler=-Wall,-Wextra,-Wno-unused-parameter>
)

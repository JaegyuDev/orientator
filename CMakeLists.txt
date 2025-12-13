cmake_minimum_required(VERSION 3.22)
project(orienter LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 23)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)

find_package(Eigen3 REQUIRED)

add_executable(orienter
    src/main.cpp
)
target_compile_options(orienter PRIVATE -O3)
target_include_directories(orienter PRIVATE
    include
)

target_link_libraries(orienter
    Eigen3::Eigen
)

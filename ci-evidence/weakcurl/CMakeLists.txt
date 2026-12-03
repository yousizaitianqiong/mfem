cmake_minimum_required(VERSION 3.21)
project(mfem_weakcurl_probe LANGUAGES CXX)

find_package(MFEM CONFIG REQUIRED)
add_executable(weakcurl weakcurl.cpp)
target_compile_features(weakcurl PRIVATE cxx_std_17)
target_link_libraries(weakcurl PRIVATE mfem)

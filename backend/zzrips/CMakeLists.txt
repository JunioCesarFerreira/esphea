cmake_minimum_required(VERSION 3.15...3.31)
project(zzrips LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
if(NOT CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE Release)
endif()

find_package(Python 3.12 COMPONENTS Interpreter Development.Module REQUIRED)
execute_process(
  COMMAND "${Python_EXECUTABLE}" -m nanobind --cmake_dir
  OUTPUT_STRIP_TRAILING_WHITESPACE OUTPUT_VARIABLE nanobind_ROOT)
find_package(nanobind CONFIG REQUIRED)

nanobind_add_module(_core NB_STATIC cpp/bindings.cpp)
target_include_directories(_core PRIVATE cpp)
target_compile_options(_core PRIVATE -Wall -Wextra -Wpedantic)
# libstdc++ is linked statically so the wheel runs on slim images without a C++ runtime.
target_link_options(_core PRIVATE -static-libstdc++ -static-libgcc)
install(TARGETS _core LIBRARY DESTINATION zzrips)

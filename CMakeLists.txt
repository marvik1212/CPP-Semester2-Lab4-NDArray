cmake_minimum_required(VERSION 3.16)
project(ndarray)

cmake_policy(SET CMP0135 NEW)

set(CMAKE_CXX_STANDARD 20)

add_library(ndarray_lib INTERFACE)

target_include_directories(ndarray_lib INTERFACE
        ${CMAKE_CURRENT_SOURCE_DIR}/lib
)

# GoogleTest
include(FetchContent)
FetchContent_Declare(
        googletest
        URL https://github.com/google/googletest/archive/refs/heads/main.zip
        DOWNLOAD_EXTRACT_TIMESTAMP true
)
FetchContent_MakeAvailable(googletest)

enable_testing()

# Тесты
add_executable(tests
        test/tests.cpp
)


target_link_libraries(tests PRIVATE
        ndarray_lib
        GTest::gtest_main
)

include(GoogleTest)
gtest_discover_tests(tests)
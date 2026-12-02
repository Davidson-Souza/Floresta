cmake_minimum_required(VERSION 3.18)
project(floresta_ultrafast LANGUAGES C CXX)
include(FetchContent)
if(POLICY CMP0135)
    cmake_policy(SET CMP0135 NEW)
endif()

# Fixed source revision and independently checked archive digest, not a moving tag.
FetchContent_Declare(ultrafast
    URL https://codeload.github.com/shrec/UltrafastSecp256k1/tar.gz/a9f98e46918b490d57a4c8f0427d5f2d8ebc5c38
    URL_HASH SHA256=d4fafb22675b68f8af006755c0470102345fe4a06454c33f6230cf1a710b1ce7
    PATCH_COMMAND ${CMAKE_COMMAND} -DUPSTREAM_SOURCE=<SOURCE_DIR>
        -P ${CMAKE_CURRENT_SOURCE_DIR}/patch-upstream.cmake
)

# Minimal engine profile: no compatibility ABI, wallets, tests, or GPU libraries.
set(SECP256K1_BUILD_LIBBITCOIN ON CACHE BOOL "" FORCE)
set(SECP256K1_BUILD_LIBBITCOIN_BRIDGE OFF CACHE BOOL "" FORCE)
set(SECP256K1_BUILD_LIBBITCOIN_GPU OFF CACHE BOOL "" FORCE)
foreach(backend CUDA ROCM OPENCL METAL)
    set(SECP256K1_BUILD_${backend} OFF CACHE BOOL "" FORCE)
endforeach()
set(SECP256K1_BUILD_SHARED OFF CACHE BOOL "" FORCE)
set(SECP256K1_USE_LTO OFF CACHE BOOL "" FORCE)
set(SECP256K1_FIXED_BASE_DISK_CACHE OFF CACHE BOOL "" FORCE)
# Do not bake the build machine's instruction set into redistributable binaries.
set(SECP256K1_MARCH x86-64 CACHE STRING "" FORCE)
set(SECP256K1_INSTALL ON CACHE BOOL "" FORCE)
set(SECP256K1_INSTALL_PKGCONFIG OFF CACHE BOOL "" FORCE)
FetchContent_MakeAvailable(ultrafast)

add_library(floresta_ultrafast STATIC shim.cpp)
target_compile_features(floresta_ultrafast PRIVATE cxx_std_20)
target_link_libraries(floresta_ultrafast PRIVATE secp256k1::fast)
set_target_properties(floresta_ultrafast PROPERTIES POSITION_INDEPENDENT_CODE ON)
install(TARGETS floresta_ultrafast ARCHIVE DESTINATION lib)

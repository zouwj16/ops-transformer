cmake_minimum_required(VERSION 3.16)
set(SDK_ROOT "$ENV{ASCEND_HOME_PATH}")
find_package(ASC REQUIRED)
project(qfa_c4_hot128 LANGUAGES ASC CXX)
set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

find_path(ACL_INCLUDE acl/acl.h PATHS "${SDK_ROOT}/aarch64-linux/include" "${SDK_ROOT}/include" NO_DEFAULT_PATH)
find_library(ACL_LIBRARY ascendcl PATHS "${SDK_ROOT}/aarch64-linux/lib64" "${SDK_ROOT}/lib64" NO_DEFAULT_PATH)
find_library(ASCENDC_RUNTIME_LIBRARY ascendc_runtime PATHS "${SDK_ROOT}/aarch64-linux/lib64" "${SDK_ROOT}/lib64" "${SDK_ROOT}/aarch64-linux/asc/lib64" NO_DEFAULT_PATH)

add_library(qfa_c4_hot128 SHARED qfa_c4_scatter_commit.asc qfa_c4_hot128_bf16.asc)
set_target_properties(qfa_c4_hot128 PROPERTIES POSITION_INDEPENDENT_CODE ON UNITY_BUILD OFF)
target_compile_options(qfa_c4_hot128 PRIVATE
    $<$<COMPILE_LANGUAGE:ASC>:--npu-arch=dav-3510>
    $<$<COMPILE_LANGUAGE:ASC>:-O2>)
target_include_directories(qfa_c4_hot128 PRIVATE
    "${CMAKE_CURRENT_SOURCE_DIR}"
    "${CMAKE_CURRENT_SOURCE_DIR}/../common/op_kernel"
    "${ACL_INCLUDE}")
foreach(suffix "" "/include" "/include/basic_api" "/include/adv_api" "/include/interface" "/include/tiling"
        "/include/utils" "/include/comm_api" "/impl" "/impl/basic_api")
    if(EXISTS "${SDK_ROOT}/aarch64-linux/asc${suffix}")
        target_include_directories(qfa_c4_hot128 PRIVATE "${SDK_ROOT}/aarch64-linux/asc${suffix}")
    endif()
endforeach()
target_link_libraries(qfa_c4_hot128 PRIVATE m "${ACL_LIBRARY}" "${ASCENDC_RUNTIME_LIBRARY}")

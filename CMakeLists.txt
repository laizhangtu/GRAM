cmake_minimum_required(VERSION 3.14)
project(GRAM_Sim3 LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)

find_package(Python3 COMPONENTS Interpreter Development Development.Module QUIET)
if(Python3_Interpreter_FOUND)
    set(Python_EXECUTABLE "${Python3_EXECUTABLE}" CACHE FILEPATH "Python executable for FindPython compatibility" FORCE)
endif()

function(gram_query_python_expr out_var expr)
    if(NOT Python3_Interpreter_FOUND)
        set(${out_var} "" PARENT_SCOPE)
        return()
    endif()

    execute_process(
        COMMAND ${Python3_EXECUTABLE} -c "${expr}"
        OUTPUT_VARIABLE _gram_python_out
        RESULT_VARIABLE _gram_python_result
        ERROR_QUIET
    )
    if(_gram_python_result EQUAL 0)
        string(STRIP "${_gram_python_out}" _gram_python_out)
    else()
        set(_gram_python_out "")
    endif()

    set(${out_var} "${_gram_python_out}" PARENT_SCOPE)
endfunction()

function(gram_prepare_linux_torch_cuda python_site_packages out_extra_libs out_include_dirs out_ready)
    set(_gram_torch_extra_libs)
    set(_gram_torch_include_dirs)

    if(EXISTS "${python_site_packages}")
        set(_gram_nvidia_root "${python_site_packages}/nvidia")
        if(EXISTS "${_gram_nvidia_root}/cuda_nvrtc/lib/libnvrtc.so.12")
            set(CUDA_nvrtc_LIBRARY "${_gram_nvidia_root}/cuda_nvrtc/lib/libnvrtc.so.12" CACHE FILEPATH "CUDA nvrtc library" FORCE)
            list(APPEND _gram_torch_extra_libs "${_gram_nvidia_root}/cuda_nvrtc/lib/libnvrtc.so.12")
        endif()
        if(EXISTS "${_gram_nvidia_root}/cublas/lib/libcublas.so.12")
            set(CUDA_cublas_LIBRARY "${_gram_nvidia_root}/cublas/lib/libcublas.so.12" CACHE FILEPATH "CUDA cublas library" FORCE)
            list(APPEND _gram_torch_extra_libs "${_gram_nvidia_root}/cublas/lib/libcublas.so.12")
        endif()
        if(EXISTS "${_gram_nvidia_root}/cusolver/lib/libcusolver.so.11")
            set(CUDA_cusolver_LIBRARY "${_gram_nvidia_root}/cusolver/lib/libcusolver.so.11" CACHE FILEPATH "CUDA cusolver library" FORCE)
            list(APPEND _gram_torch_extra_libs "${_gram_nvidia_root}/cusolver/lib/libcusolver.so.11")
        endif()
        if(EXISTS "${_gram_nvidia_root}/cublas/include")
            list(APPEND _gram_torch_include_dirs "${_gram_nvidia_root}/cublas/include")
        endif()
        if(EXISTS "${_gram_nvidia_root}/cusolver/include")
            list(APPEND _gram_torch_include_dirs "${_gram_nvidia_root}/cusolver/include")
        endif()
    endif()

    set(${out_extra_libs} "${_gram_torch_extra_libs}" PARENT_SCOPE)
    set(${out_include_dirs} "${_gram_torch_include_dirs}" PARENT_SCOPE)
    set(${out_ready} ON PARENT_SCOPE)
endfunction()

function(gram_prepare_windows_torch_cuda torch_lib_dir out_ready)
    if(NOT WIN32)
        set(${out_ready} ON PARENT_SCOPE)
        return()
    endif()

    set(_gram_cuda_root_candidates)
    foreach(_gram_cuda_env CUDA_PATH CUDA_HOME CUDAToolkit_ROOT CUDA_TOOLKIT_ROOT_DIR)
        if(DEFINED ENV{${_gram_cuda_env}} AND NOT "$ENV{${_gram_cuda_env}}" STREQUAL "")
            list(APPEND _gram_cuda_root_candidates "$ENV{${_gram_cuda_env}}")
        endif()
    endforeach()
    file(GLOB _gram_cuda_glob LIST_DIRECTORIES true "C:/Program Files/NVIDIA GPU Computing Toolkit/CUDA/v*")
    list(APPEND _gram_cuda_root_candidates ${_gram_cuda_glob})
    list(REMOVE_DUPLICATES _gram_cuda_root_candidates)

    set(_gram_cuda_root "")
    foreach(_gram_candidate IN LISTS _gram_cuda_root_candidates)
        if(EXISTS "${_gram_candidate}/bin/nvcc.exe" AND EXISTS "${_gram_candidate}/include/cuda_runtime.h")
            set(_gram_cuda_root "${_gram_candidate}")
            break()
        endif()
    endforeach()

    if(NOT _gram_cuda_root)
        message(WARNING "GRAM: Torch CUDA build detected, but no CUDA toolkit root was found. Falling back to the CPU stub backend.")
        set(${out_ready} OFF PARENT_SCOPE)
        return()
    endif()

    set(CUDAToolkit_ROOT "${_gram_cuda_root}" CACHE PATH "CUDA toolkit root used by Torch" FORCE)
    set(CUDA_TOOLKIT_ROOT_DIR "${_gram_cuda_root}" CACHE PATH "CUDA toolkit root used by FindCUDA" FORCE)
    set(ENV{CUDA_PATH} "${_gram_cuda_root}")
    set(ENV{CUDAToolkit_ROOT} "${_gram_cuda_root}")
    set(ENV{CUDA_TOOLKIT_ROOT_DIR} "${_gram_cuda_root}")
    if(EXISTS "${_gram_cuda_root}/bin")
        set(ENV{PATH} "${_gram_cuda_root}/bin;$ENV{PATH}")
    endif()

    set(_gram_nvtools_compat_dir "${CMAKE_CURRENT_BINARY_DIR}/generated/nvtoolsext-compat")
    set(_gram_nvtools_include_dir "${_gram_nvtools_compat_dir}/include")
    set(_gram_nvtools_lib_dir "${_gram_nvtools_compat_dir}/lib/x64")
    set(_gram_nvtools_header "${_gram_nvtools_include_dir}/nvToolsExt.h")
    set(_gram_nvtools_dll "${torch_lib_dir}/nvToolsExt64_1.dll")
    set(_gram_nvtools_def "${_gram_nvtools_lib_dir}/nvToolsExt64_1.def")
    set(_gram_nvtools_lib "${_gram_nvtools_lib_dir}/nvToolsExt64_1.lib")

    file(MAKE_DIRECTORY "${_gram_nvtools_include_dir}" "${_gram_nvtools_lib_dir}")
    file(WRITE "${_gram_nvtools_header}" "#pragma once\n#include <nvtx3/nvToolsExt.h>\n")

    if(EXISTS "${_gram_nvtools_dll}" AND NOT EXISTS "${_gram_nvtools_lib}")
        file(WRITE "${_gram_nvtools_def}" "LIBRARY nvToolsExt64_1.dll\nEXPORTS\n  nvtxGetExportTable\n  nvtxMarkA\n  nvtxMarkEx\n  nvtxMarkW\n  nvtxNameCategoryA\n  nvtxNameCategoryW\n  nvtxNameClCommandQueueA\n  nvtxNameClCommandQueueW\n  nvtxNameClContextA\n  nvtxNameClContextW\n  nvtxNameClDeviceA\n  nvtxNameClDeviceW\n  nvtxNameClEventA\n  nvtxNameClEventW\n  nvtxNameClMemObjectA\n  nvtxNameClMemObjectW\n  nvtxNameClProgramA\n  nvtxNameClProgramW\n  nvtxNameClSamplerA\n  nvtxNameClSamplerW\n  nvtxNameCuContextA\n  nvtxNameCuContextW\n  nvtxNameCuDeviceA\n  nvtxNameCuDeviceW\n  nvtxNameCuEventA\n  nvtxNameCuEventW\n  nvtxNameCuStreamA\n  nvtxNameCuStreamW\n  nvtxNameCudaDeviceA\n  nvtxNameCudaDeviceW\n  nvtxNameCudaEventA\n  nvtxNameCudaEventW\n  nvtxNameCudaStreamA\n  nvtxNameCudaStreamW\n  nvtxNameOsThreadA\n  nvtxNameOsThreadW\n  nvtxRangeEnd\n  nvtxRangePop\n  nvtxRangePushA\n  nvtxRangePushEx\n  nvtxRangePushW\n  nvtxRangeStartA\n  nvtxRangeStartEx\n  nvtxRangeStartW\n")

        if(CMAKE_AR)
            file(TO_NATIVE_PATH "${_gram_nvtools_def}" _gram_nvtools_def_native)
            file(TO_NATIVE_PATH "${_gram_nvtools_lib}" _gram_nvtools_lib_native)
            file(TO_NATIVE_PATH "${_gram_nvtools_lib_dir}" _gram_nvtools_lib_dir_native)
            execute_process(
                COMMAND "${CMAKE_AR}" /def:${_gram_nvtools_def_native} /machine:x64 /out:${_gram_nvtools_lib_native}
                WORKING_DIRECTORY "${_gram_nvtools_lib_dir_native}"
                RESULT_VARIABLE _gram_nvtools_result
                OUTPUT_QUIET
                ERROR_VARIABLE _gram_nvtools_error
            )
            if(NOT _gram_nvtools_result EQUAL 0)
                message(WARNING "GRAM: Failed to generate nvToolsExt compatibility import library: ${_gram_nvtools_error}")
            endif()
        else()
            message(WARNING "GRAM: CMAKE_AR is not set, cannot generate nvToolsExt compatibility import library.")
        endif()
    endif()

    if(NOT EXISTS "${_gram_nvtools_lib}")
        message(WARNING "GRAM: nvToolsExt compatibility library is unavailable. Falling back to the CPU stub backend.")
        set(${out_ready} OFF PARENT_SCOPE)
        return()
    endif()

    set(NVTOOLSEXT_PATH "${_gram_nvtools_compat_dir}" CACHE PATH "Compatibility root for nvToolsExt on modern CUDA toolkits" FORCE)
    set(ENV{NVTOOLSEXT_PATH} "${_gram_nvtools_compat_dir}")
    set(${out_ready} ON PARENT_SCOPE)
endfunction()

option(GRAM_USE_TORCH_GPU "Enable LibTorch/CUDA acceleration for GRAM core" ON)
set(GRAM_TORCH_AVAILABLE OFF)
set(GRAM_TORCH_EXTRA_LIBS)
set(GRAM_TORCH_EXTRA_INCLUDE_DIRS)
set(GRAM_TORCH_LINK_LIBRARIES)
if(GRAM_USE_TORCH_GPU AND Python3_Interpreter_FOUND)
    gram_query_python_expr(GRAM_PYTHON_SITE_PACKAGES "import sysconfig; print(sysconfig.get_paths().get('purelib', ''), end='')")

    gram_query_python_expr(GRAM_TORCH_CMAKE_PREFIX "import torch; print(torch.utils.cmake_prefix_path, end='')")
    gram_query_python_expr(GRAM_TORCH_CUDA_VERSION "import torch; print(getattr(torch.version, 'cuda', '') or '', end='')")
    gram_query_python_expr(GRAM_TORCH_LIB_DIR "import os, torch; print(os.path.join(os.path.dirname(torch.__file__), 'lib'), end='')")

    if(EXISTS "${GRAM_TORCH_CMAKE_PREFIX}")
        set(Torch_DIR "${GRAM_TORCH_CMAKE_PREFIX}/Torch" CACHE PATH "Torch CMake package directory" FORCE)
        set(Caffe2_DIR "${GRAM_TORCH_CMAKE_PREFIX}/Caffe2" CACHE PATH "Caffe2 CMake package directory" FORCE)
        list(PREPEND CMAKE_PREFIX_PATH "${GRAM_TORCH_CMAKE_PREFIX}")
    endif()

    set(GRAM_CAN_ATTEMPT_TORCH ON)
    if(WIN32 AND GRAM_TORCH_CUDA_VERSION)
        gram_prepare_windows_torch_cuda("${GRAM_TORCH_LIB_DIR}" GRAM_CAN_ATTEMPT_TORCH)
    elseif(UNIX AND NOT APPLE)
        gram_prepare_linux_torch_cuda(
            "${GRAM_PYTHON_SITE_PACKAGES}"
            GRAM_TORCH_EXTRA_LIBS
            GRAM_TORCH_EXTRA_INCLUDE_DIRS
            GRAM_CAN_ATTEMPT_TORCH)
    endif()

    if(GRAM_CAN_ATTEMPT_TORCH)
        find_package(Torch QUIET)
        if(Torch_FOUND)
            set(GRAM_TORCH_AVAILABLE ON)
            add_compile_definitions(GRAM_WITH_TORCH=1)
            set(CMAKE_CXX_FLAGS "${CMAKE_CXX_FLAGS} ${TORCH_CXX_FLAGS}")
            set(GRAM_TORCH_LINK_LIBRARIES ${TORCH_LIBRARIES})
            list(FILTER GRAM_TORCH_LINK_LIBRARIES EXCLUDE REGEX "NOTFOUND")
            list(APPEND GRAM_TORCH_LINK_LIBRARIES ${GRAM_TORCH_EXTRA_LIBS})
            list(REMOVE_DUPLICATES GRAM_TORCH_LINK_LIBRARIES)
        endif()
    endif()
endif()

if(GRAM_USE_TORCH_GPU AND NOT GRAM_TORCH_AVAILABLE)
    message(STATUS "GRAM: building without Torch GPU backend; gram/src/gpu_backend_stub.cpp will be used.")
endif()

# Dependencies
find_package(Eigen3 3.3 REQUIRED NO_MODULE)

# Core static library
set(GRAM_HEADERS
    gram/include/gram/types.hpp
    gram/include/gram/gpu_backend.hpp
    gram/include/gram/spatial_compat.hpp
    gram/include/gram/svd_solver.hpp
    gram/include/gram/clique.hpp
    gram/include/gram/refinement.hpp
    gram/include/gram/registration.hpp
    gram/include/gram/eval.hpp
)
set(GRAM_SOURCES
    gram/src/gpu_backend_stub.cpp
    gram/src/spatial_compat.cpp
    gram/src/svd_solver.cpp
    gram/src/clique.cpp
    gram/src/refinement.cpp
    gram/src/registration.cpp
    gram/src/eval.cpp
)

if(GRAM_TORCH_AVAILABLE)
    list(REMOVE_ITEM GRAM_SOURCES gram/src/gpu_backend_stub.cpp)
    list(APPEND GRAM_SOURCES gram/src/gpu_backend.cpp)
endif()

add_library(gram_core STATIC ${GRAM_SOURCES} ${GRAM_HEADERS})
set_target_properties(gram_core PROPERTIES POSITION_INDEPENDENT_CODE ON)
target_include_directories(gram_core PUBLIC gram/include)
target_link_libraries(gram_core PUBLIC Eigen3::Eigen)
if(GRAM_TORCH_AVAILABLE)
    target_include_directories(gram_core PUBLIC ${TORCH_INCLUDE_DIRS})
    if(GRAM_TORCH_EXTRA_INCLUDE_DIRS)
        target_include_directories(gram_core SYSTEM PUBLIC ${GRAM_TORCH_EXTRA_INCLUDE_DIRS})
    endif()
    target_link_libraries(gram_core PUBLIC ${GRAM_TORCH_LINK_LIBRARIES})
endif()

# C++ Demo
add_executable(gram_demo gram/src/main.cpp)
target_link_libraries(gram_demo PRIVATE gram_core)

# Optional pybind11 bindings
option(GRAM_BUILD_PYTHON "Build pybind11 Python bindings" ON)
if(GRAM_BUILD_PYTHON)
    set(PYBIND11_FINDPYTHON ON)
    find_package(Python COMPONENTS Interpreter Development.Module REQUIRED)
    find_package(pybind11 REQUIRED)
    if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/python/bindings.cpp")
        set(GRAM_PYBIND_SRC python/bindings.cpp)
    else()
        set(GRAM_PYBIND_SRC bindings/bindings.cpp)
    endif()
    pybind11_add_module(pygram ${GRAM_PYBIND_SRC})
    target_link_libraries(pygram PRIVATE gram_core)
    if(GRAM_TORCH_AVAILABLE)
        find_library(TORCH_PYTHON_LIB torch_python
                     PATHS "${TORCH_INSTALL_PREFIX}/lib"
                     NO_DEFAULT_PATH)
        if(TORCH_PYTHON_LIB)
            target_link_libraries(pygram PRIVATE ${TORCH_PYTHON_LIB})
        endif()
        if(WIN32 AND EXISTS "${GRAM_TORCH_LIB_DIR}")
            file(GLOB GRAM_TORCH_RUNTIME_DLLS "${GRAM_TORCH_LIB_DIR}/*.dll")
            if(GRAM_TORCH_RUNTIME_DLLS)
                add_custom_command(
                    TARGET pygram POST_BUILD
                    COMMAND ${CMAKE_COMMAND} -E copy_if_different
                            ${GRAM_TORCH_RUNTIME_DLLS}
                            $<TARGET_FILE_DIR:pygram>
                    COMMAND_EXPAND_LISTS
                )
            endif()
        endif()
    endif()
endif()


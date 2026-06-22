cmake_minimum_required(VERSION 3.23)
project(GRAM_Sim3 LANGUAGES CXX)

set(CMAKE_EXPORT_COMPILE_COMMANDS ON)

option(GRAM_BUILD_PYTHON "Build pybind11 Python bindings" ON)
option(GRAM_USE_TORCH_GPU "Enable LibTorch/CUDA acceleration for GRAM core" ON)
option(GRAM_REQUIRE_TORCH_GPU "Fail configuration if the requested Torch/CUDA backend is unavailable" OFF)

if(GRAM_BUILD_PYTHON)
    find_package(Python 3 REQUIRED COMPONENTS Interpreter Development.Module)
elseif(GRAM_USE_TORCH_GPU)
    find_package(Python 3 QUIET COMPONENTS Interpreter)
endif()

function(gram_query_torch_metadata out_found)
    if(NOT Python_Interpreter_FOUND)
        set(${out_found} OFF PARENT_SCOPE)
        return()
    endif()

    execute_process(
        COMMAND "${Python_EXECUTABLE}" -c [=[
import json
import os
import sysconfig
import torch
from torch.utils.cpp_extension import CUDA_HOME

print(json.dumps({
    "site_packages": sysconfig.get_paths().get("purelib", ""),
    "cmake_prefix": torch.utils.cmake_prefix_path,
    "cuda_version": getattr(torch.version, "cuda", "") or "",
    "cuda_home": CUDA_HOME or "",
    "lib_dir": os.path.join(os.path.dirname(torch.__file__), "lib"),
}), end="")
]=]
        OUTPUT_VARIABLE _gram_torch_metadata
        RESULT_VARIABLE _gram_torch_result
        ERROR_QUIET
    )
    if(NOT _gram_torch_result EQUAL 0 OR NOT _gram_torch_metadata)
        set(${out_found} OFF PARENT_SCOPE)
        return()
    endif()

    foreach(_gram_key site_packages cmake_prefix cuda_version cuda_home lib_dir)
        string(JSON _gram_value ERROR_VARIABLE _gram_json_error GET "${_gram_torch_metadata}" "${_gram_key}")
        if(_gram_json_error)
            set(${out_found} OFF PARENT_SCOPE)
            return()
        endif()
        string(TOUPPER "${_gram_key}" _gram_key_upper)
        set("GRAM_TORCH_${_gram_key_upper}" "${_gram_value}" PARENT_SCOPE)
    endforeach()

    set(${out_found} ON PARENT_SCOPE)
endfunction()

function(gram_prepare_linux_torch_cuda
        python_site_packages
        torch_cuda_home
        out_extra_libs
        out_include_dirs
        out_ready)
    set(_gram_torch_extra_libs)
    set(_gram_torch_include_dirs)
    set(_gram_cuda_root_candidates)

    if(torch_cuda_home)
        list(APPEND _gram_cuda_root_candidates
            "${torch_cuda_home}/targets/${CMAKE_SYSTEM_PROCESSOR}-linux"
            "${torch_cuda_home}")
    endif()

    set(_gram_nvidia_root "${python_site_packages}/nvidia")
    if(IS_DIRECTORY "${_gram_nvidia_root}")
        file(GLOB _gram_nvidia_cuda_roots LIST_DIRECTORIES TRUE "${_gram_nvidia_root}/*")
        list(APPEND _gram_cuda_root_candidates ${_gram_nvidia_cuda_roots})

        foreach(_gram_library_var nvrtc cublas cusolver)
            file(GLOB _gram_library_matches
                LIST_DIRECTORIES FALSE
                "${_gram_nvidia_root}/lib/lib${_gram_library_var}.so*"
                "${_gram_nvidia_root}/*/lib/lib${_gram_library_var}.so*"
                "${_gram_nvidia_root}/*/*/lib/lib${_gram_library_var}.so*")
            if(_gram_library_matches)
                list(SORT _gram_library_matches COMPARE NATURAL ORDER DESCENDING)
                list(GET _gram_library_matches 0 _gram_library)
                list(APPEND _gram_torch_extra_libs "${_gram_library}")
                set("CUDA_${_gram_library_var}_LIBRARY" "${_gram_library}"
                    CACHE FILEPATH "CUDA ${_gram_library_var} library used by Torch")
            endif()
        endforeach()

        foreach(_gram_header cublas_v2.h cusolverDn.h)
            file(GLOB _gram_header_matches
                LIST_DIRECTORIES FALSE
                "${_gram_nvidia_root}/include/${_gram_header}"
                "${_gram_nvidia_root}/*/include/${_gram_header}"
                "${_gram_nvidia_root}/*/*/include/${_gram_header}")
            foreach(_gram_header_path IN LISTS _gram_header_matches)
                get_filename_component(_gram_include_dir "${_gram_header_path}" DIRECTORY)
                list(APPEND _gram_torch_include_dirs "${_gram_include_dir}")
            endforeach()
        endforeach()
    endif()

    list(REMOVE_DUPLICATES _gram_cuda_root_candidates)
    foreach(_gram_cuda_root IN LISTS _gram_cuda_root_candidates)
        if(EXISTS "${_gram_cuda_root}/include/cuda_runtime.h")
            if(NOT CUDAToolkit_ROOT)
                set(CUDAToolkit_ROOT "${_gram_cuda_root}" CACHE PATH "CUDA toolkit root used by Torch" FORCE)
            endif()
            if(NOT CUDA_TOOLKIT_ROOT_DIR)
                set(CUDA_TOOLKIT_ROOT_DIR "${_gram_cuda_root}" CACHE PATH "CUDA toolkit root used by FindCUDA" FORCE)
            endif()
            break()
        endif()
    endforeach()

    list(REMOVE_DUPLICATES _gram_torch_extra_libs)
    list(REMOVE_DUPLICATES _gram_torch_include_dirs)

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

set(GRAM_TORCH_AVAILABLE OFF)
set(GRAM_TORCH_METADATA_FOUND OFF)
set(GRAM_TORCH_EXTRA_LIBS)
set(GRAM_TORCH_EXTRA_INCLUDE_DIRS)
set(GRAM_TORCH_LINK_LIBRARIES)
set(GRAM_TORCH_COMPILE_OPTIONS)
if(GRAM_USE_TORCH_GPU AND Python_Interpreter_FOUND)
    gram_query_torch_metadata(GRAM_TORCH_METADATA_FOUND)
endif()

if(GRAM_USE_TORCH_GPU AND GRAM_TORCH_METADATA_FOUND)
    if(EXISTS "${GRAM_TORCH_CMAKE_PREFIX}")
        if(NOT Torch_DIR)
            set(Torch_DIR "${GRAM_TORCH_CMAKE_PREFIX}/Torch" CACHE PATH "Torch CMake package directory")
        endif()
        if(NOT Caffe2_DIR)
            set(Caffe2_DIR "${GRAM_TORCH_CMAKE_PREFIX}/Caffe2" CACHE PATH "Caffe2 CMake package directory")
        endif()
        list(PREPEND CMAKE_PREFIX_PATH "${GRAM_TORCH_CMAKE_PREFIX}")
    endif()

    set(GRAM_CAN_ATTEMPT_TORCH ON)
    if(WIN32 AND GRAM_TORCH_CUDA_VERSION)
        gram_prepare_windows_torch_cuda("${GRAM_TORCH_LIB_DIR}" GRAM_CAN_ATTEMPT_TORCH)
    elseif(UNIX AND NOT APPLE)
        gram_prepare_linux_torch_cuda(
            "${GRAM_TORCH_SITE_PACKAGES}"
            "${GRAM_TORCH_CUDA_HOME}"
            GRAM_TORCH_EXTRA_LIBS
            GRAM_TORCH_EXTRA_INCLUDE_DIRS
            GRAM_CAN_ATTEMPT_TORCH)
    endif()

    if(GRAM_CAN_ATTEMPT_TORCH)
        if(DEFINED CMAKE_FIND_USE_SYSTEM_ENVIRONMENT_PATH)
            set(_gram_find_use_system_environment_path "${CMAKE_FIND_USE_SYSTEM_ENVIRONMENT_PATH}")
            set(_gram_had_find_use_system_environment_path ON)
        else()
            set(_gram_had_find_use_system_environment_path OFF)
        endif()
        set(CMAKE_FIND_USE_SYSTEM_ENVIRONMENT_PATH OFF)
        find_package(Torch QUIET)
        if(_gram_had_find_use_system_environment_path)
            set(CMAKE_FIND_USE_SYSTEM_ENVIRONMENT_PATH "${_gram_find_use_system_environment_path}")
        else()
            unset(CMAKE_FIND_USE_SYSTEM_ENVIRONMENT_PATH)
        endif()
        if(Torch_FOUND)
            set(GRAM_TORCH_AVAILABLE ON)
            set(GRAM_TORCH_LINK_LIBRARIES ${TORCH_LIBRARIES})
            list(FILTER GRAM_TORCH_LINK_LIBRARIES EXCLUDE REGEX "NOTFOUND")
            list(APPEND GRAM_TORCH_LINK_LIBRARIES ${GRAM_TORCH_EXTRA_LIBS})
            list(REMOVE_DUPLICATES GRAM_TORCH_LINK_LIBRARIES)
            if(TORCH_CXX_FLAGS)
                separate_arguments(GRAM_TORCH_COMPILE_OPTIONS NATIVE_COMMAND "${TORCH_CXX_FLAGS}")
            endif()
        endif()
    endif()
endif()

if(GRAM_REQUIRE_TORCH_GPU AND (NOT GRAM_TORCH_AVAILABLE OR NOT GRAM_TORCH_CUDA_VERSION))
    message(FATAL_ERROR
        "GRAM_REQUIRE_TORCH_GPU=ON, but a CUDA-enabled Torch installation was not found. "
        "Activate the intended Python environment and install CUDA-enabled PyTorch before configuring.")
endif()

if(GRAM_USE_TORCH_GPU AND NOT GRAM_TORCH_AVAILABLE)
    message(STATUS "GRAM: building without Torch GPU backend; gram/src/gpu_backend_stub.cpp will be used.")
endif()

# Dependencies
find_package(Eigen3 3.3 REQUIRED NO_MODULE)

add_subdirectory(gram)

if(GRAM_BUILD_PYTHON)
    add_subdirectory(bindings)
endif()

if(GRAM_TORCH_AVAILABLE)
    if(GRAM_TORCH_CUDA_VERSION)
        set(_gram_backend "Torch (CUDA ${GRAM_TORCH_CUDA_VERSION})")
    else()
        set(_gram_backend "Torch (CPU)")
    endif()
else()
    set(_gram_backend "CPU stub")
endif()
message(STATUS "GRAM: backend=${_gram_backend}, Python bindings=${GRAM_BUILD_PYTHON}")

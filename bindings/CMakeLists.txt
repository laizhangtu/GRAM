set(PYBIND11_FINDPYTHON ON)
if(NOT pybind11_DIR)
    execute_process(
        COMMAND "${Python_EXECUTABLE}" -c
            "import pybind11; print(pybind11.get_cmake_dir(), end='')"
        OUTPUT_VARIABLE _gram_pybind11_cmake_dir
        RESULT_VARIABLE _gram_pybind11_result
        ERROR_QUIET
    )
    if(_gram_pybind11_result EQUAL 0 AND IS_DIRECTORY "${_gram_pybind11_cmake_dir}")
        set(pybind11_DIR "${_gram_pybind11_cmake_dir}"
            CACHE PATH "pybind11 CMake package directory")
    endif()
endif()

find_package(pybind11 CONFIG REQUIRED)
pybind11_add_module(pygram bindings.cpp)
target_link_libraries(pygram PRIVATE gram_core)

if(GRAM_TORCH_AVAILABLE AND UNIX AND NOT APPLE)
    set_target_properties(pygram PROPERTIES INSTALL_RPATH "$ORIGIN/torch/lib")
endif()

install(TARGETS pygram
        LIBRARY DESTINATION .
        RUNTIME DESTINATION .)

if(GRAM_TORCH_AVAILABLE)
    find_library(TORCH_PYTHON_LIB torch_python
        PATHS "${GRAM_TORCH_LIB_DIR}"
        NO_DEFAULT_PATH
        NO_CACHE)
    if(TORCH_PYTHON_LIB)
        target_link_libraries(pygram PRIVATE "${TORCH_PYTHON_LIB}")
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

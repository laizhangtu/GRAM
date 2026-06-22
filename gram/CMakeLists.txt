set(GRAM_HEADERS
    include/gram/types.hpp
    include/gram/gpu_backend.hpp
    include/gram/spatial_compat.hpp
    include/gram/svd_solver.hpp
    include/gram/clique.hpp
    include/gram/refinement.hpp
    include/gram/registration.hpp
    include/gram/eval.hpp
)

set(GRAM_SOURCES
    src/spatial_compat.cpp
    src/svd_solver.cpp
    src/clique.cpp
    src/refinement.cpp
    src/registration.cpp
    src/eval.cpp
)

if(GRAM_TORCH_AVAILABLE)
    list(APPEND GRAM_SOURCES src/gpu_backend.cpp)
else()
    list(APPEND GRAM_SOURCES src/gpu_backend_stub.cpp)
endif()

add_library(gram_core STATIC ${GRAM_SOURCES} ${GRAM_HEADERS})
set_target_properties(gram_core PROPERTIES POSITION_INDEPENDENT_CODE ON)
target_compile_features(gram_core PUBLIC cxx_std_17)
target_include_directories(gram_core
    PUBLIC
        "$<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>"
)
target_link_libraries(gram_core PUBLIC Eigen3::Eigen)

if(GRAM_TORCH_AVAILABLE)
    target_compile_definitions(gram_core PUBLIC GRAM_WITH_TORCH=1)
    if(GRAM_TORCH_COMPILE_OPTIONS)
        target_compile_options(gram_core PUBLIC ${GRAM_TORCH_COMPILE_OPTIONS})
    endif()
    if(TORCH_INCLUDE_DIRS OR GRAM_TORCH_EXTRA_INCLUDE_DIRS)
        target_include_directories(gram_core SYSTEM PUBLIC
            ${TORCH_INCLUDE_DIRS}
            ${GRAM_TORCH_EXTRA_INCLUDE_DIRS}
        )
    endif()
    target_link_libraries(gram_core PUBLIC ${GRAM_TORCH_LINK_LIBRARIES})
endif()

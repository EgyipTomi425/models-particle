cmake_minimum_required(VERSION 3.28)

project(combined_dataset_builder LANGUAGES CXX)

find_package(cudf CONFIG REQUIRED)

add_executable(combined_dataset_builder
    src/main.cpp
    src/combined_dataset.cpp
)

target_sources(combined_dataset_builder
    PRIVATE
    FILE_SET cxx_modules TYPE CXX_MODULES
    FILES src/combined_dataset.cppm
)

target_compile_features(combined_dataset_builder PRIVATE cxx_std_20)
target_link_libraries(combined_dataset_builder PRIVATE cudf::cudf)

install(TARGETS combined_dataset_builder RUNTIME DESTINATION bin)

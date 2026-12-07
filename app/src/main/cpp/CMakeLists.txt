cmake_minimum_required(VERSION 3.22.1)
project(sleepmate_yunet LANGUAGES C CXX)

set(CMAKE_CXX_STANDARD 11)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_POSITION_INDEPENDENT_CODE ON)

add_library(sleepmate_yunet SHARED
    native_yunet_jni.cpp
    libfacedetection/facedetectcnn.cpp
    libfacedetection/facedetectcnn-model.cpp
    libfacedetection/facedetectcnn-data.cpp
)

target_include_directories(sleepmate_yunet PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/libfacedetection
)

target_compile_definitions(sleepmate_yunet PRIVATE _ENABLE_NEON _ENABLE_INT8)
target_compile_options(sleepmate_yunet PRIVATE -O3 -ffunction-sections -fdata-sections)
target_link_options(sleepmate_yunet PRIVATE -Wl,--gc-sections)

find_library(log-lib log)
target_link_libraries(sleepmate_yunet PRIVATE ${log-lib})

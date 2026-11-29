cmake_minimum_required(VERSION 3.22)
project(llamaclassify C CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_POSITION_INDEPENDENT_CODE ON)

if(MSVC)
    # Prevent std::mutex ABI mismatch when llamaclassify.dll is loaded into processes (e.g., JDK 17)
    # that preload an older msvcp140.dll.
    add_compile_definitions(_DISABLE_CONSTEXPR_MUTEX_CONSTRUCTOR)
endif()

if(NOT DEFINED LLAMA_SRC OR "${LLAMA_SRC}" STREQUAL "")
    message(FATAL_ERROR "LLAMA_SRC must point to a llama.cpp source tree")
endif()

# Build llama.cpp & ggml statically with minimal footprint for classification-only inference.
set(BUILD_SHARED_LIBS OFF CACHE BOOL "" FORCE)
set(LLAMA_BUILD_COMMON OFF CACHE BOOL "" FORCE)
set(LLAMA_BUILD_TESTS OFF CACHE BOOL "" FORCE)
set(LLAMA_BUILD_EXAMPLES OFF CACHE BOOL "" FORCE)
set(LLAMA_BUILD_TOOLS OFF CACHE BOOL "" FORCE)
set(LLAMA_BUILD_SERVER OFF CACHE BOOL "" FORCE)
set(LLAMA_BUILD_APP OFF CACHE BOOL "" FORCE)
set(LLAMA_CURL OFF CACHE BOOL "" FORCE)
set(LLAMA_OPENSSL OFF CACHE BOOL "" FORCE)
set(GGML_NATIVE OFF CACHE BOOL "" FORCE)
set(GGML_OPENMP OFF CACHE BOOL "" FORCE)
set(GGML_LLAMAFILE OFF CACHE BOOL "" FORCE)
set(GGML_CPU_KLEIDIAI OFF CACHE BOOL "" FORCE)

add_subdirectory(${LLAMA_SRC} build-llama)

set(LC_SOURCES
    src/llamaclassify.cpp
)

if(ANDROID)
    list(APPEND LC_SOURCES jni/llamaclassify_jni.cpp)
else()
    if(DEFINED JAVA_HOME AND EXISTS "${JAVA_HOME}/include/jni.h")
        set(LC_HAS_JNI ON)
    else()
        find_package(JNI QUIET)
        if(JNI_FOUND)
            set(LC_HAS_JNI ON)
        endif()
    endif()
    if(LC_HAS_JNI)
        list(APPEND LC_SOURCES jni/llamaclassify_jni.cpp)
    else()
        message(WARNING "JNI headers not found; building llamaclassify without JNI adapter")
    endif()
endif()

add_library(llamaclassify SHARED ${LC_SOURCES})
target_compile_definitions(llamaclassify PRIVATE LC_BUILD LC_SHARED)
target_include_directories(llamaclassify
    PUBLIC
        ${CMAKE_CURRENT_SOURCE_DIR}/include
    PRIVATE
        ${LLAMA_SRC}/src
)
target_link_libraries(llamaclassify PRIVATE llama ggml)

if(ANDROID)
    target_link_libraries(llamaclassify PRIVATE android log)
    target_link_options(llamaclassify PRIVATE "-Wl,--gc-sections" "-Wl,-z,max-page-size=16384")
else()
    if(LC_HAS_JNI)
        if(DEFINED JAVA_HOME AND EXISTS "${JAVA_HOME}/include/jni.h")
            target_include_directories(llamaclassify PRIVATE "${JAVA_HOME}/include")
            if(WIN32)
                target_include_directories(llamaclassify PRIVATE "${JAVA_HOME}/include/win32")
            elseif(APPLE)
                target_include_directories(llamaclassify PRIVATE "${JAVA_HOME}/include/darwin")
            else()
                target_include_directories(llamaclassify PRIVATE "${JAVA_HOME}/include/linux")
            endif()
        else()
            target_include_directories(llamaclassify PRIVATE ${JNI_INCLUDE_DIRS})
        endif()
    endif()

    if(MSVC)
        target_compile_options(llamaclassify PRIVATE /utf-8)
    endif()

    add_executable(lc_bench cli/lc_bench.cpp)
    target_compile_definitions(lc_bench PRIVATE LC_SHARED)
    target_link_libraries(lc_bench PRIVATE llamaclassify)
    target_include_directories(lc_bench PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}/include
        ${LLAMA_SRC}/vendor
    )
    if(MSVC)
        target_compile_options(lc_bench PRIVATE /utf-8)
    endif()
    if(WIN32)
        target_link_libraries(lc_bench PRIVATE shell32)
    endif()
endif()

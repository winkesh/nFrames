cmake_minimum_required(VERSION 3.24)
project(nframes CXX CUDA RC)
set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CUDA_STANDARD 20)
set(CMAKE_CUDA_ARCHITECTURES 86)  # RTX 30 natively; RTX 40/50 run the embedded PTX
find_package(CUDAToolkit REQUIRED)
set(TRT_ROOT C:/TensorRT CACHE PATH "TensorRT 10.x for Windows (the unpacked zip)")

# src/gen.cu holds all the CUDA and TensorRT code; nframes.cpp only includes gen.h. The app is a tray program with no
# console; started with arguments it runs a scripted test instead (redirect its output to read it). Its folder,
# dist/nFrames, holds all it needs: the exe, the TensorRT runtime DLL and the engines (scripts/build_engines.ps1).
add_executable(nframes src/nframes.cpp src/gen.cu src/nframes.rc)
target_compile_options(nframes PRIVATE $<$<COMPILE_LANGUAGE:CXX>:/EHsc /permissive- /W3 /utf-8>
                                       $<$<COMPILE_LANGUAGE:CUDA>:-O3 -Xcompiler=/Zc:preprocessor>)
target_compile_definitions(nframes PRIVATE UNICODE _UNICODE NOMINMAX WIN32_LEAN_AND_MEAN _CRT_SECURE_NO_WARNINGS)
target_include_directories(nframes PRIVATE ${TRT_ROOT}/include)
target_link_libraries(nframes PRIVATE d3d11 d2d1 dwrite dxgi dwmapi shell32 pdh windowsapp CUDA::cudart_static
                                      ${TRT_ROOT}/lib/nvinfer_10.lib)
target_link_options(nframes PRIVATE /SUBSYSTEM:WINDOWS /ENTRY:wmainCRTStartup)

set(DIST ${CMAKE_CURRENT_SOURCE_DIR}/dist/nFrames)
set_target_properties(nframes PROPERTIES OUTPUT_NAME nFrames RUNTIME_OUTPUT_DIRECTORY ${DIST})
add_custom_command(TARGET nframes POST_BUILD  # the full runtime: the 35 MB nvinfer_lean refuses these engines
    COMMAND ${CMAKE_COMMAND} -E copy_if_different ${TRT_ROOT}/bin/nvinfer_10.dll ${DIST})

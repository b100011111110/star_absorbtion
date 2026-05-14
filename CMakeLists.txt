cmake_minimum_required(VERSION 3.18)
project(NBodySimulation LANGUAGES CXX C CUDA)

# Output the compiled executable to the project root directory
set(CMAKE_RUNTIME_OUTPUT_DIRECTORY "${CMAKE_CURRENT_SOURCE_DIR}")

find_package(glfw3 REQUIRED)
find_package(OpenGL REQUIRED)

set(IMGUI_DIR "${CMAKE_CURRENT_SOURCE_DIR}/vendor/imgui")
set(IMGUI_SOURCES
    ${IMGUI_DIR}/imgui.cpp
    ${IMGUI_DIR}/imgui_draw.cpp
    ${IMGUI_DIR}/imgui_tables.cpp
    ${IMGUI_DIR}/imgui_widgets.cpp
    ${IMGUI_DIR}/backends/imgui_impl_glfw.cpp
    ${IMGUI_DIR}/backends/imgui_impl_opengl3.cpp
)

add_executable(nbody main.cpp kernel.cu glad.c ${IMGUI_SOURCES})

target_include_directories(nbody PRIVATE 
    "${CMAKE_CURRENT_SOURCE_DIR}/include"
    "${IMGUI_DIR}" 
    "${IMGUI_DIR}/backends"
)

target_link_libraries(nbody PRIVATE glfw OpenGL::GL ${CMAKE_DL_LIBS})

#include <glad/glad.h>
#include <GLFW/glfw3.h>
#include <cuda_runtime.h>
#include <cuda_gl_interop.h>
#include <iostream>
#include <vector>
#include <math.h>

#include "imgui.h"
#include "imgui_impl_glfw.h"
#include "imgui_impl_opengl3.h"

#include "kernel.h"
#include "PhysicsConstants.h"

// Basic matrices
struct Mat4 { float m[16]; };
Mat4 createPerspective(float fov, float aspect, float near, float far) {
    Mat4 mat = {0};
    float f = 1.0f / tanf(fov / 2.0f);
    mat.m[0] = f / aspect;
    mat.m[5] = f;
    mat.m[10] = (far + near) / (near - far);
    mat.m[11] = -1.0f;
    mat.m[14] = (2.0f * far * near) / (near - far);
    return mat;
}
Mat4 createLookAt(float3 eye, float3 center, float3 up) {
    float3 f = {center.x - eye.x, center.y - eye.y, center.z - eye.z};
    float lenF = sqrtf(f.x*f.x + f.y*f.y + f.z*f.z);
    f.x /= lenF; f.y /= lenF; f.z /= lenF;
    
    float3 s = {f.y * up.z - f.z * up.y, f.z * up.x - f.x * up.z, f.x * up.y - f.y * up.x};
    float lenS = sqrtf(s.x*s.x + s.y*s.y + s.z*s.z);
    s.x /= lenS; s.y /= lenS; s.z /= lenS;
    
    float3 u = {s.y * f.z - s.z * f.y, s.z * f.x - s.x * f.z, s.x * f.y - s.y * f.x};
    
    Mat4 mat = {0};
    mat.m[0] = s.x; mat.m[4] = s.y; mat.m[8] = s.z; mat.m[12] = -(s.x*eye.x + s.y*eye.y + s.z*eye.z);
    mat.m[1] = u.x; mat.m[5] = u.y; mat.m[9] = u.z; mat.m[13] = -(u.x*eye.x + u.y*eye.y + u.z*eye.z);
    mat.m[2] = -f.x; mat.m[6] = -f.y; mat.m[10] = -f.z; mat.m[14] = (f.x*eye.x + f.y*eye.y + f.z*eye.z);
    mat.m[3] = 0.0f; mat.m[7] = 0.0f; mat.m[11] = 0.0f; mat.m[15] = 1.0f;
    return mat;
}

const char* vertexShaderSource = R"(
#version 330 core
layout (location = 0) in vec4 aPos;
out vec4 particleColor;
uniform mat4 view;
uniform mat4 projection;
void main() {
    if (aPos.w == 0.0) {
        gl_Position = vec4(-1000.0, -1000.0, -1000.0, 1.0);
        particleColor = vec4(0.0);
        return;
    }
    gl_Position = projection * view * vec4(aPos.xyz, 1.0);
    gl_PointSize = 1.0;
    
    float dist = length(aPos.xyz);
    float t = clamp(dist / 100.0, 0.0, 1.0);
    vec3 colorCore = vec3(1.0, 0.9, 0.5);
    vec3 colorOut = vec3(1.0, 0.3, 0.0);
    vec3 colorFar = vec3(0.2, 0.4, 0.8);
    vec3 col = mix(colorCore, mix(colorOut, colorFar, t), t);
    particleColor = vec4(col, 0.6);
}
)";

const char* fragmentShaderSource = R"(
#version 330 core
in vec4 particleColor;
out vec4 FragColor;
void main() {
    if (particleColor.a == 0.0) discard;
    FragColor = particleColor;
}
)";

int main() {
    // Force NVIDIA GPU for OpenGL to avoid CUDA GL Interop errors on Optimus laptops (dual-GPU systems).
    // This ensures OpenGL runs on the same discrete GPU as CUDA.
    setenv("__NV_PRIME_RENDER_OFFLOAD", "1", 1);
    setenv("__GLX_VENDOR_LIBRARY_NAME", "nvidia", 1);

    if (!glfwInit()) return -1;
    
    glfwWindowHint(GLFW_CONTEXT_VERSION_MAJOR, 3);
    glfwWindowHint(GLFW_CONTEXT_VERSION_MINOR, 3);
    glfwWindowHint(GLFW_OPENGL_PROFILE, GLFW_OPENGL_CORE_PROFILE);
    
    GLFWwindow* window = glfwCreateWindow(1920, 1080, "Black Hole Star Absorption", NULL, NULL);
    if (!window) { glfwTerminate(); return -1; }
    glfwMakeContextCurrent(window);
    
    if (!gladLoadGLLoader((GLADloadproc)glfwGetProcAddress)) return -1;
    
    // Setup ImGui
    IMGUI_CHECKVERSION();
    ImGui::CreateContext();
    ImGuiIO& io = ImGui::GetIO(); (void)io;
    ImGui::StyleColorsDark();
    ImGui_ImplGlfw_InitForOpenGL(window, true);
    ImGui_ImplOpenGL3_Init("#version 330");

    // Compile Shaders
    GLuint vertexShader = glCreateShader(GL_VERTEX_SHADER);
    glShaderSource(vertexShader, 1, &vertexShaderSource, NULL);
    glCompileShader(vertexShader);
    
    int success;
    char infoLog[512];
    glGetShaderiv(vertexShader, GL_COMPILE_STATUS, &success);
    if (!success) {
        glGetShaderInfoLog(vertexShader, 512, NULL, infoLog);
        std::cerr << "ERROR::SHADER::VERTEX::COMPILATION_FAILED\n" << infoLog << std::endl;
    }
    
    GLuint fragmentShader = glCreateShader(GL_FRAGMENT_SHADER);
    glShaderSource(fragmentShader, 1, &fragmentShaderSource, NULL);
    glCompileShader(fragmentShader);
    
    glGetShaderiv(fragmentShader, GL_COMPILE_STATUS, &success);
    if (!success) {
        glGetShaderInfoLog(fragmentShader, 512, NULL, infoLog);
        std::cerr << "ERROR::SHADER::FRAGMENT::COMPILATION_FAILED\n" << infoLog << std::endl;
    }
    
    GLuint shaderProgram = glCreateProgram();
    glAttachShader(shaderProgram, vertexShader);
    glAttachShader(shaderProgram, fragmentShader);
    glLinkProgram(shaderProgram);
    
    glGetProgramiv(shaderProgram, GL_LINK_STATUS, &success);
    if (!success) {
        glGetProgramInfoLog(shaderProgram, 512, NULL, infoLog);
        std::cerr << "ERROR::SHADER::PROGRAM::LINKING_FAILED\n" << infoLog << std::endl;
    }

    // Simulation params
    SimulationParams h_params;
    h_params.numParticles = 4000000;
    h_params.activeParticles = h_params.numParticles;
    h_params.G = 1.0f;
    h_params.bhMass = 50000.0f;
    h_params.eventHorizon = 15.0f; // Increased so more particles are visually absorbed
    h_params.starMassInitial = 1000.0f;
    h_params.starMassCurrent = h_params.starMassInitial;
    // Meaningful initial velocity using orbital mechanics (Vis-viva equation).
    // This sets the star on a perfectly grazing elliptical trajectory, starting at apoapsis (150.0).
    // The periapsis (closest approach) is set deep inside the event horizon (5.0) to ensure >90% absorption.
    float r_a = 150.0f; // Apoapsis distance
    float r_p = 5.0f;   // Periapsis distance
    float v_a = sqrtf(h_params.G * h_params.bhMass * (2.0f * r_p) / (r_a * (r_a + r_p)));
    h_params.starVel = make_float3(0.0f, v_a, 0.0f);
    h_params.dt = 0.016f;
    h_params.starRadius = 15.0f;
    h_params.tidalFracture = false;
    h_params.softening = 1.0f;

    SimulationParams* d_params;
    cudaMalloc(&d_params, sizeof(SimulationParams));

    // CUDA/GL Interop
    GLuint vao, vbo;
    glGenVertexArrays(1, &vao);
    glGenBuffers(1, &vbo);
    
    glBindVertexArray(vao);
    glBindBuffer(GL_ARRAY_BUFFER, vbo);
    glBufferData(GL_ARRAY_BUFFER, h_params.numParticles * sizeof(float4), nullptr, GL_DYNAMIC_DRAW);
    glVertexAttribPointer(0, 4, GL_FLOAT, GL_FALSE, sizeof(float4), (void*)0);
    glEnableVertexAttribArray(0);
    
    struct cudaGraphicsResource* cuda_vbo_resource = nullptr;
    cudaError_t err = cudaGraphicsGLRegisterBuffer(&cuda_vbo_resource, vbo, cudaGraphicsMapFlagsNone);
    if (err != cudaSuccess) {
        std::cerr << "CUDA GL Register failed: " << cudaGetErrorString(err) << std::endl;
        return -1;
    }
    
    float4* d_velocities = nullptr;
    err = cudaMalloc(&d_velocities, h_params.numParticles * sizeof(float4));
    if (err != cudaSuccess) {
        std::cerr << "cudaMalloc d_velocities failed: " << cudaGetErrorString(err) << std::endl;
        return -1;
    }

    bool needReset = true;
    bool isPaused = false;
    float timeScale = 1.0f;
    
    glEnable(GL_BLEND);
    glBlendFunc(GL_SRC_ALPHA, GL_ONE);

    // Camera
    float3 cameraPos = make_float3(0.0f, 150.0f, 250.0f);
    float3 cameraTarget = make_float3(0.0f, 0.0f, 0.0f);
    float3 cameraUp = make_float3(0.0f, 1.0f, 0.0f);

    while (!glfwWindowShouldClose(window)) {
        glfwPollEvents();

        ImGui_ImplOpenGL3_NewFrame();
        ImGui_ImplGlfw_NewFrame();
        ImGui::NewFrame();

        ImGui::Begin("Simulation Controls");
        ImGui::Text("Active Particles: %d / %d", h_params.activeParticles, h_params.numParticles);
        if (ImGui::Button(isPaused ? "Play" : "Pause")) isPaused = !isPaused;
        ImGui::SameLine();
        if (ImGui::Button("Reset")) needReset = true;
        
        ImGui::SliderFloat("Time Scale", &timeScale, 0.1f, 5.0f);
        ImGui::SliderFloat("Black Hole Mass", &h_params.bhMass, 10000.0f, 200000.0f);
        ImGui::SliderFloat("Event Horizon", &h_params.eventHorizon, 1.0f, 20.0f);
        
        if (h_params.tidalFracture) {
            ImGui::TextColored(ImVec4(1,0,0,1), "TIDAL FRACTURE OCCURRED");
        } else {
            ImGui::TextColored(ImVec4(0,1,0,1), "STAR INTACT");
        }
        ImGui::Text("Star Mass: %.1f", h_params.starMassCurrent);
        ImGui::Text("Star Pos: %.1f, %.1f, %.1f", h_params.starPos.x, h_params.starPos.y, h_params.starPos.z);
        
        ImGui::End();

        if (needReset) {
            h_params.starPos = make_float3(150.0f, 0.0f, 0.0f);
            float r_a = 150.0f;
            float r_p = 5.0f;
            float v_a = sqrtf(h_params.G * h_params.bhMass * (2.0f * r_p) / (r_a * (r_a + r_p)));
            h_params.starVel = make_float3(0.0f, v_a, 0.0f);
            h_params.starMassCurrent = h_params.starMassInitial;
            h_params.tidalFracture = false;
            
            float4* d_positions;
            size_t num_bytes;
            cudaGraphicsMapResources(1, &cuda_vbo_resource, 0);
            cudaGraphicsResourceGetMappedPointer((void**)&d_positions, &num_bytes, cuda_vbo_resource);
            
            launchInitParticles(d_positions, d_velocities, h_params);
            
            cudaGraphicsUnmapResources(1, &cuda_vbo_resource, 0);
            needReset = false;
        }

        if (!isPaused) {
            h_params.dt = 0.016f * timeScale;
            
            // Macro Physics: Update the Star's central position based on Black Hole gravity
            if (!h_params.tidalFracture) {
                float3 p = h_params.starPos;
                float distSqBH = p.x*p.x + p.y*p.y + p.z*p.z;
                float distBH = sqrtf(distSqBH);
                
                // Calculate Roche limit to determine if the star's self-gravity fractures
                float rocheLimit = h_params.starRadius * cbrtf(2.0f * h_params.bhMass / h_params.starMassCurrent);
                if (distBH < rocheLimit) {
                    h_params.tidalFracture = true; // Trigger Tidal Disruption Event (TDE)
                } else {
                    // Apply gravitational pull from the Black Hole onto the Star Center of Mass
                    float f_bh = h_params.G * h_params.bhMass / distSqBH;
                    float3 a = make_float3(-p.x/distBH * f_bh, -p.y/distBH * f_bh, -p.z/distBH * f_bh);
                    
                    h_params.starVel.x += a.x * h_params.dt;
                    h_params.starVel.y += a.y * h_params.dt;
                    h_params.starVel.z += a.z * h_params.dt;
                    
                    h_params.starPos.x += h_params.starVel.x * h_params.dt;
                    h_params.starPos.y += h_params.starVel.y * h_params.dt;
                    h_params.starPos.z += h_params.starVel.z * h_params.dt;
                }
            } else {
                h_params.starMassCurrent = h_params.starMassInitial * ((float)h_params.activeParticles / h_params.numParticles);
            }

            updateSimulationParams(d_params, h_params);
            
            float4* d_positions;
            size_t num_bytes;
            cudaGraphicsMapResources(1, &cuda_vbo_resource, 0);
            cudaGraphicsResourceGetMappedPointer((void**)&d_positions, &num_bytes, cuda_vbo_resource);
            
            h_params.activeParticles = launchUpdateParticles(d_positions, d_velocities, d_params, h_params.numParticles);
            
            cudaGraphicsUnmapResources(1, &cuda_vbo_resource, 0);
        }

        int width, height;
        glfwGetFramebufferSize(window, &width, &height);
        glViewport(0, 0, width, height);

        glClearColor(0.0f, 0.0f, 0.02f, 1.0f);
        glClear(GL_COLOR_BUFFER_BIT);

        glUseProgram(shaderProgram);
        
        float aspect = height > 0 ? (float)width / (float)height : 1.0f;
        
        Mat4 proj = createPerspective(M_PI / 4.0f, aspect, 0.1f, 1000.0f);
        Mat4 view = createLookAt(cameraPos, cameraTarget, cameraUp);
        
        glUniformMatrix4fv(glGetUniformLocation(shaderProgram, "projection"), 1, GL_FALSE, proj.m);
        glUniformMatrix4fv(glGetUniformLocation(shaderProgram, "view"), 1, GL_FALSE, view.m);

        glBindVertexArray(vao);
        glDrawArrays(GL_POINTS, 0, h_params.numParticles);

        ImGui::Render();
        ImGui_ImplOpenGL3_RenderDrawData(ImGui::GetDrawData());

        glfwSwapBuffers(window);
    }

    ImGui_ImplOpenGL3_Shutdown();
    ImGui_ImplGlfw_Shutdown();
    ImGui::DestroyContext();
    
    glfwDestroyWindow(window);
    glfwTerminate();
    return 0;
}

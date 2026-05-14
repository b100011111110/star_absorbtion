#include "kernel.h"
#include <curand_kernel.h>
#include <stdio.h>

__global__ void initParticlesKernel(float4* positions, float4* velocities, SimulationParams params, unsigned long long seed) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= params.numParticles) return;

    curandState state;
    curand_init(seed, idx, 0, &state);

    float r = params.starRadius * powf(curand_uniform(&state), 1.0f/3.0f);
    float theta = curand_uniform(&state) * 2.0f * M_PI;
    float phi = acosf(2.0f * curand_uniform(&state) - 1.0f);

    float dx = r * sinf(phi) * cosf(theta);
    float dy = r * sinf(phi) * sinf(theta);
    float dz = r * cosf(phi);

    positions[idx] = make_float4(params.starPos.x + dx, params.starPos.y + dy, params.starPos.z + dz, 1.0f); // w=1 means active

    // Calculate initial orbital velocity magnitude for the particle to orbit the star
    float v_mag = sqrtf(params.G * params.starMassInitial / (r + params.softening));
    
    // Calculate tangential direction vector (cross product of position and "up" vector)
    float3 r_vec = make_float3(dx, dy, dz);
    float3 up = make_float3(0.0f, 1.0f, 0.0f);
    if (abs(dy) > 0.99f * r) {
        up = make_float3(1.0f, 0.0f, 0.0f); // Avoid singularity at poles
    }
    float3 v_dir = make_float3(r_vec.y * up.z - r_vec.z * up.y,
                               r_vec.z * up.x - r_vec.x * up.z,
                               r_vec.x * up.y - r_vec.y * up.x);
    float v_dir_len = sqrtf(v_dir.x*v_dir.x + v_dir.y*v_dir.y + v_dir.z*v_dir.z);
    v_dir.x /= v_dir_len; v_dir.y /= v_dir_len; v_dir.z /= v_dir_len;

    // Add random thermal velocity to prevent the particles from forming a single perfect 1D stream
    float thermal_v = 3.0f; // Adjust this for more/less gas expansion
    float tx = (curand_uniform(&state) - 0.5f) * 2.0f * thermal_v;
    float ty = (curand_uniform(&state) - 0.5f) * 2.0f * thermal_v;
    float tz = (curand_uniform(&state) - 0.5f) * 2.0f * thermal_v;

    velocities[idx] = make_float4(params.starVel.x + v_dir.x * v_mag + tx, 
                                  params.starVel.y + v_dir.y * v_mag + ty, 
                                  params.starVel.z + v_dir.z * v_mag + tz, 0.0f);
}

__global__ void updateParticlesKernel(float4* positions, float4* velocities, SimulationParams* params_ptr, int* d_activeCount) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    SimulationParams params = *params_ptr;
    if (idx >= params.numParticles) return;

    float4 pos = positions[idx];
    float4 vel = velocities[idx];

    if (pos.w == 0.0f) return;

    // Calculate distance and gravity from Black Hole
    float3 p = make_float3(pos.x, pos.y, pos.z);
    float distSqBH = p.x*p.x + p.y*p.y + p.z*p.z;
    float distBH = sqrtf(distSqBH);
    
    // Check if the particle crossed the Event Horizon
    if (distBH < params.eventHorizon) {
        pos.w = 0.0f; // Mark as absorbed
        positions[idx] = pos;
        return;
    }
    
    atomicAdd(d_activeCount, 1);

    // Apply Black Hole gravity
    float f_bh = params.G * params.bhMass / (distSqBH + params.softening);
    float3 a = make_float3(-p.x/distBH * f_bh, -p.y/distBH * f_bh, -p.z/distBH * f_bh);

    // If the star has not fractured, apply self-gravity from the Star's Center of Mass
    if (!params.tidalFracture) {
        float dx = params.starPos.x - p.x;
        float dy = params.starPos.y - p.y;
        float dz = params.starPos.z - p.z;
        float distSqStar = dx*dx + dy*dy + dz*dz;
        float distStar = sqrtf(distSqStar);
        
        float f_star = params.G * params.starMassCurrent / (distSqStar + params.softening);
        a.x += dx/distStar * f_star;
        a.y += dy/distStar * f_star;
        a.z += dz/distStar * f_star;
    }

    // Semi-implicit Euler integration
    vel.x += a.x * params.dt;
    vel.y += a.y * params.dt;
    vel.z += a.z * params.dt;

    pos.x += vel.x * params.dt;
    pos.y += vel.y * params.dt;
    pos.z += vel.z * params.dt;

    positions[idx] = pos;
    velocities[idx] = vel;
}

void launchInitParticles(float4* positions, float4* velocities, const SimulationParams& params) {
    int threads = 256;
    int blocks = (params.numParticles + threads - 1) / threads;
    initParticlesKernel<<<blocks, threads>>>(positions, velocities, params, 12345ULL);
    cudaDeviceSynchronize();
}

int* d_activeCount = nullptr;

int launchUpdateParticles(float4* positions, float4* velocities, SimulationParams* d_params, int numParticles) {
    if (d_activeCount == nullptr) {
        cudaMalloc(&d_activeCount, sizeof(int));
    }
    int zero = 0;
    cudaMemcpy(d_activeCount, &zero, sizeof(int), cudaMemcpyHostToDevice);

    int threads = 256;
    int blocks = (numParticles + threads - 1) / threads;
    updateParticlesKernel<<<blocks, threads>>>(positions, velocities, d_params, d_activeCount);
    
    int activeCount = 0;
    cudaMemcpy(&activeCount, d_activeCount, sizeof(int), cudaMemcpyDeviceToHost);
    return activeCount;
}

void updateSimulationParams(SimulationParams* d_params, const SimulationParams& h_params) {
    cudaMemcpy(d_params, &h_params, sizeof(SimulationParams), cudaMemcpyHostToDevice);
}

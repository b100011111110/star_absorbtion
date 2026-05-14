#pragma once

#include <cuda_runtime.h>
#include <cuda_gl_interop.h>
#include "PhysicsConstants.h"

// Initialize the particle positions and velocities on the GPU
void launchInitParticles(float4* positions, float4* velocities, const SimulationParams& params);

// Update particle positions and velocities based on gravity
int launchUpdateParticles(float4* positions, float4* velocities, SimulationParams* d_params, int numParticles);

// Utility to copy params to device
void updateSimulationParams(SimulationParams* d_params, const SimulationParams& h_params);

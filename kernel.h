#pragma once

#include <cuda_runtime.h>
#include <cuda_gl_interop.h>
#include "PhysicsConstants.h"

void launchInitParticles(float4* positions, float4* velocities, const SimulationParams& params);

int launchUpdateParticles(float4* positions, float4* velocities, SimulationParams* d_params, int numParticles);

void updateSimulationParams(SimulationParams* d_params, const SimulationParams& h_params);

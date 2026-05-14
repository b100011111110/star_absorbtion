#pragma once

#include <cuda_runtime.h>
#include <math.h>

struct SimulationParams {
    float G;
    float bhMass;
    float eventHorizon;
    float starMassInitial;
    float starMassCurrent;
    float3 starPos;
    float3 starVel;
    float dt;
    int numParticles;
    int activeParticles;
    float starRadius;
    bool tidalFracture;
    float softening;
};

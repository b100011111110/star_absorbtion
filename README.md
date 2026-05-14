# Black Hole Star Absorption Simulation

A high-performance CUDA/OpenGL N-body simulation of a star undergoing a Tidal Disruption Event (TDE) by a black hole.

## Overview
This project visualizes the catastrophic and fascinating astrophysical phenomenon where a star passes too close to a supermassive black hole. Using high-performance parallel computing (CUDA) combined with rapid rendering (OpenGL), the simulation calculates the gravitational forces on up to **4 million individual gas particles** in real time. 

By applying strict orbital mechanics, Roche Limit physics, and thermal gas dynamics, the simulation authentically models how a star is "spaghettified" and swallowed by an event horizon.

## Screenshots

<p align="center">
  <img src="pics/Screenshot%20From%202026-05-14%2012-02-13.png" width="800"/>
  <br>
  <img src="pics/Screenshot%20From%202026-05-14%2012-02-22.png" width="800"/>
  <br>
  <img src="pics/Screenshot%20From%202026-05-14%2012-02-38.png" width="800"/>
</p>

---

## 🌌 The Physics Model

### 1. Macro-Gravity Approach
Computing gravity directly between 4 million particles ($O(N^2)$ complexity) would be impossible in real-time. Instead, this simulation relies on a **Macro-Gravity** technique:
- The **Black Hole** is a stationary mass at the origin `(0, 0, 0)` that acts on every single particle.
- The **Star** has a central point (Center of Mass) that acts as a gravitational anchor for the gas particles, holding them together in a spherical shape. 

### 2. Meaningful Orbital Mechanics
The star is not given an arbitrary velocity. Instead, the simulation utilizes the **Vis-viva equation** to calculate the exact initial velocity required to place the star on a highly elliptical, grazing trajectory.
- **Apoapsis (Furthest point):** 150 units.
- **Periapsis (Closest point):** 5 units.
- By guaranteeing the star's periapsis is deep within the Black Hole's event horizon (15 units), we ensure a direct, visually spectacular plunge leading to >90% mass absorption.

### 3. The Roche Limit & Tidal Disruption Event (TDE)
As the star approaches the black hole, the simulation continuously monitors the distance between them.
- When the distance shrinks past the **Roche Limit** (the point where the black hole's tidal forces exceed the star's self-gravity), a *gravity fracture* occurs.
- The star's center of mass instantly loses its gravitational grip on the gas particles.
- The particles are left purely at the mercy of the black hole, causing the spherical star to violently stretch into an accretion stream.

### 4. Thermal Gas Expansion
If particles only had orbital velocity, they would form a perfectly thin, 1D "snake" when the star fractures. Real gas has internal pressure. The simulation assigns a randomized **thermal velocity** to every particle upon initialization. When the star fractures, this thermal energy causes the gas to naturally expand and bloom into a 3D accretion disk.

---

## 💻 Architecture & Code Structure

### 1. CUDA Kernels (`kernel.cu`, `kernel.h`)
The heavy lifting is completely offloaded to the GPU:
- **`initParticlesKernel`**: Uses `curand` to distribute 4 million particles in a volumetric sphere around the star's center of mass, calculating individual tangential orbital velocities and thermal expansion vectors.
- **`updateParticlesKernel`**: Computes the gravitational pull from the Black Hole and the Star (if it hasn't fractured) using Semi-implicit Euler integration. It also checks if particles cross the event horizon, flagging them as "absorbed" (w = 0.0) so they disappear.

### 2. OpenGL & CUDA Interoperability (`main.cpp`)
To render 4 million particles at 60+ FPS, we cannot afford to copy memory from the GPU back to the CPU, and then back to the GPU for rendering.
- The code uses **CUDA-GL Interop** (`cudaGraphicsGLRegisterBuffer`). 
- We generate an OpenGL Vertex Buffer Object (VBO) and map it directly into CUDA's memory space. 
- The CUDA physics kernel writes the updated positions directly into the graphics memory buffer, and OpenGL renders it instantly using `GL_POINTS` and a custom shader pipeline.

### 3. Optimus / Dual-GPU Native Support
On many Linux laptops (Intel/AMD integrated graphics paired with an NVIDIA discrete GPU), OpenGL defaults to the integrated graphics while CUDA runs on NVIDIA. This usually causes interop to crash.
The simulation natively exports `__NV_PRIME_RENDER_OFFLOAD` and `__GLX_VENDOR_LIBRARY_NAME` internally, forcing the window manager to build the OpenGL context on the discrete NVIDIA GPU.

---

## 🛠️ Prerequisites & Dependencies

To build and run this simulation, you will need:
- **Linux OS** with an X11 or Wayland display server.
- **NVIDIA GPU** with drivers installed.
- **CUDA Toolkit** (nvcc compiler and libraries).
- **CMake** (3.18 or newer).
- Standard development libraries:
  ```bash
  sudo apt install build-essential cmake libglfw3-dev libgl1-mesa-dev
  ```

---

## 🚀 Building & Running

### 1. Build the Project
Clone the repository and build using CMake:
```bash
mkdir build
cd build
cmake ..
make -j$(nproc)
```

### 2. Execute
Run the simulation:
```bash
./nbody
```

### 3. Controls (ImGui)
Once the window opens, you will see a control panel rendered via ImGui. You can:
- **Play/Pause**: Stop the simulation to admire the gas streams.
- **Time Scale**: Speed up or slow down the physics integration dynamically.
- **Black Hole Mass & Event Horizon**: Tweak the physics properties in real time.
- **Reset**: Instantly resets the star to apoapsis to watch the disruption happen all over again.

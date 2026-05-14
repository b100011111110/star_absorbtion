# Black Hole Star Absorption Simulation

A high-performance CUDA/OpenGL N-body simulation of a star undergoing a Tidal Disruption Event (TDE) by a supermassive black hole.

## Screenshots

<p align="center">
  <img src="pics/Screenshot%20From%202026-05-14%2012-02-13.png" width="800"/>
  <br>
  <img src="pics/Screenshot%20From%202026-05-14%2012-02-22.png" width="800"/>
  <br>
  <img src="pics/Screenshot%20From%202026-05-14%2012-02-38.png" width="800"/>
</p>

---

## 🌌 Mathematical Physics Model

This simulation uses a physically rigorous "Macro-Gravity" approach to compute interactions for 4 million gas particles.

### 1. The Vis-viva Equation (Orbital Kinematics)
To guarantee a grazing trajectory that causes a Tidal Disruption Event without a direct collision, the star's initial velocity is derived using the Vis-viva equation:

$$v = \sqrt{G M_{bh} \left( \frac{2}{r} - \frac{1}{a} \right)}$$

Where:
- $G$ is the gravitational constant.
- $M_{bh}$ is the mass of the black hole.
- $r$ is the current distance (initialized at apoapsis $r_a$).
- $a$ is the semi-major axis, defined as $a = \frac{r_a + r_p}{2}$.

For the simulation, we fix the apoapsis $r_a = 150.0$ and periapsis $r_p = 5.0$. The initial velocity vector is therefore entirely tangential to the radius vector at $r_a$:
$$v_a = \sqrt{G M_{bh} \frac{2 r_p}{r_a (r_a + r_p)}}$$

### 2. The Roche Limit (Tidal Fracture)
A star will hold itself together via self-gravity until the black hole's tidal forces stretch the star beyond its structural integrity. The distance at which this occurs is the Roche Limit $d_{roche}$:

$$d_{roche} \approx R_{star} \left( \frac{2 M_{bh}}{M_{star}} \right)^{1/3}$$

When the star's distance $r_{star} < d_{roche}$, a *gravity fracture* is triggered in the simulation. The star's center of mass $M_{star}$ dynamically loses its gravitational hold on the $N$ gas particles, subjecting them entirely to the gravitational shear of $M_{bh}$.

### 3. N-body Newtonian Gravity & Euler Integration
Each gas particle $i$ experiences an acceleration vector $\vec{a}_i$ governed by Newtonian gravity. Prior to the tidal fracture, the acceleration is the superposition of the black hole's pull and the star's self-gravity:

$$\vec{a}_i = - \frac{G M_{bh}}{|\vec{r}_{i, bh}|^2 + \epsilon} \mathbf{\hat{r}}_{i, bh} - \frac{G M_{star}}{|\vec{r}_{i, star}|^2 + \epsilon} \mathbf{\hat{r}}_{i, star}$$

Where $\epsilon$ is a softening parameter to prevent mathematical singularities when a particle passes exactly through the center of mass.

The system is updated using Semi-implicit Euler integration for symplectic stability:
$$\vec{v}_i(t + \Delta t) = \vec{v}_i(t) + \vec{a}_i(t) \Delta t$$
$$\vec{r}_i(t + \Delta t) = \vec{r}_i(t) + \vec{v}_i(t + \Delta t) \Delta t$$

### 4. Thermal Gas Dynamics
To model the star as a fluid rather than a rigid body of dust, particles are initialized with a localized thermal velocity vector $\vec{v}_{thermal}$ obeying an isotropic random distribution. 
$$\vec{v}_{i, initial} = \vec{v}_{orbital} + \vec{v}_{thermal}$$
This models the internal gas pressure $P = \frac{N k_B T}{V}$. Upon Roche limit fracture, this thermal kinetic energy drives the volumetric expansion of the accretion stream, forming an authentic 3D spaghettification effect.

---

## 💻 Technical Implementation

- **CUDA Kernels**: The $O(N)$ gravitational integrations are dispatched across thousands of CUDA threads.
- **CUDA-GL Interoperability**: Vertex Buffer Objects (VBOs) are mapped directly to CUDA device pointers via `cudaGraphicsGLRegisterBuffer`, achieving zero-copy rendering.
- **NVIDIA Prime Offload**: Dynamically sets `__NV_PRIME_RENDER_OFFLOAD=1` to enforce discrete GPU context creation on Optimus hardware.

## 🚀 Build & Run

```bash
./run.sh
```
*(Automatically creates the build directory, configures CMake, compiles with `make`, and executes the simulation).*

#!/bin/bash

# Create the build directory if it doesn't exist
mkdir -p build

# Navigate into build, configure CMake, and compile
cd build
cmake ..
make -j$(nproc)
cd ..

# Run the compiled simulation executable
./nbody
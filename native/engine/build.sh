#!/bin/sh
# Run in the Linux builder with the driver link library, compiler headers and cuBLAS mounted.
set -eu
cd "$(dirname "$0")"
out=${1:?output directory}
: "${CUDA_INCLUDE:?directory containing cuda.h}" "${CUDA_DRIVER:?path to libcuda.so.1}"
mkdir -p "$out"
python3 tools_bake.py "$out"
g++ -O3 -std=c++17 -fPIC -shared -fvisibility=hidden -Wall -Wextra -Wl,-z,defs -s \
    -I"$CUDA_INCLUDE" -I"$out/cv" -I"$out/cv/core" -I"$out/cv/imgproc" \
    cpp/loc_engine.cpp -o "$out/libaero_rt.so" -Wl,--exclude-libs,ALL -Wl,--gc-sections \
    -L"$out/cv/lib" -lopencv_imgproc -lopencv_core -lz -pthread \
    "$CUDA_DRIVER" "/art/runtime/libcublas.so.12" -Wl,-rpath-link,/art/runtime '-Wl,-rpath,$ORIGIN'

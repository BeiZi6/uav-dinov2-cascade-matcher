#!/bin/sh
set -eu
cd /src
inc="-I/art/reference_libs/nvidia/cuda_runtime/include -I/out -I/deps/cv -I/deps/cv/core -I/deps/cv/imgproc"
for m in calib3d features2d flann video imgcodecs; do inc="$inc -I/out/$m"; done
if [ "${1:-}" = replay ]; then
    g++ -std=c++17 -O2 -ffunction-sections -fdata-sections -Wl,--gc-sections $inc test_native.cpp \
        -L/deps/cv/lib -lopencv_core -lz -pthread -o /tmp/replay
    exec /tmp/replay
fi
if [ ! -f /out/aero_img.cubin ] || find kernels -newer /out/aero_img.cubin | grep -q .; then
    python3 tools_bake.py /out
fi
objects=""
dest=/out/aeroloc_bin
libs="/art/runtime/libcublas.so.12 -Wl,-rpath-link,/art/runtime"
if [ "${1:-}" = static ]; then
    dest=/out/aeroloc_static
    libs="-L/out -lcublas_static -lcublasLt_static -lculibos -lcudart_static -ldl -lrt -pthread"
elif [ "${1:-}" = cutlass ]; then
    dest=/out/aeroloc_cut
    libs="/out/gemm.o /out/libcudart_static.a -ldl -lrt"
    if [ ! -f /out/gemm.o ] || [ cpp/gemm.cu -nt /out/gemm.o ]; then
        mkdir -p /tmp/cuda
        for p in /deps/cuda_*.tar.xz; do python3 -m tarfile -e "$p" /tmp/redist; done
        for pkg in /tmp/redist/*; do cp -a "$pkg"/* /tmp/cuda/; done
        for pkg in /deps/cut/*.deb; do dpkg-deb -x "$pkg" /tmp/sys; done
        python3 -m zipfile -e /deps/cutlass.whl /tmp/dist
        headers=/tmp/sys/usr/include
        /tmp/cuda/bin/nvcc --version
        /tmp/cuda/bin/nvcc -std=c++17 -O3 -arch=compute_89 -code=sm_89 \
            -D__is_nothrow_convertible=__libstdcxx_nothrow_convertible --allow-unsupported-compiler \
            -I/tmp/dist/cutlass_library/source/include -I$headers/c++/12 -I$headers/x86_64-linux-gnu/c++/12 \
            -I$headers/x86_64-linux-gnu -I$headers -Xcompiler -fPIC -c cpp/gemm.cu -o /out/gemm.o
        cp /tmp/cuda/lib/libcudart_static.a /out/
    fi
fi
for f in cpp/*.cpp; do
    o=/out/$(basename "$f" .cpp).o
    flags=""
    if [ "${1:-}" = cutlass ] && [ "$f" = cpp/loc_engine.cpp ]; then
        o=/out/loc_cut.o
        flags=-DAERO_CUTLASS
    fi
    if [ ! -f "$o" ] || [ "$f" -nt "$o" ] || [ cpp/native.hpp -nt "$o" ]; then
        g++ -std=c++17 -O3 -falign-functions=32 -fvisibility=hidden -ffunction-sections -fdata-sections -Wall -Wextra $flags $inc -c "$f" -o "$o"
    fi
    objects="$objects $o"
done
if [ "${1:-}" = partial ]; then exit 0; fi
g++ -s -Wl,--gc-sections -Wl,--exclude-libs,ALL -o "$dest" $objects \
    -L/deps/cv/lib -L/out/lib -lopencv_video -lopencv_calib3d -lopencv_features2d -lopencv_flann \
    -lopencv_imgcodecs -lopencv_imgproc -lopencv_core -llibjpeg-turbo -llibpng -llibjasper -lz -pthread \
    /art/libcuda.so.1 $libs '-Wl,-rpath,$ORIGIN'
readelf -d "$dest" | grep NEEDED
if [ "${1:-}" = static ] && readelf -d "$dest" | grep -i 'NEEDED.*libcublas'; then exit 1; fi

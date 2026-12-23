#!/bin/sh
# Ubuntu 24.04 builder. Source tarball under /sources, cp312 NumPy wheel under /build/compiler.
set -eu
mkdir -p /tmp/cv /build/geo
cd /tmp/cv
tar xf /sources/opencv-python-headless-4.10.0.84.tar.gz --strip-components=1 --wildcards '*/opencv/*'
python3 -m zipfile -e /build/compiler/numpy-1.26.4-cp312-*.whl numpy-site
export PYTHONPATH=/tmp/cv/numpy-site
cmake -S opencv -B obj -G Ninja -DCMAKE_BUILD_TYPE=Release -DCMAKE_SKIP_RPATH=ON \
    -DBUILD_LIST=core,imgproc,imgcodecs,calib3d,video,python3 -DBUILD_SHARED_LIBS=OFF \
    -DPYTHON3_EXECUTABLE=/usr/bin/python3 -DPYTHON3_NUMPY_INCLUDE_DIRS="$PYTHONPATH/numpy/core/include" \
    -DBUILD_TESTS=OFF -DBUILD_PERF_TESTS=OFF -DBUILD_EXAMPLES=OFF -DBUILD_opencv_apps=OFF \
    -DWITH_IPP=OFF -DWITH_ITT=OFF -DWITH_LAPACK=OFF -DWITH_OPENCL=OFF -DWITH_QUIRC=OFF \
    -DWITH_FFMPEG=OFF -DWITH_GSTREAMER=OFF -DWITH_GTK=OFF -DWITH_QT=OFF -DWITH_V4L=OFF \
    -DWITH_OPENEXR=OFF -DWITH_WEBP=OFF -DWITH_TIFF=OFF -DWITH_OPENJPEG=OFF -DWITH_JASPER=OFF \
    -DWITH_PROTOBUF=OFF -DWITH_ADE=OFF -DCPU_DISPATCH= -DBUILD_PNG=ON -DBUILD_JPEG=ON \
    -DOPENCV_PYTHON3_INSTALL_PATH=lib -DOPENCV_SKIP_PYTHON_LOADER=ON
cmake --build obj --target opencv_python3 --parallel 4
dist=wheel/geo_cv-4.10.0.dist-info
mkdir -p "$dist"
cp obj/lib/python3/cv2*.so wheel/cv2.so
strip --strip-unneeded wheel/cv2.so
readelf -d wheel/cv2.so
if readelf -d wheel/cv2.so | grep -Ei 'RPATH|RUNPATH|lib(avcodec|avformat|ssl|crypto|gtk|Qt|X11)'; then exit 1; fi
cp opencv/LICENSE "$dist/LICENSE.opencv"
printf 'Wheel-Version: 1.0\nGenerator: wheel\nRoot-Is-Purelib: false\nTag: cp312-cp312-linux_x86_64\n' > "$dist/WHEEL"
printf 'Metadata-Version: 2.1\nName: geo-cv\nVersion: 4.10.0\n' > "$dist/METADATA"
python3 -m wheel pack wheel -d /build/geo
PYTHONPATH=wheel:$PYTHONPATH python3 -c 'import cv2; print(cv2.__version__); assert cv2.__version__ == "4.10.0" and cv2.findTransformECC'

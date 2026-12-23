# Native runtime

The release runs a C++17 executable with static OpenCV and CUDA 12.4 driver
kernels on sm_89. The platform still invokes Python 3.12. Its launcher takes
the same file lock as the background worker, starts the executable if needed,
and publishes the completed JSON with an atomic rename. No Python extension
module participates in inference.

The Python pipeline provides a numerical reference for the native implementation.

## Local build

Use the existing Linux builder, Noble base in `geo/noble.tar`, CUDA driver
stub, headers, NVRTC 12.4, cuBLAS 12.4 and five model files. Keep the
original 2.5 and 3.0 archives and evaluation fixtures available. The OpenCV 4.10
build supplies the static archives and generated headers in `deps/cv`.
Its core and imgproc module includes reside in `deps/cv/core` and
`deps/cv/imgproc`. Copy the remaining includes and codec archives once.
Use the nlohmann/json 3.11.3 single header with SHA-256
`9bea4c8066ef4a1c206b2be5a36302f8926f7fdc6087af5d20b417d0cf103ea6`
as `native/json.hpp`.

```powershell
$art = "${PWD}/assets"
$out = "${PWD}"
New-Item -ItemType Directory -Force "$out\native"
foreach ($module in 'calib3d','features2d','flann','video','imgcodecs') {
    docker cp "runtime-cvcompile:/tmp/src/opencv/modules/$module/include" "$out\native\$module"
}
docker cp runtime-cvcompile:/tmp/cv/3rdparty/lib "$out\native\lib"
docker run --rm --network none -v "${PWD}/engine:/src:ro" -v "${art}:/art:ro" -v "${out}/deps:/deps:ro" -v "${out}/native:/out" -v "${art}/nvrtc124:/nvrtc124:ro" runtime-cvtools:local sh /src/native.sh
python engine/pack.py
python engine/gates.py all
python engine/gates.py large cal_v2 mirror 1048x836
python engine/gates.py paired
```

The packer verifies the OCI metadata, DiffIDs, model hashes, kernel symbols,
native cubins, PTX version and dependency list. It stages `native/candidate.tar`
and loads the local tag `lattice-pair:native`. Use `pack.py --raw` for the flat
cuBLAS image. Passing `cutlass` to the build script uses the cached CUDA
12.4 redistributables, CUTLASS 3.5.1 wheel and compatibility headers under
`deps/cut`. Build the experimental archive with `pack.py --cutlass`.
That command changes the local tag. Reload the chosen image before tests.

For the static native build, use CUDA 12.4 `nvprune` on both
`libcublas_static.a` and `libcublasLt_static.a`, passing one
`-gencode arch=compute_XX,code=sm_XX` per architecture (80, 86, 89).
Put the two outputs, `libculibos.a` and `libcudart_static.a` in `native`.
Run the same Docker build with `sh /src/native.sh static`, then
`python engine/pack.py --static --compress-level 6`. Run the normal
gates before the large-cache checks so each dataset has a reference JSON.

## Verification

All inference tests use offline Docker with PTX JIT disabled. The gallery
batch is 24, encoder and sparse batches are 16 and dense batches are 8.
Changing the point partition order can change RANSAC output even when the
set of keypoints is identical. Keep the partition order fixed.

The scorer compares every result to local truth, the 3.0 reference, and
the saved v65 outputs. It rejects distinct-image misses, any false lock,
center errors above 25 pixels and regressions on the designated queries.
Repeated IDs, separate task IDs and grounding-only inputs use the same
calibration patches and must agree on every output box. The lifecycle
test checks foreground and background JSON byte parity, early entry,
zero hold and SIGTERM. Paired tests log the current power cap and sample power every 250 ms.
They write separate `paired_*` directories and check both outputs against the
corresponding validated predictions.

The large-device test forces the large policy and caps the JPEG cache at
1152 MiB on the laptop. Use a physical 24 GiB GPU to measure the full
cache. Run the build command with `replay` after `native.sh` to run
the native allocation test. It executes the JPEG buffer allocation path
with a simulated driver, 22 GiB free, 1048 synthetic 4032 by 3024 images
and a 7500 MiB cache. It also injects one allocation failure. The test
reserves another 8 GiB for the fixed-batch pipeline that ran on the laptop.
This budget includes an allowance for the models, driver and workspace.
The simulated allocations cover JPEG buffers only.

Both encoders are required. The first pass uses the base encoder and
selects candidates for the second encoder at diagonal similarity 0.35.
Geometric verification also considers photometric support and inliers,
with a diagonal threshold of 0.42. Selected similarities use weights
0.55 and 0.45. Ranking diagnostics report signed margins before any
photometric tie resolution, in the output order. Singletons have no
second scored candidate. The local scoring report includes the saved
reference's position in the top 50 where available.

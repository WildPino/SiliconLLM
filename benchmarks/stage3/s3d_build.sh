#!/bin/sh
# S3D part 3: the step's cell (clang, as the engine) linked with ik_llama.cpp's libggml.a (build-fa, the library S3C used) for
# iqk_mul_mat, iqk_flash_attn_noalibi and ik's quantizers, with the same WinLibs toolchain's libstdc++.
set -e
I=E:/SiliconLLM_Artifacts/wallmap/tools/ik_llama.cpp
L=/e/SiliconLLM_Artifacts/tools/winlibs_llvm/mingw64/bin
export PATH="$L:$PATH"
cd "$(dirname "$0")"
mkdir -p bin
clang -O2 -mavx2 -mfma -mf16c -DC50_FLASH_SHAPES -I../chatbot50 -c s3d_step.c -o bin/s3d_step.o
g++ -static -fopenmp bin/s3d_step.o $I/build-fa/ggml/src/libggml.a -lpsapi -o bin/s3d_step.exe
clang --version | head -1
sha256sum bin/s3d_step.exe

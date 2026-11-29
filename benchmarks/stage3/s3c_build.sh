#!/bin/sh
# S3C: the engine's attention cell (clang, as the engine) linked with ik_llama.cpp's flash attention
# (build-fa's libggml.a, the library stage 2's s2l_attn used), with the same WinLibs toolchain's libstdc++.
set -e
I=E:/SiliconLLM_Artifacts/wallmap/tools/ik_llama.cpp
L=/e/SiliconLLM_Artifacts/tools/winlibs_llvm/mingw64/bin
export PATH="$L:$PATH"
cd "$(dirname "$0")"
mkdir -p bin
clang -O2 -mavx2 -mfma -mf16c -DC50_FLASH_SHAPES -I../chatbot50 -c s3c_attn.c -o bin/s3c_attn.o
g++ -static -fopenmp bin/s3c_attn.o $I/build-fa/ggml/src/libggml.a -lpsapi -o bin/s3c_attn.exe
clang --version | head -1
sha256sum bin/s3c_attn.exe

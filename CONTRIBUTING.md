# Contributing to `llama-classify`

Thank you for your interest in contributing to `llama-classify`!

## Development Setup

### 1. Native C11/C++17 Core (`native/`)
- Requires CMake >= 3.22, Ninja, a C++17 compiler (MSVC 2022, Clang, or GCC), JDK 17+ (`JAVA_HOME` for JNI), and a `llama.cpp` source tree (`LLAMA_SRC`).
- Windows: `powershell -ExecutionPolicy Bypass -File scripts/build_windows.ps1`
- Android ARM64: `powershell -ExecutionPolicy Bypass -File scripts/build_android.ps1`

### 2. Python Toolkit (`python/`)
```bash
pip install -e "./python[dev]"
pytest python/tests
# or with unittest:
PYTHONPATH=python python -m unittest discover -s python/tests -p "test_*.py" -v
```

### 3. Kotlin / Android SDK (`kotlin/`)
```bash
cd kotlin
./gradlew test :llamaclassify-android:assembleRelease
```

## Code Standards
- Keep C public symbols strictly in `native/include/llamaclassify.h` with `LC_API` visibility and `extern "C"` linkage.
- Ensure Android shared libraries preserve 16KB ELF page alignment (`-Wl,-z,max-page-size=16384`).
- Never commit `.gguf`, `.safetensors`, `.dll`, `.so`, or private datasets.
- Add unit tests for any new head format, pooling mode, or sanitization rule.

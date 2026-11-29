param(
    [string]$LlamaSrc = $(if ($env:LLAMA_SRC) { $env:LLAMA_SRC } else { "E:\AI 키보드 앱 만들기~\dataset-evaluation\llamacpp\src" }),
    [string]$NdkDir   = $(if ($env:ANDROID_NDK_HOME) { $env:ANDROID_NDK_HOME } else { "$env:LOCALAPPDATA\Android\Sdk\ndk\29.0.13846066" }),
    [string]$BuildType = "Release"
)

$ErrorActionPreference = "Continue"
$RepoRoot = (Resolve-Path "$PSScriptRoot\..").Path
$CacheDir = Join-Path $RepoRoot ".build-cache"
$BuildDir = Join-Path $CacheDir "build-android-arm64"
$DistDir  = Join-Path $RepoRoot "dist\android-arm64-v8a"
$JniLibs  = Join-Path $RepoRoot "kotlin\llamaclassify-android\src\main\jniLibs\arm64-v8a"
$Junction = Join-Path $CacheDir "llama-src"

if (-not (Test-Path $LlamaSrc)) { throw "LLAMA_SRC not found at: $LlamaSrc" }
if (-not (Test-Path $NdkDir)) { throw "Android NDK not found at: $NdkDir" }

New-Item -ItemType Directory -Force -Path $CacheDir | Out-Null
New-Item -ItemType Directory -Force -Path $DistDir | Out-Null
New-Item -ItemType Directory -Force -Path $JniLibs | Out-Null

if (Test-Path $Junction) {
    cmd /c "rmdir `"$Junction`"" | Out-Null
}
cmd /c "mklink /J `"$Junction`" `"$LlamaSrc`"" | Out-Null

$Cmake = "$env:LOCALAPPDATA\Android\Sdk\cmake\4.1.0\bin\cmake.exe"
$Ninja = "$env:LOCALAPPDATA\Android\Sdk\cmake\4.1.0\bin\ninja.exe"
$SrcNative = Join-Path $RepoRoot "native"
$LlamaFwd  = $Junction.Replace("\", "/")

& $Cmake -S $SrcNative -B $BuildDir -G Ninja `
    "-DCMAKE_MAKE_PROGRAM=$Ninja" `
    "-DCMAKE_TOOLCHAIN_FILE=$NdkDir\build\cmake\android.toolchain.cmake" `
    -DANDROID_ABI=arm64-v8a `
    -DANDROID_PLATFORM=android-26 `
    "-DCMAKE_BUILD_TYPE=$BuildType" `
    "-DLLAMA_SRC=$LlamaFwd" `
    "-DGGML_CPU_ARM_ARCH=armv8.2-a+dotprod+fp16+i8mm"
if ($LASTEXITCODE -ne 0) { throw "Android cmake configure failed" }

& $Cmake --build $BuildDir --target llamaclassify -j 8
if ($LASTEXITCODE -ne 0) { throw "Android cmake build failed" }

$Strip = "$NdkDir\toolchains\llvm\prebuilt\windows-x86_64\bin\llvm-strip.exe"
$ReadObj = "$NdkDir\toolchains\llvm\prebuilt\windows-x86_64\bin\llvm-readobj.exe"

& $Strip -o (Join-Path $DistDir "libllamaclassify.so") (Join-Path $BuildDir "libllamaclassify.so")
if ($LASTEXITCODE -ne 0) { throw "llvm-strip failed" }

Copy-Item -Force (Join-Path $DistDir "libllamaclassify.so") (Join-Path $JniLibs "libllamaclassify.so")
Get-Item (Join-Path $DistDir "libllamaclassify.so") | Select-Object Name, Length

Write-Host "=== ELF PT_LOAD alignment check (16KB page compatibility) ==="
& $ReadObj --program-headers (Join-Path $DistDir "libllamaclassify.so") | Select-String -Pattern "Type:|Alignment:"

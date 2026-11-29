param(
    [string]$LlamaSrc = $(if ($env:LLAMA_SRC) { $env:LLAMA_SRC } else { "E:\AI 키보드 앱 만들기~\dataset-evaluation\llamacpp\src" }),
    [string]$JavaHome = $(if ($env:JAVA_HOME) { $env:JAVA_HOME } else { "C:\Program Files\Java\jdk-17" }),
    [string]$BuildType = "Release"
)

$ErrorActionPreference = "Stop"
$RepoRoot = (Resolve-Path "$PSScriptRoot\..").Path
$CacheDir = Join-Path $RepoRoot ".build-cache"
$BuildDir = Join-Path $CacheDir "build-win64"
$DistDir  = Join-Path $RepoRoot "dist\windows-x64"
$Junction = Join-Path $CacheDir "llama-src"

if (-not (Test-Path $LlamaSrc)) {
    throw "LLAMA_SRC not found at: $LlamaSrc"
}

New-Item -ItemType Directory -Force -Path $CacheDir | Out-Null
New-Item -ItemType Directory -Force -Path $DistDir | Out-Null

# Keep paths 100% ASCII for CMake/Ninja/MSVC via directory junction.
if (Test-Path $Junction) {
    cmd /c "rmdir `"$Junction`"" | Out-Null
}
cmd /c "mklink /J `"$Junction`" `"$LlamaSrc`"" | Out-Null

$Vcvars = "C:\Program Files\Microsoft Visual Studio\2022\Community\VC\Auxiliary\Build\vcvars64.bat"
if (-not (Test-Path $Vcvars)) {
    throw "vcvars64.bat not found at: $Vcvars"
}

$SdkCmake = "$env:LOCALAPPDATA\Android\Sdk\cmake\4.1.0\bin\cmake.exe"
$SdkNinja = "$env:LOCALAPPDATA\Android\Sdk\cmake\4.1.0\bin\ninja.exe"
$Cmake = if (Test-Path $SdkCmake) { $SdkCmake } else { "cmake" }
$Ninja = if (Test-Path $SdkNinja) { $SdkNinja } else { "ninja" }

$SrcNative = Join-Path $RepoRoot "native"
$LlamaFwd  = $Junction.Replace("\", "/")
$JavaFwd   = $JavaHome.Replace("\", "/")

$ConfigureCmd = "`"$Cmake`" -S `"$SrcNative`" -B `"$BuildDir`" -G Ninja `"-DCMAKE_MAKE_PROGRAM=$Ninja`" -DCMAKE_BUILD_TYPE=$BuildType `"-DLLAMA_SRC=$LlamaFwd`" `"-DJAVA_HOME=$JavaFwd`""
$BuildCmd     = "`"$Cmake`" --build `"$BuildDir`" --target llamaclassify lc_bench -j 8"

cmd /c "`"$Vcvars`" && $ConfigureCmd && $BuildCmd"
if ($LASTEXITCODE -ne 0) {
    throw "Windows native build failed with exit code $LASTEXITCODE"
}

Copy-Item -Force (Join-Path $BuildDir "llamaclassify.dll") (Join-Path $DistDir "llamaclassify.dll")
Copy-Item -Force (Join-Path $BuildDir "lc_bench.exe") (Join-Path $DistDir "lc_bench.exe")
Get-ChildItem $DistDir | Select-Object Name, Length

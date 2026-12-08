# build_engines.ps1: the TensorRT engines nFrames loads, from models/*.onnx. An engine is tied to the GPU (and TensorRT
# version) it was built for, so build them on the PC that will run nFrames, or pass -AnyRtx for engines that run on any
# RTX 30/40/50 card (a little slower: Cool 1.42 vs 1.03 ms per frame on an RTX 3050 Laptop).
#   .\scripts\build_engines.ps1                       # -> dist\nFrames, for this GPU
#   .\scripts\build_engines.ps1 -AnyRtx -Out <dir>    # portable engines
param([string]$TensorRT = "C:\TensorRT", [string]$Out = "dist\nFrames", [switch]$AnyRtx)
$ErrorActionPreference = "Stop"
$root = Split-Path $PSScriptRoot
$trtexec = Join-Path $TensorRT "bin\trtexec.exe"
if (-not (Test-Path $trtexec)) { throw "trtexec not found in $TensorRT\bin (pass -TensorRT <folder>)" }
$env:Path = "$TensorRT\bin;$TensorRT\lib;$env:Path"
New-Item -ItemType Directory -Force (Join-Path $root $Out) | Out-Null
foreach ($m in "nomid_cut_w0.75_leaky_d4", "cut_w0.75_leaky_d4", "w0.75_leaky_d6", "w1.0_leaky_d6") {  # Coolest, Cool, Balanced, Quality
    $onnx = Join-Path $root "models\flow_fp32_${m}_s0.25_in4.onnx"
    $engine = Join-Path $root "$Out\flow_fp16_${m}_s0.25_in4.engine"
    $extra = @(if ($AnyRtx) { "--hardwareCompatibilityLevel=ampere+" })  # @() keeps it an array: a splatted string goes in letter by letter
    "building $engine"
    if (Test-Path $engine) { Remove-Item $engine }  # so a failed build can't leave an old engine looking fine
    # trtexec prints warnings on stderr, which Windows PowerShell 5.1 turns into terminating errors under "Stop"
    $ErrorActionPreference = "Continue"
    & $trtexec --onnx=$onnx --saveEngine=$engine --fp16 @extra 2>&1 | Out-Null
    $ErrorActionPreference = "Stop"
    if ($LASTEXITCODE -ne 0 -or -not (Test-Path $engine)) { throw "engine build failed: $m" }
}

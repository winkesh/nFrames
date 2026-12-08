# make_portable.ps1: dist\nFrames-portable.zip, nFrames ready to unzip and run on another PC. Next to the exe: the
# engines built for this PC's GPU (fastest on the same GPU; other RTX 30 cards usually load them). In "engines for
# other RTX GPUs": engines for any RTX 30/40/50 card, to copy over if those won't load. The Visual C++ runtime DLLs go
# in app-local; the settings start at Cool / up to 4x / no clock cap. Run after building the app and its engines.
#   .\scripts\make_portable.ps1
param([string]$TensorRT = "C:\TensorRT")
$ErrorActionPreference = "Stop"
$root = Split-Path $PSScriptRoot
Set-Location $root
$any = "build\engines-any-rtx"
$missing = Get-ChildItem models\*.onnx | Where-Object { -not (Test-Path ("$any\" + ($_.BaseName -replace "^flow_fp32_", "flow_fp16_") + ".engine")) }
if ($missing) { & "$PSScriptRoot\build_engines.ps1" -TensorRT $TensorRT -AnyRtx -Out $any }  # any model without one
$p = "dist\nFrames-portable"
if (Test-Path $p) { Remove-Item -Recurse -Force $p }
New-Item -ItemType Directory $p | Out-Null
Copy-Item dist\nFrames\nFrames.exe, dist\nFrames\nvinfer_10.dll, dist\nFrames\*.engine $p
New-Item -ItemType Directory "$p\engines for other RTX GPUs" | Out-Null
Copy-Item "$any\*.engine" "$p\engines for other RTX GPUs"
$crt = Get-ChildItem "C:\Program Files\Microsoft Visual Studio\*\*\VC\Redist\MSVC\*\x64\Microsoft.VC*.CRT" -Directory | Select-Object -Last 1
Copy-Item "$($crt.FullName)\msvcp140.dll", "$($crt.FullName)\vcruntime140.dll", "$($crt.FullName)\vcruntime140_1.dll" $p
Copy-Item packaging\README.txt "$p\README.txt"
"[nframes]`r`nmodel=2`r`nmultiplier=4`r`nclock_cap_mhz=0`r`n" | Set-Content -Encoding ascii -NoNewline "$p\nframes.ini"
Compress-Archive -Path $p -DestinationPath "dist\nFrames-portable.zip" -Force
"dist\nFrames-portable.zip: {0:N0} MB" -f ((Get-Item dist\nFrames-portable.zip).Length / 1MB)

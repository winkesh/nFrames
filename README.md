# nFrames

Frame generation for any game on an NVIDIA RTX card. nFrames captures the game window, generates 1–3 in-between
frames per real frame with its own optical-flow network, and shows them in a click-through overlay: a game capped at
30 fps can look like 120. It never touches game files or injects into games, so it works with any graphics API and
doesn't trip anti-cheat.

Built for an RTX 3050 6GB Laptop GPU, where NVIDIA's own frame generation (RTX 40+) isn't available.

## Measured on an RTX 3050 6GB Laptop

| | |
|---|---|
| Generation cost | 1.35–2.2 ms of GPU time per real frame at 2x (Coolest to Quality), a little more at 3x–4x |
| Video memory | about 230 MB for nFrames itself (the log shows it as "nFrames' own VRAM") |
| Added latency, 40 fps base, 2x | +13.9 ms (the real frame must wait half a game frame) |
| Real frame to screen, 30 fps at 4x | 27.8 ms |
| Temperature with the clock cap | 71–74 °C over hours of COD, AC Black Flag Resynced, Cyberpunk 2077 (COD uncapped: 87 °C, throttling) |
| Image quality | every engine checked against the PyTorch model on every frame of real game clips: 0 NaN, within 0.07 dB |

## Download

Get **nFrames-portable.zip** from [Releases](https://github.com/winkesh/nFrames/releases), unzip it anywhere and run
`nFrames.exe`. The README inside covers setup.

**Needs:** an NVIDIA RTX 30/40/50 GPU, an NVIDIA driver from 580 on, Windows 10 (2004+) or 11, and the game in
borderless 1920×1080 (windows a few pixels larger, like Lunar Client's, are fine).

## Use

1. Cap the game's frame rate a little under your refresh rate ÷ multiplier: on 144 Hz, 35 fps for 4x or 47 for 3x;
   on 120 Hz, 29 fps for 4x or 39 for 3x. Turn off the game's own frame generation.
2. Run `nFrames.exe` (as administrator for the GPU clock cap). In the game press **Ctrl+Alt+F** to turn it on or off,
   **Ctrl+Alt+Q** to quit.
3. The tray menu picks the model (Coolest, Cool, Balanced, Quality), the multiplier (2x–4x; it steps down by itself when the
   game runs too fast for the screen) and a GPU clock cap that keeps the GPU cool while nFrames is on.

Ctrl+Alt+K runs a 21-minute clock test in the current game and writes the lowest-power cap that keeps up to the log.
Ctrl+Alt+P runs a 15-minute power test. Tray → Open log: fps, latency, GPU, CPU, RAM and every game stall, every 10 s.

## How it works

- **Capture:** Windows.Graphics.Capture copies each game frame into a D3D11 texture that CUDA reads in place.
- **Flow:** a small optical-flow network (1.4M parameters, IFNet-style, LeakyReLU so TensorRT fuses it) runs on the
  frames at 1/4 resolution in TensorRT fp16 and predicts the flow to the middle plus a blend mask.
- **Warp:** a CUDA kernel warps and blends the two real frames at full resolution. 3x/4x reuse the one network run,
  scaling the flow to t = ¼, ¾.
- **Show:** a borderless, topmost, click-through overlay presents generated and real frames evenly paced. The network
  runs at REALTIME GPU priority so it isn't queued behind the game.
- **Fallbacks:** pixels that stayed still for a second (the HUD) are never warped; scene cuts and game stalls show the
  real frame instead of a smear; the multiplier steps down when the game runs too fast for the screen.

## Build

Needs Visual Studio 2022+ (C++), CMake 3.24+, the CUDA Toolkit (13.x), and TensorRT 10.x for Windows unpacked to
`C:\TensorRT` (or pass `-DTRT_ROOT=...`).

```powershell
cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release -DCMAKE_CXX_COMPILER=cl
cmake --build build                        # -> dist\nFrames\nFrames.exe + nvinfer_10.dll
.\scripts\build_engines.ps1                # -> dist\nFrames\*.engine, built for this GPU
.\scripts\make_portable.ps1                # optional: dist\nFrames-portable.zip
```

Run the CMake commands from a "x64 Native Tools" prompt.

## Layout

| | |
|---|---|
| `src/nframes.cpp` | the app: capture, overlay, pacing, multiplier, tray, hotkeys, log |
| `src/gen.h`, `src/gen.cu` | GPU frame generation: TensorRT network, warp kernel, still-pixel mask |
| `src/cut.h` | scene-cut detector |
| `models/` | the four networks as ONNX (Coolest, Cool, Balanced, Quality) |
| `scripts/` | engine build and portable package |
| `packaging/README.txt` | the README that ships in the zip |

## License

MIT. The portable zip also includes NVIDIA TensorRT (`nvinfer_10.dll`) and the Microsoft Visual C++ runtime, which
are redistributed with the app under their own licenses.

nFrames (portable)
===================
Frame generation for any game: it captures the game window and shows extra in-between frames, like Lossless Scaling.
A game capped at 30 fps can look like 120 fps.

NEEDS
  - An NVIDIA RTX 30, 40 or 50 series GPU (desktop or laptop). RTX 20 / GTX cards won't work.
    The engines next to nFrames.exe are built for an RTX 3050 (fastest there; other RTX 30 cards usually load them).
    If nFrames says the engine failed to load, copy the 3 files from "engines for other RTX GPUs" over them:
    those run on any RTX 30/40/50 card, a little slower.
  - A recent NVIDIA driver (580 or newer; update it from nvidia.com or the NVIDIA app if nFrames won't turn on).
  - Windows 10 (2004 or newer) or Windows 11.
  - The game in BORDERLESS (or windowed fullscreen) at 1920x1080 (a window a few pixels larger is fine).
    Other resolutions aren't supported yet.

USE
  1. Unzip this folder anywhere and run nFrames.exe. Its icon appears by the clock.
  2. Cap the game's frame rate (in the game, or in the NVIDIA app), e.g. 30, 40 or 60 fps.
     Turn OFF the game's own frame generation (FSR / DLSS / XeSS frame gen) so they don't stack.
  3. In the game press Ctrl+Alt+F to turn nFrames on or off. Ctrl+Alt+Q quits.
     A small badge in the top-left corner shows it's on, the fps and the GPU temperature.

  Multiplier (tray icon menu): how many frames are shown per game frame. It steps down by itself when the game
  runs too fast for the screen. Cap the game so fps x multiplier lands a little UNDER your refresh rate
  (exactly equal, like 30 fps x 4 on a 120 Hz screen, leaves no spare refresh and drops to the next multiplier):
    144 Hz screen:  35 fps -> 4x (140)    47 fps -> 3x (141)    70 fps -> 2x (140)    or 30 fps -> 4x (120)
    120 Hz screen:  29 fps -> 4x (116)    39 fps -> 3x (117)    58 fps -> 2x (116)
  (Windows Settings > Display > Advanced display shows your refresh rate.)
  Model (tray menu or Ctrl+Alt+N): Coolest is the fastest, Quality the sharpest. Cool is the default.
  GPU clock cap (tray menu): runs the GPU cooler while nFrames is on. Off by default; it only works when
  nFrames.exe is started with "Run as administrator". On an RTX 3050 laptop: 1400 MHz was enough for COD and
  AC Black Flag (about 70-74 C, no throttling), Cyberpunk needed 1600-1800. Ctrl+Alt+K runs a 21-minute test in
  the game you're playing and writes the best cap to the log.

TIPS
  - Best for single-player games. It adds a little input lag (about one game frame), so not for competitive shooters.
  - Leave headroom: the game should hold its fps cap with the GPU not maxed out, or it will stutter.
  - The log (tray menu > Open log) records fps, temperatures and any problems every 10 seconds.
  - It never touches game files or injects into games; it only reads the window like a screen recorder does.

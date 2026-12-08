// nframes.cpp: the real-time app. Captures the game window (Windows.Graphics.Capture) and shows it in a borderless,
// topmost, click-through overlay exactly on top of it, measuring what that costs.
//   nframes                  playing (a tray icon, no window, dist/nFrames/nFrames.exe): Ctrl+Alt+F turns it on for the
//                             window in front and off again, Ctrl+Alt+Q quits. Off while another window is in front, and
//                             off for good when the game closes. Logs to nframes.log next to the exe as it runs: every
//                             event, and every 10 s a line of fps, generation, latency, GPU power and temperature.
//   nframes "<window title substring>" [seconds=20, 0 = until the hotkey] [gen|pass|dump] [delay_ms, 0 = ASAP]
//            [engine=flow_fp16_w1.0_leaky_d6_s0.25_in4.engine]     scripted test run, ignores which window is in front
//   gen:  for each new real frame B, generate the middle of (A, B), show it as soon as it is ready, and show B half a
//         (smoothed) game frame interval later. With delay_ms D instead, every frame is shown at its own game time
//         + D: the middle at (tA+tB)/2 + D, B at tB + D (D must cover capture + generation + half an interval;
//         measured: 16 ms is right at 60 fps but too short at 35 fps, and an adaptive D chased worst cases up to 34 ms).
//   pass: show the real frames only, immediately.
//         A scene cut (cut.h) or a late middle shows the real frame at once instead. Standby: near half the display
//         rate 2x doesn't fit on screen and presents queue up (measured 34.7 ms at 71 fps on 144 Hz), so real frames
//         only until the game is back under it (NFRAMES_AUTO=0 disables).
//   dump: like gen, and save 3 (A, middle, B) sets as raw BGRA to out/, to check the output against the PyTorch model.
// Models: the four in MODELS, each a TensorRT fp16 engine built on the user's PC from models/*.onnx by
// scripts/build_engines.ps1 (1/4-res frames in, 1/4-res flow + blend mask out), loaded from next to the exe. One
// thread does all D3D/CUDA work and never blocks on the compositor: it sleeps on a high-resolution timer until the
// next scheduled present or the next captured frame.
#include <windows.h>
#include <d3d11.h>
#include <d2d1_1.h>
#include <dwrite.h>
#include <dwmapi.h>
#include <dxgi1_6.h>
#include <pdh.h>
#include <shellapi.h>
#include <Windows.Graphics.Capture.Interop.h>
#include <windows.graphics.directx.direct3d11.interop.h>
#include <winrt/Windows.Foundation.h>
#include <winrt/Windows.Graphics.h>
#include <winrt/Windows.Graphics.Capture.h>
#include <winrt/Windows.Graphics.DirectX.h>
#include <winrt/Windows.Graphics.DirectX.Direct3D11.h>
#include <algorithm>
#include <array>
#include <atomic>
#include <cstdio>
#include <cstdarg>
#include <cwctype>
#include <deque>
#include <functional>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <string>
#include <thread>
#include <unordered_map>
#include <vector>
#include "cut.h"
#include "gen.h"

namespace wgc = winrt::Windows::Graphics::Capture;
constexpr auto FMT = winrt::Windows::Graphics::DirectX::DirectXPixelFormat::B8G8R8A8UIntNormalized;

static int64_t qpc_to_100ns(int64_t c) {  // the clock of Direct3D11CaptureFrame::SystemRelativeTime
    static const int64_t f = [] { LARGE_INTEGER x; QueryPerformanceFrequency(&x); return x.QuadPart; }();
    return c / f * 10'000'000 + c % f * 10'000'000 / f;
}

static int64_t now_100ns() {
    LARGE_INTEGER c;
    QueryPerformanceCounter(&c);
    return qpc_to_100ns(c.QuadPart);
}

static std::string utf8(const std::wstring& w) {
    std::string s(WideCharToMultiByte(CP_UTF8, 0, w.c_str(), -1, nullptr, 0, nullptr, nullptr), '\0');
    WideCharToMultiByte(CP_UTF8, 0, w.c_str(), -1, s.data(), (int)s.size(), nullptr, nullptr);
    s.pop_back();
    return s;
}

static std::wstring lower(std::wstring s) {
    for (auto& c : s) c = (wchar_t)towlower(c);
    return s;
}

static HWND find_window(const std::wstring& part) {
    struct Ctx { std::wstring part; HWND found; } c{lower(part), nullptr};
    EnumWindows([](HWND w, LPARAM p) -> BOOL {
        auto& c = *(Ctx*)p;
        wchar_t buf[256];
        if (!IsWindowVisible(w) || GetWindow(w, GW_OWNER) || w == GetConsoleWindow() || !GetWindowTextW(w, buf, 256))
            return TRUE;
        if (lower(buf).find(c.part) == std::wstring::npos) return TRUE;
        c.found = w;
        return FALSE;
    }, (LPARAM)&c);
    return c.found;
}

// everything the app says goes to the console (if there is one) and, when playing, to the log, flushed line by line
static FILE* g_log;
static void say(const char* fmt, ...) {
    char b[1024];
    va_list a;
    va_start(a, fmt);
    vsnprintf(b, sizeof b, fmt, a);
    va_end(a);
    fputs(b, stdout);
    if (g_log) {
        SYSTEMTIME t;
        GetLocalTime(&t);
        fprintf(g_log, "[%02d:%02d:%02d] %s", t.wHour, t.wMinute, t.wSecond, b);
        fflush(g_log);
    }
}

// the tray icon: all a user sees of the app when no game is running, and how errors reach them with no console
constexpr UINT WM_TRAY = WM_APP + 1, IDM_LOG = 1, IDM_QUIT = 2, IDM_MODEL = 10, IDM_CAP = 20, IDM_MULT = 50;  // + index
constexpr int HOTKEY_TOGGLE = 1, HOTKEY_QUIT = 2, HOTKEY_TEST = 3, HOTKEY_MODEL = 4, HOTKEY_CLOCK_TEST = 5;

// The flow nets a player can pick (tray menu or Ctrl+Alt+N), all checked frame by frame on the clips. Times are
// generation per frame in the app on a GPU-bound test scene; dB vs Quality on held-out game clips.
struct Model { const wchar_t* name; const wchar_t* detail; const char* engine; };
static constexpr Model MODELS[] = {
    {L"Quality", L"full width (2.2 ms)", "flow_fp16_w1.0_leaky_d6_s0.25_in4.engine"},
    {L"Balanced", L"3/4 width (1.85 ms, -0.06 dB)", "flow_fp16_w0.75_leaky_d6_s0.25_in4.engine"},
    // Cool is also trained not to ghost at scene cuts:
    // cuts vs a clean frame 20.2 -> 25.3 dB within a game, 16.2 -> 40.0 dB across games, -0.01..-0.04 dB on held-out AAA
    {L"Cool", L"3/4 width, shallower, clean cuts (1.7 ms, -0.1 dB)", "flow_fp16_cut_w0.75_leaky_d4_s0.25_in4.engine"},
    // Coolest: Cool without its middle block (network 0.75 vs 1.12 ms), same cut training: -0.05..-0.14 dB vs Cool on
    // held-out AAA, cuts within a game 27.3 dB (Cool 25.3)
    {L"Coolest", L"3/4 width, 2 blocks, clean cuts (1.35 ms, -0.2 dB)", "flow_fp16_nomid_cut_w0.75_leaky_d4_s0.25_in4.engine"},
};
constexpr int N_MODELS = sizeof MODELS / sizeof MODELS[0];
// GPU clock cap while nframes is on, removed when it turns off (other games run uncapped). Measured in COD with
// nframes at a 60 fps cap: 1400 MHz took the GPU from ~55 W / 87 C (2000 MHz, throttling) to 36 W / 75 C at the same
// latency. Cyberpunk needed 1600 (at 1400 it fell from 30 to 17 fps). Setting clocks needs nFrames started as
// administrator. Ctrl+Alt+K runs the clock test: each cap in turn in the running game, then the lowest-power one that
// keeps up.
// The RTX 3050 Laptop's clock table runs 405..2100 MHz; uncapped it reached ~1950-1990 in games here.
static constexpr int CAPS[] = {0, 1100, 1200, 1300, 1400, 1500, 1600, 1700, 1800, 1900, 2000};
constexpr int N_CAPS = sizeof CAPS / sizeof CAPS[0];
static int g_cap;        // index into CAPS; nframes.ini keeps the MHz (clock_cap_mhz)
static int g_model;      // index into MODELS, saved in nframes.ini next to the exe
static bool g_restart;   // a model change while on: restart the session with the new engine
// shown frames per game frame (2..4), saved in nframes.ini; takes effect on the next game frame. 3x/4x warp the one
// t = 1/2 flow to t = k/n (measured on game clips: +1.76 / +1.51 dB over blend at 20 / 15 fps bases, vs +1.99 for 2x). The
// real frame waits (k-1)/k of a game frame: 3x from 40 fps holds it as long as 2x from 30 fps.
static int g_mult = 2;
static std::string g_exe_dir;
static NOTIFYICONDATAW g_tray{};
static std::wstring g_status = L"Off";
static std::string g_log_path;
static bool g_toggle, g_quit;  // set by the window procedure, handled by whichever loop is running
static int g_test;             // the test the next session runs: 0 none, POWER_TEST (Ctrl+Alt+P), CLOCK_TEST (Ctrl+Alt+K)
constexpr int POWER_TEST = 1, CLOCK_TEST = 2;
static bool g_in_session;      // while on, the session's own 10 s log line covers the GPU
struct GpuMonitor;
static GpuMonitor* g_gpu;

static void tray_set(const std::wstring& status, bool on) {
    g_status = status;
    if (!g_tray.hWnd) return;
    g_tray.uFlags = NIF_ICON | NIF_TIP;
    g_tray.hIcon = LoadIconW(GetModuleHandleW(nullptr), MAKEINTRESOURCEW(on ? 2 : 1));
    swprintf(g_tray.szTip, 128, L"nFrames: %s", status.c_str());
    Shell_NotifyIconW(NIM_MODIFY, &g_tray);
}

static void notify(const std::wstring& text) {
    MessageBeep(MB_ICONWARNING);
    if (!g_tray.hWnd) return;
    g_tray.uFlags = NIF_INFO;
    wcsncpy_s(g_tray.szInfoTitle, L"nFrames", _TRUNCATE);
    wcsncpy_s(g_tray.szInfo, text.c_str(), _TRUNCATE);
    g_tray.dwInfoFlags = NIIF_NONE;
    Shell_NotifyIconW(NIM_MODIFY, &g_tray);
}

static void log_gpu_off();

static void set_model(int i) {
    if (i == g_model) return;
    g_model = i;
    WritePrivateProfileStringA("nframes", "model", std::to_string(i).c_str(), (g_exe_dir + "nframes.ini").c_str());
    if (g_in_session) g_restart = true;
}

static void apply_cap(bool on);

static void set_cap(int i) {
    if (i == g_cap) return;
    g_cap = i;
    WritePrivateProfileStringA("nframes", "clock_cap_mhz", std::to_string(CAPS[i]).c_str(), (g_exe_dir + "nframes.ini").c_str());
    if (g_in_session) {
        apply_cap(false);
        apply_cap(true);
    }
}

static LRESULT CALLBACK app_proc(HWND w, UINT m, WPARAM wp, LPARAM lp) {
    switch (m) {
    case WM_HOTKEY:
        if (wp == HOTKEY_MODEL) {
            set_model((g_model + 1) % N_MODELS);
            return 0;
        }
        (wp == HOTKEY_QUIT ? g_quit : g_toggle) = true;
        if (!g_in_session)  // pressed while on, a test hotkey just turns nframes off
            g_test = wp == HOTKEY_TEST ? POWER_TEST : wp == HOTKEY_CLOCK_TEST ? CLOCK_TEST : 0;
        return 0;
    case WM_TRAY:
        if (const UINT e = LOWORD(lp); e == WM_RBUTTONUP || e == WM_LBUTTONUP || e == WM_CONTEXTMENU) {
            HMENU menu = CreatePopupMenu();
            AppendMenuW(menu, MF_STRING | MF_GRAYED, 0, (L"nFrames: " + g_status).c_str());
            AppendMenuW(menu, MF_STRING | MF_GRAYED, 0, L"In your game: Ctrl+Alt+F on/off, Ctrl+Alt+Q quit");
            AppendMenuW(menu, MF_STRING | MF_GRAYED, 0, L"Ctrl+Alt+P: 15-minute power test (5 phases, then a summary in the log)");
            AppendMenuW(menu, MF_STRING | MF_GRAYED, 0, L"Ctrl+Alt+K: 21-minute clock test (7 clock caps, then the best one in the log)");
            AppendMenuW(menu, MF_SEPARATOR, 0, nullptr);
            AppendMenuW(menu, MF_STRING | MF_GRAYED, 0, L"Model (Ctrl+Alt+N cycles in-game):");
            for (int i = 0; i < N_MODELS; ++i)
                AppendMenuW(menu, MF_STRING | (i == g_model ? MF_CHECKED : 0), IDM_MODEL + i,
                            (std::wstring(MODELS[i].name) + L": " + MODELS[i].detail).c_str());
            AppendMenuW(menu, MF_SEPARATOR, 0, nullptr);
            AppendMenuW(menu, MF_STRING | MF_GRAYED, 0, L"Multiplier (game fps x this must stay under 144):");
            for (int k = 2; k <= 4; ++k)
                AppendMenuW(menu, MF_STRING | (k == g_mult ? MF_CHECKED : 0), IDM_MULT + k,
                            (std::to_wstring(k) + L"x" + (k == 3 ? L"  (e.g. 40 fps cap -> 120)" : k == 4 ? L"  (e.g. 30 fps cap -> 120)" : L"")).c_str());
            AppendMenuW(menu, MF_SEPARATOR, 0, nullptr);
            AppendMenuW(menu, MF_STRING | MF_GRAYED, 0, L"GPU clock cap while nframes is on (cooler; other games uncapped):");
            for (int i = 0; i < N_CAPS; ++i)
                AppendMenuW(menu, MF_STRING | (i == g_cap ? MF_CHECKED : 0), IDM_CAP + i,
                            CAPS[i] ? (std::to_wstring(CAPS[i]) + L" MHz").c_str() : L"Off");
            AppendMenuW(menu, MF_SEPARATOR, 0, nullptr);
            AppendMenuW(menu, MF_STRING, IDM_LOG, L"Open log");
            AppendMenuW(menu, MF_STRING, IDM_QUIT, L"Quit");
            POINT p;
            GetCursorPos(&p);
            SetForegroundWindow(w);  // or the menu won't close on a click elsewhere
            TrackPopupMenu(menu, TPM_RIGHTBUTTON, p.x, p.y, 0, w, nullptr);
            PostMessageW(w, WM_NULL, 0, 0);
            DestroyMenu(menu);
        }
        return 0;
    case WM_TIMER:  // while off, the GPU alone, every 10 s: the baseline to compare a session against
        if (!g_in_session && g_gpu) log_gpu_off();
        return 0;
    case WM_COMMAND:
        if (LOWORD(wp) == IDM_QUIT) g_quit = true;
        if (LOWORD(wp) >= IDM_MODEL && LOWORD(wp) < IDM_MODEL + N_MODELS) set_model(LOWORD(wp) - IDM_MODEL);
        if (LOWORD(wp) >= IDM_CAP && LOWORD(wp) < IDM_CAP + N_CAPS) set_cap(LOWORD(wp) - IDM_CAP);
        if (LOWORD(wp) >= IDM_MULT + 2 && LOWORD(wp) <= IDM_MULT + 4) {
            g_mult = LOWORD(wp) - IDM_MULT;
            WritePrivateProfileStringA("nframes", "multiplier", std::to_string(g_mult).c_str(), (g_exe_dir + "nframes.ini").c_str());
        }
        if (LOWORD(wp) == IDM_LOG) ShellExecuteA(nullptr, "open", g_log_path.c_str(), nullptr, nullptr, SW_SHOWNORMAL);
        return 0;
    }
    return DefWindowProcW(w, m, wp, lp);
}

// The machine stats for the log, sampled once a second on a lowest-priority thread so a slow query can never delay a
// frame (the thread's own CPU time is logged as "logger ms/s" to show it). GPU, from NVML (nvml.dll comes with the
// NVIDIA driver; left out without it): power (from the energy counter where the GPU has one, exact over the interval,
// else 1 s samples), temperature, load, clock, throttling, peak VRAM. CPU: total load and the busiest core's (a game
// held back by one thread shows a core near 100% while the GPU has room), the effective clock (base clock x "% Processor
// Performance": it drops when the CPU throttles), the CPU time of the game (or the window in front) and of nFrames,
// RAM, and AC vs battery (battery caps the GPU).
struct GpuStats {
    bool ok = false;  // the GPU part
    double watts = 0;
    int temp = -1, load = -1, mhz = -1, thermal_pct = 0, power_pct = 0;  // % of samples throttled for heat / power
    int vram_peak_mb = -1, vram_total_mb = -1;  // the most video memory in use at any sample (all programs); 6 GB is tight
    bool sys = false;  // the CPU / RAM / power part
    double cpu_pct = 0, core_pct = 0, cpu_ghz = 0, game_cores = 0, self_cores = 0, ram_gb = 0, ram_total_gb = 0, logger_ms = 0;
    int ac = -1, battery = -1;
};
static std::atomic<DWORD> g_game_pid{0};  // the game while on, the window in front while off: whose CPU time to log

struct GpuMonitor {
    std::atomic<int64_t> sum_mw{0}, sum_mhz{0}, energy_mj{-1}, energy_t{0};
    std::atomic<int> samples{0}, thermal{0}, power_capped{0}, temp{-1}, load{-1}, vram_peak{-1}, vram_total{-1};
    int64_t last_mj = -1, last_t = 0;  // energy at the previous take()
    std::mutex sys_m;  // the system sums below, shared with the sampling thread
    double sum_cpu = 0, sum_core = 0, sum_ghz = 0, sum_game = 0, sum_self = 0, ram_gb = 0, ram_total_gb = 0;
    int sys_n = 0, ac = -1, battery = -1;
    std::atomic<int64_t> logger_cpu{0};       // the sampling thread's own CPU time so far, 100 ns
    int64_t last_logger_cpu = 0, last_take_t = now_100ns();
    std::atomic<int> last_mw{-1}, last_mhz{-1}, last_vram{-1};  // the newest GPU sample, for stall snapshots
    // Stall snapshots: when the game stops sending frames (stall()), every 1 s sample around it goes to the log, so a
    // half-second freeze shows what the machine was doing (a 10 s average would bury it): GPU, CPU and its busiest core,
    // DPC / interrupt time (drivers holding the CPU), the game's disk reads and writes, how busy the disks were, pages
    // read back from the page file (RAM ran short), free RAM, and how long our own NVML query took (if the driver query
    // itself blocked, it shows here).
    struct Second { int64_t t, dt; double nvml_ms, cpu, core, dpc, irq, game, read_mb, write_mb, disk_busy, pages_in, ram_free_gb; int load, mhz, watts, vram_mb; };
    std::deque<Second> seconds;  // the last 10, sampling thread only
    std::mutex stall_m;
    std::vector<std::pair<int64_t, int64_t>> stalls;  // [last frame, next frame] of each stall not yet logged
    void stall(int64_t from, int64_t to) {
        std::lock_guard l(stall_m);
        if (stalls.size() < 16) stalls.emplace_back(from, to);
    }
    std::atomic<bool> stop{false};
    std::thread thread;
    void* gpu = nullptr;  // the NVML device, for the clock cap
    int (*lock_clocks)(void*, unsigned, unsigned) = nullptr;
    int (*reset_clocks)(void*) = nullptr;

    // NVML status: 0 ok, 4 no permission (not administrator), -1 not available
    int cap_clock(unsigned max_mhz) { return gpu && lock_clocks ? lock_clocks(gpu, 300, max_mhz) : -1; }
    int uncap_clock() { return gpu && reset_clocks ? reset_clocks(gpu) : -1; }

    GpuMonitor() {
        HMODULE dll = LoadLibraryW(L"nvml.dll");
        if (!dll) {
            start(nullptr, {});
            return;
        }
        lock_clocks = (decltype(lock_clocks))GetProcAddress(dll, "nvmlDeviceSetGpuLockedClocks");
        reset_clocks = (decltype(reset_clocks))GetProcAddress(dll, "nvmlDeviceResetGpuLockedClocks");
        using Init = int (*)();
        using GetHandle = int (*)(unsigned, void**);
        using GetU = int (*)(void*, unsigned*);
        using GetTyped = int (*)(void*, int, unsigned*);
        using GetU64 = int (*)(void*, unsigned long long*);
        struct Rates { unsigned gpu, memory; };
        using GetRates = int (*)(void*, Rates*);
        struct Memory { unsigned long long total, free, used; };  // nvmlMemory_t, bytes
        using GetMemory = int (*)(void*, Memory*);
        const auto memory = (GetMemory)GetProcAddress(dll, "nvmlDeviceGetMemoryInfo");
        const auto init = (Init)GetProcAddress(dll, "nvmlInit_v2");
        const auto handle = (GetHandle)GetProcAddress(dll, "nvmlDeviceGetHandleByIndex_v2");
        const auto power = (GetU)GetProcAddress(dll, "nvmlDeviceGetPowerUsage");
        const auto temperature = (GetTyped)GetProcAddress(dll, "nvmlDeviceGetTemperature");
        const auto rates = (GetRates)GetProcAddress(dll, "nvmlDeviceGetUtilizationRates");
        const auto clock = (GetTyped)GetProcAddress(dll, "nvmlDeviceGetClockInfo");
        const auto energy = (GetU64)GetProcAddress(dll, "nvmlDeviceGetTotalEnergyConsumption");
        auto reasons = (GetU64)GetProcAddress(dll, "nvmlDeviceGetCurrentClocksEventReasons");
        if (!reasons) reasons = (GetU64)GetProcAddress(dll, "nvmlDeviceGetCurrentClocksThrottleReasons");
        void* dev = nullptr;
        if (!init || !handle || !power || !temperature || !rates || init() != 0 || handle(0, &dev) != 0) {
            start(nullptr, {});
            return;
        }
        gpu = dev;
        start(dev, [=, this] {
            unsigned mw = 0, t, mhz;
            unsigned long long why, mj;
            Rates r;
            if (power(dev, &mw) == 0) {
                sum_mw += mw;
                last_mw = (int)mw;
                if (clock && clock(dev, 0 /* NVML_CLOCK_GRAPHICS */, &mhz) == 0) {
                    sum_mhz += mhz;
                    last_mhz = (int)mhz;
                }
                if (reasons && reasons(dev, &why) == 0) {
                    thermal += (why & (0x8 | 0x20 | 0x40 | 0x80)) != 0;  // HW slowdown, SW/HW thermal slowdown
                    power_capped += (why & (0x4 | 0x100)) != 0;          // SW power cap, HW power brake
                }
                ++samples;
            }
            if (energy && energy(dev, &mj) == 0) {
                energy_mj = (int64_t)mj;
                energy_t = now_100ns();
            }
            if (temperature(dev, 0, &t) == 0) temp = (int)t;
            if (rates(dev, &r) == 0) load = (int)r.gpu;
            if (Memory m; memory && memory(dev, &m) == 0) {
                vram_peak = std::max(vram_peak.load(), (int)(m.used >> 20));
                vram_total = (int)(m.total >> 20);
                last_vram = (int)(m.used >> 20);
            }
        });
    }

    // the sampling thread: the GPU sample (if NVML is there), then the system sample, once a second
    void start(void* dev, std::function<void()> gpu_sample) {
        thread = std::thread([this, dev, gpu_sample] {
            SetThreadPriority(GetCurrentThread(), THREAD_PRIORITY_LOWEST);
            using QuerySys = LONG(WINAPI*)(int, void*, ULONG, ULONG*);
            const auto query = (QuerySys)GetProcAddress(GetModuleHandleW(L"ntdll.dll"), "NtQuerySystemInformation");
            struct Core { LARGE_INTEGER idle, kernel, user, dpc, irq; ULONG irqs; };  // SYSTEM_PROCESSOR_PERFORMANCE_INFORMATION
            SYSTEM_INFO si;
            GetSystemInfo(&si);
            std::vector<Core> was(si.dwNumberOfProcessors), now_c(si.dwNumberOfProcessors);
            bool have_was = false;
            DWORD base_mhz = 0, size = sizeof base_mhz;
            RegGetValueW(HKEY_LOCAL_MACHINE, L"HARDWARE\\DESCRIPTION\\System\\CentralProcessor\\0", L"~MHz", RRF_RT_REG_DWORD,
                         nullptr, &base_mhz, &size);
            PDH_HQUERY pq = nullptr;
            PDH_HCOUNTER perf = nullptr, dpc = nullptr, irq = nullptr, disk_idle = nullptr, pages_in = nullptr;
            if (PdhOpenQueryW(nullptr, 0, &pq) == ERROR_SUCCESS) {
                PdhAddEnglishCounterW(pq, L"\\Processor Information(_Total)\\% Processor Performance", 0, &perf);
                PdhAddEnglishCounterW(pq, L"\\Processor(_Total)\\% DPC Time", 0, &dpc);
                PdhAddEnglishCounterW(pq, L"\\Processor(_Total)\\% Interrupt Time", 0, &irq);
                PdhAddEnglishCounterW(pq, L"\\PhysicalDisk(_Total)\\% Idle Time", 0, &disk_idle);
                PdhAddEnglishCounterW(pq, L"\\Memory\\Pages Input/sec", 0, &pages_in);
                PdhCollectQueryData(pq);
            }
            auto pdh = [](PDH_HCOUNTER c) {
                PDH_FMT_COUNTERVALUE v;
                return c && PdhGetFormattedCounterValue(c, PDH_FMT_DOUBLE | PDH_FMT_NOCAP100, nullptr, &v) == ERROR_SUCCESS ? v.doubleValue : -1.0;
            };
            IO_COUNTERS io_was{};
            bool have_io = false;
            auto cpu_time = [](HANDLE h) {  // kernel + user, 100 ns
                FILETIME c, e, k, u;
                return h && GetProcessTimes(h, &c, &e, &k, &u) ? (int64_t)(((uint64_t)k.dwHighDateTime << 32 | k.dwLowDateTime) +
                                                                          ((uint64_t)u.dwHighDateTime << 32 | u.dwLowDateTime)) : -1;
            };
            DWORD game_pid = 0;
            HANDLE game_h = nullptr;
            int64_t game_was = -1, self_was = cpu_time(GetCurrentProcess()), t_was = now_100ns();
            while (!stop) {
                const int64_t g0 = now_100ns();
                if (dev) gpu_sample();
                const double nvml_ms = (now_100ns() - g0) / 1e4;
                const int64_t t = now_100ns(), dt = std::max<int64_t>(t - t_was, 1);
                t_was = t;
                double cpu = -1, core = -1, ghz = -1, game = -1, self = -1;
                ULONG got = 0;
                if (query && query(8 /* SystemProcessorPerformanceInformation */, now_c.data(),
                                   (ULONG)(now_c.size() * sizeof(Core)), &got) == 0) {
                    if (have_was) {
                        int64_t busy = 0, all = 0;
                        core = 0;
                        for (size_t i = 0; i < now_c.size(); ++i) {
                            const int64_t a = (now_c[i].kernel.QuadPart - was[i].kernel.QuadPart) + (now_c[i].user.QuadPart - was[i].user.QuadPart);
                            const int64_t b = a - (now_c[i].idle.QuadPart - was[i].idle.QuadPart);
                            busy += b;
                            all += a;
                            if (a > 0) core = std::max(core, 100.0 * b / a);
                        }
                        cpu = all > 0 ? 100.0 * busy / all : 0;
                    }
                    was = now_c;
                    have_was = true;
                }
                const bool pdh_ok = pq && PdhCollectQueryData(pq) == ERROR_SUCCESS;
                if (const double p = pdh_ok ? pdh(perf) : -1; p >= 0 && base_mhz) ghz = base_mhz * p / 100 / 1000;
                double read_mb = -1, write_mb = -1;
                if (const DWORD pid = g_game_pid; pid != game_pid) {
                    if (game_h) CloseHandle(game_h);
                    game_pid = pid;
                    game_h = pid ? OpenProcess(PROCESS_QUERY_LIMITED_INFORMATION, FALSE, pid) : nullptr;
                    game_was = cpu_time(game_h);
                    have_io = game_h && GetProcessIoCounters(game_h, &io_was);
                } else {
                    if (const int64_t g = cpu_time(game_h); g >= 0 && game_was >= 0) {
                        game = (double)(g - game_was) / dt;
                        game_was = g;
                    }
                    if (IO_COUNTERS io; have_io && GetProcessIoCounters(game_h, &io)) {
                        read_mb = (io.ReadTransferCount - io_was.ReadTransferCount) / 1048576.0 / (dt / 1e7);
                        write_mb = (io.WriteTransferCount - io_was.WriteTransferCount) / 1048576.0 / (dt / 1e7);
                        io_was = io;
                    }
                }
                if (const int64_t s = cpu_time(GetCurrentProcess()); s >= 0) {
                    self = (double)(s - self_was) / dt;
                    self_was = s;
                }
                MEMORYSTATUSEX ms{sizeof ms};
                GlobalMemoryStatusEx(&ms);
                SYSTEM_POWER_STATUS ps;
                const bool power_ok = GetSystemPowerStatus(&ps);
                {
                    std::lock_guard l(sys_m);
                    if (cpu >= 0) {
                        sum_cpu += cpu;
                        sum_core += core;
                        sum_ghz += std::max(ghz, 0.0);
                        sum_game += std::max(game, 0.0);
                        sum_self += std::max(self, 0.0);
                        ++sys_n;
                    }
                    ram_gb = (ms.ullTotalPhys - ms.ullAvailPhys) / 1073741824.0;
                    ram_total_gb = ms.ullTotalPhys / 1073741824.0;
                    ac = power_ok && ps.ACLineStatus != 255 ? ps.ACLineStatus : -1;
                    battery = power_ok && ps.BatteryLifePercent != 255 ? ps.BatteryLifePercent : -1;
                }
                const double idle = pdh_ok ? pdh(disk_idle) : -1;
                seconds.push_back({t, dt, nvml_ms, cpu, core, pdh_ok ? pdh(dpc) : -1, pdh_ok ? pdh(irq) : -1, game, read_mb, write_mb,
                                   idle >= 0 ? std::clamp(100 - idle, 0.0, 100.0) : -1, pdh_ok ? pdh(pages_in) : -1,
                                   ms.ullAvailPhys / 1073741824.0, dev ? load.load() : -1, dev ? last_mhz.load() : -1,
                                   dev ? last_mw.load() / 1000 : -1, dev ? last_vram.load() : -1});
                if (seconds.size() > 10) seconds.pop_front();
                log_stalls(t);
                if (FILETIME c, e, k, u; GetThreadTimes(GetCurrentThread(), &c, &e, &k, &u))
                    logger_cpu = (int64_t)(((uint64_t)k.dwHighDateTime << 32 | k.dwLowDateTime) + ((uint64_t)u.dwHighDateTime << 32 | u.dwLowDateTime));
                Sleep(1000);
            }
            if (game_h) CloseHandle(game_h);
            if (pq) PdhCloseQuery(pq);
        });
    }
    // stalls whose next second has been sampled: each 1 s sample from a second before to a second after, timed from
    // the frame that ended the stall
    void log_stalls(int64_t now) {
        std::vector<std::pair<int64_t, int64_t>> ready;
        {
            std::lock_guard l(stall_m);
            for (auto it = stalls.begin(); it != stalls.end();)
                if (now - it->second >= 12'000'000) {
                    ready.push_back(*it);
                    it = stalls.erase(it);
                } else {
                    ++it;
                }
        }
        for (const auto& [from, to] : ready) {
            say("game stall %.0f ms; each second around it (time = end of that second, from the frame that ended the stall):\n", (to - from) / 1e4);
            for (const Second& s : seconds) {
                if (s.t < from - 10'000'000 || s.t - s.dt > to + 10'000'000) continue;
                say("    [%+5.1f s] GPU %d%% %d MHz %d W VRAM %.2f GB | CPU %.0f%% busiest core %.0f%% DPC %.1f%% interrupts %.1f%% | "
                    "game %.2f cores, disk read %.1f MB/s write %.1f MB/s | disks busy %.0f%% | paged in %.0f/s | RAM free %.1f GB | NVML %.1f ms\n",
                    (s.t - to) / 1e7, s.load, s.mhz, s.watts, s.vram_mb / 1024.0, s.cpu, s.core, s.dpc, s.irq, s.game, s.read_mb,
                    s.write_mb, s.disk_busy, s.pages_in, s.ram_free_gb, s.nvml_ms);
            }
        }
    }
    ~GpuMonitor() {
        stop = true;
        if (thread.joinable()) thread.join();
    }
    GpuStats take() {  // averages since the last call
        GpuStats s;
        const int n = samples.exchange(0), th = thermal.exchange(0), pc = power_capped.exchange(0);
        s.vram_peak_mb = vram_peak.exchange(-1);
        s.vram_total_mb = vram_total;
        const int64_t mw = sum_mw.exchange(0), mhz = sum_mhz.exchange(0), e = energy_mj, et = energy_t;
        if (n) {
            s.ok = true;
            s.watts = mw / 1000.0 / n;
            s.mhz = (int)(mhz / n);
            s.thermal_pct = 100 * th / n;
            s.power_pct = 100 * pc / n;
            s.temp = temp;
            s.load = load;
            // the energy counter is exact over the interval, but it sometimes jumps (40 W logged for an idle GPU at
            // 210 MHz, likely as it wakes from sleep): keep the 1 s power samples' mean then
            if (e >= 0 && last_mj >= 0 && et > last_t + 5'000'000)
                if (const double ew = (e - last_mj) / 1000.0 / ((et - last_t) / 1e7); ew >= 0 && ew <= s.watts * 1.5 + 5)
                    s.watts = ew;
        }
        last_mj = e;
        last_t = et;
        {
            std::lock_guard l(sys_m);
            if (sys_n) {
                s.sys = true;
                s.cpu_pct = sum_cpu / sys_n;
                s.core_pct = sum_core / sys_n;
                s.cpu_ghz = sum_ghz / sys_n;
                s.game_cores = sum_game / sys_n;
                s.self_cores = sum_self / sys_n;
            }
            s.ram_gb = ram_gb;
            s.ram_total_gb = ram_total_gb;
            s.ac = ac;
            s.battery = battery;
            sum_cpu = sum_core = sum_ghz = sum_game = sum_self = 0;
            sys_n = 0;
        }
        const int64_t now = now_100ns(), lc = logger_cpu;
        s.logger_ms = (lc - last_logger_cpu) / 1e4 / std::max((now - last_take_t) / 1e7, 1e-3);
        last_logger_cpu = lc;
        last_take_t = now;
        return s;
    }
    static std::string text(const GpuStats& s) {
        char b[400];
        int n = s.ok ? snprintf(b, sizeof b, "GPU %.1f W, %d C, %d%% load, %d MHz, throttled: heat %d%% power %d%%", s.watts,
                                s.temp, s.load, s.mhz, s.thermal_pct, s.power_pct)
                     : snprintf(b, sizeof b, "GPU n/a");
        auto add = [&](const char* fmt, auto... a) {
            if (n > 0 && n < (int)sizeof b) n += snprintf(b + n, sizeof b - n, fmt, a...);
        };
        if (s.vram_peak_mb >= 0) add(", VRAM peak %.2f of %.1f GB", s.vram_peak_mb / 1024.0, s.vram_total_mb / 1024.0);
        if (s.sys)
            add(", CPU %.0f%% (busiest core %.0f%%) at %.2f GHz, game %.2f cores, nframes %.2f cores", s.cpu_pct, s.core_pct,
                s.cpu_ghz, s.game_cores, s.self_cores);
        if (s.ram_total_gb > 0) add(", RAM %.1f of %.1f GB", s.ram_gb, s.ram_total_gb);
        if (s.ac == 1) add(", on AC");
        if (s.ac == 0) add(", ON BATTERY %d%%", s.battery);
        add(", logger %.2f ms/s", s.logger_ms);
        return b;
    }
};

// on: cap the clock at the chosen limit (if any). off: remove a cap we set, including one left by a crash (the ini
// remembers that a cap is active, since a clock lock outlives the process until reboot)
static void apply_cap(bool on) {
    if (!g_gpu) return;
    const std::string ini = g_exe_dir + "nframes.ini";
    if (on && CAPS[g_cap]) {
        if (const int st = g_gpu->cap_clock(CAPS[g_cap]); st == 0) {
            say("GPU clock capped at %d MHz while on\n", CAPS[g_cap]);
            WritePrivateProfileStringA("nframes", "cap_active", "1", ini.c_str());
        } else {
            say("couldn't cap the GPU clock (NVML error %d)%s\n", st, st == 4 ? ": nFrames isn't running as administrator" : "");
            notify(st == 4 ? L"The GPU clock cap needs nFrames started as administrator. nFrames is on, just uncapped."
                           : L"Couldn't cap the GPU clock. nFrames is on, just uncapped.");
        }
    } else if (!on && GetPrivateProfileIntA("nframes", "cap_active", 0, ini.c_str())) {
        const int st = g_gpu->uncap_clock();
        say(st == 0 ? "GPU clock cap removed\n" : "couldn't remove the GPU clock cap (NVML error %d); a reboot clears it\n", st);
        if (st == 0) WritePrivateProfileStringA("nframes", "cap_active", "0", ini.c_str());
    }
}

// the clock test's caps: like apply_cap, for one phase (0 = uncapped); marks the cap active so turning off removes it
static bool set_test_clock(int mhz) {
    if (!g_gpu) return false;
    const std::string ini = g_exe_dir + "nframes.ini";
    const int st = mhz ? g_gpu->cap_clock(mhz) : g_gpu->uncap_clock();
    if (st != 0) {
        say("  couldn't set the GPU clock for this phase (NVML error %d)%s\n", st, st == 4 ? ": nFrames isn't running as administrator" : "");
        return false;
    }
    WritePrivateProfileStringA("nframes", "cap_active", mhz ? "1" : "0", ini.c_str());
    return true;
}

static void log_gpu_off() {
    wchar_t title[256] = L"";
    const HWND front = GetForegroundWindow();
    DWORD pid = 0;
    GetWindowThreadProcessId(front, &pid);
    g_game_pid = pid;
    GetWindowTextW(front, title, 256);
    std::wstring t;
    for (const wchar_t c : std::wstring(title))
        if (c >= 32 && c != 0x200B) t += c;  // some games pad their titles with zero-width spaces
    const int n = WideCharToMultiByte(CP_UTF8, 0, t.c_str(), -1, nullptr, 0, nullptr, nullptr);
    std::string s(n, '\0');
    WideCharToMultiByte(CP_UTF8, 0, t.c_str(), -1, s.data(), n, nullptr, nullptr);
    s.pop_back();
    say("nframes off, %s, in front: %s\n", GpuMonitor::text(g_gpu->take()).c_str(), s.c_str());
}

static void report(const char* name, std::vector<int64_t> v, double unit = 1e4) {  // default: 100 ns ticks -> ms
    if (v.empty()) {
        say("  %-28s no samples\n", name);
        return;
    }
    std::sort(v.begin(), v.end());
    auto at = [&](double q) { return v[std::min(v.size() - 1, (size_t)(q * v.size()))] / unit; };
    say("  %-28s median %6.2f  p95 %6.2f  p99 %6.2f  max %6.2f ms  (n=%zu)\n", name, at(0.5), at(0.95), at(0.99),
           v.back() / unit, v.size());
}

static winrt::com_ptr<ID3D11Texture2D> make_texture(ID3D11Device* dev, int w, int h, D3D11_USAGE usage, UINT bind, UINT cpu,
                                                    UINT misc = 0) {
    D3D11_TEXTURE2D_DESC d{};
    d.Width = w;
    d.Height = h;
    d.MipLevels = d.ArraySize = 1;
    d.Format = DXGI_FORMAT_B8G8R8A8_UNORM;
    d.SampleDesc.Count = 1;
    d.Usage = usage;
    d.BindFlags = bind;
    d.CPUAccessFlags = cpu;
    d.MiscFlags = misc;
    winrt::com_ptr<ID3D11Texture2D> t;
    winrt::check_hresult(dev->CreateTexture2D(&d, nullptr, t.put()));
    return t;
}

static void save_raw(ID3D11DeviceContext* ctx, ID3D11Texture2D* staging, ID3D11Texture2D* src, const std::string& path) {
    ctx->CopyResource(staging, src);
    D3D11_MAPPED_SUBRESOURCE m;
    winrt::check_hresult(ctx->Map(staging, 0, D3D11_MAP_READ, 0, &m));
    D3D11_TEXTURE2D_DESC d;
    staging->GetDesc(&d);
    FILE* f = fopen(path.c_str(), "wb");
    for (UINT y = 0; y < d.Height; ++y) fwrite((const char*)m.pData + y * m.RowPitch, 4, d.Width, f);
    fclose(f);
    ctx->Unmap(staging, 0);
}

struct Opts {
    int seconds;  // 0 = until the hotkey, and overlay hidden while another window is in front
    std::wstring mode;
    int64_t fixed_delay;  // D in 100 ns ticks; 0 = ASAP pacing
    std::string engine, prio;
    std::wstring model;  // the picked model's name, for the badge ("" in scripted runs)
    double hold;
    bool tearing, standby_allowed;
};

// outlive every session: the capture callback can still be running as a session closes
static HANDLE arrived;
static std::atomic<int64_t> delivered_at{0};  // when Windows handed us the newest frame (capture callback)

// One capture + overlay session on a window, until its time is up, the hotkey, or the game closes. Everything it
// creates (including the VRAM of the engine) is gone when it returns. Returns true if the user asked to quit.
static bool run(HWND game, const Opts& o) {
    const int seconds = o.seconds;
    const std::wstring& mode = o.mode;
    const int64_t fixed_delay = o.fixed_delay;
    const std::string& engine = o.engine;
    const double hold = o.hold;
    const bool tearing = o.tearing;
    const bool generating = mode != L"pass";
    wchar_t title[256];
    GetWindowTextW(game, title, 256);

    // D3D11 on the high-performance (NVIDIA) adapter, the GPU CUDA runs on
    winrt::com_ptr<IDXGIFactory6> factory;
    winrt::check_hresult(CreateDXGIFactory2(0, IID_PPV_ARGS(factory.put())));
    winrt::com_ptr<IDXGIAdapter1> adapter;
    winrt::check_hresult(factory->EnumAdapterByGpuPreference(0, DXGI_GPU_PREFERENCE_HIGH_PERFORMANCE, IID_PPV_ARGS(adapter.put())));
    DXGI_ADAPTER_DESC1 ad;
    adapter->GetDesc1(&ad);
    winrt::com_ptr<ID3D11Device> dev;
    winrt::com_ptr<ID3D11DeviceContext> ctx;
    winrt::check_hresult(D3D11CreateDevice(adapter.get(), D3D_DRIVER_TYPE_UNKNOWN, nullptr, D3D11_CREATE_DEVICE_BGRA_SUPPORT,
                                           nullptr, 0, D3D11_SDK_VERSION, dev.put(), nullptr, ctx.put()));
    dev.as<IDXGIDevice1>()->SetMaximumFrameLatency(1);
    winrt::com_ptr<::IInspectable> insp;
    winrt::check_hresult(CreateDirect3D11DeviceFromDXGIDevice(dev.as<IDXGIDevice>().get(), insp.put()));
    const auto rtdev = insp.as<winrt::Windows::Graphics::DirectX::Direct3D11::IDirect3DDevice>();

    // capture item: the game window; its content matches the window's extended frame bounds
    auto interop = winrt::get_activation_factory<wgc::GraphicsCaptureItem, IGraphicsCaptureItemInterop>();
    wgc::GraphicsCaptureItem item{nullptr};
    winrt::check_hresult(interop->CreateForWindow(game, winrt::guid_of<wgc::GraphicsCaptureItem>(), winrt::put_abi(item)));
    // Launchers often make a "borderless" window a pixel or two bigger than the screen (Lunar Client: 1921x1080) so
    // Windows won't treat it as exclusive fullscreen. Up to 16 px over, we use its top-left 1920x1080 (the rest is
    // off-screen anyway). item_size is what Windows captures; size is what we work with.
    const auto item_size = item.Size();
    const bool near_1080p = item_size.Width >= 1920 && item_size.Width <= 1936 && item_size.Height >= 1080 && item_size.Height <= 1096;
    const winrt::Windows::Graphics::SizeInt32 size = near_1080p ? winrt::Windows::Graphics::SizeInt32{1920, 1080} : item_size;
    if (generating && !near_1080p) {
        say("\"%s\" is %dx%d; the engine needs 1920x1080 (set the game to borderless/fullscreen 1920x1080)\n",
               utf8(title).c_str(), item_size.Width, item_size.Height);
        notify(L"This window isn't 1920x1080. Set the game to borderless or fullscreen at 1920x1080, then press Ctrl+Alt+F.");
        return false;
    }
    RECT r;
    DwmGetWindowAttribute(game, DWMWA_EXTENDED_FRAME_BOUNDS, &r, sizeof(r));

    // our copies of the last two real frames + the generated frame, shared with CUDA
    winrt::com_ptr<ID3D11Texture2D> real[2], mids[Gen::MAX_OUT], staging;
    const UINT shared = D3D11_RESOURCE_MISC_SHARED | D3D11_RESOURCE_MISC_SHARED_NTHANDLE;  // imported by CUDA (gen.cu)
    for (auto& t : real) t = make_texture(dev.get(), size.Width, size.Height, D3D11_USAGE_DEFAULT, D3D11_BIND_SHADER_RESOURCE, 0, shared);
    for (auto& t : mids) t = make_texture(dev.get(), size.Width, size.Height, D3D11_USAGE_DEFAULT, D3D11_BIND_SHADER_RESOURCE, 0, shared);
    ID3D11Texture2D* const mid_ptrs[Gen::MAX_OUT] = {mids[0].get(), mids[1].get(), mids[2].get()};
    std::unique_ptr<Gen> gen;
    if (generating) gen = std::make_unique<Gen>(engine.c_str(), ctx.get(), real[0].get(), real[1].get(), mid_ptrs);
    // our own video memory (this process, all of D3D + CUDA + TensorRT), logged once generation has run
    const auto adapter3 = adapter.as<IDXGIAdapter3>();
    auto own_vram_mb = [&] {
        DXGI_QUERY_VIDEO_MEMORY_INFO vi{};
        adapter3->QueryVideoMemoryInfo(0, DXGI_MEMORY_SEGMENT_GROUP_LOCAL, &vi);
        return (int)(vi.CurrentUsage >> 20);
    };
    bool vram_logged = false;
    if (mode == L"dump") {
        staging = make_texture(dev.get(), size.Width, size.Height, D3D11_USAGE_STAGING, 0, D3D11_CPU_ACCESS_READ);
        CreateDirectoryW(L"out", nullptr);
    }

    // overlay: borderless popup, topmost, never takes focus, mouse goes through it, hidden from screen capture
    WNDCLASSEXW wc{sizeof(wc)};
    wc.lpfnWndProc = DefWindowProcW;
    wc.hInstance = GetModuleHandleW(nullptr);
    wc.lpszClassName = L"nframes_overlay";
    RegisterClassExW(&wc);
    HWND ov = CreateWindowExW(WS_EX_TOPMOST | WS_EX_TRANSPARENT | WS_EX_LAYERED | WS_EX_NOACTIVATE | WS_EX_TOOLWINDOW,
                              wc.lpszClassName, L"nframes overlay", WS_POPUP, r.left, r.top, size.Width, size.Height,
                              nullptr, nullptr, wc.hInstance, nullptr);
    SetLayeredWindowAttributes(ov, 0, 255, LWA_ALPHA);
    // hidden from screenshots and screen recorders; NFRAMES_VISIBLE_TO_CAPTURE=1 lets them see it (checking the badge,
    // recording what nframes shows)
    if (!getenv("NFRAMES_VISIBLE_TO_CAPTURE")) SetWindowDisplayAffinity(ov, WDA_EXCLUDEFROMCAPTURE);

    DXGI_SWAP_CHAIN_DESC1 sd{};
    sd.Width = size.Width;
    sd.Height = size.Height;
    sd.Format = DXGI_FORMAT_B8G8R8A8_UNORM;
    sd.SampleDesc.Count = 1;
    sd.BufferUsage = DXGI_USAGE_RENDER_TARGET_OUTPUT;
    sd.BufferCount = 3;  // middle + real queued to the compositor while we fill the next one
    sd.SwapEffect = DXGI_SWAP_EFFECT_FLIP_DISCARD;
    if (tearing) {
        BOOL ok = FALSE;
        factory.as<IDXGIFactory5>()->CheckFeatureSupport(DXGI_FEATURE_PRESENT_ALLOW_TEARING, &ok, sizeof(ok));
        if (!ok) throw std::runtime_error("NFRAMES_TEARING: this system doesn't support tearing presents");
        sd.Flags = DXGI_SWAP_CHAIN_FLAG_ALLOW_TEARING;
    }
    winrt::com_ptr<IDXGISwapChain1> sc;
    winrt::check_hresult(factory->CreateSwapChainForHwnd(dev.get(), ov, &sd, nullptr, nullptr, sc.put()));
    winrt::com_ptr<ID3D11Texture2D> back;
    winrt::check_hresult(sc->GetBuffer(0, IID_PPV_ARGS(back.put())));  // flip model + D3D11: buffer 0 is always the current one
    ShowWindow(ov, SW_SHOWNOACTIVATE);

    // status badge drawn into each presented frame (Direct2D on the same device), so it's visible that we're running
    winrt::com_ptr<ID2D1Factory1> d2f;
    winrt::check_hresult(D2D1CreateFactory(D2D1_FACTORY_TYPE_SINGLE_THREADED, __uuidof(ID2D1Factory1), nullptr, d2f.put_void()));
    winrt::com_ptr<ID2D1Device> d2dev;
    winrt::check_hresult(d2f->CreateDevice(dev.as<IDXGIDevice>().get(), d2dev.put()));
    winrt::com_ptr<ID2D1DeviceContext> d2;
    winrt::check_hresult(d2dev->CreateDeviceContext(D2D1_DEVICE_CONTEXT_OPTIONS_NONE, d2.put()));
    const auto bp = D2D1::BitmapProperties1(D2D1_BITMAP_OPTIONS_TARGET | D2D1_BITMAP_OPTIONS_CANNOT_DRAW,
                                            D2D1::PixelFormat(DXGI_FORMAT_B8G8R8A8_UNORM, D2D1_ALPHA_MODE_IGNORE));
    winrt::com_ptr<ID2D1Bitmap1> target;
    winrt::check_hresult(d2->CreateBitmapFromDxgiSurface(back.as<IDXGISurface>().get(), &bp, target.put()));
    d2->SetTarget(target.get());
    winrt::com_ptr<IDWriteFactory> dw;
    winrt::check_hresult(DWriteCreateFactory(DWRITE_FACTORY_TYPE_SHARED, __uuidof(IDWriteFactory), (IUnknown**)dw.put()));
    winrt::com_ptr<IDWriteTextFormat> font;
    winrt::check_hresult(dw->CreateTextFormat(L"Segoe UI", nullptr, DWRITE_FONT_WEIGHT_SEMI_BOLD, DWRITE_FONT_STYLE_NORMAL,
                                              DWRITE_FONT_STRETCH_NORMAL, 16, L"en-us", font.put()));
    font->SetWordWrapping(DWRITE_WORD_WRAPPING_NO_WRAP);
    winrt::com_ptr<ID2D1SolidColorBrush> badge_bg, badge_on, badge_off, temp_ok, temp_warm, temp_hot;
    winrt::check_hresult(d2->CreateSolidColorBrush(D2D1::ColorF(0, 0, 0, 0.65f), badge_bg.put()));
    winrt::check_hresult(d2->CreateSolidColorBrush(D2D1::ColorF(0.45f, 1.f, 0.45f), badge_on.put()));
    winrt::check_hresult(d2->CreateSolidColorBrush(D2D1::ColorF(1.f, 0.85f, 0.3f), badge_off.put()));
    winrt::check_hresult(d2->CreateSolidColorBrush(D2D1::ColorF(0.92f, 0.92f, 0.92f), temp_ok.put()));
    winrt::check_hresult(d2->CreateSolidColorBrush(D2D1::ColorF(1.f, 0.78f, 0.2f), temp_warm.put()));
    winrt::check_hresult(d2->CreateSolidColorBrush(D2D1::ColorF(1.f, 0.35f, 0.3f), temp_hot.put()));
    // the badge: one line, its background sized to the text; the GPU temperature in white, yellow from 80 C, red from 85
    std::wstring badge;
    winrt::com_ptr<IDWriteTextLayout> badge_layout;
    float badge_w = 0;
    auto set_badge = [&](std::wstring text) {
        const int temp = g_gpu ? g_gpu->temp.load() : -1;
        const UINT32 temp_at = (UINT32)text.size();
        if (temp > 0) text += L" · GPU " + std::to_wstring(temp) + L"°C";
        if (text == badge && badge_layout) return;
        badge = text;
        badge_layout = nullptr;
        winrt::check_hresult(dw->CreateTextLayout(text.c_str(), (UINT32)text.size(), font.get(), 2000, 40, badge_layout.put()));
        if (temp > 0)
            badge_layout->SetDrawingEffect(temp >= 85 ? temp_hot.get() : temp >= 80 ? temp_warm.get() : temp_ok.get(),
                                           {temp_at + 3, (UINT32)text.size() - temp_at - 3});
        DWRITE_TEXT_METRICS m;
        badge_layout->GetMetrics(&m);
        badge_w = m.widthIncludingTrailingWhitespace;
    };
    set_badge(generating ? L"nFrames on" : L"nFrames pass-through");

    if (item_size.Width != size.Width || item_size.Height != size.Height)
        say("  the window is %dx%d: using its top-left 1920x1080\n", item_size.Width, item_size.Height);
    DEVMODEW dm{};
    dm.dmSize = sizeof(dm);
    EnumDisplaySettingsW(nullptr, ENUM_CURRENT_SETTINGS, &dm);
    say("%s \"%s\" %dx%d at (%ld,%ld), %s, display %lu Hz, D %s, %s, %d s\n", utf8(mode).c_str(), utf8(title).c_str(),
           size.Width, size.Height, r.left, r.top, utf8(ad.Description).c_str(), dm.dmDisplayFrequency,
           fixed_delay ? (std::to_string(fixed_delay / 1e4) + " ms").c_str() : "none (ASAP)",
           generating ? engine.c_str() : "no engine", seconds);
    say("  %s, hold %.2f, tearing %s\n", o.prio.c_str(), hold, tearing ? "on" : "off");
    QUERY_USER_NOTIFICATION_STATE qs;
    if (SUCCEEDED(SHQueryUserNotificationState(&qs)) && qs == QUNS_RUNNING_D3D_FULL_SCREEN)
        say("  warning: Windows reports exclusive fullscreen; if the badge doesn't show, set the game to borderless\n");

    auto pool = wgc::Direct3D11CaptureFramePool::CreateFreeThreaded(rtdev, FMT, 2, item_size);
    auto session = pool.CreateCaptureSession(item);
    session.IsCursorCaptureEnabled(false);
    try { session.IsBorderRequired(false); } catch (...) {}
    try { session.MinUpdateInterval(winrt::Windows::Foundation::TimeSpan{10'000}); } catch (...) {}
    const auto arrived_token = pool.FrameArrived([](auto&&, auto&&) {
        delivered_at = now_100ns();
        SetEvent(arrived);
    });
    session.StartCapture();

    // content_t: the game time a frame shows (real: its capture time; generated: halfway between its two real frames)
    struct Shown { int64_t content_t, planned_t, present_t; bool generated; };
    std::unordered_map<UINT, Shown> presents;      // present id -> what it was and when
    std::unordered_map<UINT, int64_t> displayed;   // present id -> vblank it went on screen
    struct Pending { ID3D11Texture2D* tex; int64_t at, content_t; bool generated, active; };
    constexpr int REAL = Gen::MAX_OUT;
    Pending queue[REAL + 1]{};                     // the generated frames in order, then [REAL] the real frame after them
    std::vector<int64_t> frame_t, arrive, delivered, picked_up, gen_us, gaps;
    int64_t interval = 0, last_ft = 0;  // smoothed game frame interval, game time of the previous frame
    int skipped = 0, stats_fail = 0, cur = 0, dumped = 0, n_cuts = 0, n_late = 0, n_stalls = 0;
    bool have_prev = false, standby = false;
    int k_eff = g_mult, mult_was = g_mult;  // the multiplier in use: the chosen one, or less while it won't fit
    // a step down for latency within 10 s of a step up is flapping (latency hovering at the threshold flipped 3x <-> 4x
    // every 2 s in COD): then no step up for up_hold, 10 s doubling each time, back to 10 s after a calm minute. A
    // one-off step down (a game hitch) still steps back up 2 s later.
    int64_t up_after = 0, up_hold = 100'000'000, last_down_t = 0, last_up_t = 0;
    CutDetector cuts;
    std::vector<float> thumbs[2];
    for (auto& t : thumbs) t.resize(3 * CutDetector::N);
    std::vector<int64_t> recent_lat;  // real frame -> screen since the last standby decision
    std::vector<int64_t> hb_lat, hb_gen;  // since the last log line, with the counters below
    int hb_frames = 0, hb_presents = 0, hb_cuts = 0, hb_late = 0, hb_stalls = 0;
    int64_t hb_gap = 0, hb_t = now_100ns();
    auto poll = [&] {
        DXGI_FRAME_STATISTICS st;
        if (FAILED(sc->GetFrameStatistics(&st))) {
            ++stats_fail;
            return;
        }
        const int64_t t = qpc_to_100ns(st.SyncQPCTime.QuadPart);
        if (displayed.emplace(st.PresentCount, t).second)
            if (auto it = presents.find(st.PresentCount); it != presents.end() && !it->second.generated) {
                recent_lat.push_back(t - it->second.content_t);
                hb_lat.push_back(t - it->second.content_t);
            }
    };
    int badge_presents = 0, badge_frames = 0;
    int64_t badge_t = 0;
    auto present = [&](Pending& p) {
        ctx->CopyResource(back.get(), p.tex);
        d2->BeginDraw();
        d2->FillRectangle(D2D1::RectF(8, 8, 8 + badge_w + 16, 35), badge_bg.get());
        d2->DrawTextLayout(D2D1::Point2F(16, 10), badge_layout.get(), generating && !standby ? badge_on.get() : badge_off.get());
        d2->EndDraw();
        sc->Present(0, tearing ? DXGI_PRESENT_ALLOW_TEARING : 0);
        ++badge_presents;
        ++hb_presents;
        UINT id = 0;
        sc->GetLastPresentCount(&id);
        presents[id] = {p.content_t, p.at, now_100ns(), p.generated};
        p.active = false;
        poll();
    };
    HANDLE timer = CreateWaitableTimerExW(nullptr, nullptr, CREATE_WAITABLE_TIMER_HIGH_RESOLUTION, TIMER_ALL_ACCESS);
    const HANDLE waits[2] = {arrived, timer};

    // prints everything measured since the last report and starts over, so a long session doesn't grow without limit
    const double refresh = 1e7 / dm.dmDisplayFrequency;
    int64_t report_t = now_100ns();
    auto print_report = [&] {
        const double elapsed = (now_100ns() - report_t) / 1e7;
        std::vector<int64_t> real_lat, gen_lat, real_late, gen_late;
        int shown_real = 0, shown_gen = 0;
        for (const auto& [id, t] : displayed)
            if (auto it = presents.find(id); it != presents.end()) {
                const Shown& s = it->second;
                (s.generated ? shown_gen : shown_real)++;
                (s.generated ? gen_lat : real_lat).push_back(t - s.content_t);
            }
        for (const auto& [id, s] : presents)
            if (s.planned_t) (s.generated ? gen_late : real_late).push_back(std::max<int64_t>(s.present_t - s.planned_t, 0));

        // spacing between consecutive frames on screen, in display refreshes (60 -> 120 fps on 144 Hz: ideally 1,1,1,1,2)
        std::vector<std::pair<UINT, int64_t>> order(displayed.begin(), displayed.end());
        std::sort(order.begin(), order.end());
        int spacing[4]{}, n_spacing = 0;
        for (size_t i = 1; i < order.size(); ++i)
            if (const long k = std::lround((order[i].second - order[i - 1].second) / refresh); k >= 1) {
                ++spacing[std::min(k, 4L) - 1];
                ++n_spacing;
            }
        // the longest wait between two of our presents (every present, unlike the sampled screen times above): a
        // stall of ours, or the game sending nothing
        std::vector<std::pair<UINT, int64_t>> sent;
        for (const auto& [id, s] : presents) sent.emplace_back(id, s.present_t);
        std::sort(sent.begin(), sent.end());
        int64_t longest_shown = 0;
        for (size_t i = 1; i < sent.size(); ++i) longest_shown = std::max(longest_shown, sent[i].second - sent[i - 1].second);

        const double game_fps = frame_t.size() > 1 ? (frame_t.size() - 1) * 1e7 / (frame_t.back() - frame_t.front()) : 0;
        int64_t longest_gap = 0;
        for (size_t i = 1; i < frame_t.size(); ++i) longest_gap = std::max(longest_gap, frame_t[i] - frame_t[i - 1]);
        say("  game frames %zu (%.1f fps), longest gap %.0f ms, skipped as stale %d, stats failures %d, scene cuts %d, late middles %d, stalls %d, standby %s\n",
               frame_t.size(), game_fps, longest_gap / 1e4, skipped, stats_fail, n_cuts, n_late, n_stalls, standby ? "on" : "off");
        say("  on screen: %d real + %d generated = %.1f fps shown\n", shown_real, shown_gen, (shown_real + shown_gen) / elapsed);
        if (n_spacing)
            say("  spacing on screen: 1 refresh %.0f%%, 2 refreshes %.0f%%, 3 refreshes %.0f%%, 4+ %.0f%% (%d), longest between presents %.0f ms\n",
                   100.0 * spacing[0] / n_spacing, 100.0 * spacing[1] / n_spacing, 100.0 * spacing[2] / n_spacing,
                   100.0 * spacing[3] / n_spacing, spacing[3], longest_shown / 1e4);
        report("game frame -> our loop", arrive);
        report("  game frame -> delivered", delivered);
        report("  delivered -> picked up", picked_up);
        report("generation GPU time", gen_us, 1e3);
        report("middle -> real gap", gaps);
        report("generated: late vs plan", gen_late);
        report("real: late vs plan", real_late);
        report("real frame -> on screen", real_lat);
        report("generated frame -> screen", gen_lat);
        for (auto* v : {&frame_t, &arrive, &delivered, &picked_up, &gen_us, &gaps}) v->clear();
        presents.clear();
        displayed.clear();
        skipped = stats_fail = n_cuts = n_late = n_stalls = 0;
        report_t = now_100ns();
    };

    // Power test (Ctrl+Alt+P): where nframes's extra watts go. Same game scene, 5 phases; each phase's averages skip its
    // first minute so temperatures and clocks settle. The last phase repeats the first, to show drift. The game-alone
    // phase hides the overlay and stops all our GPU work, but capture keeps running.
    // Clock test (Ctrl+Alt+K): frame generation under each GPU clock cap in turn, high and low caps interleaved so heat
    // built up in one phase doesn't all land on the next, uncapped last; then the lowest-power cap that keeps the game
    // within 3% of its best frame rate. The player's own cap comes back afterwards.
    enum Phase { GEN, DUP, PASS, ALONE };
    struct TestPhase { Phase phase; const char* name; int cap; };  // cap: MHz for the clock test, 0 uncapped, -1 unchanged
    static constexpr TestPhase POWER_PHASES[] = {{GEN, "frame generation", -1}, {DUP, "overlay showing each real frame twice, no network", -1},
                                                 {PASS, "overlay only", -1}, {ALONE, "game alone (overlay off)", -1},
                                                 {GEN, "frame generation again", -1}};
    static constexpr TestPhase CLOCK_PHASES[] = {{GEN, "1500 MHz", 1500}, {GEN, "1200 MHz", 1200}, {GEN, "1700 MHz", 1700},
                                                 {GEN, "1300 MHz", 1300}, {GEN, "1600 MHz", 1600}, {GEN, "1400 MHz", 1400},
                                                 {GEN, "uncapped", 0}};
    struct PhaseSum { double watts = 0, temp = 0, mhz = 0, load = 0, game = 0, shown = 0, thermal = 0, gen = 0, lat = 0, core = 0; int n = 0, hitches = 0; };
    PhaseSum sums[8];
    const char* test_env = getenv("NFRAMES_TEST_SECONDS");  // shorter phases, for checking the test itself
    const int64_t phase_len = (test_env ? atoi(test_env) : 180) * 10'000'000LL;
    const int64_t settle = std::min<int64_t>(600'000'000, phase_len / 3);
    const int test_kind = std::exchange(g_test, 0);
    bool testing = test_kind && generating && !fixed_delay;
    const TestPhase* TEST = test_kind == CLOCK_TEST ? CLOCK_PHASES : POWER_PHASES;
    const int N_TEST = test_kind == CLOCK_TEST ? (int)std::size(CLOCK_PHASES) : (int)std::size(POWER_PHASES);
    const char* test_name = test_kind == CLOCK_TEST ? "clock test" : "power test";
    int test_i = 0;
    bool caps_ok = true;  // every clock test cap took effect
    int64_t phase_t = now_100ns();
    Phase phase = GEN;
    if (testing) {
        say("%s: %d phases of %lld s, averages skip each phase's first %lld s\n", test_name, N_TEST, phase_len / 10'000'000, settle / 10'000'000);
        say("  phase 1/%d: %s\n", N_TEST, TEST[0].name);
        if (TEST[0].cap >= 0) caps_ok &= set_test_clock(TEST[0].cap);
    }

    const bool follow_focus = seconds == 0;
    bool stop = false, visible = true;
    tray_set(testing ? (test_kind == CLOCK_TEST ? L"Clock test in " : L"Power test in ") + std::wstring(title) : L"On in " + std::wstring(title), true);
    {
        DWORD pid = 0;
        GetWindowThreadProcessId(game, &pid);
        g_game_pid = pid;
    }
    g_in_session = true;
    if (g_gpu) g_gpu->take();  // start the session's GPU average fresh
    int rate_frames = 0;  // game frames (stale ones too) since rate_t, for standby
    bool rate_stall = false;  // the game stalled since rate_t: no multiplier decision from this window
    int64_t rate_t = now_100ns();
    const int64_t start = now_100ns(), end = seconds ? start + seconds * 10'000'000LL : INT64_MAX;
    // no multiplier decisions while starting up or resuming: the first frames are slow (warm-up), which stepped
    // 30 fps x 4 down to 3x at the start of every session on a 120 Hz screen
    int64_t decide_after = start + 40'000'000;
    while (!stop && now_100ns() < end && IsWindow(game)) {
        if (follow_focus) {  // the overlay is topmost: keep it (and all our work) out of the way of other windows
            if (const bool front = GetAncestor(GetForegroundWindow(), GA_ROOT) == game; front != visible) {
                ShowWindow(ov, front ? SW_SHOWNOACTIVATE : SW_HIDE);
                visible = front;
                have_prev = false;
                last_ft = 0;  // the pause isn't a gap between game frames
                say("  %s\n", front ? "game back in front: showing again" : "another window in front: paused");
                decide_after = now_100ns() + 40'000'000;
                tray_set(front ? L"On in " + std::wstring(title) : L"Paused (game not in front)", front);
                hb_t = now_100ns();
                hb_frames = hb_presents = hb_cuts = hb_late = hb_stalls = 0;
                hb_gap = 0;
                hb_lat.clear();
                hb_gen.clear();
                recent_lat.clear();
                for (auto& p : queue) p.active = false;
            }
        }
        int64_t next = INT64_MAX;
        for (const auto& p : queue)
            if (p.active) next = std::min(next, p.at);
        DWORD n_waits = 1;
        if (next != INT64_MAX) {
            LARGE_INTEGER due;
            due.QuadPart = -std::max<int64_t>(next - now_100ns(), 1);  // relative, in 100 ns
            SetWaitableTimer(timer, &due, 0, nullptr, nullptr, FALSE);
            n_waits = 2;
        }
        MsgWaitForMultipleObjects(n_waits, waits, FALSE, 5, QS_ALLINPUT);
        MSG msg;
        while (PeekMessageW(&msg, nullptr, 0, 0, PM_REMOVE)) DispatchMessageW(&msg);
        if (g_toggle || g_quit || g_restart) {
            stop = true;
            g_toggle = false;
        }
        poll();
        for (auto& p : queue)  // [0] before [1]: the middle always goes out before its real frame
            if (p.active && now_100ns() >= p.at) present(p);

        // newest captured frame only; older queued ones are skipped
        wgc::Direct3D11CaptureFrame frame{nullptr};
        for (auto f = pool.TryGetNextFrame(); f; f = pool.TryGetNextFrame()) {
            if (frame) ++skipped;
            frame = f;
            ++rate_frames;
            if (phase == ALONE) ++hb_frames;
        }

        const int64_t now = now_100ns();
        if (testing && now - phase_t >= phase_len) {  // next phase, or the summary
            if (++test_i == N_TEST) {
                say("%s summary (averages after each phase's first %lld s; hitches = 10 s windows with a gap over 100 ms):\n",
                    test_name, settle / 10'000'000);
                say("  %-52s %6s %5s %5s %5s %7s %7s %6s %7s %6s %8s %9s\n", "phase", "GPU W", "C", "MHz", "load", "game", "shown",
                    "gen ms", "lat ms", "hitch", "CPU core", "heat-thr.");
                int best = -1;
                double best_game = 0;
                for (int i = 0; i < N_TEST; ++i) best_game = std::max(best_game, sums[i].n ? sums[i].game / sums[i].n : 0);
                for (int i = 0; i < N_TEST; ++i) {
                    const PhaseSum& p = sums[i];
                    const double n = p.n ? p.n : 1;
                    say("  %d %-50s %6.1f %5.1f %5.0f %4.0f%% %7.1f %7.1f %6.2f %7.1f %3d/%-2d %7.0f%% %8.0f%%\n", i + 1, TEST[i].name,
                        p.watts / n, p.temp / n, p.mhz / n, p.load / n, p.game / n, p.shown / n, p.gen / n, p.lat / n, p.hitches,
                        p.n, p.core / n, p.thermal / n);
                    // by watts: they follow the clock at once, while temperature lags minutes behind (and so mostly
                    // reflects the phase before)
                    if (test_kind == CLOCK_TEST && p.n && p.game / n >= 0.97 * best_game && (best < 0 || p.watts / n < sums[best].watts / sums[best].n))
                        best = i;
                }
                if (test_kind == CLOCK_TEST && !caps_ok)
                    say("  some caps couldn't be set (see above), so this table doesn't compare clocks; no recommendation\n");
                else if (best >= 0)
                    say("  best cap: %s, the lowest power that keeps the game within 3%% of its best %.1f fps (%.1f W, %.1f C)\n", TEST[best].name,
                        best_game, sums[best].watts / sums[best].n, sums[best].temp / sums[best].n);
                notify(test_kind == CLOCK_TEST ? L"Clock test done. nFrames is back to your own clock cap; open the log to see the results."
                                               : L"Power test done. nFrames is back to normal; open the log to see the results.");
                if (test_kind == CLOCK_TEST) {
                    apply_cap(false);
                    apply_cap(true);
                }
                testing = false;
                phase = GEN;
            } else {
                phase = TEST[test_i].phase;
                say("  phase %d/%d: %s\n", test_i + 1, N_TEST, TEST[test_i].name);
                if (TEST[test_i].cap >= 0) caps_ok &= set_test_clock(TEST[test_i].cap);
            }
            ShowWindow(ov, phase == ALONE ? SW_HIDE : SW_SHOWNOACTIVATE);
            have_prev = false;
            last_ft = 0;
            for (auto& p : queue) p.active = false;
            phase_t = now;
            hb_t = now;  // log lines don't straddle phases
            hb_frames = hb_presents = hb_cuts = hb_late = hb_stalls = 0;
            hb_gap = 0;
            hb_lat.clear();
            hb_gen.clear();
            if (g_gpu) g_gpu->take();
        }
        if ((g_log || testing) && now - hb_t >= 100'000'000) {  // the log's running line, every 10 s
            auto med = [](std::vector<int64_t>& v) {
                if (v.empty()) return (int64_t)0;
                std::nth_element(v.begin(), v.begin() + v.size() / 2, v.end());
                return v[v.size() / 2];
            };
            const double s = (now - hb_t) / 1e7;
            const GpuStats g = g_gpu ? g_gpu->take() : GpuStats{};
            const double shown = hb_presents / s, gen_ms = med(hb_gen) / 1e3, lat_ms = med(hb_lat) / 1e4;
            say("%sgame %.1f fps, shown %.1f fps, generation %.2f ms, real->screen %.1f ms, longest gap %.0f ms, cuts %d, late %d, standby %s, %s, %.2f J per shown frame, %dx, stalls %d\n",
                testing ? ("[test " + std::to_string(test_i + 1) + "] ").c_str() : "", hb_frames / s, shown, gen_ms,
                lat_ms, hb_gap / 1e4, hb_cuts, hb_late, standby ? "on" : "off", GpuMonitor::text(g).c_str(),
                g.ok && shown > 0 ? g.watts / shown : 0.0, k_eff, hb_stalls);
            if (testing && g.ok && now - phase_t >= settle) {
                PhaseSum& p = sums[test_i];
                p.watts += g.watts;
                p.temp += g.temp;
                p.mhz += g.mhz;
                p.load += g.load;
                p.game += hb_frames / s;
                p.shown += shown;
                p.thermal += g.thermal_pct;
                p.gen += gen_ms;
                p.lat += lat_ms;
                p.core += g.core_pct;
                p.hitches += hb_gap > 1'000'000;
                ++p.n;
            }
            hb_t = now;
            hb_frames = hb_presents = hb_cuts = hb_late = hb_stalls = 0;
            hb_gap = 0;
            hb_lat.clear();
            hb_gen.clear();
        }

        if (!frame) continue;
        if (!visible || phase == ALONE) {
            frame.Close();
            continue;
        }
        if (const auto cs = frame.ContentSize(); generating && (cs.Width != item_size.Width || cs.Height != item_size.Height)) {
            say("the window changed to %dx%d; turning off (the engine needs 1920x1080)\n", cs.Width, cs.Height);
            notify(L"The game left 1920x1080, so nFrames turned off.");
            frame.Close();
            break;
        }
        for (auto& p : queue)  // the next real frame is here: anything still queued goes out now (late)
            if (p.active) present(p);
        const int64_t t0 = now_100ns(), ft = frame.SystemRelativeTime().count();
        const int64_t prev_t = last_ft ? last_ft : ft;
        last_ft = ft;
        ++hb_frames;
        hb_gap = std::max(hb_gap, ft - prev_t);
        // the game stalled (Cyberpunk: ~0.5 s, several times a minute): frames between two real frames that far apart
        // would blend a half-second jump into garbage, so the real frame goes out as it is; and the 2 s window with the
        // stall says nothing about which multiplier fits (it flipped 4x -> 3x -> 4x around each one)
        // (and over 100 ms: the smoothed interval starts near zero, from the first two frames arriving together)
        const bool stall = have_prev && interval && ft - prev_t > std::max<int64_t>(4 * interval, 1'000'000);
        if (stall) {
            ++n_stalls;
            ++hb_stalls;
            rate_stall = true;
            if (g_gpu) g_gpu->stall(prev_t, ft);  // a snapshot of the machine around it, in the log
        }
        winrt::com_ptr<ID3D11Texture2D> tex;
        winrt::check_hresult(frame.Surface().as<::Windows::Graphics::DirectX::Direct3D11::IDirect3DDxgiInterfaceAccess>()
                                 ->GetInterface(IID_PPV_ARGS(tex.put())));
        const auto cs = frame.ContentSize();
        const D3D11_BOX box{0, 0, 0, (UINT)std::min(cs.Width, size.Width), (UINT)std::min(cs.Height, size.Height), 1};
        ctx->CopySubresourceRegion(real[cur].get(), 0, 0, 0, 0, tex.get(), 0, &box);
        frame.Close();
        frame_t.push_back(ft);
        arrive.push_back(t0 - ft);
        const int64_t d = delivered_at.load();
        delivered.push_back(d - ft);
        picked_up.push_back(t0 - d);
        ++badge_frames;
        if (t0 - badge_t >= 5'000'000) {  // refresh the badge's numbers twice a second
            if (badge_t) {
                const double s = (t0 - badge_t) / 1e7;
                wchar_t b[96];
                if (testing) {
                    const int left = (int)((phase_len - (t0 - phase_t)) / 10'000'000);
                    swprintf(b, 96, L"%hs %d/%d · %d:%02d left · %.0f fps", test_name, test_i + 1, N_TEST, left / 60, left % 60,
                             badge_presents / s);
                } else if (!generating || standby) {
                    swprintf(b, 96, !generating ? L"nFrames pass-through · %.0f fps" : L"nFrames standby · %.0f fps", badge_presents / s);
                } else {  // the model is in the tray menu; the badge keeps to what changes
                    swprintf(b, 96, L"nFrames %dx · %.0f fps · game %.0f", k_eff, badge_presents / s, badge_frames / s);
                }
                set_badge(b);
            }
            badge_t = t0;
            badge_presents = badge_frames = 0;
        }
        if (t0 - rate_t >= 20'000'000) {  // multiplier / standby decision over 2 s
            const double fps = rate_frames * 1e7 / (t0 - rate_t), hz = dm.dmDisplayFrequency;
            // Too much for the screen shows two ways: real frames waiting far longer than pacing + generation explain
            // (presents queueing; the capture rate can't tell, our own blocked loop throttles it: 57 fps seen of a 76 fps
            // game), or the capture rate itself times k over the refresh rate. Then step the multiplier down (cutscenes
            // at 60 fps: 3x -> 2x, still 120 shown) and only below 2x go to standby. Step back up, toward the chosen
            // multiplier, when the next one up fits the screen: on 144 Hz 3x leaves above 49 fps, returns at 48.
            // The latency limit is 2.5 refreshes: frames wait for the next refresh, so latency moves in whole refreshes
            // (30 fps at 4x: 27.8 / 34.7 / 41.7 ms) and 1.5 flipped a steady 30 fps game 3x <-> 4x 18 times in 44 s.
            // Queueing presents measured ~25 ms over (71 fps at 2x on 144 Hz), still well past 17.4 ms.
            const double too_late = 2.5 * refresh;
            double excess = 0;
            if (!standby && recent_lat.size() >= 10 && !gen_us.empty()) {
                std::nth_element(recent_lat.begin(), recent_lat.begin() + recent_lat.size() / 2, recent_lat.end());
                excess = (double)recent_lat[recent_lat.size() / 2] - interval * hold * 2 * (k_eff - 1) / k_eff - gen_us.back() * 10.0;
            }
            if (generating && o.standby_allowed && !fixed_delay && !testing && !rate_stall && t0 >= decide_after) {
                const int k_was = k_eff;
                const bool was_standby = standby;
                if (t0 - last_down_t > 600'000'000) up_hold = 100'000'000;
                if (standby) {
                    if (fps * 2 < 0.96 * hz && t0 >= up_after) {
                        standby = false;
                        k_eff = std::clamp((int)(0.96 * hz / fps), 2, g_mult);
                        last_up_t = t0;
                    }
                } else if (excess > too_late || fps * k_eff > 1.02 * hz) {
                    if (k_eff > 2) --k_eff;
                    else standby = true;
                    if (excess > too_late && t0 - last_up_t < 100'000'000) {
                        up_after = t0 + up_hold;
                        up_hold = std::min(up_hold * 2, 1'200'000'000LL);
                        last_down_t = t0;
                    }
                } else if (k_eff < g_mult && fps * (k_eff + 1) <= 1.005 * hz && t0 >= up_after) {
                    // up as soon as the next multiplier fits the screen (30 x 4 = 120 on 120 Hz); it once needed 10%
                    // to spare, which kept that at 3x for good. Down is above 1.02 x hz, so a steady game can't
                    // bounce between them, and the flap hold covers a latency step-down after a step up.
                    ++k_eff;
                    last_up_t = t0;
                }
                if (standby != was_standby || k_eff != k_was) {
                    have_prev = false;
                    if (standby) say("  game at %.0f fps: standby on (even 2x won't fit)\n", fps);
                    else say("  game at %.0f fps: %dx (chosen %dx)\n", fps, k_eff, g_mult);
                    tray_set(standby ? L"Standby (game too fast for 2x)" : L"On in " + std::wstring(title) + L", " + std::to_wstring(k_eff) + L"x", !standby);
                }
            }
            recent_lat.clear();
            rate_t = t0;
            rate_frames = 0;
            rate_stall = false;

            RECT now_r;  // follow the window if it moved
            if (SUCCEEDED(DwmGetWindowAttribute(game, DWMWA_EXTENDED_FRAME_BOUNDS, &now_r, sizeof(now_r))) &&
                (now_r.left != r.left || now_r.top != r.top)) {
                r = now_r;
                SetWindowPos(ov, nullptr, r.left, r.top, 0, 0, SWP_NOSIZE | SWP_NOZORDER | SWP_NOACTIVATE);
            }
        }
        if (t0 - report_t >= 3'000'000'000LL) print_report();  // every 5 minutes

        if (have_prev)
            if (const int64_t gap = ft - prev_t; gap > 0 && gap < 1'000'000)  // ignore hitches over 100 ms
                interval = interval ? (interval * 9 + gap) / 10 : gap;
        const bool do_gen = generating && !standby && phase == GEN;
        if (g_mult != mult_was) {  // changed in the tray: start from the new choice, the 2 s check steps down if needed
            k_eff = mult_was = g_mult;
            have_prev = false;
        }
        const int k = phase == DUP ? 2 : k_eff;  // shown frames per game frame
        // generated frames go out every `step`: the first at once, the real frame one step after the last
        const int64_t step = (int64_t)(interval * hold * 2 / k);
        bool mid_shown = false;
        if (generating && phase == DUP && have_prev && interval) {  // power test: the presents of 2x, without the network
            queue[0] = {real[cur].get(), now_100ns(), prev_t + (ft - prev_t) / 2, true, true};
            present(queue[0]);
            mid_shown = true;
        }
        if (do_gen) {
            gen->load(cur);
            if (have_prev) {
                gen->generate(1 - cur, cur, k - 1);
                gen_us.push_back((int64_t)(gen->last_gpu_ms() * 1000));
                hb_gen.push_back(gen_us.back());
                if (!vram_logged && gen_us.size() >= 10) {  // both directions' CUDA graphs exist by now
                    vram_logged = true;
                    say("  nFrames' own VRAM: %d MB\n", own_vram_mb());
                }
            }
            gen->thumb(cur, thumbs[cur].data());
            if (have_prev) {
                const bool cut = cuts.step(thumbs[1 - cur].data(), thumbs[cur].data());
                const bool late = interval && gen_us.back() * 10 > interval * 3 / 4;  // us -> 100 ns ticks
                n_cuts += cut;
                n_late += late && !cut;
                hb_cuts += cut;
                hb_late += late && !cut;
                if (mode == L"dump" && dumped < 3 && t0 - start > 30'000'000) {
                    const std::string p = "out/dump" + std::to_string(dumped++);
                    save_raw(ctx.get(), staging.get(), real[1 - cur].get(), p + "_a.bgra");
                    for (int j = 0; j < k - 1; ++j)  // generated frame j+1 of k: t = (j+1)/k
                        save_raw(ctx.get(), staging.get(), mids[j].get(),
                                 k == 2 ? p + "_mid.bgra" : p + "_t" + std::to_string(j + 1) + "of" + std::to_string(k) + ".bgra");
                    save_raw(ctx.get(), staging.get(), real[cur].get(), p + "_b.bgra");
                    std::vector<unsigned char> still(size.Width * size.Height);  // pixels shown unwarped (gen.cu)
                    gen->still_mask(still.data());
                    if (FILE* f = fopen((p + "_still.u8").c_str(), "wb")) {
                        fwrite(still.data(), 1, still.size(), f);
                        fclose(f);
                    }
                }
                if (!cut && !late && !stall) {
                    const int64_t at = now_100ns();
                    for (int j = 0; j < k - 1; ++j) {
                        const int64_t content_t = prev_t + (ft - prev_t) * (j + 1) / k;
                        queue[j] = {mids[j].get(), fixed_delay ? content_t + fixed_delay : at + j * step, content_t, true, true};
                    }
                    if (!fixed_delay) present(queue[0]);  // the first generated frame goes out as soon as it is ready
                    gaps.push_back(step);
                    mid_shown = true;
                }
            }
        }
        // real frame: fixed D after its game time, or one step after the last generated frame; at once if it has no
        // generated frame in front of it
        const int kk = phase == DUP ? 2 : k;
        const int64_t real_at = !mid_shown ? 0 : fixed_delay ? ft + fixed_delay : interval ? now_100ns() + (kk - 1) * step : 0;
        queue[REAL] = {real[cur].get(), real_at, ft, false, true};
        if (!real_at) present(queue[REAL]);
        have_prev = true;
        cur = 1 - cur;
    }
    pool.FrameArrived(arrived_token);
    session.Close();
    pool.Close();
    DestroyWindow(ov);
    CloseHandle(timer);
    print_report();
    if (!IsWindow(game)) say("the game closed; turning off\n");
    if (testing) say("%s stopped early (turned off in phase %d/%d); no summary\n", test_name, test_i + 1, N_TEST);
    tray_set(L"Off", false);
    g_in_session = false;
    if (g_gpu) g_gpu->take();
    return g_quit;
}

static std::string exe_dir() {
    wchar_t p[MAX_PATH];
    GetModuleFileNameW(nullptr, p, MAX_PATH);
    std::wstring s = p;
    return utf8(s.substr(0, s.find_last_of(L'\\') + 1));
}

// the window to turn on for: whatever is in front, unless that's the desktop, the taskbar, the tray or our own console
static HWND front_window(HWND self) {
    HWND w = GetAncestor(GetForegroundWindow(), GA_ROOT);
    wchar_t cls[64] = L"";
    if (w) GetClassNameW(w, cls, 64);
    const std::wstring c = cls;
    const bool shell = c == L"Progman" || c == L"WorkerW" || c == L"Shell_TrayWnd" || c == L"Shell_SecondaryTrayWnd" ||
                       c == L"NotifyIconOverflowWindow" || c == L"TopLevelWindowForOverflowXamlIsland";
    return !w || shell || w == self || w == GetConsoleWindow() ? nullptr : w;
}

// starts the log next to the exe; a long history moves to nframes.old.log so it can't grow without limit
static void open_log() {
    g_log_path = g_exe_dir + "nframes.log";
    if (WIN32_FILE_ATTRIBUTE_DATA a; GetFileAttributesExA(g_log_path.c_str(), GetFileExInfoStandard, &a) && a.nFileSizeLow > 5'000'000)
        MoveFileExA(g_log_path.c_str(), (g_exe_dir + "nframes.old.log").c_str(), MOVEFILE_REPLACE_EXISTING);
    g_log = _fsopen(g_log_path.c_str(), "a", _SH_DENYNO);
    SYSTEMTIME t;
    GetLocalTime(&t);
    if (g_log) say("=== nFrames started, %04d-%02d-%02d\n", t.wYear, t.wMonth, t.wDay);
}

// a failure before the tray exists has nowhere to go without a console
static void fatal(const std::wstring& text) {
    if (!GetConsoleWindow()) MessageBoxW(nullptr, text.c_str(), L"nFrames", MB_ICONERROR);
}

int wmain(int argc, wchar_t** argv) try {
    SetConsoleOutputCP(CP_UTF8);
    setvbuf(stdout, nullptr, _IONBF, 0);
    SetProcessDpiAwarenessContext(DPI_AWARENESS_CONTEXT_PER_MONITOR_AWARE_V2);
    winrt::init_apartment(winrt::apartment_type::multi_threaded);
    arrived = CreateEventW(nullptr, FALSE, FALSE, nullptr);
    g_exe_dir = exe_dir();

    Opts o;
    o.seconds = argc > 2 ? _wtoi(argv[2]) : argc > 1 ? 20 : 0;
    o.mode = argc > 3 ? argv[3] : L"gen";
    o.fixed_delay = argc > 4 ? (int64_t)(_wtof(argv[4]) * 1e4) : 0;
    // engines sit next to the exe in the app folder, in the repo root for a build-folder exe
    auto engine_path = [](const std::string& name) {
        return GetFileAttributesA((g_exe_dir + name).c_str()) != INVALID_FILE_ATTRIBUTES ? g_exe_dir + name
                                                                                         : g_exe_dir + "..\\..\\" + name;
    };
    // settings from nframes.ini; first run: Cool, up to 4x (it steps down by itself), no clock cap (caps are per GPU)
    const std::string ini = g_exe_dir + "nframes.ini";
    g_model = std::clamp((int)GetPrivateProfileIntA("nframes", "model", 2, ini.c_str()), 0, N_MODELS - 1);
    const int cap_mhz = GetPrivateProfileIntA("nframes", "clock_cap_mhz", 0, ini.c_str());
    g_cap = (int)(std::min_element(std::begin(CAPS), std::end(CAPS), [&](int a, int b) { return abs(a - cap_mhz) < abs(b - cap_mhz); }) - CAPS);
    g_mult = std::clamp((int)GetPrivateProfileIntA("nframes", "multiplier", 4, ini.c_str()), 2, 4);
    o.engine = argc > 5 ? utf8(argv[5]) : engine_path(MODELS[g_model].engine);

    // schedule our short GPU bursts ahead of the game's (WDDM process priority covers D3D and CUDA alike) and wake
    // our thread promptly when a frame arrives. Only the REALTIME GPU class jumps the game's queued work: measured on a
    // GPU-bound stand-in game, generation 2.4 ms vs 60 ms with HIGH (which was no better than no priority at all).
    // Falls back to HIGH if Windows refuses REALTIME. NFRAMES_PRIORITY=0 turns both off, =high forces HIGH (A/B runs)
    o.prio = "priority off";
    if (const char* e = getenv("NFRAMES_PRIORITY"); !e || strcmp(e, "0") != 0) {
        using SetGpuPriority = LONG(APIENTRY*)(HANDLE, int);
        const auto fn = (SetGpuPriority)GetProcAddress(GetModuleHandleW(L"gdi32.dll"), "D3DKMTSetProcessSchedulingPriorityClass");
        const bool want_rt = !(e && strcmp(e, "high") == 0);
        LONG st = -1;
        if (fn && want_rt) st = fn(GetCurrentProcess(), 5 /* D3DKMT_SCHEDULINGPRIORITYCLASS_REALTIME */);
        const bool rt = st == 0;
        if (fn && !rt) st = fn(GetCurrentProcess(), 4 /* D3DKMT_SCHEDULINGPRIORITYCLASS_HIGH */);
        char b[112];
        snprintf(b, sizeof b, "GPU priority %s %s (0x%08lx), CPU priority HIGH %s", rt ? "REALTIME" : "HIGH",
                 st == 0 ? "ok" : "FAILED", (unsigned long)st,
                 SetPriorityClass(GetCurrentProcess(), HIGH_PRIORITY_CLASS) ? "ok" : "FAILED");
        o.prio = b;
    }
    // latency knobs for A/B runs: NFRAMES_HOLD = how much of a game frame interval the real frame waits after its
    // middle (0.5 = even spacing; less = lower latency, uneven spacing); NFRAMES_TEARING=1 presents without vsync
    const char* hold_env = getenv("NFRAMES_HOLD");
    o.hold = hold_env ? atof(hold_env) : 0.5;
    const char* tear_env = getenv("NFRAMES_TEARING");
    o.tearing = tear_env && strcmp(tear_env, "1") == 0;
    const char* auto_env = getenv("NFRAMES_AUTO");
    o.standby_allowed = !(auto_env && strcmp(auto_env, "0") == 0);

    if (argc > 1) {  // scripted test run: console output only, no tray or log
        // a test with phases of that length: the power test, or the clock test with NFRAMES_TEST=clock
        if (getenv("NFRAMES_TEST_SECONDS"))
            g_test = getenv("NFRAMES_TEST") && strcmp(getenv("NFRAMES_TEST"), "clock") == 0 ? CLOCK_TEST : POWER_TEST;
        if (const char* m = getenv("NFRAMES_MULT")) g_mult = std::clamp(atoi(m), 2, 4);
        GpuMonitor gpu;
        g_gpu = &gpu;
        HWND game = find_window(argv[1]);
        if (!game) {
            say("no visible window title contains \"%s\"\n", utf8(argv[1]).c_str());
            return 1;
        }
        run(game, o);
        apply_cap(false);  // a clock test's cap
        g_gpu = nullptr;
        return 0;
    }

    HANDLE single = CreateMutexW(nullptr, TRUE, L"Local\\nframes_app");
    if (!single || GetLastError() == ERROR_ALREADY_EXISTS) {
        say("nFrames is already running\n");
        fatal(L"nFrames is already running. Look for its icon by the clock.");
        return 0;
    }
    open_log();
    WNDCLASSEXW wc{sizeof(wc)};
    wc.lpfnWndProc = app_proc;
    wc.hInstance = GetModuleHandleW(nullptr);
    wc.lpszClassName = L"nframes_app";
    RegisterClassExW(&wc);
    HWND app = CreateWindowExW(WS_EX_TOOLWINDOW, wc.lpszClassName, L"nFrames", WS_POPUP, 0, 0, 0, 0, nullptr, nullptr, wc.hInstance, nullptr);
    if (!RegisterHotKey(app, HOTKEY_TOGGLE, MOD_CONTROL | MOD_ALT | MOD_NOREPEAT, 'F') ||
        !RegisterHotKey(app, HOTKEY_QUIT, MOD_CONTROL | MOD_ALT | MOD_NOREPEAT, 'Q')) {
        say("can't register Ctrl+Alt+F / Ctrl+Alt+Q: another program is using them\n");
        fatal(L"Another program is using Ctrl+Alt+F or Ctrl+Alt+Q, so nFrames can't start.");
        return 1;
    }
    if (!RegisterHotKey(app, HOTKEY_TEST, MOD_CONTROL | MOD_ALT | MOD_NOREPEAT, 'P'))
        say("can't register Ctrl+Alt+P (another program uses it): no power test hotkey\n");
    if (!RegisterHotKey(app, HOTKEY_CLOCK_TEST, MOD_CONTROL | MOD_ALT | MOD_NOREPEAT, 'K'))
        say("can't register Ctrl+Alt+K (another program uses it): no clock test hotkey\n");
    if (!RegisterHotKey(app, HOTKEY_MODEL, MOD_CONTROL | MOD_ALT | MOD_NOREPEAT, 'N'))
        say("can't register Ctrl+Alt+N (another program uses it): pick the model from the tray menu\n");
    g_tray.cbSize = sizeof(g_tray);
    g_tray.hWnd = app;
    g_tray.uID = 1;
    g_tray.uFlags = NIF_MESSAGE | NIF_ICON | NIF_TIP;
    g_tray.uCallbackMessage = WM_TRAY;
    g_tray.hIcon = LoadIconW(wc.hInstance, MAKEINTRESOURCEW(1));
    wcsncpy_s(g_tray.szTip, L"nFrames: Off", _TRUNCATE);
    Shell_NotifyIconW(NIM_ADD, &g_tray);
    GpuMonitor gpu;
    g_gpu = &gpu;
    apply_cap(false);  // a cap left behind by a crash
    SetTimer(app, 1, 10'000, nullptr);

    say("ready. In your game: Ctrl+Alt+F = on/off, Ctrl+Alt+Q = quit.\n");
    g_tray.uFlags = NIF_INFO;
    wcsncpy_s(g_tray.szInfoTitle, L"nFrames is ready", _TRUNCATE);
    wcsncpy_s(g_tray.szInfo, L"In your game (borderless 1920x1080, fps capped): Ctrl+Alt+F on/off, Ctrl+Alt+Q quit.", _TRUNCATE);
    g_tray.dwInfoFlags = NIIF_NONE;
    Shell_NotifyIconW(NIM_MODIFY, &g_tray);

    for (MSG msg; !g_quit && GetMessageW(&msg, nullptr, 0, 0) > 0;) {
        DispatchMessageW(&msg);
        if (!g_toggle) continue;
        g_toggle = false;
        HWND game = front_window(app);
        if (!game) {
            say("hotkey pressed with no game in front\n");
            notify(L"Click into your game first, then press Ctrl+Alt+F.");
            continue;
        }
        bool quit = false;
        apply_cap(true);
        try {  // one bad session (a protected window, a lost device) shouldn't take the app down
            do {  // a model change while on comes back here to start again with the new engine
                g_restart = false;
                o.engine = engine_path(MODELS[g_model].engine);
                o.model = MODELS[g_model].name;
                say("model: %s\n", utf8(MODELS[g_model].name).c_str());
                quit = run(game, o);
            } while (g_restart && !quit && IsWindow(game));
        } catch (const std::exception& e) {
            say("error: %s\n", e.what());
            notify(L"nFrames couldn't turn on. See the log (tray icon, Open log).");
            tray_set(L"Off", false);
            g_in_session = false;
        } catch (const winrt::hresult_error& e) {
            say("error 0x%08lx: %s\n", (unsigned long)e.code(), utf8(e.message().c_str()).c_str());
            notify(L"nFrames couldn't turn on. See the log (tray icon, Open log).");
            tray_set(L"Off", false);
            g_in_session = false;
        }
        apply_cap(false);
        say("off\n");
        if (quit) break;
    }
    say("quit\n");
    Shell_NotifyIconW(NIM_DELETE, &g_tray);
    g_gpu = nullptr;
    return 0;
} catch (const std::exception& e) {
    say("error: %s\n", e.what());
    fatal(L"nFrames hit an error: " + std::wstring(winrt::to_hstring(e.what()).c_str()));
    return 1;
} catch (const winrt::hresult_error& e) {
    say("error 0x%08lx: %s\n", (unsigned long)e.code(), utf8(e.message().c_str()).c_str());
    fatal(L"nFrames hit an error: " + std::wstring(e.message().c_str()));
    return 1;
}

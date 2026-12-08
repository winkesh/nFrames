// gen.cu: see gen.h. D3D11 BGRA textures are read and written in place through CUDA surface objects:
// real frame -> 1/4-res planar float (the net's own bilinear downscale, done here) -> TensorRT flow net -> warp + blend
// straight from the two real textures into the output texture, all on one CUDA stream.
#include "gen.h"
#include <d3d11_4.h>
#include <dxgi1_2.h>
#include <cuda_runtime.h>
#include <NvInfer.h>
#include <cstdio>
#include <fstream>
#include <initializer_list>
#include <iterator>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

constexpr int W = 1920, H = 1080, HP = 1088;  // the net sees the frame padded to 1088 rows (replicating the last row)
constexpr int FW = W / 4, FH = HP / 4;        // net input + flow resolution
constexpr int TW = FW / 4, TH = FH / 4;       // scene cut thumbnail
// still pixels (the HUD, a cockpit): a pixel within STILL_TOL (every channel, out of 255) between consecutive real frames
// for STILL_N real frames in a row (~1 s) is shown as the plain blend of the two real frames, never warped. Measured on
// every clean frame of three game clips: still regions 29.6 -> 44.5 dB (MW3), 36.5 -> 47.6 (Cyberpunk), 50.3 -> 52.8 (Forza);
// whole frame +0.087 / +0.022 / -0.005 dB
constexpr int STILL_TOL = 8, STILL_N = 30;

void ck(cudaError_t e, const char* what) {
    if (e != cudaSuccess) throw std::runtime_error(std::string(what) + ": " + cudaGetErrorString(e));
}
#define CK(x) ck((x), #x)

struct Logger : nvinfer1::ILogger {
    std::string last_error;  // for the exception: the app may have no console to show stderr on
    void log(Severity s, const char* msg) noexcept override {
        if (s <= Severity::kWARNING) fprintf(stderr, "[TensorRT] %s\n", msg);
        if (s <= Severity::kERROR) last_error = msg;
    }
} logger;

__device__ float3 px(cudaSurfaceObject_t s, int x, int y) {  // B, G, R in [0, 1] (cv2 channel order, as trained)
    const uchar4 p = surf2Dread<uchar4>(s, x * 4, y);
    return make_float3(p.x / 255.f, p.y / 255.f, p.z / 255.f);
}

__device__ float3 lerp3(float3 a, float3 b, float t) {
    return make_float3(a.x * (1.f - t) + b.x * t, a.y * (1.f - t) + b.y * t, a.z * (1.f - t) + b.z * t);
}

// BGRA8 texture -> 1/4-res planar B, G, R floats, exactly F.interpolate(pad(x), 0.25, bilinear, align_corners=False):
// output pixel i samples at 4i + 1.5, i.e. halfway between source pixels 4i+1 and 4i+2 in each direction;
// padded rows (>= H) are row H-1
__global__ void to_quarter(cudaSurfaceObject_t src, float* __restrict__ dst) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x, y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= FW || y >= FH) return;
    const int x0 = 4 * x + 1, y0 = min(4 * y + 1, H - 1), y1 = min(4 * y + 2, H - 1);
    const float3 v = lerp3(lerp3(px(src, x0, y0), px(src, x0 + 1, y0), 0.5f),
                           lerp3(px(src, x0, y1), px(src, x0 + 1, y1), 0.5f), 0.5f);
    const int o = y * FW + x, plane = FH * FW;
    dst[o] = v.x;
    dst[plane + o] = v.y;
    dst[2 * plane + o] = v.z;
}

// 1/4-res planar frame -> 4x4 average thumbnail for the scene cut rule (cut.h)
__global__ void to_thumb(const float* __restrict__ src, float* __restrict__ dst) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x, y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= TW || y >= TH) return;
    for (int c = 0; c < 3; ++c) {
        float sum = 0;
        for (int j = 0; j < 4; ++j)
            for (int i = 0; i < 4; ++i) sum += src[c * FH * FW + (4 * y + j) * FW + 4 * x + i];
        dst[c * TH * TW + y * TW + x] = sum / 16;
    }
}

// bilinear sample of the low-res planar plane p at (x, y) >= 0
__device__ float lo(const float* __restrict__ p, float x, float y) {
    const int x0 = (int)x, y0 = (int)y, x1 = min(x0 + 1, FW - 1), y1 = min(y0 + 1, FH - 1);
    const float ax = x - x0, ay = y - y0;
    const float top = p[y0 * FW + x0] * (1.f - ax) + p[y0 * FW + x1] * ax;
    const float bot = p[y1 * FW + x0] * (1.f - ax) + p[y1 * FW + x1] * ax;
    return top * (1.f - ay) + bot * ay;
}

// bilinear sample of a real frame at (x, y), clamped into the 1080 real rows: identical to sampling the
// 1088-row padded frame, whose extra rows repeat row H-1
__device__ float3 sample(cudaSurfaceObject_t s, float x, float y) {
    x = fminf(fmaxf(x, 0.f), W - 1.f);
    y = fminf(fmaxf(y, 0.f), H - 1.f);
    const int x0 = (int)x, y0 = (int)y, x1 = min(x0 + 1, W - 1), y1 = min(y0 + 1, H - 1);
    const float ax = x - x0, ay = y - y0;
    return lerp3(lerp3(px(s, x0, y0), px(s, x1, y0), ax), lerp3(px(s, x0, y1), px(s, x1, y1), ax), ay);
}

__device__ unsigned char to_u8(float v) { return (unsigned char)__float2int_rn(fminf(fmaxf(v, 0.f), 1.f) * 255.f); }

// The warp on BGRA textures: upsample flow + mask (bilinear, align_corners=False), backward-warp both real
// frames (grid_sample bilinear, border, align_corners=True), blend by sigmoid(mask), write BGRA. The net's flows are for
// t = 1/2; other times scale them linearly (f_t0 = 2t f, f_t1 = 2(1-t) f) and lean the mask toward the nearer frame,
// measured on game clips: 3x / 4x keep +1.76 / +1.51 dB over a plain blend (+1.99 at 2x).
// still_run: per pixel, how many real frames in a row it has stayed still; the first warp of a pair (update) advances it.
__global__ void warp(cudaSurfaceObject_t img0, cudaSurfaceObject_t img1, const float* __restrict__ flow,
                     const float* __restrict__ mask, cudaSurfaceObject_t out, float t, unsigned char* __restrict__ still_run,
                     bool update) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x, y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= W || y >= H) return;
    unsigned char& run = still_run[y * W + x];
    const uchar4 a = surf2Dread<uchar4>(img0, x * 4, y), b = surf2Dread<uchar4>(img1, x * 4, y);
    if (update) {
        const int d = max(abs(a.x - b.x), max(abs(a.y - b.y), abs(a.z - b.z)));
        run = d <= STILL_TOL ? (unsigned char)min(run + 1, 255) : 0;
    }
    if (run >= STILL_N) {
        const float3 v = lerp3(make_float3(a.x / 255.f, a.y / 255.f, a.z / 255.f), make_float3(b.x / 255.f, b.y / 255.f, b.z / 255.f), t);
        surf2Dwrite(make_uchar4(to_u8(v.x), to_u8(v.y), to_u8(v.z), 255), out, x * 4, y);
        return;
    }
    const float sx = fmaxf((x + 0.5f) * ((float)FW / W) - 0.5f, 0.f);
    const float sy = fmaxf((y + 0.5f) * ((float)FH / HP) - 0.5f, 0.f);
    const int plane = FH * FW;
    const float kx = (float)W / FW * 2 * t, ky = (float)HP / FH * 2 * t;
    const float kx1 = (float)W / FW * 2 * (1 - t), ky1 = (float)HP / FH * 2 * (1 - t);
    const float f0x = lo(flow, sx, sy) * kx, f0y = lo(flow + plane, sx, sy) * ky;
    const float f1x = lo(flow + 2 * plane, sx, sy) * kx1, f1y = lo(flow + 3 * plane, sx, sy) * ky1;
    float m = 1.f / (1.f + expf(-lo(mask, sx, sy)));
    if (t != 0.5f) m = (1 - t) * m / ((1 - t) * m + t * (1 - m));
    const float3 v = lerp3(sample(img1, x + f1x, y + f1y), sample(img0, x + f0x, y + f0y), m);
    surf2Dwrite(make_uchar4(to_u8(v.x), to_u8(v.y), to_u8(v.z), 255), out, x * 4, y);
}

dim3 grid(int w, int h, dim3 b) { return dim3((w + b.x - 1) / b.x, (h + b.y - 1) / b.y); }
const dim3 BLOCK(32, 8);

}  // namespace

struct Gen::Impl {
    cudaStream_t s{};
    // real0, real1, the generated frames: shared D3D11 textures imported as external memory. Registering them
    // (cudaGraphicsD3D11RegisterResource) cost 24 MB of VRAM per 1080p texture, importing costs the texture's own 8 MB.
    // One shared fence orders D3D and CUDA work, in place of map/unmap (also 0.37 ms less per frame).
    cudaExternalMemory_t mem[2 + MAX_OUT]{};
    cudaMipmappedArray_t arr[2 + MAX_OUT]{};
    cudaSurfaceObject_t surf[2 + MAX_OUT]{};
    ID3D11DeviceContext4* d3d{};
    ID3D11Fence* fence{};
    cudaExternalSemaphore_t sem{};
    uint64_t fence_value = 0;
    float *quarter[2]{}, *thumb[2]{}, *flow{}, *mask{};
    unsigned char* still_run{};  // W x H, see warp()
    cudaEvent_t ev0{}, ev1{};
    nvinfer1::IRuntime* runtime{};
    nvinfer1::ICudaEngine* engine{};
    nvinfer1::IExecutionContext* ctx{};
    cudaGraphExec_t graph[2]{};  // the net, one per direction (index = cur slot): one launch per frame

    void net(int prev, int cur) {
        ctx->setTensorAddress("i0", quarter[prev]);
        ctx->setTensorAddress("i1", quarter[cur]);
        if (!ctx->enqueueV3(s)) throw std::runtime_error("TensorRT enqueueV3 failed");
    }

    // what map/unmap did: CUDA work queued after from_d3d() sees all D3D work queued before it, and D3D work queued after
    // to_d3d() sees all CUDA work queued before it. D3D signals only values CUDA then waits for, and waits only for
    // values CUDA has been told to signal, so neither side waits for a value nobody will set.
    void from_d3d() {
        d3d->Signal(fence, ++fence_value);
        d3d->Flush();  // the signal must reach the GPU, or CUDA would wait for it forever
        cudaExternalSemaphoreWaitParams w{};
        w.params.fence.value = fence_value;
        CK(cudaWaitExternalSemaphoresAsync(&sem, &w, 1, s));
    }

    void to_d3d() {
        cudaExternalSemaphoreSignalParams sg{};
        sg.params.fence.value = ++fence_value;
        CK(cudaSignalExternalSemaphoresAsync(&sem, &sg, 1, s));
        d3d->Wait(fence, fence_value);
    }
};

static HANDLE shared_handle(ID3D11Texture2D* r) {
    IDXGIResource1* dr = nullptr;
    HANDLE h = nullptr;
    if (FAILED(r->QueryInterface(__uuidof(IDXGIResource1), (void**)&dr)) ||
        FAILED(dr->CreateSharedHandle(nullptr, DXGI_SHARED_RESOURCE_READ | DXGI_SHARED_RESOURCE_WRITE, nullptr, &h))) {
        if (dr) dr->Release();
        throw std::runtime_error("can't share a texture with CUDA (it needs D3D11_RESOURCE_MISC_SHARED_NTHANDLE)");
    }
    dr->Release();
    return h;
}

Gen::Gen(const char* engine_path, ID3D11DeviceContext* d3d, ID3D11Texture2D* real0, ID3D11Texture2D* real1,
         ID3D11Texture2D* const* out) : p(new Impl) {
    CK(cudaSetDevice(0));
    // CUDA's default reserves (1 KB stack per resident thread, 8 MB device malloc heap, 1 MB printf buffer) cost 22 MB of
    // VRAM we never use; kernels that need more stack get it from the driver at launch
    CK(cudaDeviceSetLimit(cudaLimitStackSize, 256));
    CK(cudaDeviceSetLimit(cudaLimitMallocHeapSize, 0));
    CK(cudaDeviceSetLimit(cudaLimitPrintfFifoSize, 0));
    int least, greatest;
    CK(cudaDeviceGetStreamPriorityRange(&least, &greatest));
    CK(cudaStreamCreateWithPriority(&p->s, cudaStreamNonBlocking, greatest));
    CK(cudaEventCreate(&p->ev0));
    CK(cudaEventCreate(&p->ev1));
    ID3D11Texture2D* tex[2 + MAX_OUT] = {real0, real1};
    for (int i = 0; i < MAX_OUT; ++i) tex[2 + i] = out[i];
    for (int i = 0; i < 2 + MAX_OUT; ++i) {
        D3D11_TEXTURE2D_DESC td;
        tex[i]->GetDesc(&td);
        if (td.Width != W || td.Height != H || td.Format != DXGI_FORMAT_B8G8R8A8_UNORM)
            throw std::runtime_error("Gen needs 1920x1080 BGRA8 textures");
        cudaExternalMemoryHandleDesc hd{};
        hd.type = cudaExternalMemoryHandleTypeD3D11Resource;
        hd.handle.win32.handle = shared_handle(tex[i]);
        hd.size = (unsigned long long)W * H * 4;
        hd.flags = cudaExternalMemoryDedicated;
        const cudaError_t e = cudaImportExternalMemory(&p->mem[i], &hd);
        CloseHandle(hd.handle.win32.handle);  // the import holds its own reference
        CK(e);
        cudaExternalMemoryMipmappedArrayDesc md{};
        md.formatDesc = cudaCreateChannelDesc<uchar4>();
        md.extent = make_cudaExtent(W, H, 0);
        md.flags = cudaArraySurfaceLoadStore;
        md.numLevels = 1;
        CK(cudaExternalMemoryGetMappedMipmappedArray(&p->arr[i], p->mem[i], &md));
        cudaArray_t a;
        CK(cudaGetMipmappedArrayLevel(&a, p->arr[i], 0));
        cudaResourceDesc rd{};
        rd.resType = cudaResourceTypeArray;
        rd.res.array.array = a;
        CK(cudaCreateSurfaceObject(&p->surf[i], &rd));
    }
    ID3D11Device* dev;
    d3d->GetDevice(&dev);
    ID3D11Device5* dev5 = nullptr;
    const HRESULT hr5 = dev->QueryInterface(__uuidof(ID3D11Device5), (void**)&dev5);
    dev->Release();
    if (FAILED(hr5) || FAILED(d3d->QueryInterface(__uuidof(ID3D11DeviceContext4), (void**)&p->d3d)) ||
        FAILED(dev5->CreateFence(0, D3D11_FENCE_FLAG_SHARED, __uuidof(ID3D11Fence), (void**)&p->fence))) {
        if (dev5) dev5->Release();
        throw std::runtime_error("D3D11 fences are not available (needs Windows 10 1703+)");
    }
    dev5->Release();
    HANDLE fh = nullptr;
    if (FAILED(p->fence->CreateSharedHandle(nullptr, GENERIC_ALL, nullptr, &fh)))
        throw std::runtime_error("can't share a D3D11 fence with CUDA");
    cudaExternalSemaphoreHandleDesc sd{};
    sd.type = cudaExternalSemaphoreHandleTypeD3D11Fence;
    sd.handle.win32.handle = fh;
    const cudaError_t es = cudaImportExternalSemaphore(&p->sem, &sd);
    CloseHandle(fh);
    CK(es);
    for (auto** b : {&p->quarter[0], &p->quarter[1]}) CK(cudaMalloc(b, 3 * FH * FW * sizeof(float)));
    for (auto** b : {&p->thumb[0], &p->thumb[1]}) CK(cudaMalloc(b, 3 * TH * TW * sizeof(float)));
    CK(cudaMalloc(&p->flow, 4 * FH * FW * sizeof(float)));
    CK(cudaMalloc(&p->mask, FH * FW * sizeof(float)));
    CK(cudaMalloc(&p->still_run, W * H));
    CK(cudaMemset(p->still_run, 0, W * H));

    std::ifstream f(engine_path, std::ios::binary);
    if (!f) throw std::runtime_error(std::string("can't open engine ") + engine_path);
    const std::vector<char> plan((std::istreambuf_iterator<char>(f)), std::istreambuf_iterator<char>());
    p->runtime = nvinfer1::createInferRuntime(logger);
    p->engine = p->runtime->deserializeCudaEngine(plan.data(), plan.size());
    if (!p->engine) throw std::runtime_error("engine failed to load (built for another GPU or TensorRT version?): " + logger.last_error);
    const auto d = p->engine->getTensorShape("i0");
    if (d.nbDims != 4 || d.d[1] != 3 || d.d[2] != FH || d.d[3] != FW)
        throw std::runtime_error("engine input is not 1x3x272x480 (rebuild it from an export_onnx.py ONNX)");
    p->ctx = p->engine->createExecutionContext();
    p->ctx->setTensorAddress("flow", p->flow);
    p->ctx->setTensorAddress("mask", p->mask);
}

Gen::~Gen() {
    cudaStreamSynchronize(p->s);  // nothing of ours may still run on the shared textures
    for (auto g : p->graph)
        if (g) cudaGraphExecDestroy(g);
    delete p->ctx;
    delete p->engine;
    delete p->runtime;
    for (auto sf : p->surf)
        if (sf) cudaDestroySurfaceObject(sf);
    for (auto a : p->arr)
        if (a) cudaFreeMipmappedArray(a);
    for (auto m : p->mem)
        if (m) cudaDestroyExternalMemory(m);
    if (p->sem) cudaDestroyExternalSemaphore(p->sem);
    if (p->fence) p->fence->Release();
    if (p->d3d) p->d3d->Release();
    for (void* b : {(void*)p->quarter[0], (void*)p->quarter[1], (void*)p->thumb[0], (void*)p->thumb[1], (void*)p->flow, (void*)p->mask,
                    (void*)p->still_run})
        cudaFree(b);
    cudaEventDestroy(p->ev0);
    cudaEventDestroy(p->ev1);
    cudaStreamDestroy(p->s);
    delete p;
}

void Gen::load(int slot) {
    CK(cudaEventRecord(p->ev0, p->s));
    p->from_d3d();  // the copy of the captured frame into this texture
    to_quarter<<<grid(FW, FH, BLOCK), BLOCK, 0, p->s>>>(p->surf[slot], p->quarter[slot]);
    CK(cudaGetLastError());
    p->to_d3d();
    to_thumb<<<grid(TW, TH, BLOCK), BLOCK, 0, p->s>>>(p->quarter[slot], p->thumb[slot]);
    CK(cudaGetLastError());
}

void Gen::generate(int prev, int cur, int frames) {
    if (p->graph[cur]) {
        CK(cudaGraphLaunch(p->graph[cur], p->s));
    } else {
        // first frame in this direction: a plain run (also TensorRT's warm-up, which capture needs), then capture
        p->net(prev, cur);
        CK(cudaStreamSynchronize(p->s));
        CK(cudaStreamBeginCapture(p->s, cudaStreamCaptureModeThreadLocal));
        p->net(prev, cur);
        cudaGraph_t g;
        CK(cudaStreamEndCapture(p->s, &g));
        CK(cudaGraphInstantiate(&p->graph[cur], g, 0));
        CK(cudaGraphDestroy(g));
    }
    p->from_d3d();  // the output textures may still be in D3D copies of the last frames
    for (int i = 0; i < frames; ++i) {  // frame i at t = (i+1)/(frames+1): one net run, one warp per generated frame
        warp<<<grid(W, H, BLOCK), BLOCK, 0, p->s>>>(p->surf[prev], p->surf[cur], p->flow, p->mask, p->surf[2 + i],
                                                    (i + 1) / (frames + 1.f), p->still_run, i == 0);
        CK(cudaGetLastError());
    }
    p->to_d3d();
    CK(cudaEventRecord(p->ev1, p->s));
}

void Gen::still_mask(unsigned char* dst) {  // 1 where the last generate() showed the blend, else 0 (to check the output offline)
    std::vector<unsigned char> run(W * H);
    CK(cudaMemcpyAsync(run.data(), p->still_run, W * H, cudaMemcpyDeviceToHost, p->s));
    CK(cudaStreamSynchronize(p->s));
    for (int i = 0; i < W * H; ++i) dst[i] = run[i] >= STILL_N;
}

void Gen::thumb(int slot, float* dst) {
    CK(cudaMemcpyAsync(dst, p->thumb[slot], 3 * TH * TW * sizeof(float), cudaMemcpyDeviceToHost, p->s));
    CK(cudaStreamSynchronize(p->s));
}

float Gen::last_gpu_ms() {
    float ms = 0;
    CK(cudaEventSynchronize(p->ev1));
    CK(cudaEventElapsedTime(&ms, p->ev0, p->ev1));
    return ms;
}

#pragma once
// gen.h: frame generation on the GPU. All CUDA and TensorRT code lives in gen.cu; this header has no CUDA types.
// Two textures holding consecutive real frames and MAX_OUT output textures (all BGRA8, 1920x1080, our own D3D11 textures
// on the NVIDIA GPU, made with D3D11_RESOURCE_MISC_SHARED | D3D11_RESOURCE_MISC_SHARED_NTHANDLE) are shared with CUDA
// once. load() turns a real frame into network input; generate() writes the frames evenly between two loaded frames into
// the output textures. Both are ordered against the D3D work queued on `d3d` before and after them (a shared fence), so
// call them from the thread that uses that context. Throws std::runtime_error on any failure.
struct ID3D11DeviceContext;
struct ID3D11Texture2D;

class Gen {
public:
    static constexpr int MAX_OUT = 3;  // 4x frame generation: 3 generated frames per real one

    Gen(const char* engine_path, ID3D11DeviceContext* d3d, ID3D11Texture2D* real0, ID3D11Texture2D* real1,
        ID3D11Texture2D* const* out);
    ~Gen();
    void load(int slot);  // real frame in texture `slot` (0 or 1) -> network input
    // the `frames` (1..MAX_OUT) frames at t = 1/(frames+1), 2/(frames+1), ... between the two loaded frames ->
    // output textures 0, 1, ...; one network run however many
    void generate(int prev, int cur, int frames = 1);
    float last_gpu_ms();               // GPU time of the last load(cur) + generate()
    void thumb(int slot, float* dst);  // 120x68 planar B,G,R thumbnail of a loaded frame, for the scene cut rule (cut.h)
    void still_mask(unsigned char* dst);  // 1920x1080 bytes: 1 where the last generate() kept a still pixel unwarped

private:
    struct Impl;
    Impl* p;
};

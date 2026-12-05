// SPDX-License-Identifier: Apache-2.0
// Numerical conventions are documented in docs/surface-compatibility.md.
#include <ATen/ATen.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAException.h>
#include <cuda_runtime.h>
#include <vector>

namespace {
constexpr unsigned long long radix = 2147483647ULL;
constexpr unsigned long long empty_pixel = radix * radix + radix - 1;

struct ScreenPoint { float x, y, z, w; };

__device__ ScreenPoint project(const float* p, int width, int height) {
    return {(p[0] / p[3] * .5f + .5f) * (width - 1) + .5f,
            (.5f + .5f * p[1] / p[3]) * (height - 1) + .5f,
            p[2] / p[3] * .49999f + .5f, p[3]};
}

__device__ float orient(ScreenPoint a, ScreenPoint b, ScreenPoint c) {
    return (c.x - a.x) * (b.y - a.y) - (b.x - a.x) * (c.y - a.y);
}

__device__ float3 coordinates(ScreenPoint a, ScreenPoint b, ScreenPoint c, float x, float y) {
    const ScreenPoint sample{x, y, 0, 1};
    const float area = orient(a, b, c);
    if (area == 0) return make_float3(-1, -1, -1);
    const float inv = 1.0 / area;
    const float v = orient(a, sample, c) * inv;
    const float w = orient(a, b, sample) * inv;
    return make_float3(1.0 - v - w, v, w);
}

// Each face contributes to a deterministic lexicographic (depth, face) minimum.
// Clamping the bounding box avoids traversing off-screen pixels.
__global__ void visibility(const float* clip, const int* triangles,
                           unsigned long long* pixels, int faces, int w, int h) {
    const int f = blockIdx.x * blockDim.x + threadIdx.x;
    if (f >= faces) return;
    const ScreenPoint a = project(clip+4*triangles[3*f],w,h);
    const ScreenPoint b = project(clip+4*triangles[3*f+1],w,h);
    const ScreenPoint c = project(clip+4*triangles[3*f+2],w,h);
    const float xmin = fminf(a.x, fminf(b.x, c.x));
    const float xmax = fmaxf(a.x, fmaxf(b.x, c.x));
    const float ymin = fminf(a.y, fminf(b.y, c.y));
    const float ymax = fmaxf(a.y, fmaxf(b.y, c.y));
    if (!isfinite(xmin) || !isfinite(xmax) || !isfinite(ymin) || !isfinite(ymax)) return;
    if (xmax + 1 <= 0 || ymax + 1 <= 0 || xmin >= w || ymin >= h) return;
    const int left = xmin < 0 ? 0 : int(xmin);
    const int top = ymin < 0 ? 0 : int(ymin);
    // X-major traversal keeps the compatibility rounding of loop invariants.
    for (int x = left; x < w && x < xmax + 1; ++x) {
        for (int y = top; y < h && y < ymax + 1; ++y) {
            const float3 bc = coordinates(a, b, c, x + .5f, y + .5f);
            if (!(bc.x >= 0 && bc.x <= 1 && bc.y >= 0 && bc.y <= 1 && bc.z >= 0 && bc.z <= 1)) continue;
            const float depth = bc.x * a.z + bc.y * b.z + bc.z * c.z;
            if (depth < 0) continue;
            const int quantized = depth * 262144;
            atomicMin(pixels + y*w+x, static_cast<unsigned long long>(quantized) * radix + f + 1);
        }
    }
}

__global__ void resolve(const float* clip, const int* triangles,
                        const unsigned long long* pixels, int* ids, float* weights, int w, int h) {
    const int p = blockIdx.x * blockDim.x + threadIdx.x;
    if (p >= w*h) return;
    if (pixels[p] == empty_pixel) {
        ids[p] = 0;
        weights[3*p] = weights[3*p+1] = weights[3*p+2] = 0;
        return;
    }
    const int face = pixels[p] % radix;
    ids[p] = face;
    const int* tri = triangles + 3*(face-1);
    const ScreenPoint a=project(clip+4*tri[0],w,h), b=project(clip+4*tri[1],w,h), c=project(clip+4*tri[2],w,h);
    float3 bc = coordinates(a, b, c, float(p%w) + .5f, float(p/w) + .5f);
    bc.x /= a.w; bc.y /= b.w; bc.z /= c.w;
    const float reciprocal = 1.f / (bc.x + bc.y + bc.z);
    weights[3*p] = bc.x * reciprocal;
    weights[3*p+1] = bc.y * reciprocal;
    weights[3*p+2] = bc.z * reciprocal;
}
}

std::vector<at::Tensor> render_cuda(at::Tensor vertices, at::Tensor faces, int64_t height, int64_t width) {
    TORCH_CHECK(vertices.is_cuda() && faces.is_cuda(), "Surface rasterization requires CUDA tensors");
    TORCH_CHECK(vertices.device() == faces.device(), "Mesh tensors must use one device");
    TORCH_CHECK(vertices.scalar_type() == at::kFloat && faces.scalar_type() == at::kInt,
                "Expected float32 vertices and int32 faces");
    TORCH_CHECK(vertices.is_contiguous() && faces.is_contiguous(), "Mesh tensors must be contiguous");
    TORCH_CHECK(vertices.dim()==2 && vertices.size(1)==4 && faces.dim()==2 && faces.size(1)==3,
                "Expected [V,4] clip vertices and [F,3] triangles");
    TORCH_CHECK(height>0 && width>0 && height*width<2147483647, "Invalid image size");
    const c10::cuda::CUDAGuard guard(vertices.device());
    const auto stream = at::cuda::getCurrentCUDAStream();
    auto z = at::full({height,width}, static_cast<int64_t>(empty_pixel), vertices.options().dtype(at::kLong));
    auto ids = at::empty({height,width}, faces.options());
    auto weights = at::empty({height,width,3}, vertices.options());
    if (faces.size(0)) visibility<<<(faces.size(0)+255)/256,256,0,stream>>>(
        vertices.data_ptr<float>(), faces.data_ptr<int>(),
        reinterpret_cast<unsigned long long*>(z.data_ptr<int64_t>()),faces.size(0),width,height);
    resolve<<<(height*width+255)/256,256,0,stream>>>(
        vertices.data_ptr<float>(),faces.data_ptr<int>(),
        reinterpret_cast<unsigned long long*>(z.data_ptr<int64_t>()),ids.data_ptr<int>(),weights.data_ptr<float>(),width,height);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return {ids, weights};
}

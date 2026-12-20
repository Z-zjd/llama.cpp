// GPU 显存与 PCIe 带宽测量（CUDA 12.x，RTX 4060 Laptop 等 NVIDIA 设备）。
//
// 编译（在包含 llama.cpp 的父目录执行，或按实际路径调整）：
//   nvcc -O3 -arch=sm_89 course-qwen/optimizer/gpu_bandwidth.cu -o gpu_bandwidth.exe
// 运行：
//   .\gpu_bandwidth.exe --working-set-mb 256 --repeats 5 --pcie-mb 64 --pcie-repeats 10
//
// 说明：
// * 显存测试使用大于 L2 的工作集（RTX 4060 Laptop L2 为 32 MiB，默认 256 MiB），
//   先预热再重复；单位为 GB/s = 10^9 字节/秒。
// * read 只读 N 字节；copy 读 N 写 N，计 2N；write 写 N，计 N。
// * PCIe 使用页锁定（pinned）主机内存做 H2D 与 D2H，分别计 N 字节；
//   页锁定传输通常代表可用带宽上界的一部分，不等于 PCIe 协议理论峰值。
// * 本程序不修改系统配置；没有 CUDA 工具链时可按 README 使用 CUDA Samples bandwidthTest。

#include <cuda_runtime.h>
#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <string>
#include <vector>

#define CUDA_CHECK(call)                                                        \
    do {                                                                        \
        cudaError_t err__ = (call);                                             \
        if (err__ != cudaSuccess) {                                             \
            std::fprintf(stderr, "CUDA error %s at %s:%d\n",                    \
                         cudaGetErrorString(err__), __FILE__, __LINE__);        \
            std::exit(1);                                                       \
        }                                                                       \
    } while (0)

struct Result {
    std::string pattern;
    std::string scope;
    unsigned long long bytes_moved;
    double median_ms;
    double min_ms;
    double max_ms;
    double bandwidth_gbps;
};

__global__ void read_kernel(const uint4* __restrict__ src, size_t n4,
                            unsigned long long* __restrict__ sink) {
    size_t tid = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    size_t stride = static_cast<size_t>(gridDim.x) * blockDim.x;
    unsigned long long acc = 0;
    for (size_t i = tid; i < n4; i += stride) {
        uint4 v = src[i];
        acc += static_cast<unsigned long long>(v.x ^ v.y) +
               static_cast<unsigned long long>(v.z ^ v.w);
    }
    if (acc == 0xdeadbeefcafebabeULL) {
        sink[blockIdx.x] = acc;
    }
}

__global__ void copy_kernel(const uint4* __restrict__ src, uint4* __restrict__ dst,
                            size_t n4) {
    size_t tid = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    size_t stride = static_cast<size_t>(gridDim.x) * blockDim.x;
    for (size_t i = tid; i < n4; i += stride) {
        dst[i] = src[i];
    }
}

__global__ void write_kernel(uint4* __restrict__ dst, size_t n4, unsigned seed) {
    size_t tid = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    size_t stride = static_cast<size_t>(gridDim.x) * blockDim.x;
    for (size_t i = tid; i < n4; i += stride) {
        unsigned v = seed + static_cast<unsigned>(i);
        dst[i] = make_uint4(v, v + 1u, v + 2u, v + 3u);
    }
}

template <typename Launch>
std::vector<double> time_repeats(Launch launch, int warmup, int repeats, int sync_device) {
    for (int i = 0; i < warmup; ++i) {
        launch();
    }
    CUDA_CHECK(cudaDeviceSynchronize());
    cudaEvent_t start, stop;
    CUDA_CHECK(cudaEventCreate(&start));
    CUDA_CHECK(cudaEventCreate(&stop));
    std::vector<double> times;
    for (int r = 0; r < repeats; ++r) {
        CUDA_CHECK(cudaEventRecord(start));
        launch();
        CUDA_CHECK(cudaEventRecord(stop));
        CUDA_CHECK(cudaEventSynchronize(stop));
        float ms = 0.0f;
        CUDA_CHECK(cudaEventElapsedTime(&ms, start, stop));
        times.push_back(static_cast<double>(ms));
    }
    CUDA_CHECK(cudaEventDestroy(start));
    CUDA_CHECK(cudaEventDestroy(stop));
    return times;
}

Result summarize(const std::string& pattern, const std::string& scope,
                 unsigned long long bytes_moved, std::vector<double> times) {
    std::sort(times.begin(), times.end());
    double median = times[times.size() / 2];
    if (times.size() % 2 == 0) {
        median = 0.5 * (times[times.size() / 2 - 1] + times[times.size() / 2]);
    }
    Result out;
    out.pattern = pattern;
    out.scope = scope;
    out.bytes_moved = bytes_moved;
    out.median_ms = median;
    out.min_ms = times.front();
    out.max_ms = times.back();
    out.bandwidth_gbps = static_cast<double>(bytes_moved) / (median / 1000.0) / 1e9;
    return out;
}

static void print_json(const std::vector<Result>& results, const std::string& device_name,
                       int major, int minor, size_t total_global, int driver_version,
                       int runtime_version, unsigned long long working_set_bytes,
                       unsigned long long pcie_bytes, int repeats, int warmup,
                       int pcie_repeats, int pcie_warmup) {
    std::printf("{\n");
    std::printf("  \"version\": 1,\n");
    std::printf("  \"ok\": true,\n");
    std::printf("  \"device\": \"%s\",\n", device_name.c_str());
    std::printf("  \"compute_capability\": \"%d.%d\",\n", major, minor);
    std::printf("  \"total_global_mem_bytes\": %zu,\n", total_global);
    std::printf("  \"driver_version\": %d,\n", driver_version);
    std::printf("  \"runtime_version\": %d,\n", runtime_version);
    std::printf("  \"working_set_bytes\": %llu,\n", working_set_bytes);
    std::printf("  \"pcie_bytes\": %llu,\n", pcie_bytes);
    std::printf("  \"warmup\": %d, \"repeats\": %d, \"pcie_warmup\": %d, \"pcie_repeats\": %d,\n",
                warmup, repeats, pcie_warmup, pcie_repeats);
    std::printf("  \"units\": \"GB/s = 10^9 字节/秒；bytes_moved 为单次传输/内核的字节计数\",\n");
    std::printf("  \"results\": [\n");
    for (size_t i = 0; i < results.size(); ++i) {
        const Result& r = results[i];
        std::printf("    {\"pattern\": \"%s\", \"scope\": \"%s\", \"bytes_moved\": %llu, "
                    "\"median_ms\": %.6f, \"min_ms\": %.6f, \"max_ms\": %.6f, "
                    "\"bandwidth_gbps\": %.3f}%s\n",
                    r.pattern.c_str(), r.scope.c_str(), r.bytes_moved,
                    r.median_ms, r.min_ms, r.max_ms, r.bandwidth_gbps,
                    (i + 1 == results.size()) ? "" : ",");
    }
    std::printf("  ],\n");
    std::printf("  \"notes\": [\n");
    std::printf("    \"显存工作集默认 256 MiB，大于 RTX 4060 Laptop 的 32 MiB L2；先预热再重复\",\n");
    std::printf("    \"read 计 N 字节；copy 计 2N；write 计 N；PCIe 每方向计 N\",\n");
    std::printf("    \"PCIe 为页锁定主机内存的实测传输带宽，不等于 PCIe 协议理论带宽\",\n");
    std::printf("    \"请同时记录驱动、运行包、电源模式与后台负载；不得把标称值写成实测\"\n");
    std::printf("  ]\n");
    std::printf("}\n");
}

int main(int argc, char** argv) {
    unsigned long long working_mb = 256;
    int repeats = 5;
    int warmup = 2;
    unsigned long long pcie_mb = 64;
    int pcie_repeats = 10;
    int pcie_warmup = 2;
    for (int i = 1; i < argc; ++i) {
        std::string arg = argv[i];
        auto next = [&]() -> unsigned long long {
            if (i + 1 >= argc) {
                std::fprintf(stderr, "missing value for %s\n", arg.c_str());
                std::exit(2);
            }
            return std::strtoull(argv[++i], nullptr, 10);
        };
        if (arg == "--working-set-mb") working_mb = next();
        else if (arg == "--repeats") repeats = static_cast<int>(next());
        else if (arg == "--warmup") warmup = static_cast<int>(next());
        else if (arg == "--pcie-mb") pcie_mb = next();
        else if (arg == "--pcie-repeats") pcie_repeats = static_cast<int>(next());
        else if (arg == "--pcie-warmup") pcie_warmup = static_cast<int>(next());
        else {
            std::fprintf(stderr, "unknown argument: %s\n", arg.c_str());
            return 2;
        }
    }
    if (working_mb == 0 || repeats <= 0 || warmup < 0 || pcie_mb == 0 || pcie_repeats <= 0) {
        std::fprintf(stderr, "invalid numeric arguments\n");
        return 2;
    }

    int device = 0;
    CUDA_CHECK(cudaGetDevice(&device));
    cudaDeviceProp prop{};
    CUDA_CHECK(cudaGetDeviceProperties(&prop, device));
    int driver_version = 0, runtime_version = 0;
    CUDA_CHECK(cudaDriverGetVersion(&driver_version));
    CUDA_CHECK(cudaRuntimeGetVersion(&runtime_version));
    int sm_count = 0;
    CUDA_CHECK(cudaDeviceGetAttribute(&sm_count, cudaDevAttrMultiProcessorCount, device));

    const unsigned long long working_bytes = working_mb * 1024ULL * 1024ULL;
    const size_t n4 = static_cast<size_t>(working_bytes / sizeof(uint4));
    const size_t alloc_bytes = n4 * sizeof(uint4);
    uint4 *d_a = nullptr, *d_b = nullptr;
    unsigned long long* d_sink = nullptr;
    CUDA_CHECK(cudaMalloc(&d_a, alloc_bytes));
    CUDA_CHECK(cudaMalloc(&d_b, alloc_bytes));
    const int threads = 256;
    const int blocks = std::max(1, std::min<int>(
        static_cast<int>((n4 + threads - 1) / threads), sm_count * 32));
    CUDA_CHECK(cudaMalloc(&d_sink, sizeof(unsigned long long) * blocks));
    CUDA_CHECK(cudaMemset(d_a, 1, alloc_bytes));
    CUDA_CHECK(cudaMemset(d_b, 0, alloc_bytes));

    std::vector<Result> results;
    {
        auto launch = [&]() {
            read_kernel<<<blocks, threads>>>(d_a, n4, d_sink);
        };
        auto times = time_repeats(launch, warmup, repeats, 0);
        results.push_back(summarize("hbm_read", "device_memory", alloc_bytes, times));
    }
    {
        auto launch = [&]() {
            copy_kernel<<<blocks, threads>>>(d_a, d_b, n4);
        };
        auto times = time_repeats(launch, warmup, repeats, 0);
        results.push_back(summarize("hbm_copy", "device_memory", 2ULL * alloc_bytes, times));
    }
    {
        auto launch = [&]() {
            write_kernel<<<blocks, threads>>>(d_b, n4, 7u);
        };
        auto times = time_repeats(launch, warmup, repeats, 0);
        results.push_back(summarize("hbm_write", "device_memory", alloc_bytes, times));
    }

    const unsigned long long pcie_bytes = pcie_mb * 1024ULL * 1024ULL;
    void* h_pinned = nullptr;
    void* d_pcie = nullptr;
    CUDA_CHECK(cudaMallocHost(&h_pinned, pcie_bytes));
    CUDA_CHECK(cudaMalloc(&d_pcie, pcie_bytes));
    std::memset(h_pinned, 3, pcie_bytes);
    {
        auto launch = [&]() {
            CUDA_CHECK(cudaMemcpyAsync(d_pcie, h_pinned, pcie_bytes,
                                       cudaMemcpyHostToDevice, nullptr));
        };
        auto times = time_repeats(launch, pcie_warmup, pcie_repeats, 0);
        results.push_back(summarize("pcie_h2d_pinned", "pci_e", pcie_bytes, times));
    }
    {
        auto launch = [&]() {
            CUDA_CHECK(cudaMemcpyAsync(h_pinned, d_pcie, pcie_bytes,
                                       cudaMemcpyDeviceToHost, nullptr));
        };
        auto times = time_repeats(launch, pcie_warmup, pcie_repeats, 0);
        results.push_back(summarize("pcie_d2h_pinned", "pci_e", pcie_bytes, times));
    }
    {
        // 反向再测一次，避免计时前一次传输的热状态单向影响。
        auto launch = [&]() {
            CUDA_CHECK(cudaMemcpyAsync(d_pcie, h_pinned, pcie_bytes,
                                       cudaMemcpyHostToDevice, nullptr));
        };
        auto times = time_repeats(launch, pcie_warmup, pcie_repeats, 0);
        results.push_back(summarize("pcie_h2d_pinned_repeat", "pci_e", pcie_bytes, times));
    }

    print_json(results, prop.name, prop.major, prop.minor, prop.totalGlobalMem,
               driver_version, runtime_version, alloc_bytes, pcie_bytes,
               repeats, warmup, pcie_repeats, pcie_warmup);

    CUDA_CHECK(cudaFreeHost(h_pinned));
    CUDA_CHECK(cudaFree(d_pcie));
    CUDA_CHECK(cudaFree(d_sink));
    CUDA_CHECK(cudaFree(d_b));
    CUDA_CHECK(cudaFree(d_a));
    return 0;
}

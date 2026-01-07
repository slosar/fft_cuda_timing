#include <cuda_runtime.h>
#include <cufft.h>
#include <cufftXt.h>

#include <cstdio>
#include <cstdlib>
#include <cstdint>
#include <vector>
#include <random>
#include <string>
#include <stdexcept>
#include <iostream>
#include <algorithm>

#define CHECK_CUDA(cmd) do { \
    cudaError_t e = (cmd); \
    if (e != cudaSuccess) { \
        fprintf(stderr, "CUDA error %s:%d: %s\n", __FILE__, __LINE__, cudaGetErrorString(e)); \
        std::exit(EXIT_FAILURE); \
    } \
} while (0)

#define CHECK_CUFFT(cmd) do { \
    cufftResult e = (cmd); \
    if (e != CUFFT_SUCCESS) { \
        fprintf(stderr, "CUFFT error %s:%d: %d\n", __FILE__, __LINE__, static_cast<int>(e)); \
        std::exit(EXIT_FAILURE); \
    } \
} while (0)

struct Options {
    int pow_two = 12;          // FFT size = 2^pow_two
    int total_ffts = 1024;     // total number of FFTs
    int batch_size = 32;       // FFTs per batch
    int input_bits = 16;       // 8, 16, or 32 (32 means float)
    int output_bits = 32;      // 16 or 32
    bool use_pinned = true;    // pin host buffers
};

__global__ void convert_int8_to_float(const int8_t* src, float* dst, int n) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < n) {
        dst[idx] = static_cast<float>(src[idx]);
    }
}

__global__ void convert_int16_to_float(const int16_t* src, float* dst, int n) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < n) {
        dst[idx] = static_cast<float>(src[idx]);
    }
}

__global__ void convert_float_to_float(const float* src, float* dst, int n) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < n) {
        dst[idx] = src[idx];
    }
}

__global__ void convert_cfloat_to_int16(const cufftComplex* src, int16_t* dst, int n) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < n) {
        // Pack real then imag interleaved
        float val = src[idx].x; // only real part stored for simplicity
        val = fmaxf(fminf(val, 32767.0f), -32768.0f);
        dst[idx] = static_cast<int16_t>(val);
    }
}

void parse_args(int argc, char** argv, Options& opt) {
    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        auto take_int = [&](int& target) {
            if (i + 1 >= argc) throw std::runtime_error("Missing value for " + a);
            target = std::stoi(argv[++i]);
        };
        if (a == "-p" || a == "--pow") {
            take_int(opt.pow_two);
        } else if (a == "-n" || a == "--total") {
            take_int(opt.total_ffts);
        } else if (a == "-b" || a == "--batch") {
            take_int(opt.batch_size);
        } else if (a == "-i" || a == "--in-bits") {
            take_int(opt.input_bits);
        } else if (a == "-o" || a == "--out-bits") {
            take_int(opt.output_bits);
        } else if (a == "--pinned") {
            opt.use_pinned = true;
        } else if (a == "--no-pinned") {
            opt.use_pinned = false;
        } else if (a == "-h" || a == "--help") {
            std::printf("Usage: %s [options]\n", argv[0]);
            std::printf("  -p, --pow <10-22>        radix-2 exponent (FFT size = 2^p)\n");
            std::printf("  -n, --total <int>        total FFTs to run (default 1024)\n");
            std::printf("  -b, --batch <int>        batch size (default 32)\n");
            std::printf("  -i, --in-bits <8|16|32>  input bit depth (32 uses float)\n");
            std::printf("  -o, --out-bits <16|32>   output bit depth (32 uses float complex)\n");
            std::printf("      --pinned/--no-pinned use pinned host memory (default on)\n");
            std::exit(EXIT_SUCCESS);
        } else {
            throw std::runtime_error("Unknown argument: " + a);
        }
    }
}

void validate(const Options& opt) {
    if (opt.pow_two < 10 || opt.pow_two > 22) {
        throw std::runtime_error("pow must be between 10 and 22");
    }
    if (opt.total_ffts <= 0 || opt.batch_size <= 0) {
        throw std::runtime_error("total and batch must be positive");
    }
    if (opt.total_ffts % opt.batch_size != 0) {
        throw std::runtime_error("total FFTs must be a multiple of batch size for this simple benchmark");
    }
    if (!(opt.input_bits == 8 || opt.input_bits == 16 || opt.input_bits == 32)) {
        throw std::runtime_error("input bits must be 8, 16, or 32");
    }
    if (!(opt.output_bits == 16 || opt.output_bits == 32)) {
        throw std::runtime_error("output bits must be 16 or 32");
    }
}

int main(int argc, char** argv) {
    Options opt;
    try {
        parse_args(argc, argv, opt);
        validate(opt);
    } catch (const std::exception& e) {
        std::fprintf(stderr, "Argument error: %s\n", e.what());
        return EXIT_FAILURE;
    }

    const int fft_size = 1 << opt.pow_two;
    const int output_len = fft_size / 2 + 1; // R2C output
    const int batches = opt.total_ffts / opt.batch_size;

    std::printf("FFT size: %d (2^%d)\n", fft_size, opt.pow_two);
    std::printf("Total FFTs: %d, batch size: %d, batches: %d\n", opt.total_ffts, opt.batch_size, batches);
    std::printf("Input bits: %d, Output bits: %d\n", opt.input_bits, opt.output_bits);
    std::printf("Pinned host memory: %s\n", opt.use_pinned ? "yes" : "no");

    const size_t elems_per_batch = static_cast<size_t>(opt.batch_size) * fft_size;
    const int sample_bytes = (opt.input_bits == 8) ? static_cast<int>(sizeof(int8_t))
                          : (opt.input_bits == 16) ? static_cast<int>(sizeof(int16_t))
                          : static_cast<int>(sizeof(float));
    const size_t input_bytes = elems_per_batch * static_cast<size_t>(sample_bytes);

    // Host buffers
    void* h_input = nullptr;
    if (opt.use_pinned) {
        CHECK_CUDA(cudaMallocHost(&h_input, input_bytes));
    } else {
        h_input = std::malloc(input_bytes);
        if (!h_input) {
            std::fprintf(stderr, "Failed to allocate host input\n");
            return EXIT_FAILURE;
        }
    }

    // Fill host buffer with random data once; reused per batch to avoid CPU overhead.
    {
        std::mt19937 rng(42);
        if (opt.input_bits == 8) {
            std::uniform_int_distribution<int> dist(-128, 127);
            int8_t* p = static_cast<int8_t*>(h_input);
            for (size_t i = 0; i < elems_per_batch; ++i) p[i] = static_cast<int8_t>(dist(rng));
        } else if (opt.input_bits == 16) {
            std::uniform_int_distribution<int> dist(-32768, 32767);
            int16_t* p = static_cast<int16_t*>(h_input);
            for (size_t i = 0; i < elems_per_batch; ++i) p[i] = static_cast<int16_t>(dist(rng));
        } else {
            std::uniform_real_distribution<float> dist(-1.0f, 1.0f);
            float* p = static_cast<float*>(h_input);
            for (size_t i = 0; i < elems_per_batch; ++i) p[i] = dist(rng);
        }
    }

    // Device buffers
    void* d_raw = nullptr; // raw input
    float* d_input = nullptr; // float input for FFT
    cufftComplex* d_output = nullptr; // float complex output
    int16_t* d_output16 = nullptr; // optional int16 output

    CHECK_CUDA(cudaMalloc(&d_raw, input_bytes));
    CHECK_CUDA(cudaMalloc(&d_input, elems_per_batch * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&d_output, static_cast<size_t>(opt.batch_size) * output_len * sizeof(cufftComplex)));
    if (opt.output_bits == 16) {
        CHECK_CUDA(cudaMalloc(&d_output16, static_cast<size_t>(opt.batch_size) * output_len * sizeof(int16_t)));
    }

    // cuFFT plan
    cufftHandle plan;
    int n[1] = {fft_size};
    int inembed[1] = {fft_size};
    int istride = 1;
    int idist = fft_size;
    int onembed[1] = {output_len};
    int ostride = 1;
    int odist = output_len;
    CHECK_CUFFT(cufftPlanMany(&plan, 1, n, inembed, istride, idist, onembed, ostride, odist, CUFFT_R2C, opt.batch_size));

    cudaStream_t stream;
    CHECK_CUDA(cudaStreamCreate(&stream));
    CHECK_CUFFT(cufftSetStream(plan, stream));

    cudaEvent_t start_copy, end_copy, start_compute, end_compute;
    CHECK_CUDA(cudaEventCreate(&start_copy));
    CHECK_CUDA(cudaEventCreate(&end_copy));
    CHECK_CUDA(cudaEventCreate(&start_compute));
    CHECK_CUDA(cudaEventCreate(&end_compute));

    float total_copy_ms = 0.0f;
    float total_compute_ms = 0.0f;

    const int threads = 256;
    const int blocks_raw = static_cast<int>((elems_per_batch + threads - 1) / threads);
    const int blocks_out = static_cast<int>((static_cast<size_t>(opt.batch_size) * output_len + threads - 1) / threads);

    for (int b = 0; b < batches; ++b) {
        CHECK_CUDA(cudaEventRecord(start_copy, stream));
        CHECK_CUDA(cudaMemcpyAsync(d_raw, h_input, input_bytes, cudaMemcpyHostToDevice, stream));
        CHECK_CUDA(cudaEventRecord(end_copy, stream));

        CHECK_CUDA(cudaEventRecord(start_compute, stream));
        if (opt.input_bits == 8) {
            convert_int8_to_float<<<blocks_raw, threads, 0, stream>>>(static_cast<int8_t*>(d_raw), d_input, static_cast<int>(elems_per_batch));
        } else if (opt.input_bits == 16) {
            convert_int16_to_float<<<blocks_raw, threads, 0, stream>>>(static_cast<int16_t*>(d_raw), d_input, static_cast<int>(elems_per_batch));
        } else {
            convert_float_to_float<<<blocks_raw, threads, 0, stream>>>(static_cast<float*>(d_raw), d_input, static_cast<int>(elems_per_batch));
        }

        CHECK_CUFFT(cufftExecR2C(plan, d_input, d_output));

        if (opt.output_bits == 16) {
            convert_cfloat_to_int16<<<blocks_out, threads, 0, stream>>>(d_output, d_output16, static_cast<int>(static_cast<size_t>(opt.batch_size) * output_len));
        }
        CHECK_CUDA(cudaEventRecord(end_compute, stream));

        CHECK_CUDA(cudaEventSynchronize(end_compute));

        float copy_ms = 0.0f, compute_ms = 0.0f;
        CHECK_CUDA(cudaEventElapsedTime(&copy_ms, start_copy, end_copy));
        CHECK_CUDA(cudaEventElapsedTime(&compute_ms, start_compute, end_compute));
        total_copy_ms += copy_ms;
        total_compute_ms += compute_ms;
    }

    CHECK_CUDA(cudaStreamSynchronize(stream));

    const double samples_total = static_cast<double>(opt.total_ffts) * fft_size;
    const double total_time_s = (total_copy_ms + total_compute_ms) / 1000.0;
    const double copy_time_s = total_copy_ms / 1000.0;
    const double throughput_msps = samples_total / (total_time_s * 1e6);
    const double memory_throughput_msps = (copy_time_s > 0.0) ? (samples_total / (copy_time_s * 1e6)) : 0.0;

    std::printf("\nResults:\n");
    std::printf("  Total copy time:   %.3f ms\n", total_copy_ms);
    std::printf("  Total compute time: %.3f ms (includes input convert, FFT, and optional output convert)\n", total_compute_ms);
    std::printf("  Overall time:      %.3f ms\n", total_copy_ms + total_compute_ms);
    std::printf("  Memory throughput: %.2f Msamples/s (ignoring compute time)\n", memory_throughput_msps);
    std::printf("  Throughput:        %.2f Msamples/s\n", throughput_msps);

    // Cleanup
    CHECK_CUFFT(cufftDestroy(plan));
    CHECK_CUDA(cudaFree(d_raw));
    CHECK_CUDA(cudaFree(d_input));
    CHECK_CUDA(cudaFree(d_output));
    if (d_output16) CHECK_CUDA(cudaFree(d_output16));
    CHECK_CUDA(cudaStreamDestroy(stream));
    CHECK_CUDA(cudaEventDestroy(start_copy));
    CHECK_CUDA(cudaEventDestroy(end_copy));
    CHECK_CUDA(cudaEventDestroy(start_compute));
    CHECK_CUDA(cudaEventDestroy(end_compute));
    if (opt.use_pinned) {
        CHECK_CUDA(cudaFreeHost(h_input));
    } else {
        std::free(h_input);
    }
    return EXIT_SUCCESS;
}

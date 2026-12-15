// Transfers of the irregular coefficient matrix for host-backed polar layers.
// The two device tiles are taken from the existing Gram workspace. Only two
// tiles of host memory are pinned, independently of the number of columns.
// Included by chart_cuda.inc inside the solver's anonymous namespace.
struct ChartTransfers {
    struct Slot {
        float *pinned = nullptr;
        cudaStream_t stream = nullptr;
        cudaEvent_t ready = nullptr, computed = nullptr;
        float *output = nullptr;
        size_t count = 0;

        void release() {
            if (stream) cudaStreamSynchronize(stream);
            if (pinned) cudaFreeHost(pinned);
            if (ready) cudaEventDestroy(ready);
            if (computed) cudaEventDestroy(computed);
            if (stream) cudaStreamDestroy(stream);
            *this = Slot{};
        }
        // Split large copies across host threads. No host thread touches
        // a staging tile until its previous D2H has completed.
        static void copy(float *dst, const float *src, size_t count) {
            constexpr size_t chunk = 256 * 1024;
#pragma omp parallel for schedule(static) if(count >= 4*chunk)
            for (size_t i = 0; i < count; i += chunk)
                std::copy_n(src+i, std::min(chunk,count-i), dst+i);
        }
        void drain() {
            if (!output) return;
            CHECK(cudaStreamSynchronize(stream));
            copy(output, pinned, count);
            output = nullptr;
        }
        void upload(float *device, float *host, size_t entries) {
            drain();
            count = entries;
            output = host;
            copy(pinned, host, count);
            CHECK(cudaMemcpyAsync(device,pinned,count*sizeof(float),cudaMemcpyHostToDevice,stream));
            CHECK(cudaEventRecord(ready,stream));
            CHECK(cudaStreamWaitEvent(nullptr,ready,0));
        }
        void download(const float *device) {
            CHECK(cudaEventRecord(computed,nullptr));
            CHECK(cudaStreamWaitEvent(stream,computed,0));
            CHECK(cudaMemcpyAsync(pinned,device,count*sizeof(float),cudaMemcpyDeviceToHost,stream));
        }
    };
    Slot slots[2];
    size_t capacity = 0;
    bool disabled = false;

    ChartTransfers() = default;
    ChartTransfers(const ChartTransfers &) = delete;
    ChartTransfers &operator=(const ChartTransfers &) = delete;
    ~ChartTransfers() { release(); }

    void release() {
        for (auto &slot : slots) slot.release();
        capacity = 0;
    }
    bool prepare(size_t entries) {
        if (disabled || !entries || entries > (size_t(1)<<30)/sizeof(float)) return false;
        if (capacity >= entries) return true;
        release();
        for (auto &slot : slots) {
            const cudaError_t err = cudaMallocHost(reinterpret_cast<void**>(&slot.pinned), entries*sizeof(float));
            if (err == cudaErrorMemoryAllocation) {
                cudaGetLastError();
                release();
                disabled = true;
                std::fprintf(stderr,"chart pinned allocation unavailable, using synchronous transfers\n");
                return false;
            }
            CHECK(err);
            CHECK(cudaStreamCreateWithFlags(&slot.stream,cudaStreamNonBlocking));
            CHECK(cudaEventCreateWithFlags(&slot.ready,cudaEventDisableTiming));
            CHECK(cudaEventCreateWithFlags(&slot.computed,cudaEventDisableTiming));
        }
        capacity = entries;
        return true;
    }
    void begin() {
        // The radial LU scratch has just become our device tiles. Neither
        // nonblocking stream can use it before the last default-stream user.
        for (auto &slot : slots) {
            CHECK(cudaEventRecord(slot.computed,nullptr));
            CHECK(cudaStreamWaitEvent(slot.stream,slot.computed,0));
        }
    }
    void finish(int tiles) {
        slots[tiles&1].drain();
        slots[(tiles+1)&1].drain();
    }
};

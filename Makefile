CXX ?= g++
NVCC ?= nvcc
CUDA ?= 1
ARCH ?= sm_86
CXXFLAGS ?= -O3 -march=native
# Prefer a system LP64 BLAS. Some workstations only have the SciPy wheel BLAS.
ifeq ($(origin OPENBLAS),undefined)
OPENBLAS := $(shell pkg-config --libs openblas 2>/dev/null)
ifeq ($(strip $(OPENBLAS)),)
SCIPY_LIB := $(shell python3 -c "import pathlib,scipy; p=pathlib.Path(scipy.__file__).resolve().parents[1]/'scipy.libs'; print(next(p.glob('libscipy_openblas-*.so'),''))" 2>/dev/null)
ifneq ($(strip $(SCIPY_LIB)),)
OPENBLAS := $(SCIPY_LIB) -Wl,-rpath,$(dir $(SCIPY_LIB))
BLAS_CPPFLAGS := -DSCIPY_BLAS
else
OPENBLAS := -lopenblas
endif
endif
endif
COMMON = $(CXXFLAGS) -std=c++17 -fopenmp $(BLAS_CPPFLAGS)
BUILD = build
MSTM = third_party/mstm
HEADERS = src/special.hpp src/standing.hpp src/dense.hpp
CORE = src/hex.cpp src/dense.cpp

.PHONY: all check check-cuda
all: $(BUILD)/compact_so3 $(BUILD)/iitm_hex_cpu $(if $(filter 1,$(CUDA)),$(BUILD)/iitm_hex_cuda)

$(BUILD):
	mkdir -p $@

$(BUILD)/compact_so3: $(MSTM)/so3_recurrences.f90 $(MSTM)/so3_average.f90 src/compact_so3.f90 | $(BUILD)
	gfortran -O3 -march=native -fopenmp -cpp -DIITM_BLAS_SO3 $(BLAS_CPPFLAGS) -ffree-line-length-none -J$(BUILD) $^ $(OPENBLAS) -o $@

$(BUILD)/iitm_hex_cpu: $(CORE) $(HEADERS) | $(BUILD)
	$(CXX) $(COMMON) $(CORE) $(OPENBLAS) -o $@

$(BUILD)/iitm_hex_cuda: $(CORE) $(HEADERS) src/fast_cuda.hpp $(BUILD)/dense_cuda.o | $(BUILD)
	$(CXX) $(COMMON) -DWITH_CUDA $(CORE) $(BUILD)/dense_cuda.o $(OPENBLAS) -lcusolver -lcublas -lcudart -o $@

$(BUILD)/dense_cuda.o: src/dense_cuda.cu src/fast_cuda.hpp src/dense.hpp | $(BUILD)
	$(NVCC) -O3 -Xcompiler=-fopenmp -std=c++17 -arch=$(ARCH) -c $< -o $@

check: $(BUILD)/iitm_hex_cpu $(BUILD)/compact_so3
	OPENBLAS_NUM_THREADS=1 IITM_TEST_BIN="$(abspath $(BUILD))" python3 tests/check.py

check-cuda: $(BUILD)/iitm_hex_cuda
	OPENBLAS_NUM_THREADS=1 IITM_TEST_BIN="$(abspath $(BUILD))" python3 tests/check.py --cuda

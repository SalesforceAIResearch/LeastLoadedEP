CUDA_HOME ?= /usr/local/cuda
NVCC ?= $(shell command -v nvcc 2>/dev/null || echo $(CUDA_HOME)/bin/nvcc)
CUDA_ARCH ?= sm_70

CXX_HOST ?= $(shell if command -v g++-14 >/dev/null 2>&1; then echo g++-14; elif command -v g++-13 >/dev/null 2>&1; then echo g++-13; else echo g++; fi)
NVCC_FLAGS := -O3 -arch=$(CUDA_ARCH) -ccbin $(CXX_HOST) --compiler-options -fPIC

TARGET := libllep_inference.so

.PHONY: all clean

all: $(TARGET)

$(TARGET): llep_inference_kernels.cu
	$(NVCC) $(NVCC_FLAGS) -shared $< -o $@

clean:
	rm -f $(TARGET) *.o

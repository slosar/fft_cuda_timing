# Simple makefile for the cuFFT streaming benchmark
NVCC ?= nvcc
TARGET ?= fft_benchmark
SRCS := main.cu
NVCCFLAGS ?= -O3 -lineinfo
LDFLAGS ?= -lcufft

all: $(TARGET)

$(TARGET): $(SRCS)
	$(NVCC) $(NVCCFLAGS) $(SRCS) -o $@ $(LDFLAGS)

clean:
	rm -f $(TARGET)

.PHONY: all clean

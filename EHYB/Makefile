# EHYB Core Library Makefile
# Builds all EHYB GPU kernel objects (.o) for use by simulation Makefiles
#
# Usage: make        - build all EHYB objects
#        make clean - remove all build artifacts
#
# Note: Set CUDA_HOME to your CUDA installation directory.
#       Edit arch_config.h to match your GPU architecture before building.

CUDA_HOME ?= /usr/local/cuda
NVCC      = $(CUDA_HOME)/bin/nvcc

# Multi-architecture support — add your GPU's sm_XX here.
# Common values:
#   A100 (Ampere)      : sm_80
#   RTX 4090 / L40     : sm_89
#   RTX 6000 Ada       : sm_89
#   H100 / H200        : sm_90
#   V100 (Volta)       : sm_70
CUFLAGS = -O3 -Xcompiler -fopenmp \
          -I$(CUDA_HOME)/include \
          -I. \
          -gencode arch=compute_80,code=sm_80 \
          -gencode arch=compute_89,code=sm_89 \
          -gencode arch=compute_90,code=sm_90

# Object files
OBJS = kernel.o spmv.o convert.o reordering.o mmio.o gpu_detect.o bicgstab_solver.o

.PHONY: all clean

all: $(OBJS)
	@echo "EHYB library objects built."

kernel.o: kernel.cu kernel.h spmv.h arch_config.h
	$(NVCC) $(CUFLAGS) -c $< -o $@

spmv.o: spmv.cu spmv.h kernel.h
	$(NVCC) $(CUFLAGS) -c $< -o $@

gpu_detect.o: gpu_detect.cu gpu_detect.h
	$(NVCC) $(CUFLAGS) -c $< -o $@

bicgstab_solver.o: bicgstab_solver.cu bicgstab_solver.h kernel.h spmv.h
	$(NVCC) $(CUFLAGS) -c $< -o $@

convert.o: convert.c convert.h spmv.h kernel.h
	$(NVCC) $(CUFLAGS) -x cu -c $< -o $@

reordering.o: reordering.c reordering.h spmv.h
	$(NVCC) $(CUFLAGS) -x cu -c $< -o $@

mmio.o: mmio.c mmio.h
	$(NVCC) $(CUFLAGS) -x cu -c $< -o $@

clean:
	rm -f $(OBJS)

# GPU_testbench Makefile
# Comprehensive SpMV benchmark: EHYB vs all cuSPARSE formats
# Multi-architecture compilation for portability

CUDA_HOME ?= $(HOME)/miniconda3/envs/cuda
CC = gcc
NVCC = $(CUDA_HOME)/bin/nvcc

# Conda-style CUDA installs place headers/libraries under targets/<tuple>/
# and provide no top-level include/ or lib/. Fall back to the top level when
# the targets directory is absent.
CUDA_TARGETS := $(firstword $(wildcard $(CUDA_HOME)/targets/x86_64-linux) $(CUDA_HOME))

# CUDA includes and libraries
CU_INC = -I$(CUDA_TARGETS)/include
CUDA_LIB = -L$(CUDA_TARGETS)/lib -lcublas -lcusparse -lcudart -lcuda

# Compiler flags
# Compile-time hardware presets (override for other GPUs, e.g. for H200:
# make PRESET_SM=132 PRESET_SMEM=$((228*1024)) ...)
PRESET_DEFS := $(if $(PRESET_SM),-DPRESET_SM_COUNT=$(PRESET_SM)) \
               $(if $(PRESET_SMEM),-DPRESET_SHARED_MEM_PER_SM=$(PRESET_SMEM))

CFLAGS = -g -O3 -funroll-loops -fopenmp -I$(CUDA_TARGETS)/include $(PRESET_DEFS)
# Multi-architecture compilation for portability; override ARCH for a
# single-target build, e.g. make ARCH=89 for sm_89 (RTX 6000 Ada).
ARCH ?= 80 89 90
GENCODES := $(foreach a,$(ARCH),-gencode arch=compute_$(a),code=sm_$(a))
CUFLAGS = -O3 -Xcompiler -fopenmp -I$(CUDA_TARGETS)/include $(GENCODES) $(PRESET_DEFS)

# Source files (from EHYB_SPMV_GPU) - compiled with NVCC since they include CUDA headers
EHYB_C_FILES = convert.c mmio.c reordering.c
EHYB_CU_FILES = kernel.cu spmv.cu

# New testbench files
TESTBENCH_C = testbench.c
TESTBENCH_CU = cusparse_spmv.cu gpu_detect.cu

# PCG solver files
PCG_CU = pcg_solver.cu
PCG_C  = pcg_testbench.c

# Library
MTMETIS_LIB = -L. -lmtmetis

# All object files (all compiled with nvcc)
C_OBJECTS  = $(EHYB_C_FILES:.c=.o) $(TESTBENCH_C:.c=.o)
CU_OBJECTS = $(EHYB_CU_FILES:.cu=.o) $(TESTBENCH_CU:.cu=.o)

EHYB_OBJECTS = convert.o mmio.o reordering.o kernel.o spmv.o

# Targets
TARGET     = testbench
PCG_TARGET = pcg_test
R2_TARGET  = r2_bench

.PHONY: all clean copy_files info

all: copy_files $(TARGET) $(PCG_TARGET) $(R2_TARGET)
	@echo ""
	@echo "Build complete. Run with:"
	@echo "  ./testbench -m <matrix_name> -i <iterations>"
	@echo "  ./pcg_test  -m <matrix_name> -i <max_cg_iters> [-t <tol>]"
	@echo "  Matrices should be in ./read/<matrix_name>.mtx"

# Copy required files from EHYB_SPMV_GPU
copy_files:
	@for f in kernel.cu kernel.h spmv.cu spmv.h convert.c convert.h \
	          reordering.c reordering.h mmio.c mmio.h Partition.h \
	          mtmetis.h libmtmetis.a; do \
		if [ ! -f $$f ]; then \
			cp ../EHYB_SPMV_GPU/$$f . 2>/dev/null || true; \
		fi; \
	done

$(TARGET): $(C_OBJECTS) $(CU_OBJECTS)
	$(NVCC) -Xcompiler -fopenmp $^ $(MTMETIS_LIB) $(CUDA_LIB) -o $@

$(PCG_TARGET): $(EHYB_OBJECTS) cusparse_spmv.o gpu_detect.o pcg_solver.o pcg_testbench.o
	$(NVCC) -Xcompiler -fopenmp $^ $(MTMETIS_LIB) $(CUDA_LIB) -o $@

# Standalone SpMV driver (EHYB, its variants, cuSPARSE CSR/COO/SELL; see the top-level README)
$(R2_TARGET): r2_bench.o r2_gx.o convert.o mmio.o reordering.o kernel.o spmv.o gpu_detect.o
	$(NVCC) -Xcompiler -fopenmp $^ $(MTMETIS_LIB) $(CUDA_LIB) -o $@

# PTX capture for the GX kernels (load-instruction comparison)
r2_gx.ptx: r2_gx.cu r2_gx.h arch_config.h spmv.h
	$(NVCC) -O3 -ptx -gencode arch=compute_89,code=compute_89 $(CU_INC) $(PRESET_DEFS) $< -o $@

# Compile all files (C and CUDA) with NVCC for CUDA header compatibility
%.o: %.c
	$(NVCC) $(CUFLAGS) -x cu -c $< -o $@

%.o: %.cu
	$(NVCC) $(CUFLAGS) -c $< -o $@

clean:
	rm -f *.o $(TARGET) $(PCG_TARGET)

# Create read directory for matrices
read:
	mkdir -p read

# Platform info
info:
	@echo "=== Supported GPU Architectures ==="
	@echo "- sm_80:  NVIDIA Ampere (A100)"
	@echo "- sm_89:  NVIDIA Ada Lovelace (RTX 6000 Ada)"
	@echo "- sm_90:  NVIDIA Hopper (H100, H200)"
	@echo ""
	@echo "Binary will auto-select at runtime based on GPU detected."
	@echo ""
	@echo "=== Requirements ==="
	@echo "- CUDA 12.x via conda env 'cuda'"
	@echo "- Matrix files in ./read/<name>.mtx format"
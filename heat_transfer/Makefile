# Phase 6.3 Makefile — End-to-End MFEM + GPU Heat Transfer Simulation
#
# Standalone build: links against ../libmfem.a and ../EHYB/*.o
#
# Prerequisites:
#   1. MFEM headers installed and findable (set MFEM_INC/MFEM_DIR below).
#   2. CUDA installed and nvcc on PATH (set CUDA_HOME below).
#   3. EHYB objects built: cd ../EHYB && make
#
# Build:   make
# Run:     LD_LIBRARY_PATH=$(CUDA_HOME)/lib ./heat3d_gpu -d 1
# Compare: LD_LIBRARY_PATH=$(CUDA_HOME)/lib ./heat3d_gpu -d 1 -c

# --- Configurable paths ---
CUDA_HOME  ?= $(HOME)/miniconda3/envs/cuda
# MFEM bundled in repo root (../mfem-install). Override if using system MFEM.
MFEM_DIR   ?= ../mfem-install
MFEM_INC   = -I$(MFEM_DIR)/include

NVCC       = $(CUDA_HOME)/bin/nvcc
CUDA_LIB   = -L$(CUDA_HOME)/lib -lcublas -lcusparse -lcudart

# Multi-arch GPU support — add your GPU's sm_XX here.
CUFLAGS    = -O3 -Xcompiler -fopenmp \
             -I$(CUDA_HOME)/include \
             -I../EHYB \
             $(MFEM_INC) \
             -gencode arch=compute_80,code=sm_80 \
             -gencode arch=compute_89,code=sm_89 \
             -gencode arch=compute_90,code=sm_90

# EHYB object files (from ../EHYB/Makefile)
EHYB_OBJS  = ../EHYB/kernel.o ../EHYB/spmv.o ../EHYB/convert.o \
             ../EHYB/reordering.o ../EHYB/mmio.o ../EHYB/gpu_detect.o

# MFEM static library (bundled in repo root)
MFEM_LIB   = ../mfem-install/lib/libmfem.a

# mt-metis library
MTMETIS    = -L../EHYB -lmtmetis

TARGET     = heat3d_gpu

.PHONY: all clean check_deps

all: check_deps $(TARGET)
	@echo ""
	@echo "Build complete. Run:"
	@echo "  LD_LIBRARY_PATH=$(CUDA_HOME)/lib ./$(TARGET) -d 1"
	@echo "  LD_LIBRARY_PATH=$(CUDA_HOME)/lib ./$(TARGET) -d 1 -c   # cuSPARSE comparison"

# Verify EHYB objects exist before linking
check_deps:
	@if [ ! -f ../EHYB/kernel.o ]; then \
		echo "Error: EHYB objects not built. Run: cd ../EHYB && make"; \
		exit 1; \
	fi
	@if [ ! -f $(MFEM_LIB) ]; then \
		echo "Error: $(MFEM_LIB) not found. MFEM library should be at ../mfem-install/lib/libmfem.a"; \
		exit 1; \
	fi

$(TARGET): $(TARGET).cu $(EHYB_OBJS)
	$(NVCC) $(CUFLAGS) -Xcompiler -fopenmp $< $(EHYB_OBJS) $(MTMETIS) $(CUDA_LIB) $(MFEM_LIB) -o $@

clean:
	rm -f $(TARGET)

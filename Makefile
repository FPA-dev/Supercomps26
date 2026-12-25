NVCC = nvcc
ARCH = sm_60
HOST_COMP = mpicc
HOST_LINK = mpicxx
NVCCFLAGS = -O3 -std=c++11

.PHONY: all
all: solver_mpi_cuda

solver_mpi_cuda: solver_mpi_cuda.o
	$(NVCC) -arch=$(ARCH) -ccbin=$(HOST_LINK) $< -o $@

solver_mpi_cuda.o: solver_mpi_cuda.cu Makefile
	$(NVCC) $(NVCCFLAGS) -arch=$(ARCH) -ccbin=$(HOST_COMP) \
		-DOMPI_SKIP_MPICXX=1 -DMPICH_SKIP_MPICXX=1 -c $< -o $@
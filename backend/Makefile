CC ?= gcc
NVCC ?= nvcc
CFLAGS = -O3 -Wall -Wextra -fopenmp

omp: main.c
	$(CC) $(CFLAGS) -o rupee_screen main.c -lm

cuda: main.c ../model/cuda_features.cu
	$(NVCC) -Xcompiler -fopenmp -O3 -DUSE_CUDA -o rupee_screen main.c ../model/cuda_features.cu -lm

mpi: main.c ../model/cuda_features.cu
	mpicc $(CFLAGS) -DUSE_MPI -DUSE_CUDA -c main.c -o main.o
	$(NVCC) -Xcompiler -fopenmp -O3 -DUSE_MPI -DUSE_CUDA -c ../model/cuda_features.cu -o cuda_features.o
	mpicc -fopenmp -o rupee_screen main.o cuda_features.o -lcudart -lm

clean:
	rm -f rupee_screen *.o

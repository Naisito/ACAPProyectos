# Makefile — Resolución Ecuación de Laplace
# Versiones: Secuencial, OpenMP y MPI
#
# Uso:
#   make all        → compila las tres versiones
#   make seq        → solo secuencial
#   make omp        → solo OpenMP
#   make mpi        → solo MPI
#   make clean      → elimina binarios y CSVs generados
#   make run_seq    → ejecuta ejemplo secuencial
#   make run_omp    → ejecuta ejemplo OpenMP (4 hilos)
#   make run_mpi    → ejecuta ejemplo MPI (4 procesos)
#   make benchmark_multi → benchmark completo en varias matrices + gráficas

CC      = gcc
MPICC   = mpicc
CFLAGS  = -O2 -Wall -Wextra
LDFLAGS = -lm

# Directorios fuente
SEQ_SRC = sequential/laplace_seq.c
OMP_SRC = openmp/laplace_omp.c
MPI_SRC = mpi/laplace_mpi.c

# Parámetros de ejemplo
ROWS     = 200
COLS     = 200
PREC     = 0.001
TOP      = 100.0
BOTTOM   = 0.0
LEFT     = 0.0
RIGHT    = 0.0
ARGS     = $(ROWS) $(COLS) $(PREC) $(TOP) $(BOTTOM) $(LEFT) $(RIGHT)
NTHREADS = 4
NP       = 4

.PHONY: all seq omp mpi clean run_seq run_omp run_mpi benchmark benchmark_multi

all: seq omp mpi
	@echo ""
	@echo "✓ Compilación completada:"
	@echo "  ./laplace_seq  — versión secuencial"
	@echo "  ./laplace_omp  — versión OpenMP"
	@echo "  ./laplace_mpi  — versión MPI"

seq:
	$(CC) $(CFLAGS) -o laplace_seq $(SEQ_SRC) $(LDFLAGS)
	@echo "✓ laplace_seq compilado"

omp:
	$(CC) $(CFLAGS) -fopenmp -o laplace_omp $(OMP_SRC) $(LDFLAGS)
	@echo "✓ laplace_omp compilado"

mpi:
	$(MPICC) $(CFLAGS) -o laplace_mpi $(MPI_SRC) $(LDFLAGS)
	@echo "✓ laplace_mpi compilado"

run_seq: seq
	@echo "\n--- Ejecutando versión secuencial ---"
	./laplace_seq $(ARGS)

run_omp: omp
	@echo "\n--- Ejecutando versión OpenMP ($(NTHREADS) hilos) ---"
	OMP_NUM_THREADS=$(NTHREADS) ./laplace_omp $(ARGS)

run_mpi: mpi
	@echo "\n--- Ejecutando versión MPI ($(NP) procesos) ---"
	mpirun -np $(NP) ./laplace_mpi $(ARGS)

run_small:
	@echo "\n--- Ejemplo malla pequeña (8x8) para ver la matriz ---"
	./laplace_seq 8 8 0.0001 100.0 0.0 0.0 0.0

benchmark: all
	@echo "\n--- Ejecutando benchmark (una matriz) con script Bash ---"
	bash scripts/benchmark_all.sh --matrices $(ROWS)x$(COLS) --workers 1,2,4,8 --precision $(PREC) --output-prefix benchmark_single --no-build

benchmark_multi: all
	@echo "\n--- Ejecutando benchmark multi-matriz (tiempo + speedup) con script Bash ---"
	bash scripts/benchmark_all.sh --matrices 100x100,200x200,400x400 --workers 1,2,4,8 --precision $(PREC) --output-prefix benchmark_multi --no-build

clean:
	rm -f laplace_seq laplace_omp laplace_mpi
	rm -f *.csv *.png
	@echo "✓ Limpieza completada"

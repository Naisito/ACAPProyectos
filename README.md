# Proyecto Laplace (Secuencial, OpenMP y MPI)

Este proyecto resuelve la ecuación de Laplace 2D en estado estacionario con el método de Jacobi:

```text
T[i][j] = 0.25 * (T[i-1][j] + T[i+1][j] + T[i][j-1] + T[i][j+1])
```

Incluye 3 implementaciones:
- Secuencial (C)
- OpenMP (C)
- MPI (C)

Tambien incluye un benchmark en Bash para comparar tiempos y speedup entre las 3 versiones.

## Estructura

```text
ACAP/
├── Makefile
├── README.md
├── sequential/laplace_seq.c
├── openmp/laplace_omp.c
├── mpi/laplace_mpi.c
├── scripts/benchmark_all.sh
└── run_examples.sh
```

## Requisitos (recomendado: WSL)

- gcc (con OpenMP)
- mpicc / mpirun (OpenMPI o MPICH)
- make
- gnuplot (opcional, para generar PNG de graficas)

Instalacion tipica en Ubuntu/WSL:

```bash
sudo apt-get update
sudo apt-get install -y build-essential openmpi-bin libopenmpi-dev gnuplot
```

## Inicio Rapido

```bash
# 1) Compilar todo
make all

# 2) Ejecutar ejemplo secuencial
./laplace_seq 100 100 0.001 100 0 0 0

# 3) Benchmark de una matriz
make benchmark

# 4) Benchmark multi-matriz (comparativa completa)
make benchmark_multi
```

## Uso de Cada Version

Todas las versiones reciben los mismos parametros:

```text
<filas> <columnas> <precision> <top> <bottom> <left> <right>
```

Ejemplos:

```bash
# Secuencial
./laplace_seq 200 200 0.001 100 0 0 0

# OpenMP
OMP_NUM_THREADS=4 ./laplace_omp 200 200 0.001 100 0 0 0

# MPI
mpirun -np 4 ./laplace_mpi 200 200 0.001 100 0 0 0
```

## Benchmark Comparativo (Tiempo + Speedup)

Script principal:

```bash
bash scripts/benchmark_all.sh
```

Por defecto ejecuta matrices de ejemplo `100x100,200x200,400x400` y workers `1,2,4,8`.

Ejemplos utiles:

```bash
# Una sola matriz
bash scripts/benchmark_all.sh --matrices 500x500 --workers 1,2,4,8 --precision 0.001

# Varias matrices + 2 repeticiones por configuracion
bash scripts/benchmark_all.sh --matrices 100x100,200x200,400x400 --workers 1,2,4,8 --repeats 2

# Usar sin recompilar
bash scripts/benchmark_all.sh --no-build
```

Speedup usado:

```text
Speedup(N) = T_secuencial / T_paralelo(N)
```

## Archivos que Genera el Benchmark

Con `--output-prefix benchmark_multi` (por defecto):

- `benchmark_multi_detailed.csv`: una fila por matriz y worker.
- `benchmark_multi_summary.csv`: mejor tiempo OpenMP/MPI por matriz.
- `benchmark_multi_data/`: datos `.dat` y scripts de gnuplot.
- `benchmark_multi_times.png`: comparativa de tiempos (si hay gnuplot).
- `benchmark_multi_speedup.png`: comparativa de speedup (si hay gnuplot).

## Limpieza

```bash
make clean
```

Elimina binarios y artefactos de benchmark (`.csv`, `.png`).

## Problemas Comunes

1. Error tipo `WinError 193` al ejecutar benchmark.

   Estás intentando correr binarios Linux desde PowerShell. Ejecuta en WSL.

2. No se generan PNG.

   Falta `gnuplot`. Instalar con:

   ```bash
   sudo apt-get install -y gnuplot
   ```

3. Speedup `NaN` en matrices muy pequenas.

   Si el tiempo es `0.0000`, no se puede dividir. Usa matrices mayores (ej. 400x400 o 800x800).

## Verificacion de Consistencia

Puedes comprobar que las 3 versiones convergen a resultados similares:

```bash
./laplace_seq 50 50 0.0001 100 0 0 0
OMP_NUM_THREADS=4 ./laplace_omp 50 50 0.0001 100 0 0 0
mpirun -np 4 ./laplace_mpi 50 50 0.0001 100 0 0 0
```

Cada ejecucion guarda un CSV para comparar resultados.

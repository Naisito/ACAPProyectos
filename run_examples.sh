#!/bin/bash
# run_examples.sh — Ejecuta ejemplos de las tres versiones
# Uso: bash run_examples.sh
# Requiere que los binarios estén ya compilados (make all)

set -e

ROWS=50
COLS=50
PREC=0.0001
TOP=100.0; BOTTOM=0.0; LEFT=0.0; RIGHT=0.0
ARGS="$ROWS $COLS $PREC $TOP $BOTTOM $LEFT $RIGHT"

echo "======================================================"
echo "  Ejemplos de Laplace — malla ${ROWS}x${COLS}"
echo "======================================================"

# ---- Secuencial ----
echo ""
echo ">>> Versión Secuencial <<<"
./laplace_seq $ARGS

# ---- OpenMP ----
echo ""
echo ">>> Versión OpenMP (2 hilos) <<<"
export OMP_NUM_THREADS=2
./laplace_omp $ARGS

echo ""
echo ">>> Versión OpenMP (4 hilos) <<<"
export OMP_NUM_THREADS=4
./laplace_omp $ARGS

# ---- MPI ----
echo ""
echo ">>> Versión MPI (2 procesos) <<<"
mpirun -np 2 ./laplace_mpi $ARGS

echo ""
echo ">>> Versión MPI (4 procesos) <<<"
mpirun -np 4 ./laplace_mpi $ARGS

# ---- Malla 8x8 para ver la matriz completa ----
echo ""
echo "======================================================"
echo "  Malla pequeña 8x8 (muestra la matriz completa)"
echo "======================================================"
./laplace_seq 8 8 0.0001 100 0 0 0

echo ""
echo "======================================================"
echo "  Ejemplo con bordes múltiples (top=100, bottom=50,"
echo "  left=25, right=75)"
echo "======================================================"
./laplace_seq 8 8 0.0001 100 50 25 75

echo ""
echo "✓ Todos los ejemplos ejecutados correctamente."
echo "  Revisa los ficheros CSV generados para comparar resultados."

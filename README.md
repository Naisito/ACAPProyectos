# Resolución de la Ecuación de Laplace — Proyecto de Máster

## Descripción del Problema

La ecuación de Laplace es una ecuación diferencial parcial de la forma:

```
∂²T/∂x² + ∂²T/∂y² = 0
```

En este proyecto se utiliza para calcular la distribución de temperaturas en estado estacionario
dentro de un material cuadrado 2D, dados los valores de temperatura en sus bordes (condiciones de contorno de Dirichlet).

El método numérico empleado es el **método iterativo de Jacobi**, que discretiza el dominio en
una malla de `filas × columnas` puntos y actualiza cada punto interior como el promedio de sus
cuatro vecinos hasta que la solución converge al criterio de precisión indicado:

```
T[i][j] = 0.25 * (T[i-1][j] + T[i+1][j] + T[i][j-1] + T[i][j+1])
```

---

## Estructura del Proyecto

```
laplace/
├── Makefile                      ← Compilación y ejecución de todos los ejemplos
├── README.md                     ← Este fichero
├── sequential/
│   └── laplace_seq.c             ← Versión secuencial
├── openmp/
│   └── laplace_omp.c             ← Versión paralela con OpenMP
├── mpi/
│   └── laplace_mpi.c             ← Versión paralela con MPI
└── scripts/
    └── benchmark_speedup.py      ← Script de benchmark y análisis de speedup
```

---

## Compilación

### Requisitos
- GCC con soporte para OpenMP (`-fopenmp`)
- OpenMPI o MPICH (`mpicc`)
- Python 3 + matplotlib (solo para el benchmark)

### Compilar todo de una vez
```bash
make all
```

### Compilar por separado
```bash
make seq     # solo secuencial
make omp     # solo OpenMP
make mpi     # solo MPI
```

---

## Versión 1 — Secuencial

### Compilación manual
```bash
gcc -O2 -Wall -o laplace_seq sequential/laplace_seq.c -lm
```

### Uso
```
./laplace_seq <filas> <columnas> <precision> <top> <bottom> <left> <right>
```

| Argumento   | Descripción                                      |
|-------------|--------------------------------------------------|
| `filas`     | Número de filas de la malla                      |
| `columnas`  | Número de columnas de la malla                   |
| `precision` | Criterio de convergencia (e.g. `0.0001`)         |
| `top`       | Temperatura del borde superior                   |
| `bottom`    | Temperatura del borde inferior                   |
| `left`      | Temperatura del borde izquierdo                  |
| `right`     | Temperatura del borde derecho                    |

### Ejemplos
```bash
# Malla 100×100, borde superior caliente
./laplace_seq 100 100 0.0001 100.0 0.0 0.0 0.0

# Malla pequeña (muestra la matriz completa)
./laplace_seq 8 8 0.0001 100.0 0.0 0.0 0.0

# Malla grande con baja precisión (más rápido)
./laplace_seq 500 500 0.01 100.0 50.0 25.0 75.0
```

### Salida de ejemplo
```
=== Laplace Secuencial ===
Malla: 100 x 100
Precision: 0.0001
Contornos -> Top:100.00 Bottom:0.00 Left:0.00 Right:0.00

  Iteracion   1000 | max_diff = 0.04832100
  Iteracion   2000 | max_diff = 0.01203450
  ...

=== Resultado ===
Convergencia en 3847 iteraciones
Diferencia final: 0.0000998700
Tiempo de ejecucion: 1.2341 segundos
Temperatura en el centro [50][50]: 25.123456
Resultado guardado en: resultado_seq_100x100.csv
```

---

## Versión 2 — Paralela con OpenMP

### Estrategia de paralelización
- La región paralela cubre el doble bucle `for` sobre los puntos interiores.
- Se utiliza `collapse(2)` para fusionar ambos bucles en uno solo, mejorando el
  balanceo de carga entre hilos.
- La detección de convergencia usa `reduction(max:max_diff)` para combinar de forma
  segura los máximos calculados por cada hilo.

### Compilación manual
```bash
gcc -O2 -fopenmp -Wall -o laplace_omp openmp/laplace_omp.c -lm
```

### Uso
```bash
export OMP_NUM_THREADS=<N>
./laplace_omp <filas> <columnas> <precision> <top> <bottom> <left> <right>
```

### Ejemplos
```bash
export OMP_NUM_THREADS=4
./laplace_omp 100 100 0.0001 100.0 0.0 0.0 0.0

export OMP_NUM_THREADS=8
./laplace_omp 500 500 0.001 100.0 0.0 0.0 0.0

# Sin exportar (usa todos los disponibles)
./laplace_omp 200 200 0.0001 100.0 50.0 25.0 75.0
```

### Directivas OpenMP utilizadas
```c
#pragma omp parallel for collapse(2) reduction(max:max_diff) schedule(static)
for (int i = 1; i < rows - 1; i++) {
    for (int j = 1; j < cols - 1; j++) {
        ...
    }
}
```

---

## Versión 3 — Paralela con MPI

### Estrategia de paralelización (descomposición de dominio)
- El dominio se divide en **bandas horizontales** de filas, una por proceso MPI.
- Cada proceso almacena su subconjunto de filas más dos **filas halo** (ghost rows)
  que contienen las filas vecinas de los procesos adyacentes.
- En cada iteración se realiza un `MPI_Sendrecv` para intercambiar las filas halo
  con los procesos vecinos (arriba y abajo).
- La convergencia global se comprueba con `MPI_Allreduce` (operación `MPI_MAX`).
- El proceso 0 reconstruye la solución completa con `MPI_Gatherv` al finalizar.

### Compilación manual
```bash
mpicc -O2 -Wall -o laplace_mpi mpi/laplace_mpi.c -lm
```

### Uso
```bash
mpirun -np <N> ./laplace_mpi <filas> <columnas> <precision> <top> <bottom> <left> <right>
```

### Ejemplos
```bash
mpirun -np 4  ./laplace_mpi 100 100 0.0001 100.0 0.0 0.0 0.0
mpirun -np 8  ./laplace_mpi 500 500 0.001 100.0 0.0 0.0 0.0
mpirun -np 16 ./laplace_mpi 1000 1000 0.01 100.0 50.0 25.0 75.0
```

### Funciones MPI utilizadas
| Función            | Propósito                                               |
|--------------------|---------------------------------------------------------|
| `MPI_Sendrecv`     | Intercambio de filas halo entre procesos vecinos        |
| `MPI_Allreduce`    | Reducción del error máximo global (criterio convergencia) |
| `MPI_Gather`       | Recoger tamaños locales en proceso 0                    |
| `MPI_Gatherv`      | Recoger los datos de cada proceso en proceso 0          |

---

## Estudio de Speedup

### Ejecutar el benchmark automático
```bash
# Compila todo y lanza el benchmark
make benchmark

# Ejecuta todo seguido con varias matrices de ejemplo
# (tiempos + speedup + gráficas comparativas)
make benchmark_multi

# O directamente desde WSL con parámetros personalizados:
bash scripts/benchmark_all.sh --matrices 500x500 --workers 1,2,4,8 --precision 0.001

# Otro ejemplo con varias matrices:
bash scripts/benchmark_all.sh --matrices 100x100,200x200,400x400 --workers 1,2,4,8 --precision 0.001
```

El script `scripts/benchmark_all.sh` ejecuta las tres versiones para cada matriz
indicada y para los workers configurados, imprime tablas por matriz y genera:
- `benchmark_multi_times.png` — comparativa de tiempos (secuencial vs OpenMP vs MPI)
- `benchmark_multi_speedup.png` — comparativa de speedup (OpenMP y MPI)
- `benchmark_multi_detailed.csv` — detalle por matriz y número de workers
- `benchmark_multi_summary.csv` — mejor configuración por matriz

> Nota: para generar PNG se necesita `gnuplot` en WSL.
> Si no está instalado, se generan los CSV y los `.dat` para graficar después.

### Fórmula del Speedup
```
Speedup(N) = T_secuencial / T_paralelo(N)
```

### Resultados esperados (orientativos, malla 500×500)
| Núcleos | T_seq (s) | T_OMP (s) | Speedup OMP | T_MPI (s) | Speedup MPI |
|---------|-----------|-----------|-------------|-----------|-------------|
| 1       | ~12.5     | ~12.6     | ~1.0×       | ~13.1     | ~1.0×       |
| 2       | —         | ~6.8      | ~1.8×       | ~7.2      | ~1.7×       |
| 4       | —         | ~3.7      | ~3.4×       | ~4.0      | ~3.1×       |
| 8       | —         | ~2.1      | ~6.0×       | ~2.5      | ~5.0×       |
| 16      | —         | ~1.4      | ~9.0×       | ~1.8      | ~7.0×       |

> Los valores exactos dependen del hardware (número de núcleos físicos, caché, NUMA, etc.).
> El speedup real suele ser sublineal por la **ley de Amdahl** y la sobrecarga de comunicaciones.

### Análisis esperado
- **OpenMP** tiende a escalar mejor que MPI en un único nodo (sin latencia de red).
- **MPI** es la opción para clústeres multi-nodo; en un solo nodo sufre la sobrecarga
  del intercambio de mensajes incluso entre procesos locales.
- Ambas versiones deben producir resultados **numéricamente equivalentes** a la versión secuencial.

---

## Verificación de Resultados

Para comprobar que las tres versiones convergen al mismo resultado:
```bash
# Ejecutar las tres con los mismos parámetros
./laplace_seq 50 50 0.0001 100 0 0 0
OMP_NUM_THREADS=4 ./laplace_omp 50 50 0.0001 100 0 0 0
mpirun -np 4 ./laplace_mpi 50 50 0.0001 100 0 0 0

# Comparar los CSVs generados
diff <(sort resultado_seq_50x50.csv) <(sort resultado_omp_50x50_t4.csv)
diff <(sort resultado_seq_50x50.csv) <(sort resultado_mpi_50x50_p4.csv)
```

Las diferencias deben ser mínimas (orden del criterio de convergencia).

---

## Notas sobre la Imagen de Referencia

La imagen proporcionada muestra 15 variantes de la solución de Laplace en una malla cuadrada,
con diferentes configuraciones de condiciones de contorno:
- **Fila 1**: borde superior frío (azul) y resto cálido (rojo/naranja) → gradiente descendente
- **Fila 2**: los cuatro bordes influyen → mancha central más marcada
- **Fila 3**: dos bordes opuestos dominan → patrón de esquinas frías

Estas variantes se pueden reproducir con el programa cambiando los parámetros `top/bottom/left/right`.

---

## Referencia Rápida de Comandos

```bash
# 1. Compilar todo
make all

# 2. Probar con malla pequeña (ver la matriz)
./laplace_seq 8 8 0.0001 100 0 0 0

# 3. Benchmark completo
make benchmark

# 4. Limpiar
make clean
```

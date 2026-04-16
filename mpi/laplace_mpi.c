/*
 * Resolución de la Ecuación de Laplace - Versión Paralela con MPI
 * Método de Jacobi con descomposición por filas (domain decomposition)
 *
 * Compilación: mpicc -O2 -o laplace_mpi laplace_mpi.c -lm
 *
 * Uso:
 *   mpirun -np <N> ./laplace_mpi <filas> <columnas> <precision> <top> <bottom> <left> <right>
 *
 * Ejemplo:
 *   mpirun -np 4 ./laplace_mpi 100 100 0.0001 100.0 0.0 0.0 0.0
 *
 * Estrategia de paralelización:
 *   - El dominio se divide en bandas horizontales (filas).
 *   - Cada proceso MPI gestiona un subconjunto de filas.
 *   - En cada iteración se intercambian las filas "halo" (ghost rows)
 *     entre procesos vecinos mediante MPI_Sendrecv.
 *   - La convergencia global se comprueba con MPI_Allreduce.
 */

#include <stdio.h>
#include <stdlib.h>
#include <math.h>
#include <string.h>
#include <mpi.h>

/* Reserva matriz 2D contigua */
double **alloc_matrix(int rows, int cols) {
    double *data = (double *)malloc(rows * cols * sizeof(double));
    double **mat = (double **)malloc(rows * sizeof(double *));
    if (!data || !mat) { fprintf(stderr, "Error: sin memoria\n"); MPI_Abort(MPI_COMM_WORLD, 1); }
    for (int i = 0; i < rows; i++) mat[i] = data + i * cols;
    return mat;
}

void free_matrix(double **mat) {
    free(mat[0]);
    free(mat);
}

int main(int argc, char *argv[]) {
    MPI_Init(&argc, &argv);

    int rank, size;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &size);

    /* -------- Lectura de argumentos (todos los procesos) -------- */
    if (argc < 8) {
        if (rank == 0) {
            fprintf(stderr,
                "Uso: mpirun -np <N> %s <filas> <columnas> <precision>"
                " <top> <bottom> <left> <right>\n"
                "Ejemplo:\n"
                "  mpirun -np 4 %s 100 100 0.0001 100.0 0.0 0.0 0.0\n",
                argv[0], argv[0]);
        }
        MPI_Finalize();
        return 1;
    }

    int    rows      = atoi(argv[1]);
    int    cols      = atoi(argv[2]);
    double precision = atof(argv[3]);
    double top       = atof(argv[4]);
    double bottom    = atof(argv[5]);
    double left      = atof(argv[6]);
    double right     = atof(argv[7]);

    if (rows < 3 || cols < 3) {
        if (rank == 0) fprintf(stderr, "Error: la malla debe ser al menos 3x3\n");
        MPI_Finalize();
        return 1;
    }

    /* -------- Reparto de filas entre procesos -------- */
    /*
     * Dividimos las filas interiores (rows-2) entre los procesos.
     * Las filas de borde (0 y rows-1) son condiciones de contorno fijas.
     * Cada proceso tiene: local_rows filas propias + 2 filas halo (arriba y abajo).
     */
    int inner_rows   = rows - 2;                     /* filas interiores totales */
    int base_rows    = inner_rows / size;
    int remainder    = inner_rows % size;

    /* Proceso rank gestiona [first_row, last_row] en coordenadas globales (1-based interior) */
    int first_inner  = rank * base_rows + (rank < remainder ? rank : remainder);
    int local_inner  = base_rows + (rank < remainder ? 1 : 0);
    int last_inner   = first_inner + local_inner - 1; /* índice global interior (0-based en inner) */

    /* Convertir a índices globales de la matriz completa (incluyendo bordes) */
    int global_first = first_inner + 1;   /* +1 porque fila 0 es borde */
    int global_last  = last_inner  + 1;

    /* Cada proceso almacena: 1 fila halo superior + local_inner filas + 1 fila halo inferior */
    int local_rows = local_inner + 2;  /* +2 halos */

    if (rank == 0) {
        printf("=== Laplace MPI ===\n");
        printf("Malla: %d x %d\n", rows, cols);
        printf("Precision: %g\n", precision);
        printf("Procesos MPI: %d\n", size);
        printf("Contornos -> Top:%.2f Bottom:%.2f Left:%.2f Right:%.2f\n\n",
               top, bottom, left, right);
    }

    /* -------- Inicialización del subdominio local -------- */
    double **current = alloc_matrix(local_rows, cols);
    double **next    = alloc_matrix(local_rows, cols);

    /* Inicializar interior a 0 */
    for (int i = 0; i < local_rows; i++)
        for (int j = 0; j < cols; j++)
            current[i][j] = next[i][j] = 0.0;

    /* Aplicar condición de contorno superior si soy el proceso 0 */
    if (rank == 0) {
        for (int j = 0; j < cols; j++) current[1][j] = next[1][j] = top;
        /* La fila halo superior (índice 0) también = top (borde real) */
        for (int j = 0; j < cols; j++) current[0][j] = next[0][j] = top;
    }

    /* Aplicar condición de contorno inferior si soy el último proceso */
    if (rank == size - 1) {
        for (int j = 0; j < cols; j++)
            current[local_rows-2][j] = next[local_rows-2][j] = bottom;
        for (int j = 0; j < cols; j++)
            current[local_rows-1][j] = next[local_rows-1][j] = bottom;
    }

    /* Aplicar condiciones de contorno laterales en todas las filas del subdominio */
    for (int i = 0; i < local_rows; i++) {
        current[i][0]      = next[i][0]      = left;
        current[i][cols-1] = next[i][cols-1] = right;
    }

    /* -------- Bucle iterativo de Jacobi -------- */
    double t_start = MPI_Wtime();

    int    iter     = 0;
    double max_diff = 1.0;

    /* Rango de filas interiores locales (sin halos) */
    int row_start = 1;
    int row_end   = local_rows - 2;
    /* Si soy proceso 0, la fila local 1 es borde fijo → empezamos en 2 */
    if (rank == 0)      row_start = 2;
    /* Si soy el último, la fila local_rows-2 es borde fijo → terminamos en local_rows-3 */
    if (rank == size-1) row_end   = local_rows - 3;

    /* Tags para MPI_Sendrecv */
    int TAG_UP   = 10;
    int TAG_DOWN = 20;

    while (max_diff > precision) {
        /* ---- Intercambio de halos ---- */
        /* Enviar mi primera fila interior hacia arriba, recibir halo superior */
        if (rank > 0) {
            MPI_Sendrecv(
                current[row_start], cols, MPI_DOUBLE, rank-1, TAG_UP,
                current[0],         cols, MPI_DOUBLE, rank-1, TAG_DOWN,
                MPI_COMM_WORLD, MPI_STATUS_IGNORE);
        }
        /* Enviar mi última fila interior hacia abajo, recibir halo inferior */
        if (rank < size-1) {
            MPI_Sendrecv(
                current[row_end],         cols, MPI_DOUBLE, rank+1, TAG_DOWN,
                current[local_rows-1],    cols, MPI_DOUBLE, rank+1, TAG_UP,
                MPI_COMM_WORLD, MPI_STATUS_IGNORE);
        }

        /* ---- Cálculo de Jacobi ---- */
        double local_max_diff = 0.0;

        for (int i = row_start; i <= row_end; i++) {
            for (int j = 1; j < cols - 1; j++) {
                next[i][j] = 0.25 * (current[i-1][j] + current[i+1][j] +
                                     current[i][j-1] + current[i][j+1]);
                double diff = fabs(next[i][j] - current[i][j]);
                if (diff > local_max_diff) local_max_diff = diff;
            }
        }

        /* ---- Reducción global del máximo ---- */
        MPI_Allreduce(&local_max_diff, &max_diff, 1, MPI_DOUBLE, MPI_MAX, MPI_COMM_WORLD);

        /* Intercambiar punteros */
        double **tmp = current;
        current = next;
        next = tmp;

        /* Restaurar condiciones de contorno (pueden haberse sobrescrito) */
        if (rank == 0) {
            for (int j = 0; j < cols; j++) current[1][j] = top;
            for (int j = 0; j < cols; j++) current[0][j] = top;
        }
        if (rank == size-1) {
            for (int j = 0; j < cols; j++) current[local_rows-2][j] = bottom;
            for (int j = 0; j < cols; j++) current[local_rows-1][j] = bottom;
        }
        for (int i = 0; i < local_rows; i++) {
            current[i][0]      = left;
            current[i][cols-1] = right;
        }

        iter++;

        if (rank == 0 && iter % 1000 == 0) {
            printf("  Iteracion %6d | max_diff = %.8f\n", iter, max_diff);
        }
    }

    double elapsed = MPI_Wtime() - t_start;

    /* -------- Reconstrucción y salida en proceso 0 -------- */
    if (rank == 0) {
        printf("\n=== Resultado ===\n");
        printf("Convergencia en %d iteraciones\n", iter);
        printf("Diferencia final: %.10f\n", max_diff);
        printf("Tiempo de ejecucion: %.4f segundos (con %d procesos MPI)\n", elapsed, size);
    }

    /* Recopilar en proceso 0 para imprimir temperatura central y CSV */
    /* Reunir número de filas interiores por proceso */
    int *recv_counts = NULL;
    int *displs      = NULL;

    if (rank == 0) {
        recv_counts = (int *)malloc(size * sizeof(int));
        displs      = (int *)malloc(size * sizeof(int));
    }

    MPI_Gather(&local_inner, 1, MPI_INT, recv_counts, 1, MPI_INT, 0, MPI_COMM_WORLD);

    /* Datos locales a enviar: filas interiores propias (sin halos) */
    double *local_data  = current[row_start];  /* datos contiguos en memoria */
    int     local_count = local_inner * cols;

    double *global_data = NULL;
    int    *rcounts_flat = NULL;
    int    *rdisp_flat   = NULL;

    if (rank == 0) {
        global_data  = (double *)malloc(inner_rows * cols * sizeof(double));
        rcounts_flat = (int *)malloc(size * sizeof(int));
        rdisp_flat   = (int *)malloc(size * sizeof(int));
        int offset = 0;
        for (int p = 0; p < size; p++) {
            rcounts_flat[p] = recv_counts[p] * cols;
            rdisp_flat[p]   = offset;
            offset += rcounts_flat[p];
        }
    }

    MPI_Gatherv(local_data, local_count, MPI_DOUBLE,
                global_data, rcounts_flat, rdisp_flat, MPI_DOUBLE,
                0, MPI_COMM_WORLD);

    if (rank == 0) {
        /* Reconstruir la matriz completa */
        double **full = alloc_matrix(rows, cols);
        /* Borde top */
        for (int j = 0; j < cols; j++) full[0][j] = top;
        /* Interior */
        for (int i = 0; i < inner_rows; i++)
            for (int j = 0; j < cols; j++)
                full[i+1][j] = global_data[i * cols + j];
        /* Borde bottom */
        for (int j = 0; j < cols; j++) full[rows-1][j] = bottom;
        /* Bordes laterales */
        for (int i = 0; i < rows; i++) {
            full[i][0]      = left;
            full[i][cols-1] = right;
        }

        printf("Temperatura en el centro [%d][%d]: %.6f\n",
               rows/2, cols/2, full[rows/2][cols/2]);

        if (rows <= 12 && cols <= 12) {
            printf("\nMatriz de temperaturas:\n");
            for (int i = 0; i < rows; i++) {
                for (int j = 0; j < cols; j++) printf("%8.4f ", full[i][j]);
                printf("\n");
            }
        }

        /* Guardar CSV */
        char fname[128];
        snprintf(fname, sizeof(fname), "resultado_mpi_%dx%d_p%d.csv", rows, cols, size);
        FILE *fp = fopen(fname, "w");
        if (fp) {
            for (int i = 0; i < rows; i++) {
                for (int j = 0; j < cols; j++) {
                    if (j > 0) fprintf(fp, ",");
                    fprintf(fp, "%.6f", full[i][j]);
                }
                fprintf(fp, "\n");
            }
            fclose(fp);
            printf("Resultado guardado en: %s\n", fname);
        }

        free_matrix(full);
        free(global_data);
        free(rcounts_flat);
        free(rdisp_flat);
        free(recv_counts);
        free(displs);
    }

    free_matrix(current);
    free_matrix(next);
    MPI_Finalize();
    return 0;
}

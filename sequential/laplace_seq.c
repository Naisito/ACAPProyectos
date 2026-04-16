/*
 * Resolución de la Ecuación de Laplace - Versión Secuencial
 * Método de Jacobi para la resolución iterativa
 *
 * Uso: ./laplace_seq <filas> <columnas> <precision> <top> <bottom> <left> <right>
 *
 * Ejemplo:
 *   ./laplace_seq 100 100 0.0001 100.0 0.0 0.0 0.0
 */

#include <stdio.h>
#include <stdlib.h>
#include <math.h>
#include <time.h>
#include <string.h>

/* Inicializa la matriz con las condiciones de contorno */
void init_matrix(double **matrix, int rows, int cols,
                 double top, double bottom, double left, double right) {
    for (int i = 0; i < rows; i++) {
        for (int j = 0; j < cols; j++) {
            matrix[i][j] = 0.0;
        }
    }
    /* Bordes */
    for (int j = 0; j < cols; j++) {
        matrix[0][j]        = top;
        matrix[rows-1][j]   = bottom;
    }
    for (int i = 0; i < rows; i++) {
        matrix[i][0]        = left;
        matrix[i][cols-1]   = right;
    }
    /* Esquinas: promedio de los dos bordes adyacentes */
    matrix[0][0]           = (top + left)    / 2.0;
    matrix[0][cols-1]      = (top + right)   / 2.0;
    matrix[rows-1][0]      = (bottom + left) / 2.0;
    matrix[rows-1][cols-1] = (bottom + right)/ 2.0;
}

/* Reserva una matriz 2D contigua */
double **alloc_matrix(int rows, int cols) {
    double *data  = (double *)malloc(rows * cols * sizeof(double));
    double **mat  = (double **)malloc(rows * sizeof(double *));
    if (!data || !mat) { fprintf(stderr, "Error: sin memoria\n"); exit(1); }
    for (int i = 0; i < rows; i++) mat[i] = data + i * cols;
    return mat;
}

void free_matrix(double **mat) {
    free(mat[0]);
    free(mat);
}

/* Imprime la matriz (solo para matrices pequeñas) */
void print_matrix(double **mat, int rows, int cols) {
    for (int i = 0; i < rows; i++) {
        for (int j = 0; j < cols; j++) {
            printf("%8.4f ", mat[i][j]);
        }
        printf("\n");
    }
}

int main(int argc, char *argv[]) {
    if (argc < 8) {
        fprintf(stderr,
            "Uso: %s <filas> <columnas> <precision> <top> <bottom> <left> <right>\n"
            "  filas/columnas : tamaño de la malla\n"
            "  precision      : criterio de convergencia (e.g. 0.0001)\n"
            "  top/bottom/left/right : temperaturas de contorno\n"
            "Ejemplo:\n"
            "  %s 100 100 0.0001 100.0 0.0 0.0 0.0\n",
            argv[0], argv[0]);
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
        fprintf(stderr, "Error: la malla debe ser al menos 3x3\n");
        return 1;
    }

    printf("=== Laplace Secuencial ===\n");
    printf("Malla: %d x %d\n", rows, cols);
    printf("Precision: %g\n", precision);
    printf("Contornos -> Top:%.2f Bottom:%.2f Left:%.2f Right:%.2f\n\n",
           top, bottom, left, right);

    double **current = alloc_matrix(rows, cols);
    double **next    = alloc_matrix(rows, cols);

    init_matrix(current, rows, cols, top, bottom, left, right);
    init_matrix(next,    rows, cols, top, bottom, left, right);

    struct timespec t_start, t_end;
    clock_gettime(CLOCK_MONOTONIC, &t_start);

    int    iter     = 0;
    double max_diff = 1.0;

    while (max_diff > precision) {
        max_diff = 0.0;

        /* Iteración de Jacobi: solo puntos interiores */
        for (int i = 1; i < rows - 1; i++) {
            for (int j = 1; j < cols - 1; j++) {
                next[i][j] = 0.25 * (current[i-1][j] + current[i+1][j] +
                                     current[i][j-1] + current[i][j+1]);
                double diff = fabs(next[i][j] - current[i][j]);
                if (diff > max_diff) max_diff = diff;
            }
        }

        /* Intercambiar punteros */
        double **tmp = current;
        current = next;
        next = tmp;

        iter++;

        /* Progreso cada 1000 iteraciones */
        if (iter % 1000 == 0) {
            printf("  Iteracion %6d | max_diff = %.8f\n", iter, max_diff);
        }
    }

    clock_gettime(CLOCK_MONOTONIC, &t_end);
    double elapsed = (t_end.tv_sec - t_start.tv_sec) +
                     (t_end.tv_nsec - t_start.tv_nsec) * 1e-9;

    printf("\n=== Resultado ===\n");
    printf("Convergencia en %d iteraciones\n", iter);
    printf("Diferencia final: %.10f\n", max_diff);
    printf("Tiempo de ejecucion: %.4f segundos\n", elapsed);

    /* Temperatura en el centro */
    printf("Temperatura en el centro [%d][%d]: %.6f\n",
           rows/2, cols/2, current[rows/2][cols/2]);

    /* Imprimir la matriz si es pequeña */
    if (rows <= 12 && cols <= 12) {
        printf("\nMatriz de temperaturas:\n");
        print_matrix(current, rows, cols);
    }

    /* Guardar resultado en fichero CSV */
    char fname[128];
    snprintf(fname, sizeof(fname), "resultado_seq_%dx%d.csv", rows, cols);
    FILE *fp = fopen(fname, "w");
    if (fp) {
        for (int i = 0; i < rows; i++) {
            for (int j = 0; j < cols; j++) {
                if (j > 0) fprintf(fp, ",");
                fprintf(fp, "%.6f", current[i][j]);
            }
            fprintf(fp, "\n");
        }
        fclose(fp);
        printf("Resultado guardado en: %s\n", fname);
    }

    free_matrix(current);
    free_matrix(next);
    return 0;
}

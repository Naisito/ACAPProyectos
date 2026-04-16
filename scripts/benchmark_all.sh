#!/usr/bin/env bash
# Benchmark completo de Laplace (secuencial, OpenMP y MPI) en WSL/Linux.
# Genera comparativas de tiempo y speedup para varias matrices de ejemplo.

set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT_DIR"

MATRICES=("100x100" "200x200" "400x400")
WORKERS=(1 2 4 8)
PRECISION="0.001"
TOP="100.0"
BOTTOM="0.0"
LEFT="0.0"
RIGHT="0.0"
REPEATS=1
MPI_CMD="mpirun"
OUTPUT_PREFIX="benchmark_multi"
DO_BUILD=1

usage() {
    cat <<'EOF'
Uso:
  bash scripts/benchmark_all.sh [opciones]

Opciones:
  --matrices LISTA      Matrices separadas por coma. Ej: 100x100,200x200,400x400
  --workers LISTA       Workers para OpenMP/MPI. Ej: 1,2,4,8
  --precision VALOR     Criterio de convergencia (por defecto: 0.001)
  --top VALOR           Borde superior (por defecto: 100.0)
  --bottom VALOR        Borde inferior (por defecto: 0.0)
  --left VALOR          Borde izquierdo (por defecto: 0.0)
  --right VALOR         Borde derecho (por defecto: 0.0)
  --repeats N           Repeticiones por configuración (se toma el mejor tiempo)
  --mpi-cmd CMD         Comando MPI (por defecto: mpirun)
  --output-prefix PREF  Prefijo para CSV/PNG de salida
  --no-build            No ejecutar make all
  -h, --help            Mostrar ayuda

Salidas:
  <prefijo>_detailed.csv
  <prefijo>_summary.csv
  <prefijo>_times.png
  <prefijo>_speedup.png
  <prefijo>_data/
EOF
}

parse_csv_to_array() {
    local raw="$1"
    local -n out_ref=$2
    IFS=',' read -r -a out_ref <<< "$raw"
}

validate_workers() {
    local w
    for w in "${WORKERS[@]}"; do
        if ! [[ "$w" =~ ^[0-9]+$ ]] || (( w < 1 )); then
            echo "[ERROR] Worker invalido: $w" >&2
            exit 2
        fi
    done
}

validate_matrices() {
    local m rows cols
    for m in "${MATRICES[@]}"; do
        if ! [[ "$m" =~ ^[0-9]+x[0-9]+$ ]]; then
            echo "[ERROR] Matriz invalida: $m (formato esperado: NxM)" >&2
            exit 2
        fi
        rows="${m%x*}"
        cols="${m#*x}"
        if (( rows < 3 || cols < 3 )); then
            echo "[ERROR] Matriz invalida: $m (minimo 3x3)" >&2
            exit 2
        fi
    done
}

while [[ $# -gt 0 ]]; do
    case "$1" in
        --matrices)
            parse_csv_to_array "$2" MATRICES
            shift 2
            ;;
        --workers)
            parse_csv_to_array "$2" WORKERS
            shift 2
            ;;
        --precision)
            PRECISION="$2"
            shift 2
            ;;
        --top)
            TOP="$2"
            shift 2
            ;;
        --bottom)
            BOTTOM="$2"
            shift 2
            ;;
        --left)
            LEFT="$2"
            shift 2
            ;;
        --right)
            RIGHT="$2"
            shift 2
            ;;
        --repeats)
            REPEATS="$2"
            shift 2
            ;;
        --mpi-cmd)
            MPI_CMD="$2"
            shift 2
            ;;
        --output-prefix)
            OUTPUT_PREFIX="$2"
            shift 2
            ;;
        --no-build)
            DO_BUILD=0
            shift
            ;;
        -h|--help)
            usage
            exit 0
            ;;
        *)
            echo "[ERROR] Opcion no reconocida: $1" >&2
            usage
            exit 2
            ;;
    esac
done

if ! [[ "$REPEATS" =~ ^[0-9]+$ ]] || (( REPEATS < 1 )); then
    echo "[ERROR] --repeats debe ser un entero >= 1" >&2
    exit 2
fi

validate_workers
validate_matrices

if (( DO_BUILD == 1 )); then
    echo "Compilando binarios (make all)..."
    make all
fi

for bin in laplace_seq laplace_omp laplace_mpi; do
    if [[ ! -x "./$bin" ]]; then
        echo "[ERROR] No se encontro ejecutable: ./$bin" >&2
        echo "        Ejecuta en WSL: make all" >&2
        exit 2
    fi
done

if ! command -v awk >/dev/null 2>&1; then
    echo "[ERROR] awk es requerido" >&2
    exit 2
fi
if ! command -v sed >/dev/null 2>&1; then
    echo "[ERROR] sed es requerido" >&2
    exit 2
fi

DATA_DIR="${OUTPUT_PREFIX}_data"
DETAILED_CSV="${OUTPUT_PREFIX}_detailed.csv"
SUMMARY_CSV="${OUTPUT_PREFIX}_summary.csv"
TIMES_PNG="${OUTPUT_PREFIX}_times.png"
SPEEDUP_PNG="${OUTPUT_PREFIX}_speedup.png"

mkdir -p "$DATA_DIR"

printf 'matriz,workers,t_seq,t_omp,t_mpi,speedup_omp,speedup_mpi\n' > "$DETAILED_CSV"
printf 'matriz,t_seq,best_omp_workers,best_omp_time,best_omp_speedup,best_mpi_workers,best_mpi_time,best_mpi_speedup\n' > "$SUMMARY_CSV"

parse_time_from_text() {
    sed -nE 's/.*Tiempo de ejecucion:[[:space:]]*([0-9]+([.][0-9]+)?).*/\1/p' | head -n 1
}

is_better_time() {
    local a="$1"
    local b="$2"
    awk -v a="$a" -v b="$b" 'BEGIN { if (a == "NaN" || b == "NaN") exit 1; exit !(a < b) }'
}

calc_speedup() {
    local t_seq="$1"
    local t_par="$2"
    awk -v s="$t_seq" -v p="$t_par" 'BEGIN {
        if (s == "NaN" || p == "NaN" || p <= 0) {
            print "NaN"
        } else {
            printf "%.6f", s / p
        }
    }'
}

run_best_time() {
    local repeats="$1"
    shift

    local best=""
    local rep output status t

    for ((rep = 1; rep <= repeats; rep++)); do
        echo "    Repeticion $rep/$repeats" >&2
        set +e
        output="$("$@" 2>&1)"
        status=$?
        set -e

        if (( status != 0 )); then
            echo "    [WARN] Comando fallo (code=$status)" >&2
            echo "$output" | tail -n 8 >&2
            continue
        fi

        t="$(printf '%s\n' "$output" | parse_time_from_text)"
        if [[ -z "$t" ]]; then
            echo "    [WARN] No se pudo extraer tiempo" >&2
            echo "$output" | tail -n 8 >&2
            continue
        fi

        echo "    -> ${t}s" >&2

        if [[ -z "$best" ]]; then
            best="$t"
        elif is_better_time "$t" "$best"; then
            best="$t"
        fi
    done

    if [[ -z "$best" ]]; then
        echo "NaN"
    else
        echo "$best"
    fi
}

echo "===================================================================="
echo "Benchmark multi-matriz (WSL)"
echo "Matrices: ${MATRICES[*]}"
echo "Workers: ${WORKERS[*]}"
echo "Precision: $PRECISION"
echo "Repeticiones: $REPEATS"
echo "===================================================================="

for matrix in "${MATRICES[@]}"; do
    rows="${matrix%x*}"
    cols="${matrix#*x}"

    times_dat="$DATA_DIR/times_${matrix}.dat"
    speed_dat="$DATA_DIR/speedup_${matrix}.dat"

    printf '# workers t_seq t_omp t_mpi\n' > "$times_dat"
    printf '# workers speedup_omp speedup_mpi\n' > "$speed_dat"

    echo
    echo "--------------------------------------------------------------------"
    echo "Matriz $matrix"
    echo "--------------------------------------------------------------------"

    echo "[Secuencial]"
    echo "  $ ./laplace_seq $rows $cols $PRECISION $TOP $BOTTOM $LEFT $RIGHT"
    t_seq="$(run_best_time "$REPEATS" ./laplace_seq "$rows" "$cols" "$PRECISION" "$TOP" "$BOTTOM" "$LEFT" "$RIGHT")"

    declare -A OMP_TIMES=()
    declare -A MPI_TIMES=()

    for w in "${WORKERS[@]}"; do
        echo
        echo "[OpenMP] workers=$w"
        echo "  $ OMP_NUM_THREADS=$w ./laplace_omp $rows $cols $PRECISION $TOP $BOTTOM $LEFT $RIGHT"
        OMP_TIMES[$w]="$(run_best_time "$REPEATS" env OMP_NUM_THREADS="$w" ./laplace_omp "$rows" "$cols" "$PRECISION" "$TOP" "$BOTTOM" "$LEFT" "$RIGHT")"

        echo
        echo "[MPI] workers=$w"
        echo "  $ $MPI_CMD -np $w ./laplace_mpi $rows $cols $PRECISION $TOP $BOTTOM $LEFT $RIGHT"
        MPI_TIMES[$w]="$(run_best_time "$REPEATS" "$MPI_CMD" -np "$w" ./laplace_mpi "$rows" "$cols" "$PRECISION" "$TOP" "$BOTTOM" "$LEFT" "$RIGHT")"
    done

    echo
    echo "Resumen $matrix"
    printf '%8s | %10s | %10s | %8s | %10s | %8s\n' "workers" "T_seq" "T_omp" "S_omp" "T_mpi" "S_mpi"
    echo "--------------------------------------------------------------------"

    best_omp_w=""
    best_omp_t="NaN"
    best_mpi_w=""
    best_mpi_t="NaN"

    for w in "${WORKERS[@]}"; do
        t_omp="${OMP_TIMES[$w]}"
        t_mpi="${MPI_TIMES[$w]}"
        s_omp="$(calc_speedup "$t_seq" "$t_omp")"
        s_mpi="$(calc_speedup "$t_seq" "$t_mpi")"

        printf '%8s | %10s | %10s | %8s | %10s | %8s\n' "$w" "$t_seq" "$t_omp" "$s_omp" "$t_mpi" "$s_mpi"

        printf '%s,%s,%s,%s,%s,%s,%s\n' "$matrix" "$w" "$t_seq" "$t_omp" "$t_mpi" "$s_omp" "$s_mpi" >> "$DETAILED_CSV"
        printf '%s %s %s %s\n' "$w" "$t_seq" "$t_omp" "$t_mpi" >> "$times_dat"
        printf '%s %s %s\n' "$w" "$s_omp" "$s_mpi" >> "$speed_dat"

        if [[ "$t_omp" != "NaN" ]]; then
            if [[ "$best_omp_t" == "NaN" ]] || is_better_time "$t_omp" "$best_omp_t"; then
                best_omp_t="$t_omp"
                best_omp_w="$w"
            fi
        fi

        if [[ "$t_mpi" != "NaN" ]]; then
            if [[ "$best_mpi_t" == "NaN" ]] || is_better_time "$t_mpi" "$best_mpi_t"; then
                best_mpi_t="$t_mpi"
                best_mpi_w="$w"
            fi
        fi
    done

    best_omp_s="$(calc_speedup "$t_seq" "$best_omp_t")"
    best_mpi_s="$(calc_speedup "$t_seq" "$best_mpi_t")"

    printf '%s,%s,%s,%s,%s,%s,%s,%s\n' \
        "$matrix" "$t_seq" "$best_omp_w" "$best_omp_t" "$best_omp_s" "$best_mpi_w" "$best_mpi_t" "$best_mpi_s" >> "$SUMMARY_CSV"

done

if command -v gnuplot >/dev/null 2>&1; then
    GP_TIMES="$DATA_DIR/plot_times.gp"
    GP_SPEED="$DATA_DIR/plot_speedup.gp"

    plot_width=$((560 * ${#MATRICES[@]}))
    if (( plot_width < 900 )); then
        plot_width=900
    fi

    {
        echo "set terminal pngcairo size ${plot_width},420 enhanced"
        echo "set output '$TIMES_PNG'"
        echo "set multiplot layout 1,${#MATRICES[@]} title 'Comparativa de tiempos - Laplace'"
        for matrix in "${MATRICES[@]}"; do
            cat <<EOF
set title '$matrix'
set xlabel 'Workers'
set ylabel 'Tiempo (s)'
set key top right
set grid
plot '$DATA_DIR/times_${matrix}.dat' using 1:2 with linespoints lw 2 pt 7 lc rgb '#222222' title 'Secuencial', \\
     '$DATA_DIR/times_${matrix}.dat' using 1:3 with linespoints lw 2 pt 5 lc rgb '#e06c00' title 'OpenMP', \\
     '$DATA_DIR/times_${matrix}.dat' using 1:4 with linespoints lw 2 pt 9 lc rgb '#0070c0' title 'MPI'
EOF
        done
        echo "unset multiplot"
    } > "$GP_TIMES"

    {
        echo "set terminal pngcairo size ${plot_width},420 enhanced"
        echo "set output '$SPEEDUP_PNG'"
        echo "set multiplot layout 1,${#MATRICES[@]} title 'Comparativa de speedup - Laplace'"
        for matrix in "${MATRICES[@]}"; do
            cat <<EOF
set title '$matrix'
set xlabel 'Workers'
set ylabel 'Speedup'
set key top left
set grid
plot x with lines dt 2 lw 1 lc rgb '#444444' title 'Ideal', \\
     '$DATA_DIR/speedup_${matrix}.dat' using 1:2 with linespoints lw 2 pt 5 lc rgb '#e06c00' title 'OpenMP', \\
     '$DATA_DIR/speedup_${matrix}.dat' using 1:3 with linespoints lw 2 pt 9 lc rgb '#0070c0' title 'MPI'
EOF
        done
        echo "unset multiplot"
    } > "$GP_SPEED"

    gnuplot "$GP_TIMES"
    gnuplot "$GP_SPEED"

    echo
    echo "Graficas generadas:"
    echo "  $TIMES_PNG"
    echo "  $SPEEDUP_PNG"
else
    echo
    echo "[WARN] gnuplot no esta instalado."
    echo "       Se generaron CSV y .dat, pero no PNG."
    echo "       Instala gnuplot en WSL: sudo apt-get install -y gnuplot"
fi

echo
echo "Benchmark completado."
echo "  CSV detalle : $DETAILED_CSV"
echo "  CSV resumen : $SUMMARY_CSV"
echo "  Datos plot  : $DATA_DIR/"

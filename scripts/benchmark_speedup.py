#!/usr/bin/env python3
"""
benchmark_speedup.py

Ejecuta benchmarks de las tres versiones de Laplace (secuencial, OpenMP y MPI)
para uno o varios tamaños de matriz, y genera:
  - comparativa de tiempos
  - comparativa de speedup
  - CSV detallado por matriz y número de workers
  - CSV resumen con mejor configuración por matriz

Uso rápido (múltiples matrices de ejemplo):
  python3 scripts/benchmark_speedup.py

Uso compatible con versión anterior (una matriz):
  python3 scripts/benchmark_speedup.py 500 500 0.001

Uso avanzado:
  python3 scripts/benchmark_speedup.py \
      --matrices 100x100,200x200,400x400 \
      --workers 1,2,4,8 \
      --precision 0.001 \
      --repeats 2
"""

import argparse
import csv
import math
import os
import re
import shlex
import subprocess
import sys
from typing import Dict, List, Optional, Tuple

TIME_REGEX = re.compile(r"Tiempo de ejecucion:\s*([\d.]+)")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Benchmark multi-matriz para Laplace")

    # Compatibilidad con el uso antiguo: filas columnas precision
    parser.add_argument("rows", nargs="?", type=int, help="Filas (modo compatible)")
    parser.add_argument("cols", nargs="?", type=int, help="Columnas (modo compatible)")
    parser.add_argument("legacy_precision", nargs="?", help="Precisión (modo compatible)")

    parser.add_argument(
        "--matrices",
        default=None,
        help="Lista coma-separada de matrices, ej: 100x100,200x200,400x400",
    )
    parser.add_argument(
        "--workers",
        default="1,2,4,8,16",
        help="Lista de hilos/procesos para OpenMP/MPI, ej: 1,2,4,8",
    )
    parser.add_argument("--precision", default="0.001", help="Criterio de convergencia")
    parser.add_argument("--top", default="100.0", help="Temperatura borde superior")
    parser.add_argument("--bottom", default="0.0", help="Temperatura borde inferior")
    parser.add_argument("--left", default="0.0", help="Temperatura borde izquierdo")
    parser.add_argument("--right", default="0.0", help="Temperatura borde derecho")
    parser.add_argument(
        "--repeats",
        type=int,
        default=1,
        help="Repeticiones por configuración (se usa el mejor tiempo)",
    )
    parser.add_argument(
        "--timeout",
        type=int,
        default=900,
        help="Timeout por ejecución (segundos)",
    )
    parser.add_argument(
        "--mpi-cmd",
        default="mpirun",
        help="Comando MPI (por defecto: mpirun)",
    )
    parser.add_argument(
        "--output-prefix",
        default="benchmark_multi",
        help="Prefijo de ficheros de salida",
    )

    return parser.parse_args()


def parse_workers(raw: str) -> List[int]:
    values = []
    for token in raw.split(","):
        token = token.strip()
        if not token:
            continue
        w = int(token)
        if w < 1:
            raise ValueError("Los workers deben ser >= 1")
        values.append(w)
    if not values:
        raise ValueError("Debes indicar al menos un worker")
    # Eliminar duplicados manteniendo orden
    return list(dict.fromkeys(values))


def parse_matrices(args: argparse.Namespace) -> List[Tuple[int, int]]:
    if args.matrices:
        pairs = []
        for token in args.matrices.split(","):
            token = token.strip().lower()
            if not token:
                continue
            if "x" not in token:
                raise ValueError(f"Formato de matriz inválido: {token}")
            r_str, c_str = token.split("x", 1)
            r = int(r_str)
            c = int(c_str)
            if r < 3 or c < 3:
                raise ValueError(f"La matriz {token} debe ser al menos 3x3")
            pairs.append((r, c))
        if not pairs:
            raise ValueError("No se pudieron parsear matrices")
        return pairs

    # Compatibilidad con script antiguo
    if args.rows is not None and args.cols is not None:
        if args.rows < 3 or args.cols < 3:
            raise ValueError("La matriz debe ser al menos 3x3")
        return [(args.rows, args.cols)]

    # Valores por defecto de ejemplo
    return [(100, 100), (200, 200), (400, 400)]


def resolve_precision(args: argparse.Namespace) -> str:
    if args.legacy_precision is not None:
        return args.legacy_precision
    return args.precision


def parse_time(output: str) -> Optional[float]:
    match = TIME_REGEX.search(output)
    return float(match.group(1)) if match else None


def format_cmd(cmd: List[str]) -> str:
    return " ".join(shlex.quote(part) for part in cmd)


def run_and_extract_time(
    cmd: List[str], env: Optional[Dict[str, str]], timeout_sec: int
) -> Optional[float]:
    print(f"  $ {format_cmd(cmd)}")
    try:
        proc = subprocess.run(
            cmd,
            env=env,
            capture_output=True,
            text=True,
            timeout=timeout_sec,
            check=False,
        )
    except subprocess.TimeoutExpired:
        print(f"    [WARN] Timeout excedido ({timeout_sec}s)")
        return None

    combined = f"{proc.stdout}\n{proc.stderr}"
    elapsed = parse_time(combined)

    if proc.returncode != 0:
        tail = combined[-400:].strip()
        print(f"    [WARN] Salida con error (code={proc.returncode})")
        if tail:
            print(f"    [WARN] Últimas líneas:\n{tail}")
        return None

    if elapsed is None:
        tail = combined[-400:].strip()
        print("    [WARN] No se pudo parsear el tiempo")
        if tail:
            print(f"    [WARN] Últimas líneas:\n{tail}")
        return None

    print(f"    -> {elapsed:.4f}s")
    return elapsed


def run_repeated(
    cmd: List[str], env: Optional[Dict[str, str]], repeats: int, timeout_sec: int
) -> Optional[float]:
    best = None
    for rep in range(1, repeats + 1):
        print(f"    Repeticion {rep}/{repeats}")
        t = run_and_extract_time(cmd, env, timeout_sec)
        if t is not None:
            if best is None or t < best:
                best = t
    return best


def maybe_speedup(t_seq: Optional[float], t_par: Optional[float]) -> Optional[float]:
    if t_seq is None or t_par is None or t_par <= 0:
        return None
    return t_seq / t_par


def save_csv_detailed(path: str, rows: List[Dict[str, object]]) -> None:
    headers = [
        "matriz",
        "workers",
        "t_seq",
        "t_omp",
        "t_mpi",
        "speedup_omp",
        "speedup_mpi",
    ]
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=headers)
        writer.writeheader()
        writer.writerows(rows)


def save_csv_summary(path: str, rows: List[Dict[str, object]]) -> None:
    headers = [
        "matriz",
        "t_seq",
        "best_omp_workers",
        "best_omp_time",
        "best_omp_speedup",
        "best_mpi_workers",
        "best_mpi_time",
        "best_mpi_speedup",
    ]
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=headers)
        writer.writeheader()
        writer.writerows(rows)


def plot_results(
    output_prefix: str,
    workers: List[int],
    matrices: List[Tuple[int, int]],
    all_seq: Dict[str, Optional[float]],
    all_omp: Dict[str, Dict[int, Optional[float]]],
    all_mpi: Dict[str, Dict[int, Optional[float]]],
) -> None:
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        print("\n[INFO] matplotlib no disponible; se omiten gráficas.")
        return

    n = len(matrices)
    fig_w = 6 * n if n <= 3 else 16

    # -------- Gráfica de tiempos --------
    fig_t, axes_t = plt.subplots(1, n, figsize=(fig_w, 4.8), squeeze=False)
    for idx, (r, c) in enumerate(matrices):
        key = f"{r}x{c}"
        ax = axes_t[0][idx]
        t_seq = all_seq.get(key)
        t_omp = [all_omp[key].get(w) for w in workers]
        t_mpi = [all_mpi[key].get(w) for w in workers]

        if t_seq is not None:
            ax.plot(workers, [t_seq] * len(workers), "k--", linewidth=1.5, label="Secuencial")
        ax.plot(
            workers,
            [x if x is not None else math.nan for x in t_omp],
            "o-",
            color="#e06c00",
            linewidth=2,
            label="OpenMP",
        )
        ax.plot(
            workers,
            [x if x is not None else math.nan for x in t_mpi],
            "s-",
            color="#0070c0",
            linewidth=2,
            label="MPI",
        )
        ax.set_title(f"Tiempos {r}x{c}")
        ax.set_xlabel("Workers")
        ax.set_ylabel("Tiempo (s)")
        ax.set_xticks(workers)
        ax.grid(True, alpha=0.3)
        ax.legend()

    fig_t.suptitle("Comparativa de tiempos: Secuencial vs OpenMP vs MPI")
    fig_t.tight_layout()
    times_path = f"{output_prefix}_times.png"
    fig_t.savefig(times_path, dpi=150)
    plt.close(fig_t)

    # -------- Gráfica de speedup --------
    fig_s, axes_s = plt.subplots(1, n, figsize=(fig_w, 4.8), squeeze=False)
    for idx, (r, c) in enumerate(matrices):
        key = f"{r}x{c}"
        ax = axes_s[0][idx]
        t_seq = all_seq.get(key)

        s_omp = [maybe_speedup(t_seq, all_omp[key].get(w)) for w in workers]
        s_mpi = [maybe_speedup(t_seq, all_mpi[key].get(w)) for w in workers]

        ax.plot(workers, workers, "k--", linewidth=1.5, label="Ideal")
        ax.plot(
            workers,
            [x if x is not None else math.nan for x in s_omp],
            "o-",
            color="#e06c00",
            linewidth=2,
            label="OpenMP",
        )
        ax.plot(
            workers,
            [x if x is not None else math.nan for x in s_mpi],
            "s-",
            color="#0070c0",
            linewidth=2,
            label="MPI",
        )
        ax.set_title(f"Speedup {r}x{c}")
        ax.set_xlabel("Workers")
        ax.set_ylabel("Speedup")
        ax.set_xticks(workers)
        ax.grid(True, alpha=0.3)
        ax.legend()

    fig_s.suptitle("Comparativa de speedup respecto a la versión secuencial")
    fig_s.tight_layout()
    speedup_path = f"{output_prefix}_speedup.png"
    fig_s.savefig(speedup_path, dpi=150)
    plt.close(fig_s)

    print(f"\nGraficas generadas: {times_path}, {speedup_path}")


def main() -> int:
    args = parse_args()

    try:
        matrices = parse_matrices(args)
        workers = parse_workers(args.workers)
        precision = resolve_precision(args)
    except ValueError as exc:
        print(f"[ERROR] {exc}")
        return 2

    if args.repeats < 1:
        print("[ERROR] --repeats debe ser >= 1")
        return 2

    timeout_sec = args.timeout
    base_contours = [precision, args.top, args.bottom, args.left, args.right]

    print("=" * 72)
    print("Benchmark multi-matriz Laplace")
    print(f"Matrices: {', '.join(f'{r}x{c}' for r, c in matrices)}")
    print(f"Workers: {workers}")
    print(f"Precision: {precision}")
    print(f"Repeticiones por configuracion: {args.repeats}")
    print("=" * 72)

    all_seq: Dict[str, Optional[float]] = {}
    all_omp: Dict[str, Dict[int, Optional[float]]] = {}
    all_mpi: Dict[str, Dict[int, Optional[float]]] = {}

    detailed_rows: List[Dict[str, object]] = []
    summary_rows: List[Dict[str, object]] = []

    for rows, cols in matrices:
        key = f"{rows}x{cols}"
        print(f"\n{'-' * 72}")
        print(f"Matriz {key}")
        print(f"{'-' * 72}")

        run_args = [str(rows), str(cols), *base_contours]

        # Secuencial
        print("\n[Secuencial]")
        seq_cmd = ["./laplace_seq", *run_args]
        t_seq = run_repeated(seq_cmd, env=None, repeats=args.repeats, timeout_sec=timeout_sec)

        # OpenMP
        print("\n[OpenMP]")
        omp_times: Dict[int, Optional[float]] = {}
        for w in workers:
            print(f"  Workers={w}")
            omp_env = dict(os.environ)
            omp_env["OMP_NUM_THREADS"] = str(w)
            omp_cmd = ["./laplace_omp", *run_args]
            omp_times[w] = run_repeated(
                omp_cmd, env=omp_env, repeats=args.repeats, timeout_sec=timeout_sec
            )

        # MPI
        print("\n[MPI]")
        mpi_times: Dict[int, Optional[float]] = {}
        for w in workers:
            print(f"  Workers={w}")
            mpi_cmd = [args.mpi_cmd, "-np", str(w), "./laplace_mpi", *run_args]
            mpi_times[w] = run_repeated(
                mpi_cmd, env=None, repeats=args.repeats, timeout_sec=timeout_sec
            )

        all_seq[key] = t_seq
        all_omp[key] = omp_times
        all_mpi[key] = mpi_times

        # Tabla consola para esta matriz
        print("\nResumen por workers")
        print(
            f"{'Workers':>8} | {'T_seq(s)':>10} | {'T_omp(s)':>10} | "
            f"{'S_omp':>8} | {'T_mpi(s)':>10} | {'S_mpi':>8}"
        )
        print("-" * 68)

        for w in workers:
            t_omp = omp_times.get(w)
            t_mpi = mpi_times.get(w)
            s_omp = maybe_speedup(t_seq, t_omp)
            s_mpi = maybe_speedup(t_seq, t_mpi)

            seq_str = f"{t_seq:.4f}" if t_seq is not None else "-"
            omp_str = f"{t_omp:.4f}" if t_omp is not None else "-"
            mpi_str = f"{t_mpi:.4f}" if t_mpi is not None else "-"
            so_str = f"{s_omp:.2f}x" if s_omp is not None else "-"
            sm_str = f"{s_mpi:.2f}x" if s_mpi is not None else "-"
            print(f"{w:>8} | {seq_str:>10} | {omp_str:>10} | {so_str:>8} | {mpi_str:>10} | {sm_str:>8}")

            detailed_rows.append(
                {
                    "matriz": key,
                    "workers": w,
                    "t_seq": t_seq if t_seq is not None else "",
                    "t_omp": t_omp if t_omp is not None else "",
                    "t_mpi": t_mpi if t_mpi is not None else "",
                    "speedup_omp": s_omp if s_omp is not None else "",
                    "speedup_mpi": s_mpi if s_mpi is not None else "",
                }
            )

        valid_omp = [(w, t) for w, t in omp_times.items() if t is not None]
        valid_mpi = [(w, t) for w, t in mpi_times.items() if t is not None]

        if valid_omp:
            best_omp_workers, best_omp_time = min(valid_omp, key=lambda x: x[1])
            best_omp_speedup = maybe_speedup(t_seq, best_omp_time)
        else:
            best_omp_workers, best_omp_time, best_omp_speedup = "", "", ""

        if valid_mpi:
            best_mpi_workers, best_mpi_time = min(valid_mpi, key=lambda x: x[1])
            best_mpi_speedup = maybe_speedup(t_seq, best_mpi_time)
        else:
            best_mpi_workers, best_mpi_time, best_mpi_speedup = "", "", ""

        summary_rows.append(
            {
                "matriz": key,
                "t_seq": t_seq if t_seq is not None else "",
                "best_omp_workers": best_omp_workers,
                "best_omp_time": best_omp_time,
                "best_omp_speedup": best_omp_speedup,
                "best_mpi_workers": best_mpi_workers,
                "best_mpi_time": best_mpi_time,
                "best_mpi_speedup": best_mpi_speedup,
            }
        )

    detailed_csv = f"{args.output_prefix}_detailed.csv"
    summary_csv = f"{args.output_prefix}_summary.csv"
    save_csv_detailed(detailed_csv, detailed_rows)
    save_csv_summary(summary_csv, summary_rows)

    plot_results(
        output_prefix=args.output_prefix,
        workers=workers,
        matrices=matrices,
        all_seq=all_seq,
        all_omp=all_omp,
        all_mpi=all_mpi,
    )

    print("\n" + "=" * 72)
    print("Benchmark finalizado")
    print(f"CSV detallado: {detailed_csv}")
    print(f"CSV resumen : {summary_csv}")
    print("=" * 72)
    return 0


if __name__ == "__main__":
    sys.exit(main())

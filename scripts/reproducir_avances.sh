#!/usr/bin/env bash
# Repetir la comparación congelada en nuevas ejecuciones; no cambiar configuraciones.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
: "${PROJECT_PYTHON:?Definir con el intérprete confirmado del proyecto}"

run_stage() {
    local stage_log stage_directory line
    stage_log="$(mktemp)"
    if ! bash scripts/run_registered.sh "$@" 2>&1 | tee "$stage_log" >&2; then
        rm -f -- "$stage_log"
        return 1
    fi
    stage_directory=""
    while IFS= read -r line; do
        case "$line" in
            "Registro técnico: "*) stage_directory="${line#Registro técnico: }" ;;
        esac
    done < "$stage_log"
    rm -f -- "$stage_log"
    [[ -n "$stage_directory" && -d "$stage_directory" ]] || return 1
    printf '%s\n' "$stage_directory"
}

printf '%s\n' 'Replicación del protocolo ya observado: no constituye un nuevo test independiente.' >&2
run_stage experiments/preparar_resnet.py --config configs/sesion02_principal.json >&2
baseline_main="$(run_stage docs/programas/002_baseline.py --config configs/sesion02_principal.json)"
baseline_sensitivity="$(run_stage docs/programas/002_baseline.py --config configs/sesion02_sensibilidad.json)"
resnet_main="$(run_stage docs/programas/003_resnet50.py --config configs/sesion02_principal.json)"
resnet_sensitivity="$(run_stage docs/programas/003_resnet50.py --config configs/sesion02_sensibilidad.json)"
frozen="$(run_stage experiments/congelar_comparacion.py \
    --baseline-main "$baseline_main" --resnet-main "$resnet_main" \
    --baseline-sensitivity "$baseline_sensitivity" --resnet-sensitivity "$resnet_sensitivity" \
    --replication-of artifacts/results/P020_20261013-172533/design.json)"
test_run="$(run_stage experiments/evaluar_test_final.py --design "$frozen/design.json")"
diagnostic_run="$(run_stage experiments/analizar_sobreajuste.py \
    --design "$frozen/design.json" --test "$test_run" --replica-inputs)"
parameters_run="$(run_stage experiments/analizar_sobreajuste.py \
    --design "$frozen/design.json" --test "$test_run" --replica-inputs --parameters-only)"
report_run="$(run_stage experiments/reportar_comparacion.py \
    --design "$frozen/design.json" --test "$test_run" --preserve-report \
    --diagnostic "$diagnostic_run/diagnostico.json" --parameters "$parameters_run/hiperparametros.json")"
printf '%s\n' "Reporte reproducido: $report_run/avances_reproducidos.md" \
    "Métricas y predicciones nuevas: $test_run" "Diseño: $frozen/design.json"

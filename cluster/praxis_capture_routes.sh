#!/usr/bin/env bash
# Source from the shared host-side environment before the original job parses its mode.
# The submitted scripts have different entry points. Only these exact requests collect data.
if [[ ${NNDL_IN_PRAXIS_IMAGE:-0} == 0 ]]; then
    case "${SLURM_JOB_ID:-}/${SLURM_JOB_NAME:-}/${1:-}" in
        14322742/nndl-praxis-pair/record|14325324/nndl-praxis-short-auto/record|14368088/nndl-praxis-runway/eval)
            export NNDL_SOURCE="$NNDL_ROOT/releases/option-b-20261214-r2"
            echo "Praxis $SLURM_JOB_ID runs shared experience collection from $NNDL_SOURCE"
            exec bash "$NNDL_SOURCE/cluster/setup_praxis.sbatch" capture
            ;;
    esac
fi

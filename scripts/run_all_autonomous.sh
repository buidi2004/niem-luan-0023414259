#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT_DIR"

PY_BIN="${PY_BIN:-/tmp/ai_venv/bin/python}"
if [ ! -x "$PY_BIN" ]; then
  PY_BIN="python3"
fi

if [ -f .env ]; then
  set -a
  source .env
  set +a
fi

export PYTHONPATH="${ROOT_DIR}/ai_worker"

echo "=== [Step A] Running pytest anti-leakage & correctness suite ==="
"$PY_BIN" -m pytest ai_worker/tests/test_phase2_pipeline.py -q

echo "=== [Step B] Curating multi-source RS consensus reference dataset ==="
"$PY_BIN" scripts/auto_curate_reference.py

echo "=== [Step C] Running 4-Axis Benchmark Matrix (--mode full-matrix --auto-merge-jm --confirm-gold-once) ==="
"$PY_BIN" scripts/run_benchmark_matrix.py --mode full-matrix --auto-merge-jm --confirm-gold-once

echo "=== [Step D] Building Master Thesis Package ==="
"$PY_BIN" scripts/build_master_thesis.py

echo "=== [Step E] Verifying thesis_package outputs (non-empty, no NaN) ==="
"$PY_BIN" -c "
from pathlib import Path
pkg = Path('data/outputs/thesis_package')
required = [
    pkg / 'LUAN_VAN_THAC_SI_FULL.md',
    pkg / 'references.bib',
]
for f in required:
    assert f.is_file() and f.stat().st_size > 0, f'Missing or empty: {f}'
for f in list((pkg / 'tables').glob('*')) + list((pkg / 'figures').glob('*.png')):
    assert f.stat().st_size > 0, f'Empty artifact: {f}'
md_txt = (pkg / 'LUAN_VAN_THAC_SI_FULL.md').read_text(encoding='utf-8')
assert 'nan' not in md_txt.lower().split(), 'Found NaN in thesis markdown!'
print('STEP_E_VERIFICATION_OK:', len(list(pkg.rglob('*'))), 'files verified')
"

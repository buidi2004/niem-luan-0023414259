#!/usr/bin/env python3
"""Pull canonical 3-season S2/S1 GeoTIFF caches for the Anchor 2026 2023-2026 series."""
from __future__ import annotations

import json
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
AI_WORKER_DIR = ROOT / "ai_worker" if (ROOT / "ai_worker").is_dir() else Path("/app")
for _p in (str(AI_WORKER_DIR), str(ROOT)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from worker.pull_real_gee import pull_three_season_gee


def _pull_year(yr: int):
    t = time.monotonic()
    res = pull_three_season_gee(year=yr)
    return yr, round(time.monotonic() - t, 1), res


def main() -> None:
    years = [int(a) for a in sys.argv[1:]] or [2023, 2024, 2025, 2026]
    cache_dir = Path(os.getenv("DATA_DIR", str(ROOT / "data"))) / "raw" / "cache"
    aoi_path = Path(os.getenv("DATA_DIR", str(ROOT / "data"))) / "tram_chim_aoi.geojson"
    key_path = ROOT / "secrets" / "gee-key.json" if (ROOT / "secrets" / "gee-key.json").is_file() else Path("secrets/gee-key.json")
    t0 = time.monotonic()
    with ProcessPoolExecutor(max_workers=3) as pool:
        results = dict((yr, (sec, res)) for yr, sec, res in pool.map(_pull_year, years))
    for yr in sorted(results):
        sec, res = results[yr]
        print(f"[PULL {yr}] {sec}s | dry={res['files']['s2_dry']['path']} | valid={res['files']['s2_dry'].get('valid_pct_inside_aoi')}%", flush=True)
    manifest_path = cache_dir / "multiyear_manifest.json"
    existing = json.loads(manifest_path.read_text(encoding="utf-8")) if manifest_path.is_file() else {"by_year": {}}
    existing.setdefault("by_year", {}).update({str(yr): results[yr][1] for yr in sorted(results)})
    existing["by_year"] = {k: existing["by_year"][k] for k in sorted(existing["by_year"], key=int)}
    existing["years"] = sorted(int(y) for y in existing["by_year"])
    manifest_path.write_text(json.dumps(existing, indent=2), encoding="utf-8")
    print(f"[MANIFEST] {manifest_path} years={existing['years']} total={round(time.monotonic()-t0,1)}s", flush=True)


if __name__ == "__main__":
    import os
    main()

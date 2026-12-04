# Graph Report - niemluan  (2026-12-04)

## Corpus Check
- Corpus is ~5,189 words - fits in a single context window. You may not need a graph.

## Summary
- 202 nodes · 278 edges · 11 communities (7 shown, 4 thin omitted)
- Extraction: 92% EXTRACTED · 8% INFERRED · 0% AMBIGUOUS · INFERRED: 21 edges (avg confidence: 0.92)
- Token cost: 0 input · 0 output

## Community Hubs (Navigation)
- FastAPI Routes & Schemas
- AI Modeling & Execution Plan
- WebGIS Frontend Dependencies
- PostGIS & Docker Environment
- U-Net Inference & Grid Density
- Docker Compose Services
- GEE Sentinel Pipeline
- Celery Async Worker
- Backend Settings Config

## God Nodes (most connected - your core abstractions)
1. `NLCNPM23CS-28 Execution Plan` - 15 edges
2. `create_prediction_task()` - 9 edges
3. `get_sentinel2_composite()` - 8 edges
4. `get_sentinel1_composite()` - 7 edges
5. `postgres_postgis` - 7 edges
6. `fastapi_app` - 7 edges
7. `SMP U-Net (resnet34/efficientnet-b0, in_channels=6, classes=8)` - 7 edges
8. `retry_with_backoff()` - 6 edges
9. `get_task_status()` - 6 edges
10. `Task` - 6 edges

## Surprising Connections (you probably didn't know these)
- `backend Python Dependencies` --conceptually_related_to--> `FastAPI + Redis + Celery Async Inference Workflow`  [INFERRED]
  backend/requirements.txt → .agents/skills/tram-chim-execution-plan/references/backend_fastapi_celery.md
- `ai_worker Python Dependencies` --conceptually_related_to--> `SMP U-Net (resnet34/efficientnet-b0, in_channels=6, classes=8)`  [INFERRED]
  ai_worker/requirements.txt → .agents/skills/tram-chim-execution-plan/references/ai_modeling_unet_rf.md
- `NLCNPM23CS-28 Monorepo & Docker Quickstart` --conceptually_related_to--> `FastAPI + Redis + Celery Async Inference Workflow`  [INFERRED]
  README.md → .agents/skills/tram-chim-execution-plan/references/backend_fastapi_celery.md
- `ai_worker Python Dependencies` --conceptually_related_to--> `Celery Worker Config (redis://redis:6379/0, bind=True, track_started=True)`  [INFERRED]
  ai_worker/requirements.txt → .agents/skills/tram-chim-execution-plan/references/backend_fastapi_celery.md
- `backend Python Dependencies` --conceptually_related_to--> `AOIQuery Model (Geometry POLYGON srid=4326)`  [INFERRED]
  backend/requirements.txt → .agents/skills/tram-chim-execution-plan/references/database_postgis_geoalchemy.md

## Import Cycles
- None detected.

## Communities (11 total, 4 thin omitted)

### Community 0 - "FastAPI Routes & Schemas"
Cohesion: 0.09
Nodes (8): create_prediction_task(), get_task_status(), PredictRequest, PredictResponse, AOIQuery, Task, get_db(), health_check()

### Community 1 - "AI Modeling & Execution Plan"
Cohesion: 0.08
Nodes (32): Combo Loss (DiceLoss + CrossEntropyLoss ignore_index=0), RandomForestClassifier Baseline (train_rf.py), SentinelDataset (256x256 Patching & Albumentations), SMP U-Net (resnet34/efficientnet-b0, in_channels=6, classes=8), Evaluation Metrics (MulticlassF1Score & MulticlassJaccardIndex), API Endpoints (POST /api/predict, GET /api/tasks/{task_id}), FastAPI + Redis + Celery Async Inference Workflow, Celery Worker Config (redis://redis:6379/0, bind=True, track_started=True) (+24 more)

### Community 2 - "WebGIS Frontend Dependencies"
Cohesion: 0.09
Nodes (30): dependencies, @deck.gl/core@^9.0.0, @deck.gl/layers@^9.0.0, @deck.gl/react@^9.0.0, maplibre-gl@^4.7.0, react@^18.3.1, react-dom@^18.3.1, react-map-gl@^7.1.7 (+22 more)

### Community 3 - "PostGIS & Docker Environment"
Cohesion: 0.10
Nodes (22): POSTGRES_DB, POSTGRES_PASSWORD, POSTGRES_USER, interval, retries, test, timeout, container_name (+14 more)

### Community 4 - "U-Net Inference & Grid Density"
Cohesion: 0.11
Nodes (5): apply_majority_filter(), build_unet_model(), compute_grid_density(), compute_spectral_indices_numpy(), sliding_window_inference()

### Community 5 - "Docker Compose Services"
Cohesion: 0.12
Nodes (21): context, dockerfile, build, container_name, depends_on, env_file, environment, postgres_postgis (+13 more)

### Community 6 - "GEE Sentinel Pipeline"
Cohesion: 0.17
Nodes (6): add_spectral_indices(), get_sentinel1_composite(), get_sentinel2_composite(), init_gee(), mask_s2_clouds_scl(), retry_with_backoff()

## Knowledge Gaps
- **13 isolated node(s):** `Core Spectral & 100x100m Density Formulas (NDVI, NDWI, MNDWI, NDMI)`, `Projection Consistency (EPSG:32648 -> EPSG:4326)`, `GEE Exponential Backoff & Empty Scene Safeguard`, `SentinelDataset (256x256 Patching & Albumentations)`, `RandomForestClassifier Baseline (train_rf.py)` (+8 more)
  These have ≤1 connection - possible missing edges or undocumented components. (Counts symbols only; 82 node(s) total have ≤1 connection when file, concept and rationale nodes are included.)
- **4 thin communities (<3 nodes) omitted from report** — run `graphify query` to explore isolated nodes.

## Suggested Questions
_Questions this graph is uniquely positioned to answer:_

- **Why does `services` connect `PostGIS & Docker Environment` to `Docker Compose Services`?**
  _High betweenness centrality (0.029) - this node is a cross-community bridge._
- **Are the 2 inferred relationships involving `get_sentinel2_composite()` (e.g. with `add_spectral_indices()` and `mask_s2_clouds_scl()`) actually correct?**
  _`get_sentinel2_composite()` has 2 INFERRED edges - model-reasoned connections that need verification._
- **What connects `Core Spectral & 100x100m Density Formulas (NDVI, NDWI, MNDWI, NDMI)`, `Projection Consistency (EPSG:32648 -> EPSG:4326)`, `GEE Exponential Backoff & Empty Scene Safeguard` to the rest of the system?**
  _13 weakly-connected nodes found - possible documentation gaps or missing edges._
- **Should `FastAPI Routes & Schemas` be split into smaller, more focused modules?**
  _Cohesion score 0.08888888888888889 - nodes in this community are weakly interconnected._
- **Should `AI Modeling & Execution Plan` be split into smaller, more focused modules?**
  _Cohesion score 0.08377896613190731 - nodes in this community are weakly interconnected._
- **Should `WebGIS Frontend Dependencies` be split into smaller, more focused modules?**
  _Cohesion score 0.0855614973262032 - nodes in this community are weakly interconnected._
- **Should `PostGIS & Docker Environment` be split into smaller, more focused modules?**
  _Cohesion score 0.10276679841897234 - nodes in this community are weakly interconnected._
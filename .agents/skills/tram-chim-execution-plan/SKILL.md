---
name: tram-chim-execution-plan
description: >-
  Execution plan, architecture, tech stack, spectral formulas, and edge-case
  rules for project NLCNPM23CS-28 (Melaleuca forest land cover & density analysis
  in Tram Chim National Park). Use whenever implementing, debugging, or
  extending the GEE pipeline, AI worker, FastAPI backend, PostGIS schema, or
  WebGIS frontend.
---

# NLCNPM23CS-28 Execution Plan & Engineering Standards

Project: **Phân tích lớp phủ và mật độ rừng tràm tại VQG Tràm Chim**

Follow this decoupled architecture, exact tech stack, mathematical formulas, and
edge-case safeguards across all implementation phases.

## 1. System Architecture (Decoupled)

- **Frontend (`frontend/`)**: Interactive WebGIS (draw AOI polygon, select date range, trigger analysis, render Choropleth density map).
- **Backend (`backend/`)**: FastAPI API Gateway (request validation, task creation, spatial metadata & history in PostgreSQL/PostGIS).
- **AI Worker (`ai_worker/`)**: Celery background worker (GEE data fetching, preprocessing, PyTorch/SMP sliding-window inference, post-processing, 100x100m grid density calculation).
- **Infrastructure**: Redis (Celery broker & result backend) + PostgreSQL/PostGIS (`tasks`, `aoi_queries`).

## 2. Standard Tech Stack

- **Geospatial & GEE**: `earthengine-api` (Service Account auth; cloud masking & compositing MUST run on GEE servers—NEVER download raw `.SAFE` archives locally), `rasterio`, `geopandas`, `shapely`.
- **AI / ML**: `torch`, `segmentation_models_pytorch` (U-Net / DeepLabV3+, `resnet34` or `efficientnet-b0` encoder, `in_channels=6` `[B2, B3, B4, B8, B11, NDVI]`, `classes=8` for 7 classes + background `0`), `scikit-learn` (Random Forest baseline), `torchmetrics` (`MulticlassF1Score`, `MulticlassJaccardIndex` with `ignore_index=0`), `albumentations` (Flip, Rotate; no ColorJitter), `scipy.ndimage` (majority filter). Loss: Dice Loss + Cross-Entropy (`ignore_index=0`).
- **Backend**: `fastapi`, `celery`, `redis`, `sqlalchemy`, `geoalchemy2`, PostgreSQL + PostGIS.
- **Frontend**: React (Vite), `react-map-gl` (`maplibre-gl`) + `deck.gl`.

## 3. Core Mathematical Formulas

Implement on NumPy / PyTorch tensors (with epsilon guard against division by zero):

- **NDVI**: `(B8 - B4) / (B8 + B4)`
- **NDWI**: `(B3 - B8) / (B3 + B8)`
- **MNDWI**: `(B3 - B11) / (B3 + B11)`
- **NDMI**: `(B8 - B11) / (B8 + B11)`
- **Grid Coverage Density (100m x 100m cell)**:
  `(melaleuca_pixels / total_pixels_in_cell) * 100`

## 4. Execution Pipeline (Phases 1–5)

1. **Phase 1 — Infrastructure & DB**: Monorepo (`frontend/`, `backend/`, `ai_worker/`), `docker-compose.yml` (`postgres_postgis`, `redis`, `fastapi_app`, `celery_worker`), SQLAlchemy + GeoAlchemy2 tables (`tasks`, `aoi_queries`, `Geometry('POLYGON', srid=4326)`) per [PostGIS & GeoAlchemy2](./references/database_postgis_geoalchemy.md).
2. **Phase 2 — GEE Data Pipeline**: Service Account auth; input GeoJSON Polygon + time range; filter `COPERNICUS/S2_SR_HARMONIZED` by bbox & date; cloud mask via `SCL` keeping `[4, 5, 6, 11]`; compute `NDVI`, `MNDWI`, `NDMI`; `median()` composite; export `['B2', 'B3', 'B4', 'B8', 'B11', 'NDVI', 'MNDWI']` at `crs='EPSG:32648'`, `scale=10` (COG GeoTIFF). For flood season (Aug–Nov), use `COPERNICUS/S1_GRD` (`IW`, `DESCENDING`, `['VV', 'VH']`, 3x3 focal median speckle filter). See [GEE Data Pipeline Spec](./references/gee-data-pipeline.md) and [GEE Auth & Export Handling](./references/gee_auth_and_export_handling.md).
3. **Phase 3 — AI Modeling & Training**: Rasterize QGIS vector labels (`0..7` class mapping) aligned to reference GeoTIFF (`EPSG:32648`, `scale=10`) per [QGIS Labeling & Rasterize](./references/qgis_labeling_rasterize.md); PyTorch `SentinelDataset` (`256x256` patching + `albumentations`), `RandomForestClassifier` pixel baseline, SMP U-Net (`resnet34`, `in_channels=6`, `classes=8`), Combo Loss (`Dice + CE(ignore_index=0)`), TensorBoard, `.pt`/`.onnx` export per [AI Modeling U-Net & RF](./references/ai_modeling_unet_rf.md), [Docker WSL2 GPU & PyTorch](./references/docker_wsl2_gpu_pytorch.md), and [Advanced GPU Optimization](./references/advanced_gpu_optimization.md).
4. **Phase 4 — Backend AI Integration**: Load weights; **Sliding Window Inference** (e.g., `256x256` patches with overlap/blending); `scipy.ndimage` majority filter to remove salt-and-pepper noise; flood-season phenology post-processing per [Water Level & Phenology](./references/tramchim_water_level_phenology.md); VN-2000 Dong Thap boundary conversion per [VN-2000 CRS](./references/tramchim_vn2000_crs.md) & OSM canal/dyke auxiliary masks per [OSM Infrastructure](./references/tramchim_osm_infrastructure.md); 100x100m grid density calculation & GeoJSON export; Celery task (`bind=True`, `track_started=True`) updating status in Redis/DB per [FastAPI & Celery Async](./references/backend_fastapi_celery.md).
5. **Phase 5 — API & Frontend**: `POST /api/predict` (returns `202 Accepted` + `task_id` immediately), `GET /api/tasks/{task_id}` (status + result GeoJSON/TIFF URL), and Web Mini-QGIS polygon labeling (`POST /api/labels/rasterize`) per [WebGIS MapLibre Frontend](./references/frontend_webgis_maplibre.md) and [Frontend Web Labeling](./references/frontend_web_labeling.md).

## 5. Mandatory Edge-Case & Risk Safeguards

- **Prevent OOM**: Always use **Sliding Window Inference** (`256x256` patches) instead of feeding full-scene rasters into GPU/VRAM.
- **Projection Consistency**: Enforce **`EPSG:32648` (UTM Zone 48N)** across GEE export, AI inference, and 100x100m grid area/density calculations. Reproject final vector/GeoJSON outputs to **`EPSG:4326` (WGS84)** only when returning to the Frontend.
- **GEE Quota & Empty Results**: Wrap all Google Earth Engine API calls with **exponential backoff retry**. Check `collection.size().getInfo() == 0` and prompt to widen `start_date`/`end_date` when no cloud-free scenes are available.

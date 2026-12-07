import argparse
import json
import os
from pathlib import Path
from typing import Dict

import geopandas as gpd
import numpy as np
import pandas as pd
import rasterio
from PIL import Image
from rasterio.features import shapes as raster_shapes
from scipy.ndimage import binary_erosion
from shapely.geometry import Polygon, box, shape

from worker.gee_pipeline import (
    DEFAULT_S2_BANDS,
    aoi_utm_grid,
    download_composite_array,
    get_sentinel2_composite,
    init_gee,
)
from worker.geo_utils import (
    CLASS_MAPPING,
    diagnose_label_spectral_consistency,
    validate_label_vector,
    vector_to_mask,
)
from worker.inference import CLASS_PALETTE_RGBA, DEFAULT_CRS, OUTPUT_CRS

DEFAULT_TRAM_CHIM_AOI = {
    "type": "Polygon",
    "coordinates": [
        [
            [105.48, 10.66],
            [105.62, 10.66],
            [105.62, 10.76],
            [105.48, 10.76],
            [105.48, 10.66],
        ]
    ],
}


def download_tramchim_reference(
    out_tiff: str,
    start_date: str = "2025-01-01",
    end_date: str = "2025-03-31",
    aoi_geojson: str = "",
) -> str:
    """Download a 7-band Sentinel-2 composite GeoTIFF in EPSG:32648 for QGIS labeling."""
    aoi_str = aoi_geojson or json.dumps(DEFAULT_TRAM_CHIM_AOI)
    init_gee()
    composite = get_sentinel2_composite(aoi_str, start_date, end_date)
    minx, maxy, width, height, transform = aoi_utm_grid(aoi_str)
    data = download_composite_array(composite, minx, maxy, width, height, bands=DEFAULT_S2_BANDS)

    out_path = Path(out_tiff)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with rasterio.open(
        out_path,
        "w",
        driver="GTiff",
        height=height,
        width=width,
        count=data.shape[0],
        dtype="float32",
        crs=DEFAULT_CRS,
        transform=transform,
        compress="deflate",
        tiled=True,
        blockxsize=256,
        blockysize=256,
    ) as dst:
        dst.write(data)
        dst.descriptions = tuple(DEFAULT_S2_BANDS)

    return str(out_path)


def write_qgis_label_template(out_geojson: str) -> str:
    """Create a starter EPSG:32648 GeoJSON layer with class_id schema for QGIS digitizing."""
    template = {
        "type": "FeatureCollection",
        "name": "tramchim_labels",
        "crs": {"type": "name", "properties": {"name": "urn:ogc:def:crs:EPSG::32648"}},
        "class_mapping": {str(k): v for k, v in CLASS_MAPPING.items()},
        "features": [],
    }
    out_path = Path(out_geojson)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(template, ensure_ascii=False, indent=2), encoding="utf-8")
    return str(out_path)


def write_qgis_label_gpkg(out_gpkg: str) -> str:
    """Create a typed EPSG:32648 GeoPackage Polygon layer (class_id int32, note text) for QGIS."""
    out_path = Path(out_gpkg)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    gdf = gpd.GeoDataFrame(
        {"class_id": pd.Series(dtype="int32"), "note": pd.Series(dtype="str")},
        geometry=gpd.GeoSeries([], crs=DEFAULT_CRS, name="geometry"),
    )
    gdf.to_file(out_path, driver="GPKG", layer="labels", geometry_type="Polygon")
    qml_path = out_path.with_suffix(".qml")
    write_qgis_label_qml(str(qml_path))
    return str(out_path)


def write_qgis_label_qml(out_qml: str) -> str:
    """Write a QGIS .qml style with ValueMap dropdown (0..7) and matching category colors."""
    palette_hex = {
        0: "#607d8b",
        1: "#1b5e20",
        2: "#8bc34a",
        3: "#cddc39",
        4: "#e91e63",
        5: "#03a9f4",
        6: "#8d6e63",
        7: "#ff9800",
    }
    categories_xml = []
    symbols_xml = []
    value_map_xml = []
    for cid, name in CLASS_MAPPING.items():
        hex_col = palette_hex[cid]
        r, g, b = tuple(int(hex_col[i : i + 2], 16) for i in (1, 3, 5))
        alpha = "90" if cid == 0 else "150"
        categories_xml.append(
            f'      <category value="{cid}" label="{cid} - {name}" symbol="{cid}" render="true"/>'
        )
        symbols_xml.append(
            f'''      <symbol name="{cid}" type="fill" alpha="1">
        <layer class="SimpleFill" enabled="1" pass="0">
          <Option type="Map">
            <Option name="color" type="QString" value="{r},{g},{b},{alpha}"/>
            <Option name="outline_color" type="QString" value="{r},{g},{b},255"/>
            <Option name="outline_width" type="QString" value="0.46"/>
            <Option name="outline_width_unit" type="QString" value="MM"/>
            <Option name="style" type="QString" value="solid"/>
          </Option>
        </layer>
      </symbol>'''
        )
        value_map_xml.append(f'              <Option name="{cid} - {name}" type="QString" value="{cid}"/>')

    qml = f'''<!DOCTYPE qgis PUBLIC 'http://mrcc.com/qgis.dtd' 'SYSTEM'>
<qgis version="3.28" styleCategories="Symbology|Fields|Forms">
  <renderer-v2 type="categorizedSymbol" attr="class_id" forceraster="0">
    <categories>
{chr(10).join(categories_xml)}
    </categories>
    <symbols>
{chr(10).join(symbols_xml)}
    </symbols>
  </renderer-v2>
  <fieldConfiguration>
    <field name="class_id">
      <editWidget type="ValueMap">
        <config>
          <Option type="Map">
            <Option name="map" type="List">
{chr(10).join(f'              <Option type="Map">{chr(10)}  {item}{chr(10)}              </Option>' for item in value_map_xml)}
            </Option>
          </Option>
        </config>
      </editWidget>
    </field>
  </fieldConfiguration>
  <defaults>
    <default field="class_id" expression="1" applyOnUpdate="0"/>
  </defaults>
</qgis>
'''
    out_path = Path(out_qml)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(qml, encoding="utf-8")
    return str(out_path)


def write_false_color_tiff_qml(out_qml: str) -> str:
    """Write QGIS raster .qml displaying Sentinel-2 False Color (B8-B4-B3) on bands 4-3-2."""
    qml = """<!DOCTYPE qgis PUBLIC 'http://mrcc.com/qgis.dtd' 'SYSTEM'>
<qgis version="3.28" styleCategories="Symbology">
  <pipe>
    <rasterrenderer type="multibandcolor" redBand="4" greenBand="3" blueBand="2" opacity="1" alphaBand="-1">
      <rasterTransparency/>
      <redContrastEnhancement>
        <minValue>1100</minValue>
        <maxValue>4860</maxValue>
        <algorithm>StretchToMinimumMaximum</algorithm>
      </redContrastEnhancement>
      <greenContrastEnhancement>
        <minValue>300</minValue>
        <maxValue>1600</maxValue>
        <algorithm>StretchToMinimumMaximum</algorithm>
      </greenContrastEnhancement>
      <blueContrastEnhancement>
        <minValue>400</minValue>
        <maxValue>1450</maxValue>
        <algorithm>StretchToMinimumMaximum</algorithm>
      </blueContrastEnhancement>
    </rasterrenderer>
  </pipe>
</qgis>
"""
    out_path = Path(out_qml)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(qml, encoding="utf-8")
    return str(out_path)


def summarize_mask_classes(mask_path: str) -> Dict[str, int]:
    """Count labeled pixels per class ID (1..7) in a rasterized mask TIFF."""
    with rasterio.open(mask_path) as msrc:
        mask = msrc.read(1)
    return {
        f"{cid}:{CLASS_MAPPING[cid]}": int((mask == cid).sum())
        for cid in range(1, 8)
    }


def export_mask_overlay_png(image_path: str, mask_path: str, out_png_path: str) -> str:
    """Render a quick B8-B4-B3 false-color PNG overlaid with the rasterized label mask for QA."""
    with rasterio.open(image_path) as src:
        # Bands 4=B8, 3=B4, 2=B3 in 1-based rasterio indexing -> indices 3, 2, 1.
        rgb = np.stack([src.read(4), src.read(3), src.read(2)], axis=-1).astype(np.float32)
    with rasterio.open(mask_path) as msrc:
        mask = msrc.read(1)

    rgb_u8 = np.zeros_like(rgb, dtype=np.uint8)
    for ch in range(3):
        band = rgb[..., ch]
        valid = np.isfinite(band) & (band > 0)
        if np.any(valid):
            lo, hi = np.percentile(band[valid], [2, 98])
            scaled = np.clip((band - lo) / max(1e-6, hi - lo), 0.0, 1.0) * 255.0
            rgb_u8[..., ch] = scaled.astype(np.uint8)

    overlay = CLASS_PALETTE_RGBA[np.clip(mask, 0, len(CLASS_PALETTE_RGBA) - 1)]
    alpha = (overlay[..., 3:4].astype(np.float32) / 255.0) * 0.65
    blended = (rgb_u8.astype(np.float32) * (1.0 - alpha) + overlay[..., :3].astype(np.float32) * alpha)
    out_path = Path(out_png_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(np.clip(blended, 0, 255).astype(np.uint8), mode="RGB").save(out_path, format="PNG")
    return str(out_path)


def export_s2_reference_overlays(reference_tiff_path: str, out_dir: str) -> Dict[str, object]:
    """Export EPSG:4326 Sentinel-2 RGB and False-Color PNG overlays for Mini QGIS web digitizing."""
    from rasterio.transform import array_bounds
    from rasterio.warp import Resampling, calculate_default_transform, reproject

    out_root = Path(out_dir)
    out_root.mkdir(parents=True, exist_ok=True)
    with rasterio.open(reference_tiff_path) as src:
        src_crs = src.crs or DEFAULT_CRS
        dst_transform, dst_w, dst_h = calculate_default_transform(
            src_crs, OUTPUT_CRS, src.width, src.height, *src.bounds
        )
        # 1-based band indices: 1=B2, 2=B3, 3=B4, 4=B8
        b2 = src.read(1)
        b3 = src.read(2)
        b4 = src.read(3)
        b8 = src.read(4)
        valid = np.isfinite(b2) & np.isfinite(b4) & ((b2 + b3 + b4) > 0)

        def _render(bands_tuple, out_png):
            rgba = np.zeros((dst_h, dst_w, 4), dtype=np.uint8)
            valid_dst = np.zeros((dst_h, dst_w), dtype=np.uint8)
            reproject(
                source=valid.astype(np.uint8),
                destination=valid_dst,
                src_transform=src.transform,
                src_crs=src_crs,
                dst_transform=dst_transform,
                dst_crs=OUTPUT_CRS,
                resampling=Resampling.nearest,
            )
            for idx, band in enumerate(bands_tuple):
                dst_band = np.zeros((dst_h, dst_w), dtype=np.float32)
                reproject(
                    source=band.astype(np.float32),
                    destination=dst_band,
                    src_transform=src.transform,
                    src_crs=src_crs,
                    dst_transform=dst_transform,
                    dst_crs=OUTPUT_CRS,
                    resampling=Resampling.nearest,
                )
                good = valid_dst > 0
                if np.any(good):
                    lo, hi = np.percentile(dst_band[good], [2, 98])
                    scaled = np.clip((dst_band - lo) / max(1e-6, hi - lo), 0.0, 1.0) * 255.0
                    rgba[..., idx] = scaled.astype(np.uint8)
            rgba[..., 3] = np.where(valid_dst > 0, 255, 0).astype(np.uint8)
            Image.fromarray(rgba, mode="RGBA").save(out_png, format="PNG")

        rgb_path = out_root / "ref_s2_2025_rgb.png"
        false_path = out_root / "ref_s2_2025_false.png"
        bounds_path = out_root / "ref_s2_2025_bounds.json"
        _render((b4, b3, b2), rgb_path)
        _render((b8, b4, b3), false_path)

        west, south, east, north = array_bounds(dst_h, dst_w, dst_transform)
        bounds = [round(float(west), 6), round(float(south), 6), round(float(east), 6), round(float(north), 6)]
        bounds_path.write_text(json.dumps({"bounds": bounds}), encoding="utf-8")

    return {"rgb_png": str(rgb_path), "false_png": str(false_path), "bounds": bounds}


def generate_multisource_labels(
    image_path: str,
    out_gpkg: str,
    start_date: str = "2025-01-01",
    end_date: str = "2025-03-31",
    min_pixels: int = 2,
) -> Dict[str, object]:
    """Build eroded 7-class core polygons using GEE Dynamic World + ESA WorldCover + S2 spectral rules."""
    import ee
    from rasterio.warp import transform_bounds

    init_gee()
    with rasterio.open(image_path) as src:
        s2 = src.read()
        transform = src.transform
        crs = src.crs or DEFAULT_CRS
        height, width = src.height, src.width
        west, south, east, north = transform_bounds(crs, "EPSG:4326", *src.bounds)

    geom = ee.Geometry.BBox(west, south, east, north)
    dw_col = (
        ee.ImageCollection("GOOGLE/DYNAMICWORLD/V1")
        .filterBounds(geom)
        .filterDate(start_date, end_date)
    )
    if dw_col.size().getInfo() == 0:
        raise ValueError(f"Không có ảnh GOOGLE/DYNAMICWORLD/V1 trong khoảng {start_date}..{end_date}")

    dw_bands = [
        "water",
        "trees",
        "grass",
        "flooded_vegetation",
        "crops",
        "shrub_and_scrub",
        "built",
        "bare",
    ]
    dw_img = dw_col.select(dw_bands).median().clip(geom)
    wc_img = ee.ImageCollection("ESA/WorldCover/v200").first().select(["Map"]).rename(["wc"]).clip(geom)
    ref = download_composite_array(
        dw_img.addBands(wc_img),
        minx=float(transform.c),
        maxy=float(transform.f),
        width=width,
        height=height,
        bands=dw_bands + ["wc"],
        tile=560,
    )

    b2, b3, b4, b8, b11, ndvi, mndwi = [s2[i] for i in range(7)]
    valid = np.isfinite(s2).all(axis=0) & (s2[:5].sum(axis=0) > 0)
    water_p, trees_p, grass_p, flood_p, crops_p, shrub_p, built_p, bare_p, wc = [ref[i] for i in range(9)]
    wc_int = wc.astype(np.int32)

    c1 = (trees_p >= 0.45) & (wc_int == 10) & (ndvi >= 0.42) & (mndwi < -0.18) & (b3 <= 750) & (b4 <= 800)
    c5 = ((water_p >= 0.48) & (wc_int == 80)) | ((water_p >= 0.65) & (mndwi > 0.0) & (ndvi < 0.25))
    c4 = ((flood_p >= 0.30) | ((wc_int == 90) & (mndwi >= -0.25) & (mndwi <= 0.15))) & (ndvi >= 0.18) & (ndvi < 0.60)
    c7 = ((built_p >= 0.42) & (wc_int == 50)) | ((built_p >= 0.58) & (ndvi < 0.25) & (b2 >= 650))
    c6 = ((bare_p >= 0.28) | ((wc_int == 60) & (ndvi < 0.24))) & (ndvi < 0.26) & (mndwi < -0.05) & (b4 < 1300)
    c2 = ((crops_p >= 0.48) | (grass_p >= 0.48)) & np.isin(wc_int, [30, 40]) & (ndvi >= 0.46) & (mndwi < -0.10)
    c3 = ((grass_p >= 0.30) | (shrub_p >= 0.30) | np.isin(wc_int, [20, 30, 90])) & (ndvi >= 0.22) & (ndvi < 0.46) & (mndwi < 0.02)

    core_mask = np.zeros((height, width), dtype=np.uint8)
    struct = np.ones((3, 3), dtype=bool)
    for cid, cond in [(2, c2), (3, c3), (6, c6), (1, c1), (4, c4), (5, c5), (7, c7)]:
        eroded = binary_erosion(cond & valid, structure=struct)
        chosen = eroded if int(eroded.sum()) >= 1500 else (cond & valid)
        core_mask[chosen] = cid

    rows = []
    min_area_m2 = float(min_pixels) * 100.0
    for geom_dict, val in raster_shapes(core_mask, mask=(core_mask > 0), transform=transform):
        cid = int(val)
        if not (1 <= cid <= 7):
            continue
        poly = shape(geom_dict)
        if not poly.is_valid:
            poly = poly.buffer(0)
        if not isinstance(poly, Polygon) or poly.is_empty:
            continue
        req_area = min_area_m2 if cid in {4, 5, 6, 7} else max(min_area_m2, 400.0)
        if poly.area < req_area:
            continue
        rows.append(
            {
                "class_id": cid,
                "note": f"Auto DW+WC ({CLASS_MAPPING[cid]})",
                "geometry": poly,
            }
        )

    out_path = Path(out_gpkg)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    gdf = gpd.GeoDataFrame(rows, crs=crs)
    gdf.to_file(out_path, driver="GPKG", layer="labels", geometry_type="Polygon")
    write_qgis_label_qml(str(out_path.with_suffix(".qml")))

    summary = {
        "image_path": image_path,
        "out_gpkg": str(out_path),
        "polygons": int(len(gdf)),
        "per_class_pixels": {
            f"{cid}:{CLASS_MAPPING[cid]}": int((core_mask == cid).sum())
            for cid in range(1, 8)
        },
    }
    return summary


def write_qgis_project(raster_path: str, gpkg_path: str, out_qgs: str) -> str:
    """Create a portable relative-path .qgs QGIS project linking the false-color raster and label GPKG."""
    out_path = Path(out_qgs).resolve()
    out_dir = out_path.parent
    out_dir.mkdir(parents=True, exist_ok=True)
    r_abs = str(Path(raster_path).resolve())
    r_rel = "./" + os.path.relpath(r_abs, start=out_dir).replace("\\", "/")
    g_rel = "./" + os.path.relpath(str(Path(gpkg_path).resolve()), start=out_dir).replace("\\", "/")
    with rasterio.open(r_abs) as src:
        xmin, ymin, xmax, ymax = src.bounds

    qgs = f'''<!DOCTYPE qgis PUBLIC 'http://mrcc.com/qgis.dtd' 'SYSTEM'>
<qgis version="3.28.0" projectname="TramChim_GroundTruth">
  <properties>
    <Paths>
      <Absolute type="bool">false</Absolute>
    </Paths>
  </properties>
  <projectCrs>
    <spatialrefsys>
      <authid>EPSG:32648</authid>
    </spatialrefsys>
  </projectCrs>
  <mapcanvas name="theMapCanvas">
    <units>meters</units>
    <extent>
      <xmin>{xmin}</xmin>
      <ymin>{ymin}</ymin>
      <xmax>{xmax}</xmax>
      <ymax>{ymax}</ymax>
    </extent>
  </mapcanvas>
  <projectlayers>
    <maplayer type="vector" geometry="Polygon" autoRefreshEnabled="0">
      <id>tramchim_labels</id>
      <datasource>{g_rel}|layername=labels</datasource>
      <layername>labels</layername>
      <srs><spatialrefsys><authid>EPSG:32648</authid></spatialrefsys></srs>
      <provider encoding="UTF-8">ogr</provider>
    </maplayer>
    <maplayer type="raster" autoRefreshEnabled="0">
      <id>tramchim_s2</id>
      <datasource>{r_rel}</datasource>
      <layername>{Path(r_abs).stem}</layername>
      <srs><spatialrefsys><authid>EPSG:32648</authid></spatialrefsys></srs>
      <provider>gdal</provider>
    </maplayer>
  </projectlayers>
</qgis>
'''
    out_path.write_text(qgs, encoding="utf-8")
    return str(out_path)


def main():
    parser = argparse.ArgumentParser(description="Prepare Sentinel-2 GeoTIFF and QGIS masks")
    sub = parser.add_subparsers(dest="cmd", required=True)

    dl = sub.add_parser("download", help="Download Sentinel-2 GeoTIFF from GEE for QGIS labeling")
    dl.add_argument("--out", default="/app/data/raw/tramchim_2025_dry.tif")
    dl.add_argument("--start-date", default="2025-01-01")
    dl.add_argument("--end-date", default="2025-03-31")
    dl.add_argument("--template", default="/app/data/processed/labels_template.geojson")
    dl.add_argument("--gpkg", default="/app/data/processed/tramchim_labels.gpkg")

    al = sub.add_parser("auto-label", help="Generate high-purity 7-class QGIS polygons from DW + WorldCover")
    al.add_argument("--image", required=True)
    al.add_argument("--start-date", default="2025-01-01")
    al.add_argument("--end-date", default="2025-03-31")
    al.add_argument("--out-gpkg", default="/app/data/processed/tramchim_labels.gpkg")
    al.add_argument("--qgs", default=None)

    val = sub.add_parser("validate", help="Validate QGIS label polygons before rasterizing")
    val.add_argument("--vector", required=True)
    val.add_argument("--ref-tiff", default="/app/data/raw/tramchim_2025_dry.tif")
    val.add_argument("--class-col", default="class_id")

    rz = sub.add_parser("rasterize", help="Convert QGIS vector labels into an aligned mask.tif")
    rz.add_argument("--vector", required=True)
    rz.add_argument("--ref-tiff", required=True)
    rz.add_argument("--out-mask", default="/app/data/processed/tramchim_mask.tif")
    rz.add_argument("--class-col", default="class_id")
    rz.add_argument("--overlay-png", default=None)

    tl = sub.add_parser("tile", help="Tile GeoTIFF image and mask into 256x256 pairs for data/train")
    tl.add_argument("--image", required=True)
    tl.add_argument("--mask", required=True)
    tl.add_argument("--out-images-dir", default="/app/data/train/images")
    tl.add_argument("--out-masks-dir", default="/app/data/train/masks")
    tl.add_argument("--patch-size", type=int, default=256)
    tl.add_argument("--stride", type=int, default=256)
    tl.add_argument("--min-labeled-ratio", type=float, default=0.05)

    args = parser.parse_args()
    if args.cmd == "download":
        tiff_path = download_tramchim_reference(
            out_tiff=args.out, start_date=args.start_date, end_date=args.end_date
        )
        write_false_color_tiff_qml(str(Path(tiff_path).with_suffix(".qml")))
        tpl_path = write_qgis_label_template(args.template)
        gpkg_path = write_qgis_label_gpkg(args.gpkg)
        print(
            json.dumps(
                {
                    "reference_tiff": tiff_path,
                    "label_template": tpl_path,
                    "qgis_gpkg": gpkg_path,
                },
                indent=2,
            )
        )
    elif args.cmd == "auto-label":
        summary = generate_multisource_labels(
            image_path=args.image,
            out_gpkg=args.out_gpkg,
            start_date=args.start_date,
            end_date=args.end_date,
        )
        if args.qgs:
            summary["qgs_project"] = write_qgis_project(args.image, args.out_gpkg, args.qgs)
        print(json.dumps(summary, ensure_ascii=False, indent=2))
    elif args.cmd == "validate":
        report = validate_label_vector(
            vector_path=args.vector,
            reference_tiff_path=args.ref_tiff,
            class_col=args.class_col,
        )
        print(json.dumps(report, ensure_ascii=False, indent=2))
    elif args.cmd == "rasterize":
        mask_path = vector_to_mask(
            vector_path=args.vector,
            reference_tiff_path=args.ref_tiff,
            output_mask_path=args.out_mask,
            class_col=args.class_col,
        )
        overlay_out = args.overlay_png or str(Path(mask_path).with_suffix(".preview.png"))
        export_mask_overlay_png(args.ref_tiff, mask_path, overlay_out)
        print(
            json.dumps(
                {
                    "mask_tiff": mask_path,
                    "overlay_png": overlay_out,
                    "class_pixels": summarize_mask_classes(mask_path),
                },
                ensure_ascii=False,
                indent=2,
            )
        )
    elif args.cmd == "tile":
        count = tile_image_and_mask(
            image_path=args.image,
            mask_path=args.mask,
            out_images_dir=args.out_images_dir,
            out_masks_dir=args.out_masks_dir,
            patch_size=args.patch_size,
            stride=args.stride,
            min_labeled_ratio=args.min_labeled_ratio,
        )
        print(json.dumps({"tiles_written": count}, indent=2))


def tile_image_and_mask(
    image_path: str,
    mask_path: str,
    out_images_dir: str,
    out_masks_dir: str,
    patch_size: int = 256,
    stride: int = 256,
    min_labeled_ratio: float = 0.05,
    prefix: str = "",
) -> int:
    """Slice an aligned GeoTIFF and mask into labeled 256x256 GeoTIFF training pairs."""
    from rasterio.windows import Window

    img_out = Path(out_images_dir)
    msk_out = Path(out_masks_dir)
    img_out.mkdir(parents=True, exist_ok=True)
    msk_out.mkdir(parents=True, exist_ok=True)
    scene_prefix = prefix or Path(image_path).stem

    written = 0
    with rasterio.open(image_path) as src, rasterio.open(mask_path) as msrc:
        y_starts = list(range(0, max(1, src.height - patch_size + 1), stride))
        if src.height >= patch_size and y_starts[-1] + patch_size < src.height:
            y_starts.append(src.height - patch_size)
        x_starts = list(range(0, max(1, src.width - patch_size + 1), stride))
        if src.width >= patch_size and x_starts[-1] + patch_size < src.width:
            x_starts.append(src.width - patch_size)

        for y in y_starts:
            for x in x_starts:
                win = Window(x, y, patch_size, patch_size)
                msk_patch = msrc.read(1, window=win)
                labeled_px = int((msk_patch > 0).sum())
                if labeled_px == 0 or (min_labeled_ratio > 0 and float(labeled_px / msk_patch.size) < min_labeled_ratio):
                    continue
                img_patch = src.read(window=win)
                win_transform = src.window_transform(win)

                name = f"{scene_prefix}_patch_{y}_{x}.tif"
                img_meta = src.meta.copy()
                img_meta.update({"height": patch_size, "width": patch_size, "transform": win_transform})
                with rasterio.open(img_out / name, "w", **img_meta) as idst:
                    idst.write(img_patch)
                    if src.descriptions:
                        idst.descriptions = src.descriptions

                msk_meta = msrc.meta.copy()
                msk_meta.update({"height": patch_size, "width": patch_size, "transform": win_transform})
                with rasterio.open(msk_out / name, "w", **msk_meta) as mdst:
                    mdst.write(msk_patch, 1)
                written += 1
    return written


if __name__ == "__main__":
    main()

export const BASEMAPS = [
  {
    id: "streets",
    label: "Đường phố",
    tileUrl:
      "https://server.arcgisonline.com/ArcGIS/rest/services/World_Street_Map/MapServer/tile/{z}/{y}/{x}",
    maxNativeZoom: 16,
    attribution: "Esri World Street Map",
  },
  {
    id: "satellite",
    label: "Vệ tinh",
    tileUrl:
      "https://server.arcgisonline.com/ArcGIS/rest/services/World_Imagery/MapServer/tile/{z}/{y}/{x}",
    maxNativeZoom: 18,
    attribution: "Esri World Imagery",
  },
  {
    id: "topo",
    label: "Địa hình",
    tileUrl:
      "https://server.arcgisonline.com/ArcGIS/rest/services/World_Topo_Map/MapServer/tile/{z}/{y}/{x}",
    maxNativeZoom: 16,
    attribution: "Esri World Topo Map",
  },
  {
    id: "gray",
    label: "Nền sáng",
    tileUrl:
      "https://server.arcgisonline.com/ArcGIS/rest/services/Canvas/World_Light_Gray_Base/MapServer/tile/{z}/{y}/{x}",
    maxNativeZoom: 15,
    attribution: "Esri Light Gray Canvas",
  },
  {
    id: "dark",
    label: "Nền tối",
    tileUrl:
      "https://server.arcgisonline.com/ArcGIS/rest/services/Canvas/World_Dark_Gray_Base/MapServer/tile/{z}/{y}/{x}",
    maxNativeZoom: 15,
    attribution: "Esri Dark Gray Canvas",
  },
];

export function getBasemapConfig(id) {
  return BASEMAPS.find((b) => b.id === id) || BASEMAPS[0];
}

export function buildMapLibreRasterStyle(basemapId) {
  const cfg = getBasemapConfig(basemapId);
  return {
    version: 8,
    sources: {
      "basemap-raster": {
        type: "raster",
        tiles: [cfg.tileUrl],
        tileSize: 256,
        maxzoom: cfg.maxNativeZoom,
        attribution: cfg.attribution,
      },
    },
    layers: [
      {
        id: "basemap-raster-layer",
        type: "raster",
        source: "basemap-raster",
        minzoom: 0,
        maxzoom: 20,
        paint: {
          "raster-fade-duration": 0,
          "raster-resampling": "linear",
        },
      },
    ],
  };
}

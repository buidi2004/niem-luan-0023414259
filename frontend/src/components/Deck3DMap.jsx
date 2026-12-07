import { useMemo } from "react";
import DeckGL from "@deck.gl/react";
import { GeoJsonLayer } from "@deck.gl/layers";
import Map from "react-map-gl/maplibre";

const DECK_DEVICE_PIXELS =
  typeof window !== "undefined" ? Math.min(2, Math.max(window.devicePixelRatio || 1, 2)) : 2;

function getDeckColor(props, isCompare, alpha) {
  if (isCompare) {
    if (props.change_type === "Tăng") return [46, 125, 50, alpha];
    if (props.change_type === "Giảm") return [211, 47, 47, alpha];
    return [207, 216, 220, alpha];
  }
  if (props.density_class === "Thưa") return [165, 214, 167, alpha];
  if (props.density_class === "Trung bình") return [67, 160, 71, alpha];
  if (props.density_class === "Dày") return [27, 94, 32, alpha];
  return [204, 204, 204, alpha];
}

export default function Deck3DMap({
  viewState,
  onViewStateChange,
  activeMapStyle,
  filteredGeojson,
  hideAnalysisLayers,
  opacity,
  isCompare,
  hasHover,
  onHoverInfo,
  onSelectCell,
  onDeckError,
  onMapError,
}) {
  const deckLayers = useMemo(() => {
    if (hideAnalysisLayers || !filteredGeojson) return [];
    const alpha = Math.round(opacity * 255);
    return [
      new GeoJsonLayer({
        id: "density-3d-layer",
        data: filteredGeojson,
        pickable: true,
        stroked: true,
        filled: true,
        extruded: true,
        wireframe: false,
        getLineColor: [60, 60, 60, 140],
        lineWidthMinPixels: 1,
        getFillColor: (f) => getDeckColor(f.properties || {}, isCompare, alpha),
        getElevation: (f) => {
          const p = f.properties || {};
          if (isCompare) return Math.max(20, Math.abs(Number(p.delta_pct || 0)) * 8);
          return Math.max(20, Number(p.melaleuca_pct || 0) * 6);
        },
        updateTriggers: {
          getFillColor: [isCompare, opacity],
          getElevation: [isCompare],
        },
        onHover: (info) => {
          if (info.object) {
            onHoverInfo?.({ x: info.x, y: info.y, properties: info.object.properties });
          } else {
            onHoverInfo?.(null);
          }
        },
        onClick: (info) => {
          if (info.object && info.coordinate) {
            onSelectCell?.({
              longitude: info.coordinate[0],
              latitude: info.coordinate[1],
              properties: info.object.properties,
            });
          } else {
            onSelectCell?.(null);
          }
        },
      }),
    ];
  }, [hideAnalysisLayers, filteredGeojson, opacity, isCompare, onHoverInfo, onSelectCell]);

  return (
    <DeckGL
      viewState={viewState}
      onViewStateChange={({ viewState: vs }) => onViewStateChange(vs)}
      controller={true}
      useDevicePixels={DECK_DEVICE_PIXELS}
      layers={deckLayers}
      getCursor={() => (hasHover ? "pointer" : "grab")}
      onError={onDeckError}
    >
      <Map mapStyle={activeMapStyle} antialias={true} onError={onMapError} />
    </DeckGL>
  );
}

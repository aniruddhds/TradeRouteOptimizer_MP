import { useEffect, useRef } from "react";
import * as L from "leaflet";
import "leaflet/dist/leaflet.css";
import type { LatLng, RouteResult, Stop } from "../types/route";

interface Props {
  depot: LatLng;
  stops: Stop[];
  routes: { geometry: RouteResult["geometry"]; label: string; color: string }[];
}

export default function RouteMap({ depot, stops, routes }: Props) {
  const containerRef = useRef<HTMLDivElement>(null);
  const mapRef = useRef<L.Map | null>(null);
  const layerRef = useRef<L.LayerGroup | null>(null);

  useEffect(() => {
    if (!containerRef.current || mapRef.current) return;
    const map = L.map(containerRef.current).setView([depot.lat, depot.lng], 12);
    L.tileLayer("https://{s}.tile.openstreetmap.org/{z}/{x}/{y}.png", {
      attribution: "© OpenStreetMap contributors",
    }).addTo(map);
    mapRef.current = map;
    layerRef.current = L.layerGroup().addTo(map);
    return () => {
      map.remove();
      mapRef.current = null;
      layerRef.current = null;
    };
  }, []);

  useEffect(() => {
    const map = mapRef.current, layer = layerRef.current;
    if (!map || !layer) return;
    layer.clearLayers();

    const bounds = L.latLngBounds([[depot.lat, depot.lng]]);
    L.circleMarker([depot.lat, depot.lng], { radius: 9, color: "#166534", fillColor: "#166534", fillOpacity: 1 })
      .bindTooltip("Depot")
      .addTo(layer);

    stops.forEach((st, i) => {
      L.circleMarker([st.location.lat, st.location.lng], { radius: 6, color: "#334155", fillColor: "#fff", fillOpacity: 1, weight: 2 })
        .bindTooltip(`${i + 1}. ${st.name}`)
        .addTo(layer);
      bounds.extend([st.location.lat, st.location.lng]);
    });

    routes.forEach(({ geometry, label, color }) => {
      if (geometry.length < 2) return;

      L.polyline(geometry, {
        color,
        weight: 4,
        opacity: 0.85,
      }).bindTooltip(label).addTo(layer);

      [1 / 3, 2 / 3].forEach((fraction) => {
        const index = Math.min(
          geometry.length - 2,
          Math.max(1, Math.floor((geometry.length - 1) * fraction)),
        );
        const previous = map.latLngToLayerPoint(geometry[index - 1]);
        const next = map.latLngToLayerPoint(geometry[index + 1]);
        const angle = Math.atan2(next.y - previous.y, next.x - previous.x) * (180 / Math.PI);
        const arrowIcon = L.divIcon({
          className: "route-direction-icon",
          html: `<svg viewBox="0 0 20 20" aria-hidden="true" style="transform: rotate(${angle}deg)"><path d="M3 2 17 10 3 18 6 10Z" fill="${color}" stroke="white" stroke-width="1.5" stroke-linejoin="round"/></svg>`,
          iconSize: [20, 20],
          iconAnchor: [10, 10],
        });
        L.marker(geometry[index], {
          icon: arrowIcon,
          interactive: false,
          keyboard: false,
          zIndexOffset: 1000,
        }).addTo(layer);
      });
    });

    if (bounds.isValid()) map.fitBounds(bounds, { padding: [30, 30] });
  }, [depot, stops, routes]);

  return <div ref={containerRef} className="h-[420px] w-full rounded-xl border border-slate-200" />;
}

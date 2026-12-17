import { useState } from "react";
import { TransformComponent, TransformWrapper } from "react-zoom-pan-pinch";
import { LocateFixed, Minus, Plus, SlidersHorizontal, X } from "lucide-react";
import { detections, severityClass, type Severity } from "./data";
import { Card, Pill } from "./shared";

const markerPositions = [
  { x: 212, y: 189 }, { x: 459, y: 102 }, { x: 604, y: 307 }, { x: 319, y: 374 },
  { x: 131, y: 430 }, { x: 736, y: 206 }, { x: 518, y: 481 }, { x: 777, y: 396 },
];

export function RoadMap({ large = false, area = "All areas" }: { large?: boolean; area?: string }) {
  const [selectedId, setSelectedId] = useState<string | null>(null);
  const [severityFilter, setSeverityFilter] = useState("All severity");
  const selected = detections.find((item) => item.id === selectedId);
  const filtered = detections.filter((item) => (severityFilter === "All severity" || item.severity === severityFilter) && ((area === "All areas" || area === "All service areas") || item.area === area));
  const positionById = new Map(detections.map((detection, index) => [detection.id, markerPositions[index] ?? { x: 100, y: 100 }]));

  return <div className={`relative overflow-hidden rounded-xl border border-border ${large ? "h-[540px]" : "h-[300px]"}`}>
    <TransformWrapper minScale={0.75} maxScale={4} initialScale={1} centerOnInit wheel={{ step: 0.12 }} doubleClick={{ disabled: true }}>
      {({ zoomIn, zoomOut, resetTransform }) => <>
        <TransformComponent wrapperClass="map-surface h-full w-full" contentClass="h-full w-full">
          <svg viewBox="0 0 900 600" role="img" aria-label="Illustrative city road map with demonstration road anomaly locations" className="h-full w-full select-none">
            <path d="M0 118 C120 124 120 62 248 78 S430 132 520 83 S700 39 900 72" fill="none" stroke="var(--color-card)" strokeWidth="52" opacity=".72" />
            <path d="M0 118 C120 124 120 62 248 78 S430 132 520 83 S700 39 900 72" fill="none" stroke="var(--color-border)" strokeWidth="1.5" />
            <path d="M-24 275 C154 254 204 307 352 265 S578 208 936 265" fill="none" stroke="var(--color-card)" strokeWidth="62" opacity=".8" />
            <path d="M-24 275 C154 254 204 307 352 265 S578 208 936 265" fill="none" stroke="var(--color-border)" strokeWidth="1.5" />
            <path d="M38 514 C196 453 212 473 339 416 S547 330 705 362 S839 390 930 355" fill="none" stroke="var(--color-card)" strokeWidth="48" opacity=".8" />
            <path d="M38 514 C196 453 212 473 339 416 S547 330 705 362 S839 390 930 355" fill="none" stroke="var(--color-border)" strokeWidth="1.5" />
            <path d="M157 -20 C169 109 132 179 178 280 S245 455 217 630" fill="none" stroke="var(--color-card)" strokeWidth="42" opacity=".78" />
            <path d="M157 -20 C169 109 132 179 178 280 S245 455 217 630" fill="none" stroke="var(--color-border)" strokeWidth="1.5" />
            <path d="M386 -25 C376 87 411 191 384 284 S355 456 391 626" fill="none" stroke="var(--color-card)" strokeWidth="52" opacity=".78" />
            <path d="M386 -25 C376 87 411 191 384 284 S355 456 391 626" fill="none" stroke="var(--color-border)" strokeWidth="1.5" />
            <path d="M615 -10 C594 122 664 203 631 294 S581 434 636 628" fill="none" stroke="var(--color-card)" strokeWidth="42" opacity=".78" />
            <path d="M615 -10 C594 122 664 203 631 294 S581 434 636 628" fill="none" stroke="var(--color-border)" strokeWidth="1.5" />
            <path d="M803 -10 C787 97 833 173 797 273 S747 430 792 610" fill="none" stroke="var(--color-card)" strokeWidth="50" opacity=".78" />
            <path d="M803 -10 C787 97 833 173 797 273 S747 430 792 610" fill="none" stroke="var(--color-border)" strokeWidth="1.5" />
            <path d="M0 190 C203 201 298 170 476 183 S704 235 910 190" fill="none" stroke="var(--color-card)" strokeWidth="22" opacity=".6" />
            <path d="M0 190 C203 201 298 170 476 183 S704 235 910 190" fill="none" stroke="var(--color-card)" strokeWidth="20" opacity=".6" />
            <path d="M0 388 C181 359 279 385 448 350 S700 301 903 343" fill="none" stroke="var(--color-card)" strokeWidth="24" opacity=".6" />
            <path d="M270 0 C274 147 314 207 285 337 S272 500 291 600" fill="none" stroke="var(--color-card)" strokeWidth="17" opacity=".65" />
            <path d="M510 0 C492 135 543 209 501 332 S477 495 505 600" fill="none" stroke="var(--color-card)" strokeWidth="18" opacity=".65" />
            <path d="M714 0 C684 134 730 212 696 332 S675 506 703 600" fill="none" stroke="var(--color-card)" strokeWidth="16" opacity=".65" />
            <g fill="var(--color-chart-2)" opacity=".15"><rect x="38" y="302" width="80" height="42" rx="8" /><rect x="433" y="130" width="101" height="35" rx="8" /><rect x="691" y="442" width="72" height="50" rx="8" /><rect x="458" y="408" width="75" height="37" rx="8" /></g>
            <text x="64" y="163" fill="var(--color-muted-foreground)" fontSize="12" fontWeight="600" letterSpacing="1.2">NORTH DISTRICT</text>
            <text x="273" y="311" fill="var(--color-muted-foreground)" fontSize="12" fontWeight="600" letterSpacing="1.2">CENTRAL WARD</text>
            <text x="614" y="328" fill="var(--color-muted-foreground)" fontSize="12" fontWeight="600" letterSpacing="1.2">EAST WARD</text>
            <text x="740" y="515" fill="var(--color-muted-foreground)" fontSize="12" fontWeight="600" letterSpacing="1.2">SOUTH DISTRICT</text>
            {filtered.map((detection) => {
              const position = positionById.get(detection.id) ?? { x: 100, y: 100 };
              const color = detection.severity === "Critical" ? "var(--color-brand-critical)" : detection.severity === "Severe" ? "var(--color-chart-4)" : detection.severity === "Moderate" ? "var(--color-brand-warning)" : "var(--color-brand-success)";
              return <g key={detection.id} role="button" tabIndex={0} aria-label={`${detection.id}, ${detection.severity} ${detection.type}`} onClick={() => setSelectedId(detection.id)} onKeyDown={(event) => { if (event.key === "Enter" || event.key === " ") setSelectedId(detection.id); }} className="cursor-pointer">
                <circle cx={position.x} cy={position.y} r={large ? 22 : 17} fill={color} opacity=".15" />
                <circle cx={position.x} cy={position.y} r={large ? 12 : 9} fill={color} stroke="var(--color-card)" strokeWidth="3" />
                {detection.severity === "Critical" && <circle cx={position.x} cy={position.y} r="19" fill="none" stroke={color} strokeWidth="1.5" opacity=".5"><animate attributeName="r" values="13;22;13" dur="3s" repeatCount="indefinite" /><animate attributeName="opacity" values=".55;.08;.55" dur="3s" repeatCount="indefinite" /></circle>}
              </g>;
            })}
          </svg>
        </TransformComponent>
        <div className="absolute left-3 top-3 flex items-center gap-2 rounded-lg border border-border/70 bg-card/90 px-2.5 py-2 shadow-sm backdrop-blur-md"><span className="size-1.5 rounded-full bg-brand-success" /><span className="text-[10px] font-medium text-foreground">Illustrative GIS layer</span></div>
        <div className="absolute right-3 top-3 flex items-center gap-2 rounded-lg border border-border/70 bg-card/90 px-2 py-1.5 shadow-sm backdrop-blur-md"><SlidersHorizontal size={13} className="text-muted-foreground" /><select aria-label="Filter map by severity" value={severityFilter} onChange={(event) => setSeverityFilter(event.target.value)} className="max-w-[120px] bg-transparent text-[10px] font-medium text-foreground outline-hidden"><option>All severity</option>{(["Critical", "Severe", "Moderate", "Minor"] satisfies Severity[]).map((severity) => <option key={severity}>{severity}</option>)}</select></div>
        <div className="absolute bottom-3 left-3 flex items-center gap-2 rounded-lg border border-border/70 bg-card/90 px-2.5 py-2 shadow-sm backdrop-blur-md"><span className="size-1.5 rounded-full bg-brand-warning" /><span className="text-[9px] text-muted-foreground">Markers are illustrative, not GPS plot output</span></div>
        <div className="absolute bottom-3 right-3 flex flex-col gap-1"><button onClick={() => zoomIn()} className="grid size-8 place-items-center rounded-lg border border-border bg-card/95 text-foreground shadow-sm hover:bg-muted" aria-label="Zoom in"><Plus size={15} /></button><button onClick={() => zoomOut()} className="grid size-8 place-items-center rounded-lg border border-border bg-card/95 text-foreground shadow-sm hover:bg-muted" aria-label="Zoom out"><Minus size={15} /></button><button onClick={() => resetTransform()} className="grid size-8 place-items-center rounded-lg border border-border bg-card/95 text-foreground shadow-sm hover:bg-muted" aria-label="Reset map view"><LocateFixed size={14} /></button></div>
        {selected && <div className="absolute right-12 top-14 w-[min(280px,calc(100%-5rem))] rounded-xl border border-border bg-card p-4 shadow-xl animate-rise-in">
          <button onClick={() => setSelectedId(null)} className="absolute right-2 top-2 grid size-7 place-items-center rounded-md text-muted-foreground hover:bg-muted" aria-label="Close detection details"><X size={14} /></button>
          <div className="mb-2 text-[10px] font-semibold uppercase tracking-wide text-muted-foreground">{selected.id}</div><div className="pr-4 text-sm font-semibold text-foreground">{selected.type}</div><div className="mt-2"><Pill className={severityClass(selected.severity)}>{selected.severity}</Pill></div>
          <div className="mt-3 space-y-1.5 text-[10px] text-muted-foreground"><div className="flex justify-between gap-2"><span>Location</span><span className="text-right font-medium text-foreground">{selected.location} · {selected.area}</span></div><div className="flex justify-between"><span>Confidence</span><span className="font-medium text-foreground">{selected.confidence}%</span></div><div className="flex justify-between"><span>Coordinates</span><span className="font-medium text-foreground">{selected.latitude.toFixed(4)}, {selected.longitude.toFixed(4)}</span></div><div className="flex justify-between"><span>Repair status</span><span className="font-medium text-foreground">{selected.status}</span></div></div>
        </div>}
      </>}
    </TransformWrapper>
  </div>;
}
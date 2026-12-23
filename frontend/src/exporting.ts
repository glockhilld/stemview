// What an export of the map or the DP contains: the image, its display, a file name that says what it shows and
// the metadata stored in the PNG. The pixel work is in lib/export.ts.
import type { Display, ImageData2D } from "./lib/contracts";
import { type Crop, safeName } from "./lib/export";
import { VIRTUAL_LIVE, type Viewer } from "./state.svelte";

export type ExportTarget = "map" | "dp";

export interface ExportSubject {
  image: ImageData2D;
  display: Display;
  unit: string;
  name: string;                            // file name without extension
  meta: Record<string, unknown>;
}

const cropText = (c: Crop | null) => (c ? `_crop_y${c.y0}-${c.y1 - 1}_x${c.x0}-${c.x1 - 1}` : "");

/** What the file name says of a map: what a computed one shows, else the layer's id. */
function mapFile(v: Viewer, lid: string): string {
  const q = lid === VIRTUAL_LIVE ? v.live?.com?.maps[0] : null;
  if (q) return /com$/.test(q) ? q : `com_${q}`;
  return lid === VIRTUAL_LIVE ? "virtual" : v.layerMeta?.group === "virtual" ? v.mapName : lid;
}

/** The shown map or DP, or null when there is nothing to export. */
export function exportSubject(v: Viewer, target: ExportTarget, crop: Crop | null): ExportSubject | null {
  const ds = v.ds;
  if (!ds) return null;
  const common = { dataset: ds.id, dataset_name: ds.name, crop, exported: new Date().toISOString(),
                   client: "stemview web client" };
  if (target === "map") {
    const img = v.mapImage, lid = v.mapLayer;
    if (!img || !lid || (lid === VIRTUAL_LIVE && v.live?.state !== "exact")) return null;    // no previews
    const d = v.mapDisplay;
    return {
      image: img, display: d, unit: v.mapUnit,
      name: safeName(`${ds.id}_${mapFile(v, lid)}${cropText(crop)}`),
      meta: { ...common, kind: "map", layer: lid, layer_name: v.mapName, unit: v.mapUnit,
              display: { ...d }, grid: ds.grid, scan_step: ds.calib.scan_step || null, scan_unit: ds.calib.scan_unit },
    };
  }
  const dp = v.dp;
  if (!dp) return null;
  const h = dp.hdr, d = v.dpDisplay, c = ds.calib;
  let what = "pacbed", src: Record<string, unknown> = { source: v.pacbedName };
  if (h) {
    const one = h.y1 - h.y0 === 1 && h.x1 - h.x0 === 1, g = ds.grid;
    what = one ? `dp_y${h.y0}_x${h.x0}` : `dp_y${h.y0}-${h.y1 - 1}_x${h.x0}-${h.x1 - 1}`;
    const pose = /^p(\d+)$/.exec(v.dpSource);
    if (pose) what += `_pose${pose[1]}`;
    if (!v.inpaint) what += "_noinpaint";
    src = { source: pose ? `pose ${pose[1]}` : ds.n_poses > 1 ? `aligned sum of ${ds.n_poses} poses` : "frame",
            grid_rect: { y0: h.y0, y1: h.y1, x0: h.x0, x1: h.x1 },
            pose0_scan_rect: { y0: h.y0 + g[0], y1: h.y1 + g[0], x0: h.x0 + g[2], x1: h.x1 + g[2] },
            frames: h.n, total_counts: h.total, inpaint: v.inpaint };
  }
  return {
    image: dp.image, display: d, unit: "counts",
    name: safeName(`${ds.id}_${what}${cropText(crop)}`),
    meta: { ...common, kind: "dp", ...src, unit: "counts", display: { ...d },
            contrast_percentiles: { min: v.minPct, max: v.maxPct },
            calib: { centre: c.centre, mrad_per_px: c.mrad_per_px || null, inv_nm_per_px: c.inv_nm_per_px || null,
                     ht_kv: c.ht_kv } },
  };
}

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
    if (v.m.fft) {
      const f = v.m.spec, { per, unit } = v.m.specAxis;
      return f && { image: f, display: v.m.specDisplay, unit: "", name: safeName(`${ds.id}_${mapFile(v, lid)}_fft${cropText(crop)}`),
                    meta: { ...common, kind: "map_fft", layer: lid, layer_name: v.mapName, per_px: per, frequency_unit: unit, display: { ...v.m.specDisplay } } };
    }
    const d = v.mapDisplay;
    return {
      image: img, display: d, unit: v.mapUnit,
      name: safeName(`${ds.id}_${mapFile(v, lid)}${cropText(crop)}`),
      meta: { ...common, kind: "map", layer: lid, layer_name: v.mapName, unit: v.mapUnit,
              display: { ...d }, grid: ds.grid, scan_step: ds.calib.scan_step || null, scan_unit: ds.calib.scan_unit },
    };
  }
  const dp = v.m.shown;
  if (!dp) return null;
  if (v.m.show === "diff" && v.m.ref) return {
    image: dp.image, display: v.dpDisplay, unit: "counts/frame", name: safeName(`${ds.id}_dp_difference${cropText(crop)}`),
    meta: { ...common, kind: "dp_difference", a: v.position.where, b: v.m.ref.name, display: { ...v.dpDisplay } },
  };
  const h = dp.hdr, d = v.dpDisplay, c = ds.calib;
  let what = "pacbed", src: Record<string, unknown> = { source: v.pacbedName };
  if (h && v.mode === "range" && v.pick && v.m.show === "a") {
    what = `dp_${v.pick.layer.startsWith("__") ? "virtual" : v.pick.layer}_in_range`;
    src = { source: "positions by value", layer: v.pick.layer, lo: v.pick.lo, hi: v.pick.hi, positions: v.pick.n, frames: h.n };
  } else if (h) {
    const one = h.y1 - h.y0 === 1 && h.x1 - h.x0 === 1, g = ds.grid;
    what = one ? `dp_y${h.y0}_x${h.x0}` : `dp_y${h.y0}-${h.y1 - 1}_x${h.x0}-${h.x1 - 1}`;
    const pose = /^p(\d+)$/.exec(v.dpSource);
    if (pose) what += `_pose${pose[1]}`;
    if (!v.inpaint) what += "_noinpaint";
    if (v.dpSource === "max") what += "_max";
    src = { source: pose ? `pose ${pose[1]}` : ds.n_poses > 1 ? `aligned sum of ${ds.n_poses} poses` : "frame",
            grid_rect: { y0: h.y0, y1: h.y1, x0: h.x0, x1: h.x1 },
            pose0_scan_rect: { y0: h.y0 + g[0], y1: h.y1 + g[0], x0: h.x0 + g[2], x1: h.x1 + g[2] },
            frames: h.n, reduce: v.dpSource === "max" ? "max" : "sum", total_counts: h.total, inpaint: v.inpaint && v.dpSource !== "max" };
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

const quote = (s: string) => `'${s.replace(/'/g, `'\\''`)}'`;

/** The command that writes the values of the map or pattern shown, CONFIG standing for the dataset's file (null: there
 *  is none, e.g. for a kept or a pinned one). */
export function command(v: Viewer, target: ExportTarget): string | null {
  const ds = v.ds;
  if (!ds) return null;
  const end = `${v.inpaint || !ds.inpaint ? "" : " --no-inpaint"} --dataset ${quote(ds.id)}`;
  if (target === "map") {
    const lid = v.mapLayer, fft = v.m.fft ? " --fft" : "", com = v.live?.com, det = v.quantity === "sum" && v.whole;
    if (lid && lid !== VIRTUAL_LIVE) return v.layerMeta?.group === "virtual" ? null : `stemview layer CONFIG ${quote(lid)}${fft} --dataset ${quote(ds.id)} -o map.npy`;
    if (com && v.live?.state === "exact") return `stemview com CONFIG --map ${com.maps[0]}${v.det ? ` --region ${quote(JSON.stringify(v.det))}` : ""}` +
      `${com.rotation_deg != null ? ` --rotation ${com.rotation_deg}` : ""}${com.flip == null ? "" : com.flip ? " --flip" : " --no-flip"}` +
      `${v.com.descan ? "" : " --no-descan"}${v.com.highpass ? ` --highpass ${v.com.highpass}` : ""}${v.com.pose ? ` --pose ${v.com.pose}` : ""}${fft}${end} -o map.npy`;
    return lid && det ? `stemview virtual CONFIG --det ${quote(JSON.stringify(det))}${fft}${end} -o map.npy` : null;
  }
  const h = v.dp?.hdr, pose = /^p(\d+)$/.exec(v.dpSource), p = v.mode === "range" ? v.pick : null;
  if (v.m.show !== "a" || !v.dp || (p && p.layer.startsWith("__"))) return null;
  if (!h) return `stemview calibrate CONFIG --dataset ${quote(ds.id)} -o dp.npy`;
  const at = p ? ` --where ${quote(p.layer)} ${p.lo} ${p.hi}` : ` --y ${h.y0} --x ${h.x0}` + (h.y1 - h.y0 > 1 || h.x1 - h.x0 > 1 ? ` --h ${h.y1 - h.y0} --w ${h.x1 - h.x0}` : "");
  return `stemview dp CONFIG${at}${v.dpSource === "max" ? " --max" : ""}${pose ? ` --pose ${pose[1]}` : ""}${end} -o dp.npy`;
}

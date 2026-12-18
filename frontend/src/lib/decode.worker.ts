// Decode worker: server frames -> dense images + histograms, and histograms of REST images. Buffers move in
// and out as transferables. Protocol with the main thread (lib/api.ts, Decoder):
//   -> {id, op: "frame", buf, sig}   <- {id, ok: Decoded}
//   -> {id, op: "hist", data}        <- {id, ok: {data, hist}}
//   <- {id, err: message} on failure
//   <- {ready: true} once, when this module has loaded (the main thread decodes inline until then)

import { decodeFrame, transferables } from "./decode";
import { histogram } from "./histogram";

export type WorkerJob =
  | { id: number; op: "frame"; buf: ArrayBuffer; sig?: [number, number] }
  | { id: number; op: "hist"; data: Float32Array };

const ctx = self as unknown as {
  onmessage: ((e: MessageEvent<WorkerJob>) => void) | null;
  postMessage(msg: unknown, transfer: Transferable[]): void;
};

ctx.onmessage = (e) => {
  const job = e.data;
  try {
    const ok = job.op === "frame" ? decodeFrame(job.buf, job.sig) : { data: job.data, hist: histogram(job.data) };
    ctx.postMessage({ id: job.id, ok }, transferables(ok));
  } catch (err) {
    ctx.postMessage({ id: job.id, err: err instanceof Error ? err.message : String(err) }, []);
  }
};

ctx.postMessage({ ready: true }, []);

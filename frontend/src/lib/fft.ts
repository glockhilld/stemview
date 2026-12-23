// |FFT| of a map, the same as render.spectrum on the server: mean subtracted, Hann window, zeros added up to a square of
// n = 2^k px, so that a pixel is 1 / n per map pixel in both directions; zero frequency at [n / 2, n / 2].
import type { ImageData2D } from "./contracts";

type Fft = (re: Float64Array, im: Float64Array) => void;

function radix2(n: number): Fft {
  const cos = new Float64Array(n / 2), sin = new Float64Array(n / 2), rev = new Uint32Array(n);
  for (let i = 0; i < n / 2; i++) { cos[i] = Math.cos((2 * Math.PI * i) / n); sin[i] = -Math.sin((2 * Math.PI * i) / n); }
  for (let i = 1; i < n; i++) rev[i] = (rev[i >> 1] >> 1) | (i & 1 ? n >> 1 : 0);
  return (re, im) => {
    for (let i = 0; i < n; i++) {
      const j = rev[i];
      if (j > i) { let t = re[i]; re[i] = re[j]; re[j] = t; t = im[i]; im[i] = im[j]; im[j] = t; }
    }
    for (let half = 1; half < n; half *= 2) {
      const step = n / (2 * half);
      for (let a = 0; a < n; a += 2 * half) for (let k = 0, w = 0; k < half; k++, w += step) {
        const i = a + k, j = i + half, xr = re[j] * cos[w] - im[j] * sin[w], xi = re[j] * sin[w] + im[j] * cos[w];
        re[j] = re[i] - xr; im[j] = im[i] - xi; re[i] += xr; im[i] += xi;
      }
    }
  };
}

const hann = (n: number) => Float64Array.from({ length: n }, (_, i) => Math.sin((Math.PI * (i + 0.5)) / n) ** 2);

export function spectrum({ data, width: w, height: h }: ImageData2D): ImageData2D {
  let sum = 0, num = 0;
  for (const v of data) if (Number.isFinite(v)) { sum += v; num++; }
  const mean = num ? sum / num : 0, wy = hann(h), wx = hann(w), n = 2 ** Math.ceil(Math.log2(Math.max(w, h, 2))), fft = radix2(n);
  const re = new Float64Array(n * n), im = new Float64Array(n * n);
  for (let y = 0; y < h; y++) {
    for (let x = 0, i = y * w; x < w; x++, i++) re[y * n + x] = Number.isFinite(data[i]) ? (data[i] - mean) * wy[y] * wx[x] : 0;
    fft(re.subarray(y * n, y * n + n), im.subarray(y * n, y * n + n));
  }
  const out = new Float32Array(n * n), cr = new Float64Array(n), ci = new Float64Array(n);
  for (let x = 0; x < n; x++) {
    for (let y = 0; y < n; y++) { cr[y] = re[y * n + x]; ci[y] = im[y * n + x]; }
    fft(cr, ci);
    const to = (x + n / 2) % n;
    for (let y = 0; y < n; y++) out[((y + n / 2) % n) * n + to] = Math.hypot(cr[y], ci[y]);
  }
  return { data: out, width: n, height: n };
}

// WebGL2 renderer of one float image: the image is an R32F texture (uploaded once per image), the colormap a
// 256x1 RGBA8 texture; vmin / vmax / scale / NaN colour are uniforms, so a display change only redraws.
// Sampling is exact: the fragment shader maps its device pixel to image coordinates with the view transform
// and reads the texel with texelFetch (no filtering, no float-linear extension needed).
import type { Display, ImageData2D } from "../contracts";
import { NAN_RGB, lutRGBA, scaleRange } from "./colormaps";
import type { Transform } from "./transform";

const VERT = `#version 300 es
uniform vec2 u_view;    // drawing buffer size, device px
uniform vec2 u_scale;   // device px per image px
uniform vec2 u_off;     // device px, from the top-left corner
uniform vec2 u_size;    // image width, height
void main() {
  vec2 c = vec2(float(gl_VertexID & 1), float(gl_VertexID >> 1));   // triangle strip over the image rect
  vec2 dev = c * u_size * u_scale + u_off;
  vec2 clip = dev / u_view * 2.0 - 1.0;
  gl_Position = vec4(clip.x, -clip.y, 0.0, 1.0);
}`;

const FRAG = `#version 300 es
precision highp float;
precision highp int;
precision highp sampler2D;
uniform sampler2D u_img;   // R32F
uniform sampler2D u_cmap;  // 256x1 RGBA8
uniform vec2 u_view;
uniform vec2 u_scale;
uniform vec2 u_off;
uniform ivec2 u_isize;
uniform int u_mode;        // 0 linear, 1 log1p, 2 sqrt
uniform float u_a;         // scaled vmin
uniform float u_inv;       // 255 / (scaled vmax - scaled vmin)
uniform vec3 u_nan;
uniform bool u_largest;    // zoomed out: the largest of the texels under a device pixel (up to 16 x 16)
out vec4 color;
bool isNaN(float v) {
  uint bits = floatBitsToUint(v);                                    // isnan() is unreliable under fast math
  return (bits & 0x7f800000u) == 0x7f800000u && (bits & 0x007fffffu) != 0u;
}
void main() {
  vec2 dev = vec2(gl_FragCoord.x, u_view.y - gl_FragCoord.y);       // device px, top-down
  ivec2 ij = clamp(ivec2(floor((dev - u_off) / u_scale)), ivec2(0), u_isize - 1);
  float v = texelFetch(u_img, ij, 0).r;
  if (u_largest && u_scale.x < 1.0) {
    ivec2 a = clamp(ivec2(floor((dev - 0.5 - u_off) / u_scale)), ivec2(0), u_isize - 1);
    ivec2 b = min(clamp(ivec2(ceil((dev + 0.5 - u_off) / u_scale)), a + 1, u_isize), a + 16);
    for (int y = a.y; y < b.y; y++) for (int x = a.x; x < b.x; x++) {
      float w = texelFetch(u_img, ivec2(x, y), 0).r;
      if (isNaN(v) || w > v) v = w;
    }
  }
  if (isNaN(v)) { color = vec4(u_nan, 1.0); return; }
  if (u_mode == 1) v = log(1.0 + max(v, 0.0));
  else if (u_mode == 2) v = sqrt(max(v, 0.0));
  float q = clamp(trunc((v - u_a) * u_inv), 0.0, 255.0);
  color = vec4(texelFetch(u_cmap, ivec2(int(q), 0), 0).rgb, 1.0);
}`;

export interface RenderParams {
  width: number;          // drawing buffer, device px
  height: number;
  kx: number;             // device px per CSS px (horizontal / vertical)
  ky: number;
  t: Transform;           // CSS px
  display: Display;
  largest?: boolean;      // zoomed out: the largest value under a device pixel instead of the one at its centre
}

/** Per-frame breakdown (ms) of an ImageView draw; flags say what changed (`transform`: zoom / pan / resize). */
export interface DrawStats {
  total: number; upload: number; gl: number; overlay: number;
  image: boolean; display: boolean; transform: boolean; overlayOnly: boolean;
}

export interface RendererEvents { lost?(): void; restored?(): void }

type Uniforms = Record<"view" | "scale" | "off" | "size" | "isize" | "mode" | "a" | "inv" | "nan" | "img" | "cmap" | "largest",
  WebGLUniformLocation | null>;

export class ImageRenderer {
  readonly gl: WebGL2RenderingContext | null;
  /** Why nothing can be drawn (no WebGL2, image too large, context lost), else null. */
  error: string | null = null;
  maxTextureSize = 0;
  private lost = false;
  private prog: WebGLProgram | null = null;
  private vao: WebGLVertexArrayObject | null = null;
  private imgTex: WebGLTexture | null = null;
  private cmapTex: WebGLTexture | null = null;
  private u!: Uniforms;
  private img: ImageData2D | null = null;
  private texW = 0;
  private texH = 0;
  private hasImage = false;
  private cmap = "";
  private tooLarge: string | null = null;
  private readonly pixel = new Uint8Array(4);
  private readonly off: () => void;

  constructor(canvas: HTMLCanvasElement, private readonly events: RendererEvents = {}) {
    this.gl = canvas.getContext("webgl2", {
      alpha: true, premultipliedAlpha: true, antialias: false, depth: false, stencil: false,
      preserveDrawingBuffer: false,
    });
    const lost = (e: Event) => {
      e.preventDefault();                          // allows the restore
      this.lost = true;
      this.error = "WebGL context lost; waiting for the browser to restore it...";
      this.events.lost?.();
    };
    const restored = () => {
      this.lost = false;
      this.error = null;
      this.init();
      if (this.img) this.setImage(this.img);
      this.events.restored?.();
    };
    canvas.addEventListener("webglcontextlost", lost);
    canvas.addEventListener("webglcontextrestored", restored);
    this.off = () => {
      canvas.removeEventListener("webglcontextlost", lost);
      canvas.removeEventListener("webglcontextrestored", restored);
    };
    if (!this.gl) {
      this.error = "WebGL2 is not available in this browser, so images cannot be shown "
        + "(enable hardware acceleration or use a current Chrome, Edge, Firefox or Safari; in the desktop app: "
        + "Connection > Open in Browser).";
      return;
    }
    this.init();
  }

  get ok(): boolean { return !!this.gl && !this.lost && !!this.prog; }

  private init() {
    const gl = this.gl!;
    this.cmap = ""; this.texW = this.texH = 0; this.hasImage = false; this.imgTex = null;
    this.maxTextureSize = gl.getParameter(gl.MAX_TEXTURE_SIZE) as number;
    const sh = (type: number, src: string) => {
      const s = gl.createShader(type)!;
      gl.shaderSource(s, src);
      gl.compileShader(s);
      if (!gl.getShaderParameter(s, gl.COMPILE_STATUS) && !gl.isContextLost()) {
        throw new Error("shader: " + gl.getShaderInfoLog(s));
      }
      return s;
    };
    try {
      const p = gl.createProgram()!;
      gl.attachShader(p, sh(gl.VERTEX_SHADER, VERT));
      gl.attachShader(p, sh(gl.FRAGMENT_SHADER, FRAG));
      gl.linkProgram(p);
      if (!gl.getProgramParameter(p, gl.LINK_STATUS) && !gl.isContextLost()) {
        throw new Error("program: " + gl.getProgramInfoLog(p));
      }
      this.prog = p;
    } catch (e) {
      this.prog = null;
      this.error = `WebGL2 setup failed: ${(e as Error).message}`;
      return;
    }
    const p = this.prog;
    const loc = (n: string) => gl.getUniformLocation(p, "u_" + n);
    this.u = {
      view: loc("view"), scale: loc("scale"), off: loc("off"), size: loc("size"), isize: loc("isize"),
      mode: loc("mode"), a: loc("a"), inv: loc("inv"), nan: loc("nan"), img: loc("img"), cmap: loc("cmap"), largest: loc("largest"),
    };
    this.vao = gl.createVertexArray();                // attribute-less: corners come from gl_VertexID
    this.cmapTex = this.texture(1);
    gl.texStorage2D(gl.TEXTURE_2D, 1, gl.RGBA8, 256, 1);
    gl.useProgram(p);
    gl.uniform1i(this.u.img, 0);
    gl.uniform1i(this.u.cmap, 1);
    gl.uniform3f(this.u.nan, NAN_RGB[0] / 255, NAN_RGB[1] / 255, NAN_RGB[2] / 255);
    gl.disable(gl.BLEND);
    gl.disable(gl.DEPTH_TEST);
  }

  private texture(unit: number): WebGLTexture {
    const gl = this.gl!, t = gl.createTexture()!;
    gl.activeTexture(gl.TEXTURE0 + unit);
    gl.bindTexture(gl.TEXTURE_2D, t);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, gl.NEAREST);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MAG_FILTER, gl.NEAREST);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_S, gl.CLAMP_TO_EDGE);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_T, gl.CLAMP_TO_EDGE);
    return t;
  }

  /** Uploads the image (texSubImage2D into the existing texture when the size is unchanged); null clears.
   *  Returns the time spent (ms). */
  setImage(img: ImageData2D | null): number {
    this.img = img;
    this.tooLarge = null;
    if (!img) { this.hasImage = false; return 0; }
    if (!this.ok) return 0;
    const gl = this.gl!, { width: w, height: h, data } = img;
    if (w > this.maxTextureSize || h > this.maxTextureSize) {
      this.tooLarge = `Image ${w}×${h} exceeds the maximum texture size of this GPU (${this.maxTextureSize} px).`;
      this.hasImage = false;
      return 0;
    }
    if (data.length < w * h || w < 1 || h < 1) {
      this.tooLarge = `Image data (${data.length} values) does not match its size ${w}×${h}.`;
      this.hasImage = false;
      return 0;
    }
    const t0 = performance.now();
    if (w !== this.texW || h !== this.texH || !this.imgTex) {
      if (this.imgTex) gl.deleteTexture(this.imgTex);
      this.imgTex = this.texture(0);
      gl.texStorage2D(gl.TEXTURE_2D, 1, gl.R32F, w, h);
      this.texW = w; this.texH = h;
    } else {
      gl.activeTexture(gl.TEXTURE0);
      gl.bindTexture(gl.TEXTURE_2D, this.imgTex);
    }
    gl.pixelStorei(gl.UNPACK_ALIGNMENT, 4);
    gl.texSubImage2D(gl.TEXTURE_2D, 0, 0, 0, w, h, gl.RED, gl.FLOAT, data);
    this.hasImage = true;
    return performance.now() - t0;
  }

  /** Message to show instead of the image, or null. */
  get message(): string | null { return this.error ?? this.tooLarge; }

  /** Draws the image (or clears). `sync` waits for the GPU (1-pixel readPixels) so that timings are honest. */
  render(p: RenderParams, sync = false): void {
    const gl = this.gl;
    if (!gl || !this.ok) return;
    gl.viewport(0, 0, p.width, p.height);
    gl.clearColor(0, 0, 0, 0);
    gl.clear(gl.COLOR_BUFFER_BIT);
    if (this.hasImage && this.imgTex) {
      const d = p.display, u = this.u;
      gl.activeTexture(gl.TEXTURE1);
      gl.bindTexture(gl.TEXTURE_2D, this.cmapTex);
      if (d.cmap !== this.cmap) {
        gl.pixelStorei(gl.UNPACK_ALIGNMENT, 4);
        gl.texSubImage2D(gl.TEXTURE_2D, 0, 0, 0, 256, 1, gl.RGBA, gl.UNSIGNED_BYTE, lutRGBA(d.cmap));
        this.cmap = d.cmap;
      }
      gl.activeTexture(gl.TEXTURE0);
      gl.bindTexture(gl.TEXTURE_2D, this.imgTex);
      gl.useProgram(this.prog);
      gl.bindVertexArray(this.vao);
      const { a, inv } = scaleRange(d.vmin, d.vmax, d.scale);
      gl.uniform2f(u.view, p.width, p.height);
      gl.uniform2f(u.scale, p.t.scale * p.kx, p.t.scale * p.ky);
      gl.uniform2f(u.off, p.t.ox * p.kx, p.t.oy * p.ky);
      gl.uniform2f(u.size, this.texW, this.texH);
      gl.uniform2i(u.isize, this.texW, this.texH);
      gl.uniform1i(u.mode, d.scale === "log" ? 1 : d.scale === "sqrt" ? 2 : 0);
      gl.uniform1f(u.a, a);
      gl.uniform1f(u.inv, inv);
      gl.uniform1i(u.largest, p.largest ? 1 : 0);
      gl.drawArrays(gl.TRIANGLE_STRIP, 0, 4);
      gl.bindVertexArray(null);
    }
    if (sync) gl.readPixels(0, 0, 1, 1, gl.RGBA, gl.UNSIGNED_BYTE, this.pixel);
  }

  /** The drawing buffer as RGBA rows from the top (debugging and tests); valid right after `render` in the
   *  same task (the buffer is not preserved). */
  readPixels(): { data: Uint8Array; width: number; height: number } {
    const gl = this.gl;
    if (!gl) return { data: new Uint8Array(0), width: 0, height: 0 };
    const w = gl.drawingBufferWidth, h = gl.drawingBufferHeight, raw = new Uint8Array(w * h * 4);
    gl.readPixels(0, 0, w, h, gl.RGBA, gl.UNSIGNED_BYTE, raw);
    const out = new Uint8Array(raw.length), row = w * 4;
    for (let y = 0; y < h; y++) out.set(raw.subarray((h - 1 - y) * row, (h - y) * row), y * row);
    return { data: out, width: w, height: h };
  }

  /** Simulates a context loss and restores it after `ms` (WEBGL_lose_context; debugging). */
  simulateContextLoss(ms = 500): boolean {
    const ext = this.gl?.getExtension("WEBGL_lose_context");
    if (!ext) return false;
    ext.loseContext();
    setTimeout(() => ext.restoreContext(), ms);
    return true;
  }

  dispose(): void {
    this.off();
    const gl = this.gl;
    if (gl && !gl.isContextLost()) {
      if (this.imgTex) gl.deleteTexture(this.imgTex);
      if (this.cmapTex) gl.deleteTexture(this.cmapTex);
      if (this.vao) gl.deleteVertexArray(this.vao);
      if (this.prog) gl.deleteProgram(this.prog);
    }
    this.img = null;
  }
}

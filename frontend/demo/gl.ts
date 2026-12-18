// Dev-only demo / benchmark of lib/gl (ImageView, Colorbar): open /demo/gl.html on the Vite dev server.
import { mount } from "svelte";
import GlDemo from "./GlDemo.svelte";

export default mount(GlDemo, { target: document.getElementById("app")! });

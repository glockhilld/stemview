// UI demo (dev server only): every lib/ui component, fake info tables and a plain 2D canvas DP view with overlay
// drawing and key hover. Not in the production build (vite builds index.html only).
import { mount } from "svelte";
import "../src/lib/ui/tokens.css";
import UiDemo from "./UiDemo.svelte";

export default mount(UiDemo, { target: document.getElementById("app")! });

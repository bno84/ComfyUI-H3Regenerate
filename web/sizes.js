// H3 Regenerate Sizes: a live panel with the sizes the node will output, and its notes and warnings.
//
// The panel recomputes as the inputs change, with web/sizes_math.js (a mirror of sizes.py). It reads the
// reference's size from the node that sends it: a preview image on that node, or the file a Load Image node
// names. When neither is there, for example inside a subgraph, it uses the size from the node's last run.
// The panel is not saved with the workflow.
import { api } from "../../scripts/api.js";
import { app } from "../../scripts/app.js";
import { inputSource } from "./links.js";
import { planSizes, threeDecimals } from "./sizes_math.js";

const NODE = "H3RegenerateSizes";
const MIN_WIDTH = 380;

function styles() {
  if (document.getElementById("h3-sizes-styles")) return;
  const style = document.createElement("style");
  style.id = "h3-sizes-styles";
  style.textContent = `
    .h3-sizes { box-sizing: border-box; width: 100%; min-width: 0; max-width: 100%; contain: inline-size;
      overflow: hidden; padding: 6px 8px; overflow-wrap: anywhere;
      background: var(--comfy-input-bg, #1d1d1d); border: 1px solid var(--border-color, #444); border-radius: 6px;
      color: var(--input-text, #ddd); font: 11px sans-serif; line-height: 1.4; }
    .h3-sizes table { width: 100%; border-collapse: collapse; table-layout: fixed; margin-bottom: 4px; }
    .h3-sizes th { width: 34%; text-align: left; font-weight: normal; color: var(--descrip-text, #9c9c9c); padding: 1px 0; }
    .h3-sizes td { font-variant-numeric: tabular-nums; padding: 1px 0; }
    .h3-sizes td.big { font-size: 13px; font-weight: 600; }
    .h3-sizes .muted { color: var(--descrip-text, #9c9c9c); }
    .h3-sizes p { margin: 4px 0 0; }
    .h3-sizes .warning { color: #f0b429; }
    .h3-sizes .error { color: #f06a6a; }
  `;
  document.head.append(style);
}

const value = (node, name) => node.widgets?.find((w) => w.name === name)?.value;

// Load Image's "sub/name.png [input]" widget value, as a /view URL.
function viewUrl(name) {
  const match = /^(.*?)(?: \[(input|output|temp)\])?$/.exec(String(name));
  const path = match[1], type = match[2] ?? "input";
  const slash = path.lastIndexOf("/");
  const params = new URLSearchParams({ filename: path.slice(slash + 1), type, subfolder: slash < 0 ? "" : path.slice(0, slash) });
  return api.apiURL(`/view?${params}`);
}

const fileSizes = new Map();
function fileSize(name, redraw) {
  if (!fileSizes.has(name)) {
    fileSizes.set(name, null);
    const img = new Image();
    img.onload = () => { fileSizes.set(name, [img.naturalWidth, img.naturalHeight]); redraw(); };
    img.onerror = () => fileSizes.set(name, "missing");
    img.src = viewUrl(name);
  }
  const size = fileSizes.get(name);
  return Array.isArray(size) ? size : null;
}

// [width, height, where it came from] or null.
function referenceSize(node) {
  const source = inputSource(node, "reference");
  const img = source?.imgs?.[source.imageIndex ?? 0] ?? source?.imgs?.[0];
  if (img?.naturalWidth) return [img.naturalWidth, img.naturalHeight, source.title ?? source.type];
  const file = source && value(source, "image");
  if (typeof file === "string" && file) {
    const size = fileSize(file, () => node.h3Sizes?.update(true));
    if (size) return [...size, source.title ?? source.type];
  }
  if (node.h3SizesLastRun) return [...node.h3SizesLastRun, "last run"];
  return null;
}

const dims = ([w, h]) => `${w} × ${h}`;
const fmt = (x) => String(threeDecimals(x));
function aspect([w, h]) {
  let a = w, b = h;
  while (b) [a, b] = [b, a % b];
  return `${w / a}:${h / a}`;
}

class SizesPanel {
  constructor(node) {
    this.node = node;
    this.root = document.createElement("div");
    this.root.className = "h3-sizes";
    // Measured on its own: the root's height is the one the frontend gives the widget.
    this.body = document.createElement("div");
    this.root.append(this.body);
    // During tab restore the widget can briefly be only a few pixels wide.
    // Never expose a height measured at that width to ComfyUI's layout pass.
    this.minHeight = 60;
    this.widget = node.addDOMWidget("sizes_panel", "sizes_panel", this.root, {
      serialize: false, hideOnZoom: false,
      getMinHeight: () => this.minHeight,
    });
    this.widget.serialize = false;
    this.observer = new ResizeObserver(() => this.fit());
    this.observer.observe(this.body);
    this.key = null;
    this.timer = setInterval(() => { if (this.root.isConnected) this.update(); }, 250);
    this.update();
  }

  update(force = false) {
    const node = this.node;
    const mode = value(node, "mode"), edge = value(node, "short_edge"), factor = Number(value(node, "target_factor"));
    const fixed = Boolean(value(node, "fixed_factor"));
    const ref = referenceSize(node);
    const key = JSON.stringify([mode, edge, factor, fixed, ref]);
    if (!force && key === this.key) return;
    this.key = key;

    const rows = [];
    const row = (label, text, cls = "") => {
      const tr = document.createElement("tr");
      const th = document.createElement("th");
      th.textContent = label;
      const td = document.createElement("td");
      td.textContent = text;
      if (cls) td.className = cls;
      tr.append(th, td);
      rows.push(tr);
    };
    const paragraphs = [];
    const para = (text, cls) => {
      const p = document.createElement("p");
      p.textContent = text;
      p.className = cls;
      paragraphs.push(p);
    };

    if (!ref) {
      row("Reference", "unknown", "muted");
      para("Connect a Load Image, or run the node once, to see the sizes.", "muted");
    } else {
      row("Reference", `${dims(ref)}  (${ref[2]})`);
      const plan = planSizes(ref[0], ref[1], mode, edge, factor, fixed);
      if (plan.error) {
        para(plan.error, "error");
      } else {
        row("Draft", dims(plan.draft), "big");
        row("Target", dims(plan.target), "big");
        row("Factor", fixed ? `${fmt(plan.factor)}  (fixed)` : `${fmt(plan.factor)}  (aimed for ${fmt(factor)})`);
        row("Aspect ratio", aspect(plan.target));
        for (const note of plan.notes) {
          const warning = note.startsWith("WARNING: ");
          para(warning ? `⚠ ${note.slice(9)}` : note, warning ? "warning" : "muted");
        }
      }
    }
    const table = document.createElement("table");
    table.append(...rows);
    this.body.replaceChildren(table, ...paragraphs);
    this.fit();
  }

  // Grows the node until the panel fits; never shrinks it below the size the user set.
  fit() {
    const node = this.node;
    if (this.removed) return;
    if (node.size[0] < MIN_WIDTH) node.setSize([MIN_WIDTH, node.size[1]]);
    // Allow room for the widget margins and panel padding. ResizeObserver
    // retries when the body has its actual layout width.
    if (!this.root.isConnected || this.body.offsetWidth < MIN_WIDTH - 60) return;
    const heightNeeded = Math.max(60, this.body.offsetHeight + 14);
    if (heightNeeded === this.minHeight) return;
    this.minHeight = heightNeeded;
    const needed = node.computeSize();
    const width = Math.max(node.size[0], MIN_WIDTH), height = Math.max(node.size[1], needed[1]);
    if (width !== node.size[0] || height !== node.size[1]) node.setSize([width, height]);
    node.setDirtyCanvas?.(true, true);
  }

  remove() {
    this.removed = true;
    this.observer.disconnect();
    clearInterval(this.timer);
  }
}

app.registerExtension({
  name: "bno84.H3Regenerate.Sizes",
  beforeRegisterNodeDef(nodeType, nodeData) {
    if (nodeData.name !== NODE) return;
    const onNodeCreated = nodeType.prototype.onNodeCreated;
    nodeType.prototype.onNodeCreated = function (...args) {
      const result = onNodeCreated?.apply(this, args);
      styles();
      this.h3Sizes = new SizesPanel(this);
      return result;
    };
    const onRemoved = nodeType.prototype.onRemoved;
    nodeType.prototype.onRemoved = function (...args) {
      this.h3Sizes?.remove();
      return onRemoved?.apply(this, args);
    };
    const onExecuted = nodeType.prototype.onExecuted;
    nodeType.prototype.onExecuted = function (output) {
      const result = onExecuted?.apply(this, arguments);
      const ref = output?.reference;
      if (Array.isArray(ref) && ref.length === 2) {
        this.h3SizesLastRun = ref.map(Number);
        this.h3Sizes?.update(true);
      }
      return result;
    };
  },
});

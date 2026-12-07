// H3 Regenerate Schedule: a chart of the schedule and a Load preset button above the node's inputs.
//
// The chart shows sigma against unshifted time t, from t = 1 (noise) on the left to 0 (clean) on the right: the
// shift curve, the strength, every evaluated step, the compressed tail and the final jump to clean. It redraws
// from the widget values, so it follows edits, undo and pasted values. The preset button only writes values
// into the inputs; neither it nor the chart is saved with the workflow.
//
// While the sigmas input is connected to an active source, the inputs and the button are greyed out and the chart
// plots the sigmas the node passed on in its last run. A muted or bypassed source sends nothing, so the node's
// own inputs apply again. Sigmas on a shifted grid are drawn like the node's own; others as points
// at the reference shift's t, joined by straight lines.
import { app } from "../../scripts/app.js";
import { inputIsLive } from "./links.js";
import { PRESET_GROUPS, REFERENCE_SHIFT, customGeometry, scheduleGeometry, shifted } from "./schedule_math.js";

const NODE = "H3RegenerateSchedule";
const INPUTS = ["strength", "steps", "shift", "compress"];
const HEIGHT = 210;
const VIEW = { width: 400, height: 210, left: 30, right: 10, top: 14, bottom: 30 };
const SVG = "http://www.w3.org/2000/svg";

function styles() {
  if (document.getElementById("h3-schedule-styles")) return;
  const style = document.createElement("style");
  style.id = "h3-schedule-styles";
  style.textContent = `
    .h3-schedule { box-sizing: border-box; width: 100%; height: 100%; padding: 4px 2px 2px;
      background: var(--comfy-input-bg, #1d1d1d); border: 1px solid var(--border-color, #444); border-radius: 6px; }
    .h3-schedule svg { display: block; width: 100%; height: 100%; overflow: visible; }
    .h3-schedule .grid { stroke: var(--border-color, #3a3a3a); stroke-width: 1; opacity: .7; }
    .h3-schedule .tick, .h3-schedule .axis, .h3-schedule .note { fill: var(--descrip-text, #9c9c9c); font: 10px sans-serif; }
    .h3-schedule .curve { fill: none; stroke: #338ced; stroke-width: 1.5; opacity: .3; }
    .h3-schedule .steps { fill: none; stroke: #338ced; stroke-width: 2; stroke-linecap: round; }
    .h3-schedule .jump { fill: none; stroke: #338ced; stroke-width: 1.5; stroke-dasharray: 4 3; opacity: .8; }
    .h3-schedule .point { fill: #338ced; stroke: var(--comfy-input-bg, #1d1d1d); stroke-width: 2; }
    .h3-schedule .clean { fill: var(--comfy-input-bg, #1d1d1d); stroke: var(--descrip-text, #9c9c9c); stroke-width: 1.5; }
    .h3-schedule .value { fill: var(--input-text, #eee); font: 10.5px sans-serif; font-variant-numeric: tabular-nums; }
    .h3-schedule .strength { stroke: var(--input-text, #ddd); stroke-width: 1; stroke-dasharray: 2 3; opacity: .6; }
    .h3-schedule .hatch { stroke: var(--descrip-text, #888); stroke-width: 1.2; opacity: .45; }
    .h3-schedule .custom { fill: none; stroke: #338ced; stroke-width: 2; stroke-linejoin: round; }
  `;
  document.head.append(style);
}

function widget(node, name) {
  return node.widgets?.find((w) => w.name === name);
}

const trim = (value, digits) => value.toFixed(digits).replace(/0+$/, "").replace(/\.$/, "");

class ScheduleChart {
  constructor(node) {
    this.node = node;
    this.root = document.createElement("div");
    this.root.className = "h3-schedule";
    this.svg = document.createElementNS(SVG, "svg");
    this.svg.setAttribute("viewBox", `0 0 ${VIEW.width} ${VIEW.height}`);
    this.svg.setAttribute("role", "img");
    this.root.append(this.svg);
    this.widget = node.addDOMWidget("schedule_chart", "schedule_chart", this.root, {
      serialize: false, hideOnZoom: false, getMinHeight: () => HEIGHT,
    });
    this.widget.serialize = false;
    // Above the inputs. Unsaved widgets are skipped when values are saved and restored, so the order is safe.
    node.widgets.splice(node.widgets.indexOf(this.widget), 1);
    node.widgets.unshift(this.widget);

    this.button = node.addWidget("button", "Load preset…", null, (...args) => this.presetMenu(args), { serialize: false });
    this.button.serialize = false;
    // Between the chart and the first input.
    node.widgets.splice(node.widgets.indexOf(this.button), 1);
    node.widgets.splice(1, 0, this.button);

    this.custom = null;
    this.live = null;
    this.drawn = null;
    this.timer = setInterval(() => { if (this.root.isConnected) this.update(); }, 200);
    this.update();
  }

  remove() {
    clearInterval(this.timer);
  }

  // Polled with the widget values, as muting or bypassing the source fires no event here.
  connected() {
    return inputIsLive(this.node, "sigmas");
  }

  // Grey out what a connected schedule replaces; forget plotted sigmas once the link is removed.
  sync() {
    if (this.node.inputs?.find((slot) => slot.name === "sigmas")?.link == null) this.custom = null;
    this.update();
  }

  executed(sigmas) {
    this.custom = Array.isArray(sigmas) ? sigmas.map(Number) : null;
    this.update();
  }

  values() {
    return Object.fromEntries(INPUTS.map((name) => [name, widget(this.node, name)?.value]));
  }

  update() {
    const live = this.connected();
    if (live !== this.live) {
      this.live = live;
      for (const target of [this.button, ...INPUTS.map((name) => widget(this.node, name))])
        if (target) target.disabled = live;
      this.node.setDirtyCanvas?.(true, true);
    }
    const values = this.values();
    const custom = live ? this.custom ?? [] : null;
    const key = JSON.stringify([values, custom]);
    if (key === this.drawn) return;
    this.drawn = key;
    this.draw(values, custom);
  }

  presetMenu(args) {
    if (this.button.disabled) return;
    const event = args.find((arg) => arg instanceof Event) ?? app.canvas?.last_mouse_event;
    const entries = PRESET_GROUPS.flatMap((group, i) => [
      ...(i ? [null] : []),
      { content: group.title, disabled: true },
      ...group.presets.map((preset) => ({ content: preset.label, callback: () => this.load(preset.values) })),
    ]);
    new globalThis.LiteGraph.ContextMenu(entries, { event, title: "Load preset" });
  }

  load(values) {
    for (const [name, value] of Object.entries(values)) {
      const target = widget(this.node, name);
      if (!target) continue;
      target.value = value;
      target.callback?.(value, app.canvas, this.node);
    }
    this.update();
    this.node.setDirtyCanvas?.(true, true);
  }

  // custom: null for the node's own schedule, else the connected sigmas from the last run ([] before one).
  draw({ strength, steps, shift, compress }, custom) {
    const svg = this.svg;
    svg.replaceChildren();
    const { width, height, left, right, top, bottom } = VIEW;
    const plotWidth = width - left - right, plotHeight = height - top - bottom;
    const x = (t) => left + (1 - t) * plotWidth;
    const y = (sigma) => top + (1 - sigma) * plotHeight;
    const add = (name, attrs, parent = svg) => {
      const element = document.createElementNS(SVG, name);
      for (const [key, value] of Object.entries(attrs)) element.setAttribute(key, value);
      parent.append(element);
      return element;
    };
    const text = (attrs, content) => { add("text", attrs).textContent = content; };

    const defs = add("defs", {});
    const hatch = add("pattern", { id: `h3-hatch-${this.node.id}`, width: 6, height: 6, patternUnits: "userSpaceOnUse",
                                   patternTransform: "rotate(45)" }, defs);
    add("line", { class: "hatch", x1: 0, y1: 0, x2: 0, y2: 6 }, hatch);
    for (let i = 0; i <= 4; i++) {
      const v = i / 4;
      add("line", { class: "grid", x1: left, x2: left + plotWidth, y1: y(v), y2: y(v) });
      add("line", { class: "grid", x1: x(v), x2: x(v), y1: top, y2: top + plotHeight });
      text({ class: "tick", x: left - 5, y: y(v) + 3, "text-anchor": "end" }, trim(v, 2) || "0");
      text({ class: "tick", x: x(v), y: top + plotHeight + 12, "text-anchor": "middle" }, trim(v, 2) || "0");
    }
    text({ class: "axis", x: left + plotWidth / 2, y: height - 2, "text-anchor": "middle" }, "t   1 = noise  →  0 = clean");
    text({ class: "axis", x: 4, y: top - 4 }, "σ");

    const middle = (content) => {
      text({ class: "note", x: left + plotWidth / 2, y: top + plotHeight / 2, "text-anchor": "middle" }, content);
      this.svg.setAttribute("aria-label", content);
    };
    let geometry, label = null;
    if (custom) {
      if (!custom.length) return middle("Run this node to plot the connected sigmas.");
      geometry = customGeometry(custom);
      if (!geometry) return middle("The connected sigmas are not a refine schedule.");
      if (geometry.fit) {
        ({ strength, steps, shift, compress } = geometry.fit);
        label = `connected · shift ${trim(shift, 2)}${compress ? `, compress ${trim(compress, 2)}` : ""}`;
      } else {
        label = `connected · no shifted grid, placed at shift ${REFERENCE_SHIFT}`;
      }
    } else {
      geometry = scheduleGeometry(strength, steps, shift, compress);
      if (!geometry) return middle("These settings give no schedule.");
    }
    // Top right, clear of the steps, which start at the strength further left.
    if (label) text({ class: "note", x: left + plotWidth - 4, y: top + 11, "text-anchor": "end" }, label);
    const { evaluated, tStart, tEnd } = geometry;
    const grid = !custom || geometry.fit;
    if (!grid) strength = evaluated[0].sigma;
    if (grid && compress > 0) {
      add("rect", { x: x(tEnd), y: top, width: x(0) - x(tEnd), height: plotHeight, fill: `url(#${hatch.id})` });
      if (!label) text({ class: "note", x: x(tEnd) - 3, y: top + 11, "text-anchor": "end" }, `compress ${trim(compress, 2)}`);
    }
    const path = (from, to, samples) => {
      let d = "";
      for (let i = 0; i <= samples; i++) {
        const t = from + (to - from) * i / samples;
        d += `${i ? "L" : "M"}${x(t).toFixed(1)},${y(shifted(shift, t)).toFixed(1)}`;
      }
      return d;
    };
    const last = evaluated[evaluated.length - 1];
    if (grid) {
      add("path", { class: "curve", d: path(0, 1, 120) });
      if (evaluated.length > 1) add("path", { class: "steps", d: path(last.t, tStart, 60) });
    } else if (evaluated.length > 1) {
      add("path", { class: "custom", d: evaluated.map(({ t, sigma }, i) => `${i ? "L" : "M"}${x(t).toFixed(1)},${y(sigma).toFixed(1)}`).join("") });
    }
    add("line", { class: "strength", x1: x(tStart), x2: x(tStart), y1: y(strength), y2: top + plotHeight });
    add("line", { class: "strength", x1: left, x2: x(tStart), y1: y(strength), y2: y(strength) });
    text({ class: "note", x: x(tStart) - 4, y: top + plotHeight - 5, "text-anchor": "end" }, `strength ${trim(strength, 3)}`);
    add("line", { class: "jump", x1: x(last.t), y1: y(last.sigma), x2: x(0), y2: y(0) });
    add("circle", { class: "clean", cx: x(0), cy: y(0), r: 3.5 });
    evaluated.forEach(({ t, sigma }, i) => {
      const point = add("circle", { class: "point", cx: x(t), cy: y(sigma), r: 4.5 });
      add("title", {}, point).textContent = `step ${i + 1}: t ${t.toFixed(3)}, σ ${sigma.toFixed(3)}`;
      if (evaluated.length <= 6 || i === 0 || i === evaluated.length - 1)
        text({ class: "value", x: x(t) + 4, y: y(sigma) - 7 }, sigma.toFixed(3));
    });
    this.svg.setAttribute("aria-label",
      `Schedule: sigmas ${geometry.sigmas.map((s) => s.toFixed(3)).join(", ")}`);
  }
}

app.registerExtension({
  name: "bno84.H3Regenerate.Schedule",
  beforeRegisterNodeDef(nodeType, nodeData) {
    if (nodeData.name !== NODE) return;
    for (const name of ["onConnectionsChange", "onConfigure"]) {
      const original = nodeType.prototype[name];
      nodeType.prototype[name] = function (...args) {
        const result = original?.apply(this, args);
        this.scheduleChart?.sync();
        return result;
      };
    }
    const onExecuted = nodeType.prototype.onExecuted;
    nodeType.prototype.onExecuted = function (output) {
      const result = onExecuted?.apply(this, arguments);
      this.scheduleChart?.executed(output?.sigmas);
      return result;
    };
    const onRemoved = nodeType.prototype.onRemoved;
    nodeType.prototype.onRemoved = function (...args) {
      this.scheduleChart?.remove();
      return onRemoved?.apply(this, args);
    };
  },
  nodeCreated(node) {
    if (node.comfyClass !== NODE) return;
    styles();
    node.scheduleChart = new ScheduleChart(node);
    node.scheduleChart.sync();
    const [width, height] = node.computeSize();
    node.setSize([Math.max(node.size[0], 340, width), Math.max(node.size[1], height)]);
  },
});

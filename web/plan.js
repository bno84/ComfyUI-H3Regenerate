// H3 Regenerate Plan: grey out sigma_schedule, strength and steps while the sigmas input is connected to an
// active source. The plan ignores them then and takes the schedule, and its step count, from the connected
// sigmas. A muted or bypassed source sends nothing, so they apply again.
import { app } from "../../scripts/app.js";
import { inputIsLive } from "./links.js";

const NODE = "H3RegeneratePlan";
const REPLACED = ["sigma_schedule", "strength", "steps"];

// Marks the canvas dirty only on a change, as it also runs on every redraw.
function sync(node) {
  const live = inputIsLive(node, "sigmas");
  if (live === node.h3SigmasLive) return;
  node.h3SigmasLive = live;
  for (const widget of node.widgets ?? []) {
    if (REPLACED.includes(widget.name)) widget.disabled = live;
  }
  node.setDirtyCanvas?.(true, true);
}

app.registerExtension({
  name: "bno84.H3Regenerate.Plan",
  beforeRegisterNodeDef(nodeType, nodeData) {
    if (nodeData.name !== NODE) return;
    const onConnectionsChange = nodeType.prototype.onConnectionsChange;
    nodeType.prototype.onConnectionsChange = function (...args) {
      const result = onConnectionsChange?.apply(this, args);
      sync(this);
      return result;
    };
    // Muting or bypassing the source fires no event here, but redraws the canvas.
    const onDrawForeground = nodeType.prototype.onDrawForeground;
    nodeType.prototype.onDrawForeground = function (...args) {
      const result = onDrawForeground?.apply(this, args);
      sync(this);
      return result;
    };
    const onConfigure = nodeType.prototype.onConfigure;
    nodeType.prototype.onConfigure = function (...args) {
      const result = onConfigure?.apply(this, args);
      sync(this);
      return result;
    };
  },
  nodeCreated(node) {
    if (node.comfyClass === NODE) sync(node);
  },
});

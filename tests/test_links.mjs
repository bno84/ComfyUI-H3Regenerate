// Run with: node --test tests/*.mjs
import assert from "node:assert/strict";
import test from "node:test";
import { inputIsLive } from "../web/links.js";

// A chain source -> ... -> target over links 1, 2, ...; each entry is [type, mode, inputs].
function chain(...sources) {
  const nodes = new Map(), links = new Map();
  sources.forEach(([type, mode, inputType], i) => {
    const id = i + 1;
    const inputs = i ? [{ name: "in", type: inputType ?? "SIGMAS", link: i }] : [];
    nodes.set(id, { id, type, mode, inputs, outputs: [{ type: "SIGMAS" }] });
    links.set(id, { origin_id: id, origin_slot: 0 });
  });
  const graph = { links, getNodeById: (id) => nodes.get(id) };
  return { graph, inputs: [{ name: "sigmas", link: sources.length }] };
}

test("a link counts only while its source is active", () => {
  assert.equal(inputIsLive(chain(["ManualSigmas", 0]), "sigmas"), true);
  assert.equal(inputIsLive(chain(["ManualSigmas", 2]), "sigmas"), false);
  assert.equal(inputIsLive(chain(["ManualSigmas", 4]), "sigmas"), false);
  assert.equal(inputIsLive({ graph: chain().graph, inputs: [{ name: "sigmas", link: null }] }, "sigmas"), false);
});

test("reroutes and bypassed nodes pass on their own input", () => {
  assert.equal(inputIsLive(chain(["ManualSigmas", 0], ["Reroute", 0, "*"]), "sigmas"), true);
  assert.equal(inputIsLive(chain(["ManualSigmas", 2], ["Reroute", 0, "*"]), "sigmas"), false);
  assert.equal(inputIsLive(chain(["ManualSigmas", 0], ["SplitSigmas", 4]), "sigmas"), true);
  assert.equal(inputIsLive(chain(["ManualSigmas", 0], ["SplitSigmas", 4, "MODEL"]), "sigmas"), false);
  assert.equal(inputIsLive(chain(["ManualSigmas", 0], ["SplitSigmas", 2]), "sigmas"), false);
});

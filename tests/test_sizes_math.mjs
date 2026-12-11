// Run with: node --test tests/*.mjs
import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import test from "node:test";
import { GRID, MODES, centerCrop, planSizes } from "../web/sizes_math.js";

const { cases } = JSON.parse(readFileSync(new URL("./sizes_cases.json", import.meta.url)));

test("reproduces the cases sizes.py reproduces", () => {
  for (const c of cases) {
    const got = planSizes(...c.reference, c.mode, c.short_edge, c.target_factor, c.fixed_factor);
    const label = JSON.stringify([c.reference, c.mode, c.short_edge, c.target_factor, c.fixed_factor]);
    assert.deepEqual([got.draft, got.target, got.notes], [c.draft, c.target, c.notes], label);
    assert.ok(Math.abs(got.factor - c.factor) < 1e-12, label);
  }
});

test("both sizes are on the grid with the same aspect ratio", () => {
  for (const c of cases) {
    const { draft, target } = planSizes(...c.reference, c.mode, c.short_edge, c.target_factor, c.fixed_factor);
    for (const side of [...draft, ...target]) assert.equal(side % GRID, 0);
    assert.equal(draft[0] * target[1], draft[1] * target[0]);
  }
});

test("refuses what the node refuses", () => {
  assert.ok(planSizes(0, 100, MODES[0], 704, 2).error);
  assert.ok(planSizes(100, 100, "sideways", 704, 2).error);
  assert.ok(planSizes(100, 100, MODES[0], 704, 1).error);
});

test("crops never expand", () => {
  assert.deepEqual(centerCrop(1920, 1080, 1056, 576), [1920, 1047]);
});

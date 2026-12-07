// Run with: node --test tests/*.mjs
import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import test from "node:test";
import { MAX_STEPS, PRESET_GROUPS, REFERENCE_SHIFT, customGeometry, fitSchedule, scheduleGeometry, scheduleSigmas, shifted, unshifted }
  from "../web/schedule_math.js";

const { cases } = JSON.parse(readFileSync(new URL("./schedule_cases.json", import.meta.url)));
const close = (a, b) => assert.ok(Math.abs(a - b) < 1e-12, `${a} != ${b}`);

test("reproduces the cases schedule.py reproduces", () => {
  for (const { strength, steps, shift, compress, sigmas } of cases) {
    const got = scheduleSigmas(strength, steps, shift, compress);
    assert.equal(got.length, sigmas.length);
    got.forEach((value, i) => close(value, sigmas[i]));
  }
});

test("shift and its inverse agree", () => {
  for (const shift of [1, 6, 10]) for (const t of [0.1, 0.4, 0.9]) close(unshifted(shift, shifted(shift, t)), t);
});

test("refuses the settings the node refuses", () => {
  for (const args of [[0, 3, 6, 0], [1, 3, 6, 0], [0.8, 0, 6, 0], [0.8, MAX_STEPS + 1, 6, 0], [0.8, 3, 0, 0], [0.8, 3, 6, 1]]) {
    assert.equal(scheduleSigmas(...args), null, String(args));
  }
});

test("the chart's geometry", () => {
  const g = scheduleGeometry(0.8, 3, 6, 0.25);
  close(g.tStart, 0.4);
  close(g.tEnd, 0.1);
  assert.equal(g.evaluated.length, 3);
  close(g.evaluated[2].t, 0.2);
  close(g.evaluated[2].sigma, 0.6);
});

test("presets hold valid values for every input, grouped by their step count", () => {
  for (const { title, presets } of PRESET_GROUPS) {
    const steps = Number.parseInt(title, 10);
    for (const { label, values } of presets) {
      assert.deepEqual(Object.keys(values).sort(), ["compress", "shift", "steps", "strength"], label);
      assert.equal(values.steps, steps, label);
      assert.ok(scheduleSigmas(values.strength, values.steps, values.shift, values.compress), label);
    }
  }
});

test("custom sigmas on a shifted grid are recognised as the settings that make them", () => {
  for (const { strength, steps, shift, compress, sigmas } of cases) {
    if (steps < 2 || (steps === 2 && compress && shift !== REFERENCE_SHIFT)) continue;
    const fit = fitSchedule(sigmas);
    assert.ok(fit, JSON.stringify({ strength, steps, shift, compress }));
    scheduleSigmas(fit.strength, fit.steps, fit.shift, fit.compress).forEach((value, i) => assert.ok(Math.abs(value - sigmas[i]) < 5e-4));
  }
  assert.deepEqual(fitSchedule(scheduleSigmas(0.8, 3, 8, 0.15)), { strength: 0.8, steps: 3, shift: 8, compress: 0.15 });
  assert.deepEqual(fitSchedule(scheduleSigmas(0.8, 2, 6, 0.25)), { strength: 0.8, steps: 2, shift: 6, compress: 0.25 });
  assert.deepEqual(fitSchedule([0.909, 0.811, 0.612, 0]), { strength: 0.909, steps: 3, shift: 6, compress: 0 });
});

test("custom sigmas off every grid are plotted as points at the reference shift", () => {
  // Open-H3's published 3-step schedule: hand-picked times 0.626, 0.5 and 0.25 on the shift-6 curve.
  const g = customGeometry([0.909375, 6 / 7, 2 / 3, 0]);
  assert.equal(g.fit, null);
  [0.6258, 0.5, 0.25].forEach((t, i) => assert.ok(Math.abs(g.evaluated[i].t - t) < 1e-4));
  assert.equal(customGeometry([0.8, 0]).fit, null);
  for (const bad of [[0.8], [1, 0.5, 0], [0.8, 0.9, 0], [0.8, 0.4, 0.1], "0.8, 0"]) assert.equal(customGeometry(bad), null, String(bad));
});

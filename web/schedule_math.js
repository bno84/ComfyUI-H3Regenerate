// Schedule math shared by the H3 Regenerate Schedule chart and its tests. Mirrors schedule.py; both must
// reproduce tests/schedule_cases.json.

export const MAX_STEPS = 16;

// Sigma for unshifted time t, and back.
export const shifted = (shift, t) => shift * t / (1 + (shift - 1) * t);
export const unshifted = (shift, sigma) => sigma / (shift - (shift - 1) * sigma);

// Descending sigmas: strength first, one per step, then the final 0. Null for settings the node refuses.
export function scheduleSigmas(strength, steps, shift, compress) {
  if (!(strength > 0 && strength < 1) || !(steps >= 1 && steps <= MAX_STEPS) || !(shift > 0)
      || !(compress >= 0 && compress < 1)) return null;
  const tStart = unshifted(shift, strength);
  const tEnd = compress * tStart;
  const sigmas = [strength];
  for (let i = 1; i < steps; i++) sigmas.push(shifted(shift, tStart - i * (tStart - tEnd) / steps));
  sigmas.push(0);
  return sigmas;
}

// What the chart draws: the evaluated steps in t and sigma, and where the spacing ends.
export function scheduleGeometry(strength, steps, shift, compress) {
  const sigmas = scheduleSigmas(strength, steps, shift, compress);
  if (!sigmas) return null;
  const tStart = unshifted(shift, strength);
  const evaluated = sigmas.slice(0, -1).map((sigma) => ({ t: unshifted(shift, sigma), sigma }));
  return { sigmas, evaluated, tStart, tEnd: compress * tStart };
}

// Shift used to place custom sigmas that lie on no shifted grid: Open-H3's refine grid.
export const REFERENCE_SHIFT = 6;
const FIT_TOLERANCE = 5e-4;

const maxError = (a, b) => (a && a.length === b.length ? Math.max(...a.map((v, i) => Math.abs(v - b[i]))) : Infinity);

// Custom sigmas the plan accepts: strictly descending from below 1 to a final 0, at least one step.
export function validSigmas(sigmas) {
  return Array.isArray(sigmas) && sigmas.length >= 2 && sigmas.at(-1) === 0 && sigmas[0] > 0 && sigmas[0] < 1
    && sigmas.every((v, i) => i === 0 || v < sigmas[i - 1]);
}

// The node settings that reproduce custom sigmas, or null when they lie on no shifted grid. Compress 0 is tried
// first, over every shift. Then compress may vary: with three or more steps their spacing fixes it for each shift;
// two steps fit some compress at any shift, so only the reference shift counts there.
export function fitSchedule(sigmas) {
  if (!validSigmas(sigmas) || sigmas.length < 3 || sigmas.length > MAX_STEPS + 1) return null;
  const strength = sigmas[0], steps = sigmas.length - 1;
  const spacedCompress = (shift) => {
    const t0 = unshifted(shift, strength), spacing = (t0 - unshifted(shift, sigmas[steps - 1])) / (steps - 1);
    return (t0 - steps * spacing) / t0;
  };
  const searches = [{ shifts: [1, 30], compressOf: () => 0 },
                    steps > 2 ? { shifts: [1, 30], compressOf: spacedCompress }
                              : { shifts: [REFERENCE_SHIFT, REFERENCE_SHIFT], compressOf: spacedCompress }];
  for (const { shifts: [low, high], compressOf } of searches) {
    const error = (shift) => {
      const compress = compressOf(shift);
      return compress >= 0 && compress <= 0.95 ? maxError(scheduleSigmas(strength, steps, shift, compress), sigmas) : Infinity;
    };
    let best = low;
    for (let shift = low; shift <= high; shift += 0.01) if (error(shift) < error(best)) best = shift;
    for (let step = 0.005; step > 1e-7; step /= 2)
      for (const shift of [best - step, best + step]) if (shift >= low && shift <= high && error(shift) < error(best)) best = shift;
    if (!(error(best) <= FIT_TOLERANCE)) continue;
    // Prefer the values a person would type, when they fit as well.
    const round = { strength, steps, shift: Math.round(best * 10) / 10, compress: Math.round(compressOf(best) * 100) / 100 };
    if (maxError(scheduleSigmas(strength, steps, round.shift, round.compress), sigmas) <= FIT_TOLERANCE) return round;
    return { strength, steps, shift: best, compress: compressOf(best) };
  }
  return null;
}

// What the chart draws for custom sigmas: the fitted grid when there is one, otherwise the points themselves,
// placed at the reference shift's t and joined by straight lines.
export function customGeometry(sigmas) {
  if (!validSigmas(sigmas)) return null;
  const fit = fitSchedule(sigmas);
  if (fit) return { fit, ...scheduleGeometry(fit.strength, fit.steps, fit.shift, fit.compress) };
  const evaluated = sigmas.slice(0, -1).map((sigma) => ({ t: unshifted(REFERENCE_SHIFT, sigma), sigma }));
  return { fit: null, sigmas, evaluated, tStart: evaluated[0].t, tEnd: evaluated.at(-1).t };
}

// Values the Load preset button writes into the node's inputs, grouped by step count. Nothing refers to a preset by
// name, so the list can change freely; a saved workflow keeps the values it holds.
export const PRESET_GROUPS = [
  { title: "3 steps", presets: [
    // The published 3-step schedule (0.909375, 6/7, 2/3) is not an even grid; shift 10 matches its last step.
    { label: "Open-H3-Regenerate-2K release, approx.", values: { strength: 0.909, steps: 3, shift: 10, compress: 0 } },
    { label: "Open-H3-Regenerate-2K shift-6", values: { strength: 0.909, steps: 3, shift: 6, compress: 0 } },
    { label: "bno84 shift-8 compressed", values: { strength: 0.8, steps: 3, shift: 8, compress: 0.15 } },
  ] },
  { title: "2 steps", presets: [
    { label: "Open-H3-Regenerate-2K shift-6", values: { strength: 0.7, steps: 2, shift: 6, compress: 0 } },
    { label: "bno84 shift-6 compressed", values: { strength: 0.8, steps: 2, shift: 6, compress: 0.25 } },
  ] },
];

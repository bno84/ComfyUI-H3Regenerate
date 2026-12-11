// Size search shared by the H3 Regenerate Sizes panel and its tests. Mirrors sizes.py; both must reproduce
// tests/sizes_cases.json. Rounding is half up, as in sizes.py.

export const GRID = 32;
export const FACTORS = ["1.5", "2.0", "2.25", "2.5"];
export const MODES = ["draft → target", "target → draft"];
export const MAX_SIDE = 16384;
const FACTOR_REACH = 1.5;
const LONG_REACH = 1.25;

const roundHalfUp = (x) => Math.floor(x + 0.5);

// Python's "{:g}" for the values the notes print, and three_decimals for factors.
const g = (x) => String(Number(x.toPrecision(6)));
export const threeDecimals = (x) => Math.floor(x * 1000 + 0.5) / 1000;

function gcd(a, b) {
  while (b) [a, b] = [b, a % b];
  return a;
}

// Python compares tuples element by element; so does this.
function less(a, b) {
  for (let i = 0; i < a.length; i++) if (a[i] !== b[i]) return a[i] < b[i];
  return false;
}

export function centerCrop(width, height, outWidth, outHeight) {
  if (width * outHeight > height * outWidth) return [roundHalfUp(height * outWidth / outHeight), height];
  return [width, roundHalfUp(width * outHeight / outWidth)];
}

const CROP_WEIGHT = 4.0;
const UPSCALE_WEIGHT = 8.0;
const SIZE_WEIGHT = 8.0;
const HINT_REACH = 2;
const HINT_SHARE = 0.5;
const HINT_MIN = 0.02;

// The share of the reference a crop removes, in percent to one decimal.
export const cropPercent = (cropCost) => Math.floor((1 - Math.exp(-cropCost)) * 1000 + 0.5) / 10;

// The best { key, s0, l0, s1, l1, actual } for the deciding stage's short edges in grid units, or null.
// fixed = [n, d] only considers the exact factor n / d.
function search(edges, shortEdge, factor, draftDecides, refShort, refLong, belowFactorCost = Infinity, fixed = null) {
  const ratio = refLong / refShort;
  let best = null;
  for (const s0 of edges) {
    const other = draftDecides ? s0 * factor : s0 / factor;
    const sizeCost = Math.abs(Math.log(s0 * GRID / shortEdge));
    let others;
    if (fixed) {
      const [n, d] = draftDecides ? fixed : [fixed[1], fixed[0]];
      if ((s0 * n) % d) continue;
      others = [s0 * n / d];
    } else {
      others = [];
      for (let s1 = Math.max(1, Math.floor(other / FACTOR_REACH)); s1 <= Math.ceil(other * FACTOR_REACH); s1++) others.push(s1);
    }
    for (const s1 of others) {
      const actual = draftDecides ? s1 / s0 : s0 / s1;
      if (actual <= 1) continue;
      const factorCost = Math.abs(Math.log(actual / factor));
      if (factorCost >= belowFactorCost) continue;
      for (let l0 = s0; l0 <= Math.ceil(s0 * ratio * LONG_REACH); l0++) {
        if ((l0 * s1) % s0) continue; // the other stage's long side would be off the grid
        const l1 = l0 * s1 / s0;
        const cropCost = Math.abs(Math.log(l0 / s0 / ratio));
        const [ts, tl] = draftDecides ? [s1, l1] : [s0, l0];
        // 0 when the target is a crop of the reference, without upscaling it
        const upscale = Math.max(0, Math.log(ts * GRID / refShort), Math.log(tl * GRID / refLong));
        const total = CROP_WEIGHT * cropCost + factorCost + SIZE_WEIGHT * sizeCost + UPSCALE_WEIGHT * upscale;
        // rounded, so near-ties break the same way as in sizes.py, whose log may differ in the last bit
        const key = [...[total, upscale, cropCost, sizeCost, factorCost].map((v) => Math.floor(v * 1e9 + 0.5) / 1e9), s0, l0];
        if (!best || less(key, best.key)) best = { key, s0, l0, s1, l1, actual };
      }
    }
  }
  return best;
}

// { draft: [w, h], target: [w, h], factor, notes } or { error } for inputs the node refuses.
// factor as [numerator, denominator] with the smallest denominator up to 16, for fixed factors.
export function exactRatio(factor) {
  for (let d = 1; d <= 16; d++) {
    const n = roundHalfUp(factor * d);
    if (Math.abs(n / d - factor) < 1e-9) return [n, d];
  }
  return null;
}

// With fixedFactor the factor is exact, and the short edge moves to the nearest value that allows it on the grid.
export function planSizes(refWidth, refHeight, mode, shortEdge, factor, fixedFactor = false) {
  if (!MODES.includes(mode)) return { error: `unknown mode ${mode}` };
  if (!(refWidth >= 1 && refHeight >= 1)) return { error: "the reference image is empty" };
  if (!(factor > 1)) return { error: `factor must be above 1, got ${factor}` };
  const draftDecides = mode === MODES[0];
  const portrait = refHeight > refWidth;
  const refShort = Math.min(refWidth, refHeight), refLong = Math.max(refWidth, refHeight);
  // shortEdge is kept: on the grid exactly, otherwise one of its two neighbours on it
  const freeEdges = [...new Set([Math.max(1, Math.floor(shortEdge / GRID)), Math.max(1, Math.ceil(shortEdge / GRID))])];
  let edges = freeEdges;
  const fixed = fixedFactor ? exactRatio(factor) : null;
  if (fixedFactor && !fixed) return { error: `factor ${factor} has no exact ratio with a denominator up to 16` };
  if (fixed) {
    // an exact factor n/d needs the deciding short edge to be a multiple of d (draft) or n (target)
    const period = draftDecides ? fixed[1] : fixed[0];
    edges = [];
    for (let e = Math.max(1, freeEdges[0] - period); e <= freeEdges[freeEdges.length - 1] + period; e++) edges.push(e);
  }
  const best = search(edges, shortEdge, factor, draftDecides, refShort, refLong, Infinity, fixed);
  if (!best) return { error: `no draft is smaller than a ${shortEdge} px target short edge on the ${GRID} px grid` };
  const { key, s0, l0, s1, l1, actual } = best;

  // The alternatives, as hints: the best size with a closer factor, and a nearby short edge that costs much less
  // (not counting the chosen size's distance from an off-grid shortEdge).
  const hints = [];
  if (fixed) {
    // with a fixed factor, the free factor's best size is only a hint
    const free = search(freeEdges, shortEdge, factor, draftDecides, refShort, refLong);
    if (free && free.key[0] < key[0] - 1e-9) {
      hints.push(`Hint: without fixed_factor, short_edge ${free.s0 * GRID} px gives factor ${g(threeDecimals(free.actual))} `
        + `and would ${costs(free.key)}.`);
    }
  } else {
    const closer = search(edges, shortEdge, factor, draftDecides, refShort, refLong, key[4] - 1e-9);
    if (closer) hints.push(`Hint: factor ${g(threeDecimals(closer.actual))} would ${costs(closer.key)}.`);
  }
  let nearby = null;
  const own = key[0] - SIZE_WEIGHT * key[3];
  if (!fixed && own > HINT_MIN) {
    for (let alt = Math.max(1, s0 - HINT_REACH); alt <= s0 + HINT_REACH; alt++) {
      const other = alt !== s0 ? search([alt], alt * GRID, factor, draftDecides, refShort, refLong) : null;
      if (other && other.key[0] < HINT_SHARE * own && (!nearby || less(other.key, nearby.key))) nearby = other;
    }
  }
  if (nearby) {
    hints.push(`Hint: short_edge ${nearby.s0 * GRID} px gives factor ${g(threeDecimals(nearby.actual))} and would ${costs(nearby.key)}.`);
  }
  const [[ds, dl], [ts, tl]] = draftDecides ? [[s0, l0], [s1, l1]] : [[s1, l1], [s0, l0]];
  const side = (short, long) => (portrait ? [short * GRID, long * GRID] : [long * GRID, short * GRID]);
  const draft = side(ds, dl), target = side(ts, tl);
  if (Math.max(...target) > MAX_SIDE) return { error: `the target ${target[0]}x${target[1]} is larger than ${MAX_SIDE} px` };
  const lines = [...notes(refWidth, refHeight, draftDecides, shortEdge, s0, factor, actual, target, fixedFactor), ...hints];
  return { draft, target, factor: actual, notes: lines };
}

// What a candidate does to the reference, for the hints.
function costs(key) {
  const parts = [];
  if (cropPercent(key[2]) > 0) parts.push(`crop ${g(cropPercent(key[2]))}% of the reference`);
  if (key[1] > 0) parts.push(`upscale it ${g(Math.floor((Math.exp(key[1]) - 1) * 1000 + 0.5) / 10)}%`);
  return parts.length ? parts.join(" and ") : "use the whole reference";
}

export function notes(refWidth, refHeight, draftDecides, shortEdge, s0, factor, actual, target, fixedFactor = false) {
  const out = [];
  const stage = draftDecides ? "draft" : "target";
  const d = gcd(...target);
  const aspect = `${target[0] / d}:${target[1] / d}`;
  const [cropW, cropH] = centerCrop(refWidth, refHeight, ...target);
  if (refWidth * target[1] !== refHeight * target[0]) {
    const removed = cropW < refWidth ? `${refWidth - cropW} px of width` : `${refHeight - cropH} px of height`;
    out.push(`WARNING: the reference (${refWidth}x${refHeight}) does not have the output aspect ratio ${aspect}. `
      + `Crop it to ${cropW}x${cropH} (removes ${removed}). The guide crops it to the centre; Ref2VA references keep their own aspect.`);
  }
  if (cropW < target[0]) {
    const cropped = cropW !== refWidth || cropH !== refHeight ? ` crop (${cropW}x${cropH})` : "";
    const larger = Math.floor((target[0] / cropW - 1) * 1000 + 0.5) / 10;
    out.push(`WARNING: the target ${target[0]}x${target[1]} is ${g(larger)}% larger than the reference${cropped}, so it `
      + `upscales the reference, which limits detail. Use a larger reference, upscale it to ${target[0]}x${target[1]} first, `
      + "or see the hints.");
  }
  if (s0 * GRID !== shortEdge && fixedFactor) {
    out.push(`The ${stage} short edge is ${s0 * GRID} px instead of ${shortEdge} px, the nearest that keeps factor ${g(factor)} `
      + `exact on the ${GRID} px grid.`);
  } else if (s0 * GRID !== shortEdge) {
    out.push(`The ${stage} short edge is ${s0 * GRID} px instead of ${shortEdge} px, the nearest multiple of ${GRID} px that fits.`);
  }
  if (Math.abs(actual - factor) > 1e-9) {
    out.push(`The factor is ${g(threeDecimals(actual))} instead of ${g(factor)}, to keep both sizes on the ${GRID} px grid with the same aspect ratio and the least change to the reference.`);
  }
  return out;
}

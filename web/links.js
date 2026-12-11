// Whether an input will receive a value when the workflow runs. A link only counts while its source is active:
// a muted source sends nothing, and a bypassed one only passes on its own input of the same type. Reroute nodes
// are followed to their source.
const MUTED = 2;
const BYPASSED = 4;

function link(graph, id) {
  return graph?.getLink?.(id) ?? graph?.links?.get?.(id) ?? graph?.links?.[id];
}

// The node that will send an input its value, or null: Reroutes and bypassed nodes are followed to their
// source, and a muted source sends nothing.
export function inputSource(node, name) {
  let graph = node.graph, id = node.inputs?.find((slot) => slot.name === name)?.link;
  for (const seen = new Set(); id != null && !seen.has(id);) {
    seen.add(id);
    const current = link(graph, id);
    const source = current && graph.getNodeById?.(current.origin_id);
    if (!source) return null;
    if (source.mode === MUTED) return null;
    const reroute = source.type === "Reroute";
    if (source.mode !== BYPASSED && !reroute) return source;
    const type = source.outputs?.[current.origin_slot]?.type;
    id = (reroute ? source.inputs?.[0]
                  : source.inputs?.find((slot) => slot.link != null && (slot.type === type || slot.type === "*")))?.link;
  }
  return null;
}

export function inputIsLive(node, name) {
  return inputSource(node, name) !== null;
}

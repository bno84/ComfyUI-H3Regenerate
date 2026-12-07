// Whether an input will receive a value when the workflow runs. A link only counts while its source is active:
// a muted source sends nothing, and a bypassed one only passes on its own input of the same type. Reroute nodes
// are followed to their source.
const MUTED = 2;
const BYPASSED = 4;

function link(graph, id) {
  return graph?.getLink?.(id) ?? graph?.links?.get?.(id) ?? graph?.links?.[id];
}

export function inputIsLive(node, name) {
  let graph = node.graph, id = node.inputs?.find((slot) => slot.name === name)?.link;
  for (const seen = new Set(); id != null && !seen.has(id);) {
    seen.add(id);
    const current = link(graph, id);
    const source = current && graph.getNodeById?.(current.origin_id);
    if (!source) return false;
    if (source.mode === MUTED) return false;
    const reroute = source.type === "Reroute";
    if (source.mode !== BYPASSED && !reroute) return true;
    const type = source.outputs?.[current.origin_slot]?.type;
    id = (reroute ? source.inputs?.[0]
                  : source.inputs?.find((slot) => slot.link != null && (slot.type === type || slot.type === "*")))?.link;
  }
  return false;
}

// The board: a world map of territory shapes, each filled in its owner's
// colour with the army count on a badge, kept in step with a position.  It
// knows nothing about turns or rules, so the practice page, coach mode and a
// screen-reading overlay can all use it.
//
//   const board = createBoard(svgElement, map, { onPick: id => ... });
//   board.update({ owner: [...], armies: [...] }, playerNames);
//   board.mark({ pickable: [ids], targets: [ids], selected: id });
//   board.showMove({ from, to, player });
//
// Each territory has a badge, `g.territory[data-id]`, which carries the state
// classes (pickable, target, selected, dim) and can be used to find where the
// territory is on the page.  Clicking the land does the same as clicking the badge.

const SVG = "http://www.w3.org/2000/svg";

// One colour per seat.  `fill` is the full-strength colour (badges, dots in
// lists) with `text` the colour of writing on it; `land` is the lighter tone
// used for whole territories, so a badge stands out on its own land.
export const PLAYER_COLOURS = [
  { fill: "#1f5fbf", text: "#ffffff", land: "#5b90dc", name: "blue" },
  { fill: "#c63d2f", text: "#ffffff", land: "#de7669", name: "red" },
  { fill: "#1b8a57", text: "#ffffff", land: "#57b98a", name: "green" },
  { fill: "#e3a81c", text: "#1b2430", land: "#f0cc6a", name: "yellow" },
  { fill: "#7a4bb8", text: "#ffffff", land: "#a685d6", name: "purple" },
  { fill: "#3a4048", text: "#ffffff", land: "#8a929c", name: "grey" },
];

function el(name, attrs = {}, text) {
  const node = document.createElementNS(SVG, name);
  for (const [key, value] of Object.entries(attrs)) node.setAttribute(key, value);
  if (text !== undefined) node.textContent = text;
  return node;
}

export function createBoard(svg, map, { onPick } = {}) {
  svg.setAttribute("viewBox", `0 0 ${map.width} ${map.height}`);
  svg.setAttribute("preserveAspectRatio", "xMidYMid meet");
  svg.replaceChildren();
  const at = map.territories;
  // A map that comes without territory shapes is drawn as a plain diagram:
  // discs joined by border lines.
  const shaped = at.every((t) => t.path);
  const RADIUS = shaped ? 18 : 20;
  svg.classList.toggle("diagram", !shaped);
  if (!shaped) drawDiagram(svg, map);

  // A soft shelf of each continent's own tint in the sea around it.
  const shelves = el("g", { class: "shelves" });
  if (!shaped) map = { ...map, continents: [], borders: [] };
  for (const continent of map.continents) {
    shelves.append(el("path", { d: continent.outline, class: "shelf", stroke: continent.tint,
                                fill: continent.tint }));
  }
  svg.append(shelves);

  const names = el("g");
  for (const continent of map.continents) {
    const label = el("text", { x: continent.x, y: continent.y, class: "continent-name" },
                     continent.name);
    label.append(el("tspan", { class: "continent-bonus", dx: 8 }, `+${continent.bonus} a turn`));
    names.append(label);
  }

  // Sea links: a dashed line between two shores.  The one that would cross
  // the whole map runs off both edges instead.
  const links = el("g");
  const dot = (x, y) => el("circle", { cx: x, cy: y, r: 2.6, class: "link-end" });
  for (const border of map.borders) {
    if (!border.sea) continue;
    const [x1, y1] = border.from, [x2, y2] = border.to;
    if (!border.wraps) {
      links.append(el("line", { x1, y1, x2, y2, class: "link" }), dot(x1, y1), dot(x2, y2));
      continue;
    }
    const [left, right] = x1 < x2 ? [border.from, border.to] : [border.to, border.from];
    const [onLeft, onRight] = x1 < x2 ? [at[border.a], at[border.b]] : [at[border.b], at[border.a]];
    links.append(el("line", { x1: left[0], y1: left[1], x2: 0, y2: left[1], class: "link" }),
                 el("line", { x1: right[0], y1: right[1], x2: map.width, y2: right[1], class: "link" }),
                 dot(left[0], left[1]), dot(right[0], right[1]));
    links.append(el("text", { x: 5, y: left[1] - 7, class: "wrap-note" }, `to ${onRight.name}`));
    links.append(el("text", { x: map.width - 5, y: right[1] - 7, class: "wrap-note",
                              "text-anchor": "end" }, `to ${onLeft.name}`));
  }
  svg.append(links);

  // The land, then a firmer line round each continent, then the outlines
  // that show what can be clicked (above the land so neighbours do not hide them).
  const lands = el("g", { class: "lands" });
  const coasts = el("g");
  for (const continent of map.continents) {
    coasts.append(el("path", { d: continent.outline, class: "coast" }));
  }
  const glows = el("g");
  const overlay = el("g");            // arrows for the latest move
  const badges = el("g");

  const nodes = at.map((t) => {
    const land = el("path", { d: t.path || "", class: "land", "fill-rule": "evenodd",
                              "data-id": t.id });
    const landTitle = el("title");
    land.append(landTitle);
    const glow = el("g", { class: "glow" });
    glow.append(el("path", { d: t.path || "", class: "casing" }),
                el("path", { d: t.path || "", class: "edge" }));
    const g = el("g", { class: "territory", transform: `translate(${t.x} ${t.y})`,
                        "data-id": t.id });
    const title = el("title");
    const ring = el("circle", { r: RADIUS + 5, class: "ring" });
    const disc = el("circle", { r: RADIUS, class: "disc" });
    const count = el("text", { class: "count" });
    const name = el("text", { class: "name", y: RADIUS + (shaped ? 16 : 15) }, t.label);
    g.append(title, ring, disc, count, name);

    const pick = () => {
      if (g.classList.contains("pickable") && onPick) onPick(t.id);
    };
    const all = [land, glow, g];
    const flag = (word, on) => all.forEach((node) => node.classList.toggle(word, on));
    for (const node of [land, g]) {
      node.addEventListener("click", pick);
      node.addEventListener("pointerenter", () => flag("hover", true));
      node.addEventListener("pointerleave", () => flag("hover", false));
    }
    g.addEventListener("keydown", (event) => {
      if ((event.key === "Enter" || event.key === " ") && g.classList.contains("pickable")) {
        event.preventDefault();
        if (onPick) onPick(t.id);
      }
    });
    lands.append(land);
    glows.append(glow);
    badges.append(g);
    return { g, land, title, landTitle, disc, count, flag };
  });
  svg.append(lands, coasts, names, glows, badges, overlay);

  // Keyboard focus on a badge is shown on its land as well.  This is watched
  // from the document: a focus listener on the badge itself would make every
  // badge a tab stop, whether or not it can be picked.
  const showFocus = () => {
    const active = svg.ownerDocument.activeElement;
    nodes.forEach((node) => node.flag("focus", node.g === active && node.g.matches(":focus-visible")));
  };
  svg.ownerDocument.addEventListener("focusin", showFocus);
  svg.ownerDocument.addEventListener("focusout", showFocus);

  let fading = null;

  return {
    // Colour every territory by its owner and write the army count on it.
    update(position, playerNames = []) {
      position.owner.forEach((owner, t) => {
        const colour = PLAYER_COLOURS[owner % PLAYER_COLOURS.length];
        const armies = position.armies[t];
        const node = nodes[t];
        node.land.setAttribute("fill", colour.land);
        node.disc.setAttribute("fill", colour.fill);
        node.count.setAttribute("fill", colour.text);
        node.count.textContent = armies;
        node.count.classList.toggle("big", armies >= 100);
        const who = playerNames[owner] ?? `Player ${owner + 1}`;
        const words = `${at[t].name}: ${who}, ${armies} ${armies === 1 ? "army" : "armies"}`;
        node.title.textContent = words;
        node.landTitle.textContent = words;
        node.g.setAttribute("aria-label", words);
      });
    },

    // Show what can be clicked.  pickable: outlined; targets: outlined in
    // dashed red (also clickable); selected: heavy outline on the territories
    // already chosen.  Everything else fades back while a choice is being made.
    mark({ pickable = [], targets = [], selected = [] } = {}) {
      const pick = new Set(pickable), aim = new Set(targets);
      const held = new Set([selected].flat().filter((t) => t !== null && t !== undefined));
      const choosing = pick.size + aim.size > 0;
      nodes.forEach((node, t) => {
        const live = pick.has(t) || aim.has(t);
        node.flag("pickable", live);
        node.flag("target", aim.has(t));
        node.flag("selected", held.has(t));
        node.flag("dim", choosing && !live && !held.has(t));
        if (live) {
          node.g.setAttribute("tabindex", "0");
          node.g.setAttribute("role", "button");
        } else {
          node.g.removeAttribute("tabindex");
          node.g.removeAttribute("role");
        }
      });
    },

    // Point out the latest move: an arrow for an attack or a transfer, a
    // ring for a placement.  It fades when the next move is shown.
    showMove({ from = null, to = null, player = 0 } = {}) {
      overlay.replaceChildren();
      clearTimeout(fading);
      if (to === null || to === undefined) return;
      const colour = PLAYER_COLOURS[player % PLAYER_COLOURS.length].fill;
      const b = at[to];
      const pulse = (spot, dashed) => {
        const attrs = { cx: spot.x, cy: spot.y, r: RADIUS + 9, class: "move-pulse" };
        if (dashed) attrs["stroke-dasharray"] = "5 4";
        overlay.append(el("circle", { ...attrs, class: "move-pulse casing" }),
                       el("circle", { ...attrs, stroke: colour }));
      };
      if (from === null || from === undefined) {
        pulse(b, false);
      } else {
        const a = at[from];
        const wraps = Math.abs(a.x - b.x) > 0.6 * map.width;
        if (wraps) {
          pulse(a, false);
          pulse(b, true);
        } else {
          const dx = b.x - a.x, dy = b.y - a.y;
          const length = Math.hypot(dx, dy) || 1;
          const ux = dx / length, uy = dy / length;
          const sx = a.x + ux * (RADIUS + 4), sy = a.y + uy * (RADIUS + 4);
          const ex = b.x - ux * (RADIUS + 13), ey = b.y - uy * (RADIUS + 13);
          const size = 11;
          const px = -uy, py = ux;
          const head = `${ex + ux * size},${ey + uy * size} ` +
                       `${ex + px * size * 0.7},${ey + py * size * 0.7} ` +
                       `${ex - px * size * 0.7},${ey - py * size * 0.7}`;
          overlay.append(
            el("line", { x1: sx, y1: sy, x2: ex, y2: ey, class: "move-arrow casing" }),
            el("polygon", { points: head, class: "move-head casing" }),
            el("line", { x1: sx, y1: sy, x2: ex, y2: ey, class: "move-arrow", stroke: colour }),
            el("polygon", { points: head, fill: colour }));
        }
      }
      fading = setTimeout(() => overlay.replaceChildren(), 4000);
    },
  };
}

// The plain diagram: a tinted patch per continent, lines for borders.
function drawDiagram(svg, map) {
  const at = map.territories;
  const blobs = el("g");
  for (const continent of map.continents) {
    const inside = new Set(continent.territories);
    const g = el("g", { fill: continent.tint, stroke: continent.tint,
                        "stroke-width": 74, "stroke-linecap": "round" });
    for (const border of map.borders) {
      if (inside.has(border.a) && inside.has(border.b)) {
        g.append(el("line", { x1: at[border.a].x, y1: at[border.a].y,
                              x2: at[border.b].x, y2: at[border.b].y }));
      }
    }
    for (const t of continent.territories) {
      g.append(el("circle", { cx: at[t].x, cy: at[t].y + 6, r: 44, stroke: "none" }));
    }
    blobs.append(g);
  }
  const names = el("g");
  for (const continent of map.continents) {
    const label = el("text", { x: continent.x, y: continent.y, class: "continent-name" },
                     continent.name);
    label.append(el("tspan", { class: "continent-bonus", dx: 8 }, `+${continent.bonus} a turn`));
    names.append(label);
  }
  const lines = el("g");
  for (const border of map.borders) {
    const a = at[border.a], b = at[border.b];
    if (!border.wraps) {
      const far = a.continent !== b.continent;
      lines.append(el("line", { x1: a.x, y1: a.y, x2: b.x, y2: b.y,
                                class: far ? "border far" : "border" }));
      continue;
    }
    const [left, right] = a.x < b.x ? [a, b] : [b, a];
    lines.append(el("line", { x1: left.x, y1: left.y, x2: 0, y2: left.y - 10, class: "border far" }));
    lines.append(el("line", { x1: right.x, y1: right.y, x2: map.width, y2: right.y - 10,
                              class: "border far" }));
    lines.append(el("text", { x: 6, y: left.y - 20, class: "wrap-note" }, `to ${right.name}`));
    lines.append(el("text", { x: map.width - 6, y: right.y - 20, class: "wrap-note",
                              "text-anchor": "end" }, `to ${left.name}`));
  }
  svg.append(blobs, names, lines);
}

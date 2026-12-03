// The practice page: shows the game the server is running, lets the person
// make their moves by clicking, and plays the opponents' moves one at a time.
// Every rule and every die roll happens on the server; this page only asks.

import { createBoard, PLAYER_COLOURS } from "./board.js";

const $ = (id) => document.getElementById(id);
const sleep = (ms) => new Promise((done) => setTimeout(done, ms));
const PHASE_WORDS = { reinforce: "placing armies", attack: "attacking", occupy: "moving in",
                      fortify: "fortifying", game_over: "finished" };
const QUIET = new Set(["end_attack", "end_turn", "turn", "start"]);
// The choice for the first seat that means the person plays it themselves.
const YOU = { kind: "you", label: "You", about: "You play this seat by clicking" };
const PENDING_GAME = "practice-pending-game";   // a new game asked for while the board updates

let setup = null;        // choices for a new game and how to draw the map
let board = null;
let view = null;         // the latest state of the game from the server
let lastEvent = 0;       // number of the last event already in the log
let chosen = { from: null, to: null };
let botsRunning = false;
let waiting = false;     // a request for the person's own move is in flight
let errorText = "";
let job = null;          // what the panel on the map is offering right now
let slider = null;       // the panel's slider, when it has one: { set, value, nudge }
let keepBack = { pair: "", value: 1 };   // armies a blitz leaves behind, per attack
let frozenWithFocus = false;   // the keyboard was in the panel when a move was sent
let justPicked = false;  // a territory took this click, so it is not a click on the sea
let lastWhy = null;      // the latest trainer move's reasoning: { player, text }

// --- talking to the server ---------------------------------------------------

async function api(path, body) {
  const options = body === undefined ? {} : {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(body),
  };
  let response;
  try {
    response = await fetch(path, options);
  } catch {
    return waitForBoard();              // restarting, or stopped: see below
  }
  const data = await response.json();
  if (data.updating) return waitForBoard();
  if (!response.ok) throw new Error(data.error || "That did not work.");
  return data;
}

// The board restarts itself to move to a newer version (and may simply have
// been stopped).  Either way: say so, keep knocking, and load the page afresh
// the moment it answers, which brings the new page code and the same game.
// The promise never settles, so whatever was waiting just stays put.
let reconnecting = null;
function waitForBoard() {
  if (!reconnecting) {
    reconnecting = (async () => {
      $("updating").hidden = false;
      const since = Date.now();
      for (;;) {
        await sleep(1000);
        try {
          const response = await fetch("/api/setup");
          const data = await response.json();
          if (response.ok && !data.updating) {
            location.reload();
            return;
          }
        } catch { /* not back yet */ }
        if (Date.now() - since > 90000) {
          $("updating-text").textContent = "The board is not answering. If you stopped it, " +
            "start it again from the terminal; this page will reconnect by itself";
        }
      }
    })();
  }
  return new Promise(() => {});
}

// --- small builders ------------------------------------------------------------

function make(tag, props = {}, ...children) {
  const node = document.createElement(tag);
  for (const [key, value] of Object.entries(props)) {
    if (key === "class") node.className = value;
    else if (key === "text") node.textContent = value;
    else if (key.startsWith("on")) node.addEventListener(key.slice(2), value);
    else node.setAttribute(key, value);
  }
  node.append(...children.filter((child) => child !== null && child !== undefined));
  return node;
}

const territoryName = (id) => setup.map.territories[id].name;
const colourOf = (player) => PLAYER_COLOURS[player % PLAYER_COLOURS.length];
const count = (n, one, many) => `${n} ${n === 1 ? one : many}`;
const ordinal = (n) => `${n}${["th", "st", "nd", "rd"][n % 10 > 3 || (n % 100 > 10 && n % 100 < 14) ? 0 : n % 10]}`;

// --- drawing the page ------------------------------------------------------------

function render() {
  renderStatus();
  renderRace();
  renderPlayers();
  renderCards();
  renderAction();
  if (view && view.playing) {
    board.update(view, view.players.map((p) => p.name));
    board.mark(marks());
  }
  renderPanel();
}

function renderStatus() {
  const status = $("status");
  status.replaceChildren();
  $("update-note").hidden = !(view && view.playing && view.update_ready && !view.over);
  if (!view || !view.playing) {
    status.textContent = "No game yet.";
    return;
  }
  if (view.over) {
    status.append(make("strong", { text: view.winner === view.human ? "You won." :
      `${view.players[view.winner].name} won.` }));
    return;
  }
  const who = view.players[view.current].name;
  status.append(`Turn ${view.turn}. `,
    make("strong", { text: view.your_turn ? "Your move" : who }),
    view.your_turn ? `: ${PHASE_WORDS[view.phase]}.` : ` is ${PHASE_WORDS[view.phase]}.`);
}

// Who is most likely to win, across the top of the map: the leader by name
// and a bar split between everyone still in, by the network's estimate.
function renderRace() {
  const race = $("race");
  race.replaceChildren();
  const show = view && view.playing && (view.over || view.chances);
  race.hidden = !show;
  if (!show) return;
  const dot = (seat) => make("span", { class: "dot", style: `background:${colourOf(seat).fill}` });
  if (view.over) {
    const won = view.winner;
    race.append(make("p", { class: "race-lead" }, dot(won),
      make("b", { text: won === view.human ? "You won the game" :
                        `${view.players[won].name} won the game` })),
      make("div", { class: "race-bar" },
        make("span", { style: `width:100%;background:${colourOf(won).fill}` })));
    return;
  }
  const alive = view.players.map((p, seat) => ({ seat, name: p.name, alive: p.alive,
                                                 chance: view.chances[seat] }))
    .filter((p) => p.alive);
  const lead = alive.reduce((a, b) => (b.chance > a.chance ? b : a));
  const percent = (x) => `${Math.round(100 * x)}%`;
  const about = "The neural network's estimate, from what it learned by studying finished games";
  race.title = about;
  race.append(
    make("p", { class: "race-lead" }, dot(lead.seat),
      make("b", { text: lead.seat === view.human ? "You" : lead.name }),
      lead.seat === view.human ? " are most likely to win: " : " is most likely to win: ",
      make("b", { class: "race-number", text: percent(lead.chance) })),
    make("div", { class: "race-bar", role: "img",
      "aria-label": alive.map((p) => `${p.name} ${percent(p.chance)}`).join(", ") },
      ...alive.map((p) => make("span", { title: `${p.name}: ${percent(p.chance)} to win`,
        style: `flex:${Math.max(p.chance, 0.004).toFixed(4)} 1 0;background:${colourOf(p.seat).fill}` }))),
    make("p", { class: "race-note", text: "network's estimate" }));
}

function renderPlayers() {
  const list = $("players");
  list.replaceChildren();
  if (!view || !view.playing) return;
  view.players.forEach((p, seat) => {
    const held = p.continents.map((c) => setup.map.continents[c].name);
    let numbers = `${count(p.territories, "territory", "territories")}, ` +
                  `${count(p.armies, "army", "armies")}, ${count(p.cards, "card", "cards")}`;
    if (held.length) {
      const list = held.length > 1 ? `${held.slice(0, -1).join(", ")} and ${held.at(-1)}` : held[0];
      numbers += `. Holds ${list}`;
    }
    if (!p.alive) numbers = `Out, finished ${ordinal(p.place)}`;
    const classes = [p.alive ? "" : "out", !view.over && view.current === seat ? "current" : ""];
    const row = make("li", { class: classes.join(" ").trim() },
      make("span", { class: "dot", style: `background:${colourOf(seat).fill}` }),
      make("span", { class: "who", text: p.name }),
      make("span", { class: "income",
                     text: p.alive && !view.over ? `+${p.income} next turn` : "" }),
      make("span", { class: "numbers", text: numbers }));
    // The trained network's estimate of who is winning, when there is one.
    if (view.chances && p.alive && !view.over) {
      const percent = Math.round(100 * view.chances[seat]);
      row.append(make("span", { class: "chance",
        title: "The neural network's estimate of this player's chance of winning" },
        make("span", { class: "chance-bar" },
          make("span", { style: `width:${percent}%;background:${colourOf(seat).fill}` })),
        make("span", { class: "chance-text", text: `${percent}% to win` })));
    }
    list.append(row);
  });
}

function renderCards() {
  const cards = $("cards"), trades = $("trades");
  cards.replaceChildren();
  trades.replaceChildren();
  $("cards-section").hidden = Boolean(view && view.playing && view.human === null);
  if (!view || !view.playing || view.human === null) return;
  if (!view.hand.length) {
    const playing = !view.over && view.players[view.human].alive;
    cards.append(make("span", { class: "none",
      text: playing ? "None yet. Capture a territory in a turn to earn one." : "None." }));
  }
  for (const card of view.hand) {
    const mine = card.territory !== null && view.owner[card.territory] === view.human;
    const chip = make("span", { class: mine ? "card owned" : "card",
      title: mine ? "You own this territory: trading it puts 2 extra armies there" : card.symbol },
      make("span", { class: `sym ${card.symbol}` }), card.name);
    cards.append(chip);
  }
  const legal = view.legal;
  if (!legal || !legal.trades.length || waiting) return;
  const best = [...legal.trades].sort((a, b) => b.value - a.value).slice(0, 4);
  for (const trade of best) {
    trades.append(make("button", { type: "button",
      onclick: () => act({ kind: "trade", cards: trade.cards }) },
      "Trade ", make("b", { text: trade.names.join(", ") }), ` for ${trade.value} armies`));
  }
}

// Which territories can be clicked right now.
function marks() {
  const legal = view && view.legal;
  if (!legal || waiting) return {};
  if (legal.phase === "reinforce" && !legal.must_trade) {
    return { pickable: legal.place.map((p) => p.territory), selected: chosen.to };
  }
  if (legal.phase === "attack") {
    const sources = [...new Set(legal.attacks.map((a) => a.from))];
    const targets = legal.attacks.filter((a) => a.from === chosen.from).map((a) => a.to);
    return { pickable: sources, targets, selected: [chosen.from, chosen.to] };
  }
  if (legal.phase === "fortify") {
    if (chosen.from === null) {
      return { pickable: [...new Set(legal.fortifies.map((f) => f.from))] };
    }
    const ends = legal.fortifies.filter((f) => f.from === chosen.from).map((f) => f.to);
    return { pickable: [...ends, chosen.from], selected: [chosen.from, chosen.to] };
  }
  if (legal.phase === "occupy") return { selected: [legal.occupy.from, legal.occupy.to] };
  return {};
}

function pick(id) {
  const legal = view && view.legal;
  if (!legal || waiting) return;
  justPicked = true;
  setTimeout(() => { justPicked = false; }, 0);
  errorText = "";
  if (legal.phase === "reinforce") {
    chosen = id === chosen.to ? { from: null, to: null } : { from: null, to: id };
  } else if (legal.phase === "attack") {
    const isTarget = legal.attacks.some((a) => a.from === chosen.from && a.to === id);
    if (isTarget) chosen.to = id;
    else if (id === chosen.from) chosen = { from: null, to: null };
    else chosen = { from: id, to: null };
  } else if (legal.phase === "fortify") {
    const isEnd = chosen.from !== null &&
      legal.fortifies.some((f) => f.from === chosen.from && f.to === id);
    if (id === chosen.from) chosen = { from: null, to: null };
    else if (isEnd) chosen.to = id;
    else chosen = { from: id, to: null };
  }
  render();
}

// Step back one stage: close the panel, or with no panel drop the selection.
// Moving in after a capture is compulsory, so there is nothing to step back to.
function backOut() {
  if (waiting || !view || !view.legal || view.legal.phase === "occupy") return false;
  if (chosen.from === null && chosen.to === null) return false;
  if (view.legal.phase === "attack" && chosen.to !== null) chosen.to = null;
  else chosen = { from: null, to: null };
  errorText = "";
  render();
  return true;
}

function renderAction() {
  const bar = $("action");
  bar.replaceChildren();
  const prompt = make("p", { class: "prompt" });
  const controls = make("div", { class: "controls" });
  bar.append(prompt, controls);
  const say = (...parts) => prompt.append(...parts);
  const bold = (text) => make("b", { text });

  if (!view || !view.playing) {
    say("Deal a game to start playing.");
    controls.append(make("button", { type: "button", class: "primary", text: "New game",
                                     onclick: openSetup }));
    return;
  }
  if (view.over) {
    say(view.winner === view.human ? "You won the game." :
      `${view.players[view.winner].name} won the game.`);
    controls.append(make("button", { type: "button", class: "primary", text: "New game",
                                     onclick: openSetup }));
    return;
  }
  if (!view.your_turn) {
    const who = view.players[view.current];
    const watching = view.human === null;
    const out = !watching && !view.players[view.human].alive;
    const lead = watching ? "Watching. " : out ? "You are out. " : "";
    if (paused()) say(`${lead}Paused. Pick a speed at the top to carry on.`);
    else say(make("span", { class: "thinking",
      text: `${lead}${who.name} is ${thinks(who.kind) ? "thinking" : "playing"}` }));
    // Why the trainer now moving made its last move (a pause is a chance to read it).
    if (lastWhy && lastWhy.player === view.current) {
      bar.append(make("p", { class: "why", title: lastWhy.text },
        make("span", { class: "dot", style: `background:${colourOf(lastWhy.player).fill}` }),
        make("b", { text: `${view.players[lastWhy.player].name}: ` }), lastWhy.text));
    }
    return;
  }

  const legal = view.legal;
  if (legal.phase === "reinforce") {
    if (legal.must_trade) {
      say("You hold ", bold(count(view.hand.length, "card", "cards")),
          " and must trade a set before placing. Choose one under “Your cards”.");
    } else if (chosen.to === null) {
      say("Place ", bold(count(view.pending, "army", "armies")),
          ". Click one of your territories.");
    } else {
      say("Placing on ", bold(territoryName(chosen.to)), ". ",
          bold(count(view.pending, "army", "armies")), " left to place.");
    }
  } else if (legal.phase === "attack") {
    const attack = legal.attacks.find((a) => a.from === chosen.from && a.to === chosen.to);
    if (attack) say(bold(territoryName(attack.from)), " attacks ", bold(territoryName(attack.to)), ".");
    else if (!legal.attacks.length) say("You have no attacks to make.");
    else if (chosen.from === null) say("Attack: click one of your territories with 2 or more armies.");
    else say("From ", bold(territoryName(chosen.from)), ": click an enemy territory ringed in red.");
    controls.append(make("button", { type: "button", class: legal.attacks.length ? "" : "primary",
      text: "End attacks", onclick: () => act({ kind: "end_attack" }) }));
  } else if (legal.phase === "occupy") {
    say("You took ", bold(territoryName(legal.occupy.to)), ". Choose how many armies move in from ",
        bold(territoryName(legal.occupy.from)), ".");
  } else if (legal.phase === "fortify") {
    const move = legal.fortifies.find((f) => f.from === chosen.from && f.to === chosen.to);
    if (move) say("Moving armies from ", bold(territoryName(move.from)), " to ",
                  bold(territoryName(move.to)), ". This ends your turn.");
    else if (!legal.fortifies.length) say("Nothing to move. End your turn.");
    else if (chosen.from === null) say("Fortify: move armies once between your connected territories, or end your turn.");
    else say("From ", bold(territoryName(chosen.from)), ": click where the armies should go.");
    controls.append(make("button", { type: "button", class: move ? "" : "primary", text: "End turn",
                                     onclick: () => act({ kind: "end_turn" }) }));
  }
  bar.append(make("p", { class: "error", role: "alert", text: errorText }));
}

// --- the panel on the map ------------------------------------------------------------
// One small panel beside the territory concerned does all four jobs: placing,
// attacking, moving in after a capture and fortifying.

// What the person can confirm right now, taken from the server's legal moves.
function currentJob() {
  if (!view || !view.playing || view.over || !view.your_turn || !view.legal) return null;
  const legal = view.legal;
  if (legal.phase === "reinforce" && !legal.must_trade && chosen.to !== null) {
    const spot = legal.place.find((p) => p.territory === chosen.to);
    return spot ? { kind: "place", from: null, to: spot.territory, min: 1, max: spot.max } : null;
  }
  if (legal.phase === "attack") {
    const attack = legal.attacks.find((a) => a.from === chosen.from && a.to === chosen.to);
    return attack ? { kind: "attack", ...attack } : null;
  }
  if (legal.phase === "occupy") return { kind: "occupy", ...legal.occupy };
  if (legal.phase === "fortify") {
    const move = legal.fortifies.find((f) => f.from === chosen.from && f.to === chosen.to);
    return move ? { kind: "fortify", from: move.from, to: move.to, min: 1, max: move.max } : null;
  }
  return null;
}

function renderPanel() {
  const panel = $("panel");
  const hadFocus = panel.contains(document.activeElement) || frozenWithFocus;
  frozenWithFocus = false;
  job = currentJob();
  slider = null;
  panel.replaceChildren();
  panel.hidden = !job;
  if (!job) {
    // Hand the keyboard back to the map rather than leaving it nowhere.
    const back = hadFocus && chosen.from !== null &&
      $("board").querySelector(`.territory[data-id="${chosen.from}"][tabindex]`);
    if (back) back.focus({ preventScroll: true });
    return;
  }
  panel.dataset.kind = job.kind;
  panel.append(...(job.kind === "attack" ? attackPanel(job) : sliderPanel(job)));
  placePanel();
  if (!$("setup").open) {
    // With the main button switched off, rest on the panel itself, so a
    // repeated Enter cannot fall through to "Roll once".
    const first = panel.querySelector("button.primary:not(:disabled)");
    if (first) {
      first.focus({ preventScroll: true });
    } else {
      panel.tabIndex = -1;
      panel.focus({ preventScroll: true });
    }
  }
}

function attackPanel(attack) {
  const pair = `${attack.from}>${attack.to}`;
  if (keepBack.pair !== pair) keepBack = { pair, value: 1 };
  // A blitz that ran down to the number kept back has done what was asked.
  // Going again must be the person's choice, never a quiet change to the number.
  const held = keepBack.value > attack.max_keep;
  const disc = (t) => {
    const colour = colourOf(view.owner[t]);
    return make("span", { class: "mini", style: `background:${colour.fill};color:${colour.text}`,
                          text: view.armies[t] });
  };
  const blitz = make("button", { type: "button", class: "primary big", text: "Blitz",
    onclick: () => act({ kind: "blitz", from: attack.from, to: attack.to,
                         keep: keepBack.value }) });
  const stopped = make("p", { class: "after",
    text: `Stopped with ${keepBack.value} kept back. Lower it to keep attacking.` });
  blitz.disabled = held;
  stopped.hidden = !held;
  const parts = [
    make("p", { class: "panel-title" }, make("b", { text: territoryName(attack.from) }),
         " attacks ", make("b", { text: territoryName(attack.to) })),
    make("p", { class: "versus", "aria-label":
      `${view.armies[attack.from]} against ${view.armies[attack.to]}` },
      disc(attack.from), make("span", { class: "v", text: "v" }), disc(attack.to)),
    blitz, stopped,
  ];
  const row = make("div", { class: "panel-row" },
    make("button", { type: "button", class: "small", text: "Roll once",
      onclick: () => act({ kind: "attack", from: attack.from, to: attack.to,
                           dice: attack.max_dice }) }));
  if (attack.max_keep > 1 || held) {
    const shown = make("output", { text: keepBack.value });
    const bump = (by) => () => {
      keepBack.value = Math.min(attack.max_keep, Math.max(1, keepBack.value + by));
      shown.textContent = keepBack.value;
      blitz.disabled = false;
      stopped.hidden = true;
    };
    row.append(make("span", { class: "keep",
      title: "A blitz stops when this many armies are left on the attacking territory" },
      "Keep back",
      make("button", { type: "button", class: "small", text: "−",
                       "aria-label": "keep one fewer back", onclick: bump(-1) }),
      shown,
      make("button", { type: "button", class: "small", text: "+",
                       "aria-label": "keep one more back", onclick: bump(1) })));
  }
  parts.push(row);
  return parts;
}

// Placing, moving in and fortifying are the same question: how many armies?
function sliderPanel(move) {
  const to = territoryName(move.to);
  const from = move.from === null ? null : territoryName(move.from);
  const words = {
    place: { title: ["Place on ", make("b", { text: to })], verb: (n) => `Place ${n}` },
    occupy: { title: ["Move into ", make("b", { text: to })], verb: (n) => `Move ${n}` },
    fortify: { title: [make("b", { text: from }), " to ", make("b", { text: to })],
               verb: (n) => `Move ${n} and end turn` },
  }[move.kind];
  const after = make("p", { class: "after" });
  const button = make("button", { type: "button", class: "primary big" });
  const range = move.max > move.min ? make("input", { type: "range", min: move.min,
    max: move.max, step: 1, "aria-label": "Armies" }) : null;
  // Everything goes by default, except after a blitz that was told to keep
  // armies back: then that many stay behind unless the person says otherwise.
  const stay = move.kind === "occupy" && keepBack.pair === `${move.from}>${move.to}` ?
    keepBack.value : 1;
  let value = move.kind === "occupy" ? view.armies[move.from] - stay : move.max;
  const set = (n) => {
    value = Math.min(move.max, Math.max(move.min, Math.round(Number(n)) || move.min));
    if (range) range.value = value;
    button.textContent = words.verb(value);
    const armies = [...view.armies];
    armies[move.to] += value;
    if (move.from !== null) armies[move.from] -= value;
    after.textContent = move.from === null ? `${to} will have ${armies[move.to]}.` :
      `${from} keeps ${armies[move.from]}, ${to} gets ${armies[move.to]}.`;
    board.update({ owner: view.owner, armies }, view.players.map((p) => p.name));
  };
  button.addEventListener("click", () => act(
    move.kind === "place" ? { kind: "place", territory: move.to, armies: value } :
    move.kind === "occupy" ? { kind: "occupy", armies: value } :
    { kind: "fortify", from: move.from, to: move.to, armies: value }));
  const parts = [make("p", { class: "panel-title" }, ...words.title)];
  if (range) {
    range.addEventListener("input", () => set(range.value));
    parts.push(make("div", { class: "slide" },
      make("button", { type: "button", class: "small", text: "Min",
                       "aria-label": `the fewest, ${move.min}`, onclick: () => set(move.min) }),
      range,
      make("button", { type: "button", class: "small", text: "All",
                       "aria-label": `the most, ${move.max}`, onclick: () => set(move.max) })));
    slider = { nudge: (by) => set(value + by), range };
  }
  parts.push(after, button);
  set(value);
  return parts;
}

// Where a territory is drawn, measured from the corner of the map area.
function spotOf(id) {
  const node = $("board").querySelector(`.territory[data-id="${id}"]`);
  if (!node) return null;
  const area = $("map-area").getBoundingClientRect();
  const box = node.getBoundingClientRect();
  return { left: box.left - area.left, right: box.right - area.left,
           top: box.top - area.top, bottom: box.bottom - area.top,
           x: (box.left + box.right) / 2 - area.left, y: (box.top + box.bottom) / 2 - area.top };
}

// Put the panel beside its territory, on the side away from the other
// territory in the move, and keep all of it on screen.
function placePanel() {
  const panel = $("panel");
  if (!job || panel.hidden) return;
  const spot = spotOf(job.to);
  if (!spot) return;
  const other = job.from === null ? null : spotOf(job.from);
  const area = $("map-area");
  const width = panel.offsetWidth, height = panel.offsetHeight;
  const gap = 12, edge = 8;
  const maxLeft = area.clientWidth - width - edge;
  const fitsRight = spot.right + gap + width + edge <= area.clientWidth;
  const fitsLeft = spot.left - gap - width >= edge;
  let wantRight = other ? other.x <= spot.x : spot.x < area.clientWidth / 2;
  if (wantRight && !fitsRight && fitsLeft) wantRight = false;
  if (!wantRight && !fitsLeft && fitsRight) wantRight = true;
  let left, top;
  if (fitsRight || fitsLeft) {
    left = wantRight ? spot.right + gap : spot.left - gap - width;
    top = spot.y - height / 2;
  } else {                                  // too narrow for either side: go under or over
    left = spot.x - width / 2;
    const under = !other || other.y <= spot.y;
    top = under ? spot.bottom + gap : spot.top - gap - height;
  }
  const floor = Math.max(edge, area.clientHeight - height - edge);
  panel.style.left = `${Math.round(Math.min(Math.max(edge, left), Math.max(edge, maxLeft)))}px`;
  panel.style.top = `${Math.round(Math.min(Math.max(edge, top), floor))}px`;
}

// While a move is with the server the panel stays put but cannot be pressed.
function freezePanel() {
  frozenWithFocus = $("panel").contains(document.activeElement);
  for (const control of $("panel").querySelectorAll("button, input")) control.disabled = true;
}

// Show what a battle cost, on the map: "-2" drifting up off each territory.
function showLosses(events) {
  const layer = $("floats");
  for (const event of events) {
    if (event.kind !== "blitz" && event.kind !== "attack") continue;
    for (const [id, lost] of [[event.from, event.lost], [event.to, event.killed]]) {
      const spot = lost > 0 ? spotOf(id) : null;
      if (!spot) continue;
      const note = make("span", { class: "loss", text: `−${lost}`,
                                  style: `left:${Math.round(spot.x)}px;top:${Math.round(spot.top)}px` });
      layer.append(note);
      setTimeout(() => note.remove(), 1500);
    }
  }
}

// --- the log ----------------------------------------------------------------------

function logEvents(events) {
  const log = $("log");
  for (const event of events) {
    const item = make("li", { class: event.kind, text: event.text });
    if (event.player !== null && event.player !== undefined) {
      item.style.borderLeftColor = colourOf(event.player).fill;
    }
    // The reasoning already gives the look-ahead's figures; the short note is for moves without it.
    if (event.note && !event.why) {
      item.append(make("span", { class: "note", text: ` It ${event.note}.` }));
    }
    if (event.why) {
      item.append(make("span", { class: "why", text: event.why }));
      lastWhy = { player: event.player, text: event.why };
    }
    log.append(item);
    lastEvent = Math.max(lastEvent, event.n);
  }
  while (log.children.length > 500) log.firstChild.remove();
  log.scrollTop = log.scrollHeight;
}

// Take in a new state from the server.
function absorb(next, { catchingUp = false } = {}) {
  const events = next.events || [];
  view = next;
  logEvents(events);
  const shown = [...events].reverse().find((e) => e.to !== undefined);
  if (shown) board.showMove(shown);
  tidyChoice(events);
  render();
  if (!catchingUp) showLosses(events);       // not the whole history when the page opens
  const log = $("log");               // the panels above may have changed height
  log.scrollTop = log.scrollHeight;
  return events;
}

// Keep a useful selection after the person's move.
function tidyChoice(events) {
  const legal = view.legal;
  if (!legal) { chosen = { from: null, to: null }; return; }
  if (legal.phase === "attack") {
    const still = legal.attacks.some((a) => a.from === chosen.from && a.to === chosen.to);
    if (still) return;
    // After a capture the territory just taken becomes the attacker, so
    // carrying on is one click on the next red ring.
    const moved = [...events].reverse().find((e) => e.kind === "occupy" || e.captured);
    const from = moved && legal.attacks.some((a) => a.from === moved.to) ? moved.to : null;
    chosen = { from, to: null };
  } else {
    chosen = { from: null, to: null };
  }
}

// --- moves ---------------------------------------------------------------------------

async function act(action) {
  if (waiting) return;
  waiting = true;
  errorText = "";
  freezePanel();
  let next = null;
  try {
    next = await api("/api/act", { action, since: lastEvent });
  } catch (error) {
    errorText = error.message;
  }
  waiting = false;
  if (next) absorb(next);
  else render();
  runBots();
}

const paused = () => $("speed").value === "pause";
// Seats that look ahead: the trainer and the "smart" versions of the personas.
const thinks = (kind) => kind === "trainer" || kind.startsWith("smart_");

// Play the opponents' moves one at a time, pausing so they can be followed.
async function runBots() {
  if (botsRunning) return;
  botsRunning = true;
  try {
    while (view && view.playing && !view.over && !view.your_turn && !$("setup").open &&
           !paused()) {
      const events = absorb(await api("/api/step", { since: lastEvent }));
      const pause = Number($("speed").value);
      const quiet = events.every((e) => QUIET.has(e.kind));
      await sleep(quiet ? pause * 0.35 : pause);
    }
  } catch (error) {
    errorText = error.message;
    $("status").textContent = error.message;
  }
  botsRunning = false;
  if (view && view.playing) render();
}

// --- starting a game -------------------------------------------------------------------

function buildSeats() {
  const players = Number($("setup-players").value);
  const seats = $("setup-seats");
  const before = [...seats.querySelectorAll("select")].map((s) => s.value);
  seats.replaceChildren();
  // The first seat (blue) is the person's unless they hand it to a bot to watch.
  for (let i = 0; i < players; i++) {
    const select = make("select", { "aria-label": `Seat ${i + 1}, ${colourOf(i).name}` });
    if (i === 0) select.append(make("option", { value: YOU.kind, text: YOU.label }));
    for (const choice of setup.seats) {
      select.append(make("option", { value: choice.kind, text: choice.label }));
    }
    select.value = before[i] || (i === 0 ? YOU.kind : setup.defaults.opponents[i - 1]) || "steady";
    const about = make("span", { class: "about" });
    const explain = () => {
      about.textContent = [YOU, ...setup.seats].find((c) => c.kind === select.value).about;
      if (i === 0) $("setup-start").textContent = select.value === YOU.kind ?
        "Deal the game" : "Deal and watch";
    };
    select.addEventListener("change", explain);
    explain();
    seats.append(make("div", { class: "seat" },
      make("span", { class: "dot", style: `background:${colourOf(i).fill}` }), select, about));
  }
}

function openSetup() {
  $("setup-error").textContent = "";
  $("setup-cancel").hidden = !(view && view.playing && !view.over);
  if (!$("setup").open) $("setup").showModal();
}

async function startGame(event) {
  event.preventDefault();
  const chosenSeats = [...$("setup-seats").querySelectorAll("select")].map((s) => s.value);
  const watch = chosenSeats[0] !== YOU.kind;
  const options = {
    players: Number($("setup-players").value),
    watch,
    opponents: watch ? chosenSeats : chosenSeats.slice(1),
    think_seconds: Number($("setup-think").value),
    card_mode: $("setup-cards").value,
  };
  $("setup-start").disabled = true;
  try {
    await deal(options);
  } catch (error) {
    $("setup-error").textContent = error.message;
  }
  $("setup-start").disabled = false;
}

// Ask for a new game.  If the board first moves to a newer version, the page
// reloads; the request is kept so the game is dealt as soon as it is back.
async function deal(options) {
  try { sessionStorage.setItem(PENDING_GAME, JSON.stringify(options)); } catch { /* ignore */ }
  let next;
  try {
    next = await api("/api/new", options);
  } finally {
    if (!reconnecting) {
      try { sessionStorage.removeItem(PENDING_GAME); } catch { /* ignore */ }
    }
  }
  $("log").replaceChildren();
  lastEvent = 0;
  lastWhy = null;
  chosen = { from: null, to: null };
  errorText = "";
  board.showMove({});
  if ($("setup").open) $("setup").close();
  absorb(next);
  runBots();
}

function takePendingGame() {
  try {
    const kept = sessionStorage.getItem(PENDING_GAME);
    sessionStorage.removeItem(PENDING_GAME);
    return kept ? JSON.parse(kept) : null;
  } catch {
    return null;
  }
}

// When the trainer on this board was last updated, in the corner of the top bar.
function showVersion(version) {
  const brain = $("brain");
  if (!version || !version.id) {
    brain.textContent = "";
    return;
  }
  const when = new Date(version.when);
  const today = when.toDateString() === new Date().toDateString();
  const clock = when.toLocaleTimeString([], { hour: "numeric", minute: "2-digit" });
  const day = when.toLocaleDateString([], { day: "numeric", month: "short" });
  brain.textContent = `Trainer updated ${today ? clock : `${day}, ${clock}`}`;
  brain.title = `Version ${version.id}. The board moves to each new version by itself: ` +
                "between games, when you refresh, or when you ask.";
}

async function start() {
  setup = await api("/api/setup");
  showVersion(setup.version);
  $("update-now").addEventListener("click", () => api("/api/update", {}));
  // Between games nothing else talks to the board, so look in now and then:
  // that is when it can move to a newer version without interrupting anything.
  setInterval(() => {
    const idle = !view || !view.playing || view.over;
    if (idle && !reconnecting && !$("setup").open) api("/api/state").catch(() => {});
  }, 12000);
  board = createBoard($("board"), setup.map, { onPick: pick });
  const players = $("setup-players");
  for (let n = 2; n <= 6; n++) players.append(make("option", { value: n, text: `${n} players` }));
  players.value = setup.defaults.players;
  players.addEventListener("change", buildSeats);
  $("setup-think").value = setup.defaults.think_seconds;
  buildSeats();

  try {
    const saved = localStorage.getItem("practice-speed");
    if (saved) $("speed").value = saved;
  } catch { /* storage may be unavailable */ }
  $("speed").addEventListener("change", () => {
    // A pause is for now only: the next visit starts moving again.
    try {
      if (!paused()) localStorage.setItem("practice-speed", $("speed").value);
    } catch { /* ignore */ }
    render();
    runBots();
  });
  $("new-game").addEventListener("click", openSetup);
  $("setup-cancel").addEventListener("click", () => { $("setup").close(); runBots(); });
  $("setup").addEventListener("cancel", (event) => {
    if (!(view && view.playing)) event.preventDefault();      // nothing to go back to
  });
  $("setup").addEventListener("close", runBots);
  $("setup-form").addEventListener("submit", startGame);
  // Escape steps back; Enter confirms the panel's main button; the arrow
  // keys work its slider from anywhere.
  document.addEventListener("keydown", (event) => {
    if ($("setup").open || event.defaultPrevented) return;
    const on = event.target instanceof Element ? event.target : document.body;
    if (event.key === "Escape") {
      if (backOut()) event.preventDefault();
      return;
    }
    if (!job || waiting) return;
    const inPanel = $("panel").contains(on);
    if (!inPanel && on.closest("button, select, input, textarea, a")) return;
    if (event.key === "Enter" && !on.closest("button")) {
      event.preventDefault();
      $("panel").querySelector("button.primary").click();
    } else if (slider && on !== slider.range && event.key.startsWith("Arrow")) {
      event.preventDefault();
      slider.nudge(event.key === "ArrowRight" || event.key === "ArrowUp" ? 1 : -1);
    }
  });
  // A click on the map that is not on a ringed territory steps back too.
  $("board").addEventListener("click", () => {
    if (!justPicked) backOut();
  });
  window.addEventListener("resize", placePanel);

  const current = await api("/api/state");
  const pending = takePendingGame();          // a game asked for just before an update
  if (current.playing) {
    absorb(current, { catchingUp: true });
    runBots();
  } else {
    view = current;
    render();
    if (!pending) openSetup();
  }
  if (pending) {
    try {
      await deal(pending);
    } catch (error) {
      openSetup();
      $("setup-error").textContent = error.message;
    }
  }
}

start().catch((error) => { $("status").textContent = error.message; });

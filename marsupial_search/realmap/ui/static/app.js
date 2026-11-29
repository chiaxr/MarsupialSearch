/* Map builder: pick an area, build its map folder, edit edits.geojson over the built road graph.
   Everything the map shows comes from the server's preview (the folder as a mission loads it); edits are
   kept here until "Save & refresh" writes edits.geojson and reloads the preview. */
"use strict";

// ------------------------------------------------------------------ constants

const KIND = {  // edit kinds: colour and a short label
  road: { color: "#22d3ee", label: "add road" },
  remove: { color: "#ef4444", label: "remove" },
  remove_edge: { color: "#f87171", label: "remove edge" },
  move: { color: "#a78bfa", label: "move node" },
  blocked: { color: "#e879f9", label: "blocked" },
  rendezvous: { color: "#fbbf24", label: "rendezvous" },
  no_rendezvous: { color: "#78716c", label: "no rendezvous" },
  canopy: { color: "#22c55e", label: "tree cover" },
  obstruction: { color: "#b91c1c", label: "obstruction" },
  no_target: { color: "#3b82f6", label: "no target" },
  label: { color: "#f5f5f5", label: "label" },
};
const TOOLS = [  // [id, label, swatch kind, hint]
  ["select", "Select", null, "Click a road node or edge for what you can do with it; click an edit to change or delete it."],
  ["road", "Add road", "road", "Click along the road, double-click (or click the last point) to finish. An end within 10 m of a road joins it."],
  ["connect", "Connect", "road", "Click two road nodes: a road between them."],
  ["remove", "Remove area", "remove", "Draw a polygon: every road node inside is taken off the map and the ground truth."],
  ["blocked", "Block area", "blocked", "Draw a polygon: the road nodes inside stay on the robots' map but cannot be traversed (a blockage they find by looking)."],
  ["no_rendezvous", "No landing", "no_rendezvous", "Draw a polygon: no road node inside is a rendezvous point."],
  ["canopy", "Tree cover", "canopy", "Draw a polygon: tree cover in the cells inside (outside towns) is set to the value. It hides the target and roads from the sensors."],
  ["obstruction", "Obstruction", "obstruction", "Draw a polygon: the 1 m ground inside counts as obstructed (or open) for the rendezvous rule. Needs a map built with imagery."],
  ["no_target", "No target", "no_target", "Draw a polygon: the target is never there."],
  ["label", "Label", "label", "Draw a polygon: the cells inside carry the label (for prior_labels), or lose it."],
];
const DRAW_SHAPE = { road: "Line", remove: "Polygon", blocked: "Polygon", no_rendezvous: "Polygon", canopy: "Polygon",
  obstruction: "Polygon", no_target: "Polygon", label: "Polygon" };
const NEAR_M = 1.5;  // an edit "at" a node: within this

// ------------------------------------------------------------------ state

const S = {
  config: null, maps: [], name: null, info: null, preview: null,
  edits: [], savedEdits: "[]", undo: [], suggestions: [], savedSuggestions: "[]",
  tool: "select", connectFrom: null, localPos: {}, job: null, jobSince: 0, jobTimer: null, onJobDone: null,
  createBox: null,
};
const $ = (id) => document.getElementById(id);

// ------------------------------------------------------------------ helpers

async function api(path, opts = {}) {
  const init = { method: opts.method || "GET", headers: {} };
  if (opts.body !== undefined) {
    init.body = JSON.stringify(opts.body);
    init.headers["Content-Type"] = "application/json";
  }
  const r = await fetch(path, init);
  const doc = await r.json().catch(() => ({ error: `HTTP ${r.status}` }));
  if (!r.ok) throw new Error(doc.error || `HTTP ${r.status}`);
  return doc;
}
let toastTimer = null;
function toast(msg, isError = false) {
  const t = $("toast");
  t.textContent = msg;
  t.className = isError ? "error" : "";
  t.hidden = false;
  clearTimeout(toastTimer);
  toastTimer = setTimeout(() => (t.hidden = true), isError ? 8000 : 3500);
}
function el(tag, attrs = {}, ...kids) {
  const e = document.createElement(tag);
  for (const [k, v] of Object.entries(attrs)) {
    if (k === "onclick") e.addEventListener("click", v);
    else if (k === "class") e.className = v;
    else if (k === "style") e.style.cssText = v;
    else e.setAttribute(k, v);
  }
  for (const k of kids) if (k != null) e.append(k);
  return e;
}
const btn = (label, fn, cls = "") => el("button", { onclick: fn, class: cls }, label);
const ll2 = (lonlat) => L.latLng(lonlat[1], lonlat[0]);
const round7 = (v) => Math.round(v * 1e7) / 1e7;
const lonlat = (latlng) => [round7(latlng.lng), round7(latlng.lat)];
const dist = (a, b) => map.distance(a, b);
const swatch = (color) => el("span", { class: "swatch", style: `background:${color}` });
function feature(kind, geometry, props = {}) {
  return { type: "Feature", properties: { edit: kind, source: "ui", ...props }, geometry };
}
function roundGeom(g) {
  const r = (c) => (typeof c[0] === "number" ? [round7(c[0]), round7(c[1])] : c.map(r));
  return { type: g.type, coordinates: r(g.coordinates) };
}

// ------------------------------------------------------------------ the Leaflet map

L.PM.setOptIn(true);  // Geoman only touches layers that ask for it (pmIgnore: false)
const map = L.map("map", { zoomControl: true, preferCanvas: true, doubleClickZoom: false, pmIgnore: false }).setView([39.95, -75.16], 13);
// panes: edit areas (overlayPane, 400) under the road graph, model suggestions over it, pins (markerPane) on top
map.createPane("graph").style.zIndex = 420;
map.createPane("suggestions").style.zIndex = 440;
const canvas = L.canvas({ tolerance: 6, pane: "graph" });
const suggCanvas = L.canvas({ tolerance: 4, pane: "suggestions" });
const BASE = {
  "USGS imagery": L.tileLayer("https://basemap.nationalmap.gov/arcgis/rest/services/USGSImageryOnly/MapServer/tile/{z}/{y}/{x}", {
    maxZoom: 21, maxNativeZoom: 16, attribution: "USGS The National Map: orthoimagery (public domain)" }),
  "Esri World Imagery": L.tileLayer("https://server.arcgisonline.com/ArcGIS/rest/services/World_Imagery/MapServer/tile/{z}/{y}/{x}", {
    maxZoom: 21, maxNativeZoom: 19, attribution: "Imagery &copy; Esri, Maxar, Earthstar Geographics, and the GIS User Community (view only)" }),
  "OpenStreetMap": L.tileLayer("https://tile.openstreetmap.org/{z}/{x}/{y}.png", {
    maxZoom: 21, maxNativeZoom: 19, attribution: "&copy; <a href='https://www.openstreetmap.org/copyright'>OpenStreetMap</a> contributors" }),
};
BASE["USGS imagery"].addTo(map);
const G = {  // overlay groups (kept across maps; their contents change)
  imagery: L.layerGroup(), obstruction: L.layerGroup(), prior: L.layerGroup(), tree: L.layerGroup(),
  osmRoads: L.layerGroup(), graph: L.layerGroup(), edits: L.layerGroup(), suggestions: L.layerGroup(),
  outlines: L.layerGroup(), pending: L.layerGroup(),
};
for (const k of ["imagery", "graph", "edits", "suggestions", "outlines", "pending"]) G[k].addTo(map);
L.control.layers(BASE, {
  "Map imagery (built)": G.imagery, "Obstruction (1 m)": G.obstruction, "Prior": G.prior, "Tree cover": G.tree,
  "OSM road lines": G.osmRoads, "Road graph": G.graph, "Edits": G.edits, "Model suggestions": G.suggestions,
  "Map outlines": G.outlines,
}, { collapsed: window.innerWidth < 1200, position: "topright" }).addTo(map);
L.control.scale({ imperial: false }).addTo(map);

// ------------------------------------------------------------------ start-up and map choice

async function init() {
  S.config = await api("/api/config");
  const sel = $("newImagery");
  sel.append(el("option", { value: "" }, "none (OSM only)"));
  for (const k of Object.keys(S.config.imagery)) sel.append(el("option", { value: k }, k));
  sel.addEventListener("change", imageryChanged);
  $("vlmUrl").value = S.config.vlm_url;
  $("vlmModel").value = S.config.vlm_model;
  buildTools();
  buildLegend();
  bindUi();
  await loadMaps();
  const want = decodeURIComponent((location.hash.match(/map=([^&]+)/) || [])[1] || "");
  if (want && S.maps.some((m) => m.name === want)) await openMap(want);
  else showCreate();
}

async function loadMaps() {
  S.maps = await api("/api/maps");
  const sel = $("mapSelect");
  sel.innerHTML = "";
  sel.append(el("option", { value: "" }, "+ New map"));
  for (const m of S.maps) sel.append(el("option", { value: m.name }, m.name + (m.built ? "" : " (not built)")));
  sel.value = S.name || "";
  G.outlines.clearLayers();
  for (const m of S.maps) {
    if (!m.bounds) continue;
    L.rectangle(m.bounds, { color: "#fff", weight: 1, dashArray: "4 4", fill: false, interactive: false })
      .bindTooltip(m.name, { permanent: true, direction: "center", className: "map-label" }).addTo(G.outlines);
  }
}

function dirty() {
  return JSON.stringify(S.edits) !== S.savedEdits || JSON.stringify(S.suggestions) !== S.savedSuggestions;
}
function confirmLeave() {
  return !dirty() || confirm("Unsaved edits on this map will be lost. Go on?");
}
window.addEventListener("beforeunload", (e) => { if (dirty()) { e.preventDefault(); e.returnValue = ""; } });

async function chooseMap(name) {
  if (!confirmLeave()) { $("mapSelect").value = S.name || ""; return; }
  if (name) await openMap(name);
  else showCreate();
}

function clearMapLayers() {
  for (const k of ["imagery", "obstruction", "prior", "tree", "osmRoads", "graph", "edits", "suggestions", "pending"]) G[k].clearLayers();
  setTool("select");
}

// ------------------------------------------------------------------ create mode

function showCreate() {
  S.name = null; S.info = null; S.preview = null; S.edits = []; S.savedEdits = "[]"; S.suggestions = [];
  S.savedSuggestions = "[]"; S.undo = [];
  clearMapLayers();
  history.replaceState(null, "", "#new");
  $("mapSelect").value = "";
  $("createPanel").hidden = false;
  $("editPanel").hidden = true;
  $("legend").hidden = true;
  G.outlines.addTo(map);
  imageryChanged();
  updateBox();
}

function imageryChanged() {
  const v = $("newImagery").value;
  $("imageryOpts").hidden = !v;
  $("imageryHint").textContent = v ? S.config.imagery[v] + (v === "usgs_naip_plus" ? ". United States only." :
    v === "nrw_dop" ? ". North Rhine-Westphalia (Germany) only." : "") :
    "Without imagery, rendezvous points come from OSM tree cover (coarse), and the model steps are off.";
}

function setCreateBox(layer) {
  if (S.createBox) G.pending.removeLayer(S.createBox);
  S.createBox = layer;
  layer.setStyle({ color: "#f59e0b", weight: 2, fillOpacity: 0.08 });
  layer.addTo(G.pending);
  layer.pm.enable({ allowSelfIntersection: false });
  layer.pm.enableLayerDrag();
  layer.on("pm:edit pm:drag pm:dragend pm:markerdragend", updateBox);
  layer.on("pm:dragend", () => { if (!layer.pm.enabled()) layer.pm.enable({ allowSelfIntersection: false }); });
  updateBox();
}

function boxBounds() {
  return S.createBox ? S.createBox.getBounds() : null;
}

function updateBox() {
  const b = boxBounds();
  if (!b) { $("boxSize").textContent = "No area yet."; $("buildBtn").disabled = true; return; }
  const w = dist(b.getSouthWest(), b.getSouthEast()), h = dist(b.getSouthWest(), b.getNorthWest());
  const big = Math.max(w, h) > S.config.max_side_m;
  const msg = `Area <b>${(w / 1000).toFixed(2)} km × ${(h / 1000).toFixed(2)} km</b>, centre ` +
    `${b.getCenter().lat.toFixed(5)}, ${b.getCenter().lng.toFixed(5)}` +
    (big ? ` — <span style="color:var(--bad)">over ${S.config.max_side_m / 1000} km a side</span>` :
      Math.max(w, h) > 3000 && $("newImagery").value ? " — large: the imagery fetch will take a while" : "");
  $("boxSize").innerHTML = msg;
  $("buildBtn").disabled = big || !$("newName").value.match(/^[A-Za-z0-9][A-Za-z0-9_\-]*$/);
}

function dropBox() {
  const c = map.getCenter(), half = Number($("dropSize").value) / 2;
  const dLat = half / 111320, dLon = half / (111320 * Math.cos((c.lat * Math.PI) / 180));
  setCreateBox(L.rectangle([[c.lat - dLat, c.lng - dLon], [c.lat + dLat, c.lng + dLon]], { pmIgnore: false }));
  map.fitBounds(S.createBox.getBounds().pad(0.3));
}

async function buildNew() {
  const b = boxBounds();
  const req = {
    name: $("newName").value.trim(), bbox: [b.getWest(), b.getSouth(), b.getEast(), b.getNorth()].map(round7),
    cell_m: Number($("newCell").value), imagery: $("newImagery").value || null,
    canopy_source: $("newCanopy").value, landing_in_towns: $("newInTowns").checked,
  };
  try {
    const out = await api("/api/maps", { method: "POST", body: req });
    toast(`maps/${out.name}: area.yaml written, building…`);
    watchJob(out.job, async (job) => {
      await loadMaps();
      if (job.status === "done") {
        if (S.createBox) { G.pending.removeLayer(S.createBox); S.createBox = null; }
        await openMap(out.name);
      }
    });
  } catch (e) { toast(e.message, true); }
}

// ------------------------------------------------------------------ edit mode

async function openMap(name) {
  clearMapLayers();
  if (S.createBox) { G.pending.removeLayer(S.createBox); S.createBox = null; }
  S.name = name;
  history.replaceState(null, "", "#map=" + encodeURIComponent(name));
  $("mapSelect").value = name;
  $("createPanel").hidden = true;
  $("editPanel").hidden = false;
  $("legend").hidden = false;
  map.removeLayer(G.outlines);  // (the other maps' outlines are a layer to turn on)
  S.info = await api(`/api/maps/${name}`);
  const prior = $("prior");
  prior.innerHTML = "";
  prior.append(el("option", { value: "" }, "semantic (OSM labels)"));
  for (const p of S.info.priors) prior.append(el("option", { value: p }, p));
  $("usage").textContent = `scenario: {base: real, map_dir: ${S.info.map_dir}}`;
  if (S.info.running_job) watchJob({ id: S.info.running_job }, () => openMap(name));
  if (!S.info.built) {
    $("summary").innerHTML = `<b>${name}</b>: not built yet (area.yaml only). Use Rebuild.`;
    if (S.info.area && S.info.area.bbox) {
      const [w, s, e, n] = S.info.area.bbox;
      map.fitBounds([[s, w], [n, e]]);
    }
    return;
  }
  map.fitBounds(S.info.bounds);
  if (S.info.files.includes("imagery.jpg"))
    L.imageOverlay(`/api/maps/${name}/file/imagery.jpg?v=${encodeURIComponent(S.info.built_date || "")}`, S.info.bounds,
      { attribution: S.info.imagery || "", interactive: false }).addTo(G.imagery);
  if (S.info.obstruction)
    L.imageOverlay(`/api/maps/${name}/obstruction.png?v=${encodeURIComponent(S.info.built_date || "")}`, S.info.bounds,
      { interactive: false, className: "pixelated" }).addTo(G.obstruction);
  api(`/api/maps/${name}/file/roads.geojson`).then((doc) => {
    L.geoJSON(doc, { style: { color: "#fde68a", weight: 1, opacity: 0.7, dashArray: "2 3" }, interactive: false,
      pmIgnore: true }).addTo(G.osmRoads);
  }).catch(() => {});
  const [edits, sugg] = await Promise.all([api(`/api/maps/${name}/edits`), api(`/api/maps/${name}/suggestions`)]);
  S.edits = edits.features; S.savedEdits = JSON.stringify(S.edits); S.undo = [];
  S.suggestions = sugg.features; S.savedSuggestions = JSON.stringify(S.suggestions);
  renderEdits();
  renderSuggestions();
  await refreshPreview();
}

async function refreshPreview() {
  if (!S.name || !S.info || !S.info.built) return;
  const q = new URLSearchParams({ seed: $("seed").value || "0", object: $("object").value, prior: $("prior").value });
  $("summary").innerHTML = `<b>${S.name}</b>: loading…`;
  try {
    S.preview = await api(`/api/maps/${S.name}/preview?${q}`);
  } catch (e) {
    $("summary").innerHTML = `<b>${S.name}</b>: could not load (${e.message})`;
    toast(e.message, true);
    return;
  }
  S.localPos = {};
  const p = S.preview, st = p.stats;
  $("summary").innerHTML = `<b>${S.name}</b> · ${(S.info.size_m[0] / 1000).toFixed(1)} × ${(S.info.size_m[1] / 1000).toFixed(1)} km, ` +
    `${S.info.cell_m} m cells<br><b>${st.nodes}</b> road nodes · <b>${st.rendezvous}</b> rendezvous · ` +
    `<b>${st.blocked}</b> blocked · ${p.seconds} s to load` +
    (p.error ? `<br><span style="color:var(--bad)">${p.error}</span>` : "");
  G.prior.clearLayers(); G.tree.clearLayers();
  if (p.rasters.prior) L.imageOverlay(p.rasters.prior, p.bounds, { className: "pixelated", interactive: false }).addTo(G.prior);
  if (p.rasters.tree_cover) L.imageOverlay(p.rasters.tree_cover, p.bounds, { className: "pixelated", interactive: false }).addTo(G.tree);
  const w = $("warnings");
  w.innerHTML = "";
  for (const s of p.warnings) w.append(el("li", {}, "⚠ " + s));
  $("report").textContent = p.report || "";
  renderGraph();
  renderEdits();
}

// ------------------------------------------------------------------ the road graph

function nodeLatLng(i) {
  return S.localPos[i] || ll2(S.preview.nodes[i]);
}

function renderGraph() {
  G.graph.clearLayers();
  const p = S.preview;
  if (!p) return;
  const rv = new Set(p.rendezvous), bl = new Set(p.blocked);
  const pendingRemove = S.edits.filter((f) => f.properties.edit === "remove" && f.geometry.type === "Point")
    .map((f) => ll2(f.geometry.coordinates));
  p.edges.forEach(([a, b], k) => {
    const blocked = bl.has(a) || bl.has(b);
    const line = L.polyline([nodeLatLng(a), nodeLatLng(b)], {
      renderer: canvas, color: blocked ? KIND.blocked.color : "#f8fafc", weight: blocked ? 3 : 2,
      opacity: 0.85, dashArray: blocked ? "4 4" : null, pmIgnore: true,
    });
    line.on("click", (e) => edgePopup(k, e.latlng));
    line.addTo(G.graph);
  });
  p.nodes.forEach((_, i) => {
    const at = nodeLatLng(i);
    const gone = pendingRemove.some((q) => dist(q, at) < NEAR_M);
    const style = gone ? { radius: 4, fillColor: "#6b7280", color: KIND.remove.color } :
      bl.has(i) ? { radius: 5, fillColor: KIND.blocked.color, color: "#fff" } :
      rv.has(i) ? { radius: 4.5, fillColor: KIND.rendezvous.color, color: "#1f2937" } :
      S.localPos[i] ? { radius: 4, fillColor: KIND.move.color, color: "#fff" } :
      { radius: 2.8, fillColor: "#1e3a8a", color: "#e2e8f0" };
    const m = L.circleMarker(at, { renderer: canvas, weight: 1, fillOpacity: 1, pmIgnore: false, ...style });
    m.on("click", (e) => { L.DomEvent.stopPropagation(e); nodeClicked(i); });
    m.addTo(G.graph);
  });
  if (p.ugv_start) L.circleMarker(ll2(p.ugv_start), { renderer: canvas, radius: 7, color: "#22c55e", weight: 3, fill: false, interactive: false })
    .bindTooltip("UGV start (this seed)").addTo(G.graph);
  if (p.target) L.circleMarker(ll2(p.target), { renderer: canvas, radius: 6, color: "#f43f5e", weight: 2, fillOpacity: 0.3, interactive: false })
    .addTo(G.graph);
}

function pointEditAt(kind, at) {
  return S.edits.findIndex((f) => f.properties.edit === kind && f.geometry.type === "Point" &&
    dist(ll2(f.geometry.coordinates), at) < NEAR_M);
}

function nodeClicked(i) {
  if (S.tool === "connect") return connectClick(i);
  if (S.tool !== "select") return;
  const p = S.preview, at = nodeLatLng(i);
  const isRv = p.rendezvous.includes(i), isBl = p.blocked.includes(i);
  const deg = p.edges.filter(([a, b]) => a === i || b === i).length;
  const removing = pointEditAt("remove", at) >= 0;
  const div = el("div", {},
    el("h3", {}, `Road node ${i}`),
    el("small", {}, [isRv ? "rendezvous point" : "not a rendezvous point", isBl ? "blocked" : null,
      `${deg} edge${deg === 1 ? "" : "s"}`, removing ? "removal pending (save)" : null].filter(Boolean).join(" · ")),
    el("div", { class: "row" },
      btn("Move", () => { map.closePopup(); startMove(i); }),
      removing ? btn("Keep", () => { delEdit(pointEditAt("remove", at)); map.closePopup(); }) :
        btn("Remove", () => { addEdit(feature("remove", { type: "Point", coordinates: lonlat(at) })); map.closePopup(); }, "danger"),
      btn(isBl ? "Unblock" : "Block", () => { toggleBlocked(i); map.closePopup(); }),
      btn(isRv ? "No landing here" : "Landing here", () => { toggleRendezvous(i); map.closePopup(); }),
      btn("Connect…", () => { map.closePopup(); setTool("connect"); connectClick(i); })));
  L.popup().setLatLng(at).setContent(div).openOn(map);
}

function edgePopup(k, at) {
  if (S.tool !== "select") return;
  const [a, b] = S.preview.edges[k];
  const A = nodeLatLng(a), B = nodeLatLng(b);
  const div = el("div", {},
    el("h3", {}, `Edge ${a}–${b}`), el("small", {}, `${dist(A, B).toFixed(0)} m`),
    el("div", { class: "row" },
      btn("Remove edge", () => {
        addEdit(feature("remove_edge", { type: "LineString", coordinates: [lonlat(A), lonlat(B)] }));
        map.closePopup();
      }, "danger"),
      btn("Block both ends", () => {
        for (const i of [a, b]) if (!S.preview.blocked.includes(i)) addEdit(feature("blocked", { type: "Point", coordinates: lonlat(nodeLatLng(i)) }));
        map.closePopup();
      })));
  L.popup().setLatLng(at).setContent(div).openOn(map);
}

function toggleBlocked(i) {
  const at = nodeLatLng(i);
  if (S.preview.blocked.includes(i)) {
    const k = pointEditAt("blocked", at);
    if (k >= 0) delEdit(k);
    else toast("This node is blocked by an area edit: delete or reshape that edit.", true);
  } else {
    const k = pointEditAt("blocked", at);
    if (k >= 0) delEdit(k);  // added since the last save: take it back
    else addEdit(feature("blocked", { type: "Point", coordinates: lonlat(at) }));
  }
}

function toggleRendezvous(i) {
  const at = nodeLatLng(i);
  const isRv = S.preview.rendezvous.includes(i);
  const undo = pointEditAt(isRv ? "rendezvous" : "no_rendezvous", at);
  const redo = pointEditAt(isRv ? "no_rendezvous" : "rendezvous", at);
  if (redo >= 0) return delEdit(redo);  // toggled since the last save: take it back
  if (undo >= 0) return delEdit(undo);
  addEdit(feature(isRv ? "no_rendezvous" : "rendezvous", { type: "Point", coordinates: lonlat(at) }));
}

function startMove(i) {
  const from = nodeLatLng(i);
  const marker = L.marker(from, { draggable: true, autoPan: true, pmIgnore: true,
    icon: L.divIcon({ className: "edit-pin", iconSize: [14, 14], html: "" }) }).addTo(G.pending);
  marker.getElement().style.background = KIND.move.color;
  toast("Drag the node to where the road is.");
  marker.on("dragend", () => {
    const to = marker.getLatLng();
    G.pending.removeLayer(marker);
    // a node moved before (since the build) has a move edit ending where it is now: change that edit
    const k = S.edits.findIndex((f) => f.properties.edit === "move" && dist(ll2(f.geometry.coordinates), from) < NEAR_M);
    pushUndo();
    if (k >= 0) S.edits[k] = { ...S.edits[k], geometry: { type: "Point", coordinates: lonlat(to) } };
    else S.edits.push(feature("move", { type: "Point", coordinates: lonlat(to) }, { from: lonlat(from) }));
    S.localPos[i] = to;
    editsChanged();
    renderGraph();
  });
}

function connectClick(i) {
  if (S.connectFrom === null) {
    S.connectFrom = i;
    $("toolHint").textContent = `From node ${i}: now click the node to connect it to (Esc to cancel).`;
    return;
  }
  if (S.connectFrom === i) return;
  addEdit(feature("road", { type: "LineString", coordinates: [lonlat(nodeLatLng(S.connectFrom)), lonlat(nodeLatLng(i))] }));
  S.connectFrom = null;
  $("toolHint").textContent = TOOLS.find((t) => t[0] === "connect")[3];
}

// ------------------------------------------------------------------ edits

function pushUndo() {
  S.undo.push(JSON.stringify(S.edits));
  if (S.undo.length > 200) S.undo.shift();
}
function addEdit(f) { pushUndo(); S.edits.push(f); editsChanged(); }
function delEdit(k) { pushUndo(); S.edits.splice(k, 1); editsChanged(); }
function editsChanged() { renderEdits(); renderGraph(); }

function undo() {
  if (!S.undo.length) return toast("Nothing to undo.");
  S.edits = JSON.parse(S.undo.pop());
  S.localPos = {};
  for (const f of S.edits) if (f.properties.edit === "move") localMove(f);
  editsChanged();
}
function localMove(f) {  // show an unsaved move on the graph
  if (!S.preview) return;
  const from = ll2(f.properties.from);
  let best = -1, bd = 10;
  S.preview.nodes.forEach((n, i) => { const d = dist(ll2(n), from); if (d < bd) { bd = d; best = i; } });
  if (best >= 0) S.localPos[best] = ll2(f.geometry.coordinates);
}

function editLayer(f, k) {
  const kind = f.properties.edit, c = (KIND[kind] || { color: "#fff" }).color;
  const color = kind === "obstruction" && f.properties.obstructed === false ? "#93c5fd" : c;
  const layer = L.GeoJSON.geometryToLayer(f, {
    pointToLayer: (_, at) => L.marker(at, { draggable: true, pmIgnore: true,
      icon: L.divIcon({ className: "edit-pin", iconSize: kind === "move" ? [12, 12] : [10, 10], html: "" }) }),
    pmIgnore: false,
  });
  if (layer.setStyle) layer.setStyle({ color, weight: kind === "road" ? 4 : 2, fillOpacity: 0.18,
    dashArray: kind === "remove_edge" || kind === "label" || kind === "no_rendezvous" ? "6 4" : null });
  if (layer instanceof L.Marker) {
    layer.on("add", () => { layer.getElement().style.background = color; });
    layer.on("dragend", () => {
      pushUndo();
      S.edits[k] = { ...S.edits[k], geometry: { type: "Point", coordinates: lonlat(layer.getLatLng()) } };
      if (kind === "move") { S.localPos = {}; for (const g of S.edits) if (g.properties.edit === "move") localMove(g); }
      editsChanged();
    });
    if (kind === "move") {
      const from = ll2(f.properties.from);
      L.polyline([from, layer.getLatLng()], { color, weight: 2, dashArray: "3 3", interactive: false, pmIgnore: true }).addTo(G.edits);
    }
  }
  layer.on("click", (e) => { L.DomEvent.stopPropagation(e); if (S.tool === "select") editPopup(k, layer, e.latlng); });
  return layer;
}

function editPopup(k, layer, at) {
  const f = S.edits[k], props = f.properties;
  const extra = Object.entries(props).filter(([key]) => !["edit", "source"].includes(key))
    .map(([key, v]) => `${key}: ${JSON.stringify(v)}`).join(", ");
  const outcome = !dirty() && S.preview && S.preview.edit_outcomes[k] ? S.preview.edit_outcomes[k].lines.join("; ") : "";
  const kids = [el("h3", {}, `${(KIND[props.edit] || { label: props.edit }).label} (edit ${k})`),
    extra ? el("small", {}, extra) : null, outcome ? el("small", {}, "→ " + outcome) : null];
  const row = el("div", { class: "row" });
  if (!(layer instanceof L.Marker)) {
    row.append(btn("Reshape", () => {
      map.closePopup();
      layer.pm.enable({ allowSelfIntersection: false });
      layer.pm.enableLayerDrag();
      toast("Drag the vertices (or the shape); click the map when done.");
      const done = () => {
        layer.pm.disable();
        layer.pm.disableLayerDrag();
        map.off("click", done);
        pushUndo();
        S.edits[k] = { ...S.edits[k], geometry: roundGeom(layer.toGeoJSON().geometry) };
        editsChanged();
      };
      setTimeout(() => map.on("click", done), 0);
    }));
  }
  if (props.edit === "canopy") row.append(btn("Value…", () => {
    const v = prompt("Tree cover, 0 to 1", props.canopy);
    if (v === null || isNaN(Number(v)) || Number(v) < 0 || Number(v) > 1) return;
    pushUndo(); S.edits[k] = { ...f, properties: { ...props, canopy: Number(v) } }; editsChanged(); map.closePopup();
  }));
  if (props.edit === "obstruction") row.append(btn(props.obstructed ? "Make open" : "Make obstructed", () => {
    pushUndo(); S.edits[k] = { ...f, properties: { ...props, obstructed: !props.obstructed } }; editsChanged(); map.closePopup();
  }));
  row.append(btn("Delete", () => { delEdit(k); map.closePopup(); }, "danger"));
  kids.push(row);
  L.popup().setLatLng(at).setContent(el("div", {}, ...kids)).openOn(map);
}

function renderEdits() {
  G.edits.clearLayers();
  const list = $("editList");
  list.innerHTML = "";
  const outcomes = !dirty() && S.preview ? S.preview.edit_outcomes : null;
  S.edits.forEach((f, k) => {
    let layer = null;
    try { layer = editLayer(f, k); layer.addTo(G.edits); } catch (e) { console.warn("edit", k, e); }
    const kind = f.properties.edit, o = outcomes && outcomes[k];
    const extra = kind === "canopy" ? ` ${f.properties.canopy}` : kind === "obstruction" ? (f.properties.obstructed ? " (obstructed)" : " (open)") :
      kind === "label" ? ` ${f.properties.label}${f.properties.remove ? " (remove)" : ""}` : "";
    const li = el("li", { class: o && o.ignored ? "ignored" : "" },
      swatch((KIND[kind] || { color: "#fff" }).color),
      el("span", { class: "what" }, `${k}. ${(KIND[kind] || { label: kind }).label}${extra}`,
        el("small", {}, o ? o.lines.join("; ") || "(no effect logged)" : (f.properties.source || ""))),
      btn("⌖", () => {
        if (!layer) return;
        if (layer.getBounds) map.fitBounds(layer.getBounds().pad(0.5), { maxZoom: 18 });
        else map.setView(layer.getLatLng(), Math.max(map.getZoom(), 17));
      }),
      btn("✕", () => delEdit(k), "danger"));
    list.append(li);
  });
  $("nEdits").textContent = S.edits.length;
  const d = dirty();
  $("dirty").innerHTML = d ? "<b style='color:var(--warn)'>Unsaved changes</b> (the graph shows them after Save &amp; refresh)" :
    "Saved in edits.geojson.";
  $("saveBtn").disabled = !d && !!S.preview;
  $("discardBtn").disabled = !d;
  $("undoBtn").disabled = !S.undo.length;
}

async function save() {
  if (!S.name) return;
  try {
    const out = await api(`/api/maps/${S.name}/edits`, { method: "PUT", body: { features: S.edits } });
    S.savedEdits = JSON.stringify(S.edits);
    if (JSON.stringify(S.suggestions) !== S.savedSuggestions) {
      await api(`/api/maps/${S.name}/suggestions`, { method: "PUT", body: { features: S.suggestions } });
      S.savedSuggestions = JSON.stringify(S.suggestions);
    }
    toast(`Saved ${out.saved} edit(s).`);
    await refreshPreview();
    renderSuggestions();
  } catch (e) { toast(e.message, true); }
}

function discard() {
  if (!confirm("Drop the changes since the last save?")) return;
  S.edits = JSON.parse(S.savedEdits);
  S.suggestions = JSON.parse(S.savedSuggestions);
  S.undo = []; S.localPos = {};
  editsChanged();
  renderSuggestions();
}

// ------------------------------------------------------------------ tools

function buildTools() {
  const box = $("tools");
  for (const [id, label, kind] of TOOLS) {
    const b = el("button", { "data-tool": id, onclick: () => setTool(id) }, kind ? swatch(KIND[kind].color) : null, label);
    box.append(b);
  }
}

function setTool(id) {
  S.tool = id;
  S.connectFrom = null;
  map.pm.disableDraw();
  document.querySelectorAll("#tools button").forEach((b) => b.classList.toggle("on", b.dataset.tool === id));
  $("toolHint").textContent = TOOLS.find((t) => t[0] === id)[3];
  const opts = $("toolOpts");
  opts.innerHTML = "";
  if (id === "canopy") opts.append(el("label", {}, "Tree cover ", el("input", { id: "optCanopy", type: "number", min: "0", max: "1", step: "0.05", value: "0.8", style: "width:5em" })));
  if (id === "obstruction") opts.append(el("label", {}, "Ground ", (() => {
    const s = el("select", { id: "optObstructed" }, el("option", { value: "true" }, "obstructed"), el("option", { value: "false" }, "open"));
    return s;
  })()));
  if (id === "label") opts.append(el("label", {}, "Label ", el("input", { id: "optLabel", value: "parking", style: "width:7em" })),
    el("label", { class: "check" }, el("input", { id: "optLabelRemove", type: "checkbox" }), "take away"));
  if (DRAW_SHAPE[id]) {
    map.pm.enableDraw(DRAW_SHAPE[id], {
      snappable: true, snapDistance: 12, continueDrawing: true, finishOn: id === "road" ? "dblclick" : null,
      templineStyle: { color: KIND[id].color }, hintlineStyle: { color: KIND[id].color, dashArray: "4 4" },
      pathOptions: { color: KIND[id].color },
    });
  }
}

map.on("pm:create", (e) => {
  const layer = e.layer;
  if (S.tool === "select" || !S.name) {  // the new-map box
    map.removeLayer(layer);
    if (!S.name) setCreateBox(L.rectangle(layer.getBounds(), { pmIgnore: false }));
    return;
  }
  const geometry = roundGeom(layer.toGeoJSON().geometry);
  map.removeLayer(layer);
  const kind = S.tool, props = {};
  if (kind === "canopy") {
    const v = Number($("optCanopy").value);
    if (isNaN(v) || v < 0 || v > 1) return toast("Tree cover: 0 to 1", true);
    props.canopy = v;
  }
  if (kind === "obstruction") props.obstructed = $("optObstructed").value === "true";
  if (kind === "label") {
    props.label = $("optLabel").value.trim();
    if (!props.label) return toast("Give the label a name", true);
    if ($("optLabelRemove").checked) props.remove = true;
  }
  if (kind === "obstruction" && !(S.info && S.info.obstruction)) toast("This map has no obstruction raster (built without imagery): the edit will be ignored.", true);
  addEdit(feature(kind, geometry, props));
});

// ------------------------------------------------------------------ suggestions

function renderSuggestions() {
  G.suggestions.clearLayers();
  $("nSugg").textContent = S.suggestions.length;
  S.suggestions.forEach((f, k) => {
    const kind = f.properties.edit, c = (KIND[kind] || { color: "#fff" }).color;
    const layer = L.GeoJSON.geometryToLayer(f, {
      pointToLayer: (_, at) => L.circleMarker(at, { renderer: suggCanvas, radius: 8, color: c, weight: 2, fillOpacity: 0.12, dashArray: "2 2", pmIgnore: true }),
      pmIgnore: true,
    });
    if (!(layer instanceof L.CircleMarker) && layer.setStyle) {
      layer.options.renderer = suggCanvas;
      layer.setStyle({ color: c, weight: 2, dashArray: "2 4", fillOpacity: 0.05 });
    }
    const info = Object.entries(f.properties).filter(([key]) => key !== "edit").map(([key, v]) => `${key}: ${v}`).join(", ");
    layer.on("click", (e) => {
      L.DomEvent.stopPropagation(e);
      L.popup().setLatLng(e.latlng).setContent(el("div", {},
        el("h3", {}, `Suggested: ${(KIND[kind] || { label: kind }).label}`), el("small", {}, info),
        el("div", { class: "row" },
          btn("Accept", () => { acceptSuggestion(k); map.closePopup(); }),
          btn("Reject", () => { S.suggestions.splice(k, 1); renderSuggestions(); renderEdits(); map.closePopup(); }, "danger")))).openOn(map);
    });
    layer.addTo(G.suggestions);
  });
}
function acceptSuggestion(k) {
  const f = S.suggestions[k];
  pushUndo();
  S.edits.push({ type: "Feature", properties: { ...f.properties }, geometry: f.geometry });
  S.suggestions.splice(k, 1);
  editsChanged();
  renderSuggestions();
}

// ------------------------------------------------------------------ jobs

function watchJob(job, onDone) {
  S.job = job; S.jobSince = 0; S.onJobDone = onDone;
  $("jobPanel").hidden = false;
  $("jobLog").textContent = "";
  $("jobTitle").textContent = `${job.kind || ""} ${job.map || ""}`;
  $("jobCancel").disabled = false;
  clearTimeout(S.jobTimer);
  pollJob();
}
async function pollJob() {
  if (!S.job) return;
  let j;
  try { j = await api(`/api/jobs/${S.job.id}?since=${S.jobSince}`); }
  catch (e) { $("jobStatus").textContent = e.message; return; }
  $("jobTitle").textContent = `${j.kind} ${j.map}`;
  if (j.lines.length) {
    const log = $("jobLog");
    log.textContent += j.lines.join("\n") + "\n";
    log.scrollTop = log.scrollHeight;
    S.jobSince += j.lines.length;
  }
  $("jobStatus").innerHTML = `<b>${j.status}</b> · ${j.elapsed_s.toFixed(0)} s`;
  if (j.status === "running") { S.jobTimer = setTimeout(pollJob, 1000); return; }
  $("jobCancel").disabled = true;
  if (j.status === "done") toast(`${j.kind}: done in ${j.elapsed_s.toFixed(0)} s`);
  else toast(`${j.kind}: ${j.status} (see the log)`, j.status === "failed");
  const cb = S.onJobDone;
  S.onJobDone = null;
  if (cb) await cb(j);
}

async function startJob(path, body, after) {
  if (dirty() && confirm("Save your edits first? (OK saves them; Cancel runs on the last saved file)")) await save();
  try {
    const job = await api(path, { method: "POST", body });
    watchJob(job, after);
  } catch (e) { toast(e.message, true); }
}

// ------------------------------------------------------------------ wiring

function bindUi() {
  $("mapSelect").addEventListener("change", (e) => chooseMap(e.target.value));
  $("drawBox").onclick = () => { setTool("select"); map.pm.enableDraw("Rectangle", { pathOptions: { color: "#f59e0b" } }); };
  $("dropBox").onclick = dropBox;
  $("gotoBtn").onclick = () => {
    const m = $("gotoInput").value.match(/(-?\d+(?:\.\d+)?)[ ,]+(-?\d+(?:\.\d+)?)/);
    if (!m) return toast("Give latitude, longitude in degrees", true);
    map.setView([Number(m[1]), Number(m[2])], 15);
  };
  $("gotoInput").addEventListener("keydown", (e) => { if (e.key === "Enter") $("gotoBtn").click(); });
  $("newName").addEventListener("input", updateBox);
  $("newImagery").addEventListener("change", updateBox);
  $("buildBtn").onclick = buildNew;
  $("saveBtn").onclick = save;
  $("undoBtn").onclick = undo;
  $("discardBtn").onclick = discard;
  $("refreshBtn").onclick = refreshPreview;
  for (const id of ["seed", "object", "prior"]) $(id).addEventListener("change", refreshPreview);
  $("checkBtn").onclick = () => startJob(`/api/maps/${S.name}/check`, { object: $("object").value, seed: Number($("seed").value) },
    () => openMap(S.name));
  $("rebuildBtn").onclick = () => startJob(`/api/maps/${S.name}/build`, {}, () => openMap(S.name));
  $("refetchBtn").onclick = () => confirm("Download OpenStreetMap again for this area, then rebuild?") &&
    startJob(`/api/maps/${S.name}/build`, { refetch: true }, () => openMap(S.name));
  document.querySelectorAll("button[data-task]").forEach((b) => (b.onclick = () => startJob(`/api/maps/${S.name}/models`,
    { task: b.dataset.task, url: $("vlmUrl").value, model: $("vlmModel").value, object: $("object").value },
    () => openMap(S.name))));
  $("acceptAll").onclick = () => {
    if (!S.suggestions.length) return;
    pushUndo();
    for (const f of S.suggestions) S.edits.push({ type: "Feature", properties: { ...f.properties }, geometry: f.geometry });
    S.suggestions = [];
    editsChanged(); renderSuggestions();
  };
  $("rejectAll").onclick = () => { if (S.suggestions.length && confirm("Reject every suggestion?")) { S.suggestions = []; renderSuggestions(); renderEdits(); } };
  $("jobCancel").onclick = async () => { if (S.job) await api(`/api/jobs/${S.job.id}/cancel`, { method: "POST" }).catch((e) => toast(e.message, true)); };
  $("jobClose").onclick = () => { $("jobPanel").hidden = true; };
  document.addEventListener("keydown", (e) => {
    const typing = ["INPUT", "SELECT", "TEXTAREA"].includes(document.activeElement.tagName);
    if ((e.metaKey || e.ctrlKey) && e.key === "s") { e.preventDefault(); if (S.name) save(); }
    else if ((e.metaKey || e.ctrlKey) && e.key === "z" && !typing) { e.preventDefault(); undo(); }
    else if (e.key === "Escape") { setTool("select"); map.closePopup(); }
  });
}

function buildLegend() {
  const items = [["#1e3a8a", "road node"], [KIND.rendezvous.color, "rendezvous point"], [KIND.blocked.color, "blocked"],
    ["#6b7280", "removal pending"], [KIND.move.color, "moved"], ["#22c55e", "UGV start (ring)"], ["#f43f5e", "target (this seed)"]];
  $("legend").append(...items.map(([c, t]) => el("span", {}, swatch(c), t)),
    el("div", { class: "hint" }, "Map data © OpenStreetMap contributors (ODbL). Esri imagery is for viewing only; builds use open data."));
}

init().catch((e) => toast(e.message, true));

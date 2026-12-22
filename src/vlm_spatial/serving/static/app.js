"use strict";

const $ = selector => document.querySelector(selector);
const names = { frozen: "Frozen", fixed: "LoRA fixed", shuffled: "LoRA shuffled" };
const views = {
  direct: "Direct uses the original image alone.",
  pair: "Pair adds the crop around both objects.",
  duplicate: "Duplicate adds a second copy of the full image."
};
let view = "direct";
let metric = "both_correct";
let examples = [];
let generation = 0;
let viewRequest = 0;
let selection = null;
const archive = new Map();
const seeds = Array.from($("#seed").options, option => option.value);

function element(tag, text, className = "") {
  const node = document.createElement(tag);
  node.textContent = text;
  node.className = className;
  return node;
}

async function request(url, body) {
  const options = body ? {
    method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(body)
  } : {};
  const response = await fetch(url, options);
  const data = await response.json();
  if (!response.ok) throw new Error(data.detail);
  return data;
}

function buttons(group, action) {
  const list = document.querySelectorAll(group + " button");
  for (const button of list) {
    button.onclick = () => {
      for (const item of list) item.setAttribute("aria-pressed", item === button);
      action(button);
    };
  }
}

function drawBoxes(svg, result) {
  svg.setAttribute("viewBox", "0 0 " + result.size.join(" "));
  for (const [role, box] of Object.entries(result.boxes)) {
    if (!box) continue;
    const [x, y, right, bottom] = box;
    const rect = document.createElementNS("http://www.w3.org/2000/svg", "rect");
    for (const [key, value] of Object.entries({ x, y, width: right - x, height: bottom - y, class: role })) {
      rect.setAttribute(key, value);
    }
    svg.append(rect);
  }
}

// The server returns the exact stored crop rectangles. For uploads, preview
// them locally without retaining the user's image on a server route.
function cropPreview(source, rect) {
  const [x, y, right, bottom] = rect;
  const w = right - x;
  const h = bottom - y;
  const scale = 256 / Math.max(w, h);
  const canvas = document.createElement("canvas");
  canvas.width = canvas.height = 256;
  const ctx = canvas.getContext("2d");
  ctx.fillStyle = "white";
  ctx.fillRect(0, 0, 256, 256);
  ctx.drawImage(source, x, y, w, h, (256 - w * scale) / 2, (256 - h * scale) / 2, w * scale, h * scale);
  return canvas.toDataURL();
}

function showImages(panel, result, upload) {
  const original = panel.querySelector(".original");
  const path = "/examples/" + result.id + "/image";
  original.src = upload ? upload.src : path;
  for (const type of ["target", "pair"]) {
    panel.querySelector(".crop." + type).src = upload ?
      cropPreview(upload, result.crops[type]) : path + "?crop=" + type;
  }
  const svg = panel.querySelector(".boxes");
  drawBoxes(svg, result);
  panel.querySelector(".legend input").onchange = event => {
    svg.style.visibility = event.target.checked ? "visible" : "hidden";
  };
  const missing = !result.boxes.target || !result.boxes.reference;
  const timing = result.localization_s === null ? "" : " Box prediction took " + result.localization_s.toFixed(2) + " s.";
  panel.querySelector(".inputs").textContent = views[result.view] +
    (missing ? " Missing box. Both crops use the full frame." : timing);
}

function answerCell(trial) {
  const cell = element("td", "");
  const scored = trial.correct !== null;
  const mark = scored ? (trial.correct ? "✓" : "×") : "";
  const label = scored ? (trial.correct ? "Correct" : "Incorrect") : "Unscored";
  const icon = element("span", mark, trial.correct ? "ok" : "miss");
  icon.setAttribute("aria-label", label);
  icon.title = label;
  const content = trial.prediction ? trial.prediction + " · " + trial.content : "Invalid";
  cell.append(element("strong", content), icon, element("small", trial.seconds.toFixed(2) + " s"));
  return cell;
}

function resultsTable(panel, result, swapped) {
  const body = panel.querySelector("tbody");
  body.replaceChildren();
  for (const first of [true, false]) {
    const header = panel.querySelector(first ? ".start-order" : ".end-order");
    const order = first ? swapped : !swapped;
    header.textContent = order ? "Swapped" : "Original";
    const [a, b] = order ? [...result.choices].reverse() : result.choices;
    header.append(element("small", "A " + a + " / B " + b));
  }
  for (const [name, same] of Object.entries(result.consistent)) {
    const trials = result.predictions.filter(p => p.model === name);
    const row = element("tr", "");
    const verdict = trials.some(p => p.prediction === null) ? "Invalid" : same ? "Same" : "Changed";
    const status = element("td", "");
    status.append(element("span", verdict, same ? "same" : "changed"));
    row.append(element("th", names[name]), answerCell(trials.find(p => p.swapped === swapped)),
      answerCell(trials.find(p => p.swapped !== swapped)), status);
    body.append(row);
  }
}

function comparison(target, result, upload = null) {
  const panel = $("#comparison").content.cloneNode(true).querySelector("article");
  showImages(panel, result, upload);
  const title = panel.querySelector(".question");
  title.textContent = result.question;
  if (result.mode === "recorded" && result.choices[0] === "left") {
    title.textContent = "Is the " + result.target + " to the left or right of the " + result.reference + "?";
    const details = document.createElement("details");
    details.append(element("summary", "Original question"), element("p", result.question));
    title.after(details);
  }
  const answer = result.answer ? result.choices[result.answer === "A" ? 0 : 1] : null;
  const truth = panel.querySelector(".truth");
  truth.textContent = answer ? "Correct answer " : "No answer key supplied";
  if (answer) truth.append(element("strong", answer));
  const toggle = panel.querySelector(".swap");
  let swapped = false;
  toggle.onclick = () => {
    swapped = !swapped;
    toggle.setAttribute("aria-pressed", swapped);
    toggle.querySelector("span").textContent = swapped ? "Restore order" : "Swap options";
    resultsTable(panel, result, swapped);
  };
  resultsTable(panel, result, swapped);
  const frozen = result.predictions.filter(p => p.model === "frozen");
  let note = "Consistency means choosing the same content across both orders.";
  if (frozen.length && frozen.every(p => p.prediction)) {
    note = result.consistent.frozen
      ? "Frozen switches letters to keep the same answer."
      : "Frozen picks " + frozen[0].prediction + " twice, changing its answer from " +
        frozen[0].content + " to " + frozen[1].content + ".";
  }
  panel.querySelector(".interpretation").textContent = note + " Times exclude loading and localization.";
  target.replaceChildren(panel);
}

function updateSummary() {
  const cohort = archive.get(view)?.flat();
  if (!cohort) return;
  const count = cohort.length;
  $("#summary-title").textContent = metric === "both_correct" ?
    "Correct in both orders" : "Same answer after swapping";
  $("#coverage").textContent = $("#view [aria-pressed=true]").textContent + " across all " +
    examples.length + " questions and " + seeds.length + " seeds. " +
    (metric === "both_correct" ? "Both answers must be correct." : "Both answers can be wrong.");
  $("#bars").replaceChildren();
  for (const [key, label] of Object.entries(names)) {
    const hits = cohort.filter(row => row[metric][key]).length;
    const percent = 100 * hits / count;
    const row = element("div", "", "bar-row " + key);
    const track = element("div", "", "track");
    const fill = element("div", "", "fill");
    fill.style.width = percent + "%";
    track.append(fill);
    row.append(element("span", label), track, element("strong", percent.toFixed(1) + "%"));
    $("#bars").append(row);
  }
}

async function displayExample() {
  const token = ++generation;
  const id = $("#qid").value;
  $("#status").hidden = true;
  $("#saved-results").hidden = true;
  selection = null;
  try {
    if (!id) throw new Error("No question matches this filter. Choose another outcome.");
    const sample = {mode: "recorded", id, view, seed: Number($("#seed").value)};
    const result = await request("/evaluate/swap", {sample});
    if (token !== generation) return;
    selection = result;
    comparison($("#saved-results"), result);
    $("#saved-results").hidden = false;
  } catch (error) {
    if (token === generation) {
      $("#status").textContent = error.message;
      $("#status").hidden = false;
    }
  }
}

function filterExamples() {
  const select = $("#qid");
  const old = select.value || "q012";
  const conditions = {
    all: () => true,
    changed: row => row.changed,
    corrected: row => !row.both_correct.frozen && row.both_correct.fixed,
    miss: row => !row.both_correct.fixed,
    success: row => Object.values(row.both_correct).every(Boolean)
  };
  const matches = examples.filter(conditions[$("#filter").value]);
  select.replaceChildren(...matches.map(row => new Option("Question " + row.id.slice(1), row.id)));
  if (matches.some(row => row.id === old)) select.value = old;
  for (const id of ["prev", "next"]) $("#" + id).disabled = matches.length < 2;
  displayExample();
}

async function loadExamples() {
  ++generation;
  const token = ++viewRequest;
  try {
    const input = view;
    if (!archive.has(input)) {
      const data = await Promise.all(seeds.map(seed => request("/examples?view=" + input + "&seed=" + seed)));
      archive.set(input, data);
    }
    if (token !== viewRequest) return;
    examples = archive.get(input)[seeds.indexOf($("#seed").value)];
    filterExamples();
    updateSummary();
  } catch (error) {
    if (token !== viewRequest) return;
    $("#status").hidden = false;
    $("#status").textContent = error.message;
    $("#saved-results").hidden = true;
  }
}

for (const [id, offset] of [["prev", -1], ["next", 1]]) {
  $("#" + id).onclick = () => {
    const select = $("#qid");
    select.selectedIndex = (select.selectedIndex + offset + select.length) % select.length;
    displayExample();
  };
}
$("#qid").onchange = displayExample;
$("#filter").onchange = filterExamples;
$("#seed").onchange = loadExamples;
buttons("#view", button => {
  view = button.dataset.view;
  loadExamples();
});
buttons("#metric", button => {
  metric = button.dataset.metric;
  updateSummary();
});

async function liveStatus() {
  try {
    const {live} = await request("/models");
    const lines = $("#availability");
    lines.replaceChildren();
    for (const [key, info] of Object.entries(live)) {
      if (key !== "frozen" && !live.frozen.available) continue;
      const label = element("label", names[key]);
      const input = document.createElement("input");
      input.type = "checkbox";
      input.value = key;
      input.checked = info.available;
      input.disabled = !info.available;
      label.prepend(input);
      if (!info.available) label.append(element("small", info.reason));
      lines.append(label);
    }
    $("#run").disabled = !live.frozen.available;
    if (!live.frozen.available) $("#progress").textContent = "Live inference is unavailable. Recorded results work offline.";
  } catch (error) {
    $("#progress").textContent = error.message;
  }
}

function previewImage(file) {
  const preview = $("#preview");
  preview.hidden = true;
  preview.removeAttribute("src");
  if (!file) return;
  if (file.size > 5 * 1024 * 1024 || !["image/jpeg", "image/png"].includes(file.type)) {
    $("#progress").textContent = "Choose a PNG or JPEG up to 5 MiB.";
    return;
  }
  const reader = new FileReader();
  reader.onload = () => {
    if (file instanceof File && file !== $("#file").files[0]) return;
    preview.src = reader.result;
    preview.hidden = false;
  };
  reader.readAsDataURL(file);
}

$("#preset").onclick = async () => {
  const row = selection;
  if (!row) {
    $("#progress").textContent = "Choose a recorded question first.";
    return;
  }
  try {
    const response = await fetch("/examples/" + row.id + "/image");
    if (!response.ok) throw new Error("Unable to load this image.");
    const file = await response.blob();
    $("#file").value = "";
    $("#target").value = row.target;
    $("#reference").value = row.reference;
    $("#answer").value = row.choices[0] === "left" ? row.answer : "";
    $("#question").value = "";
    $("#live-view").value = row.view;
    $("#live-results").replaceChildren();
    previewImage(file);
    $("#progress").textContent = "Using image " + row.id + " for a new left/right question.";
  } catch (error) {
    $("#progress").textContent = error.message;
  }
};

$("#file").onchange = () => {
  $("#answer").value = "";
  $("#progress").textContent = "";
  previewImage($("#file").files[0]);
};

$("#live-form").oninput = event => {
  if ($("#live-results").childElementCount) {
    $("#live-results").replaceChildren();
    $("#progress").textContent = "Inputs changed. Run both orders again to refresh the results.";
  }
  if (["target", "reference", "question"].includes(event.target.id)) $("#answer").value = "";
};
$("#live-form").onsubmit = async event => {
  event.preventDefault();
  const preview = $("#preview");
  const models = Array.from(document.querySelectorAll("#availability :checked"), item => item.value);
  if (!models.length) {
    $("#progress").textContent = "Choose at least one available model.";
    return;
  }
  const controls = Array.from(event.target.elements).filter(item => !item.disabled);
  controls.forEach(item => item.disabled = true);
  $("#progress").textContent = "Running the selected models locally…";
  $("#live-results").replaceChildren();
  try {
    if (preview.hidden) throw new Error("Choose an image first.");
    await preview.decode();
    const sample = {
      mode: "live", image: preview.src.split(",")[1],
      target: $("#target").value.trim(), reference: $("#reference").value.trim(),
      question: $("#question").value.trim() || null, view: $("#live-view").value,
      answer: $("#answer").value || null
    };
    comparison($("#live-results"), await request("/evaluate/swap", {sample, models}), preview);
    $("#progress").textContent = "Live results for seed 4542. The answer limit is eight tokens.";
  } catch (error) {
    $("#progress").textContent = error.message;
  } finally {
    controls.forEach(item => item.disabled = false);
  }
};

buttons("#charts", button => {
  $("#chart-error").hidden = true;
  $("#full").hidden = false;
  $("#chart").alt = button.textContent + " in the recorded study";
  $("#full").href = $("#chart").src = "/figures/" + button.dataset.chart;
});
$("#chart").onerror = () => {
  $("#full").hidden = true;
  $("#chart-error").hidden = false;
};

async function navigate() {
  const route = ["#live", "#figures"].includes(location.hash) ? location.hash : "#recorded";
  for (const section of document.querySelectorAll("main > section")) section.hidden = "#" + section.id !== route;
  for (const link of document.querySelectorAll("nav a")) {
    if (link.hash === route) link.setAttribute("aria-current", "page");
    else link.removeAttribute("aria-current");
  }
  if (route === "#figures" && !$("#chart").src) {
    $("#charts button").click();
    try {
      const figures = await request("/figures");
      $('[data-chart="transfer"]').hidden = !figures.includes("transfer");
    } catch {
      $("#chart-error").hidden = false;
    }
  }
  if (route === "#live" && !$("#availability").children.length) liveStatus();
  window.scrollTo(0, 0);
}

window.addEventListener("hashchange", navigate);
navigate();
loadExamples();

/* UI не генерирует распознавания: отображает нормализованный ответ Python API. */
const $ = (id) => document.getElementById(id);
const state = {
  rows: [],
  source: "",
  result: null,
  page: 0,
  version: 0,
  threshold: 0.5,
  classThreshold: 0.5,
};
const statuses = {
  animal: "Животное",
  human_activity: "Человек / транспорт",
  no_detection: "Нет детекций",
  error: "Ошибка",
};
const categories = {
  animal: "Животное",
  human: "Человек",
  vehicle: "Транспорт",
};
const esc = (value) =>
  String(value ?? "").replace(
    /[&<>"']/g,
    (c) =>
      ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" })[
        c
      ],
  );
const pct = (n) => `${Math.round(n * 100)}%`;
async function request(path, options) {
  const r = await fetch(path, options);
  const data = await r.json();
  if (!r.ok)
    throw new Error(
      typeof data.detail === "string" ? data.detail : "Ошибка запроса",
    );
  return data;
}
function notice(text, error = false) {
  $("notice").textContent = text;
  $("notice").className = error ? "error" : "";
}
function busy(value) {
  ["run", "demo", "import", "files", "det", "cls"].forEach(
    (id) => ($(id).disabled = value),
  );
  if (value) {
    clearTimeout(debounce);
    // Ответ от предыдущего пересчёта не должен заменить новый набор.
    state.version++;
  }
  $("run").textContent = value ? "Обработка…" : "Распознать снимки →";
}
async function load(data) {
  state.page = 0;
  await refresh(data);
}
async function refresh(data = { rows: state.rows, source: state.source }) {
  const v = ++state.version;
  const threshold = +$("det").value / 100;
  const classThreshold = +$("cls").value / 100;
  $("det-value").textContent = $("det").value + "%";
  $("cls-value").textContent = $("cls").value + "%";
  // Данные, их источник и применённые пороги обновляем одним снимком состояния.
  // При ошибке запроса на экране остаётся предыдущий завершённый расчёт.
  const result = await request("/api/summary", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({
      rows: data.rows,
      threshold,
      class_threshold: classThreshold,
    }),
  });
  if (v !== state.version) return;
  state.rows = data.rows;
  state.source = data.source;
  state.result = result;
  state.threshold = threshold;
  state.classThreshold = classThreshold;
  $("source").textContent =
    {
      demo: "Синтетическое демо",
      model: "Реальный ML-анализ",
      import: "Импорт результатов",
    }[data.source] || "Данные";
  render();
}
function render() {
  const { metrics: m, taxa, trend, alerts } = state.result;
  const cards = [
    ["Кадров", m.images],
    ["С животными", m.animal_frames],
    ["Видов по модели", m.species],
    ["Детекций животных", m.animal_detections],
    ["Человек / транспорт", m.human_frames],
    ["Нужна проверка", m.review],
  ];
  $("metrics").innerHTML = cards
    .map(
      ([label, n]) =>
        `<div class="metric"><b>${n}</b><span>${label}</span></div>`,
    )
    .join("");
  $("quality").textContent =
    `Успешно обработано: ${m.valid} · Без детекций: ${m.no_detection} · Ошибок: ${m.errors}. ${state.source === "demo" ? "Демо не оценивает качество моделей." : "Отсутствие детекции не означает отсутствие животного."}`;
  $("taxa").innerHTML = taxa.length
    ? taxa
        .map(
          (t) =>
            `<div class="bar-row"><span>${esc(t.name)}</span><div class="track"><div class="fill" style="width:${(100 * t.detections) / taxa[0].detections}%"></div></div><b>${t.detections}</b></div>`,
        )
        .join("")
    : '<p class="empty">Нет определённых видов при заданном пороге.</p>';
  $("trend").innerHTML = trend.length
    ? trend
        .map(
          (d) =>
            `<div class="day" title="${d.animal_frames} из ${d.images} кадров"><b>${d.rate}%</b><div class="day-bar"><i style="height:${d.rate}%"></i></div>${esc(d.date.slice(5))}</div>`,
        )
        .join("")
    : '<p class="empty">Для графика необходима дата съёмки (EXIF или ручной ввод).</p>';
  $("alert-count").textContent = alerts.length + " событий";
  $("alerts").innerHTML = alerts.length
    ? alerts
        .map(
          (a) =>
            `<div class="event"><div><strong>${a.kind === "human_activity" ? "Активность человека" : "Проверка результата"}</strong><small>${esc(a.file)} · ${esc(a.camera)}</small></div><div>${esc(a.message)}</div></div>`,
        )
        .join("")
    : '<p class="empty">Событий при выбранных порогах нет.</p>';
  $("export").disabled = !m.images;
  renderTable();
}
function renderTable() {
  const filter = $("filter").value;
  const rows = (state.result?.frames || []).filter(
    (f) =>
      filter === "all" ||
      (filter === "review"
        ? f.review
        : filter === "human_activity"
          ? !f.failed && f.visible_objects.some((o) => o.category !== "animal")
          : f.status === filter),
  );
  const size = 20;
  const pages = Math.max(1, Math.ceil(rows.length / size));
  state.page = Math.min(state.page, pages - 1);
  $("frames").innerHTML =
    rows
      .slice(state.page * size, (state.page + 1) * size)
      .map(
        (f) =>
          `<tr><td><strong>${esc(f.file)}</strong></td><td>${esc(f.date || "Не указана")}<br><small>${esc(f.camera)}</small></td><td><span class="pill ${esc(f.status)}">${statuses[f.status]}</span>${f.review ? ' <span class="pill review">Проверка</span>' : ""}</td><td>${esc(f.species_labels.join(", ") || "Не определены")}</td><td><button class="secondary details" data-id="${esc(f.id)}">Детали</button></td></tr>`,
      )
      .join("") ||
    '<tr><td colspan="5" class="empty">Нет подходящих кадров.</td></tr>';
  $("page").textContent =
    `${state.page + 1} / ${pages} · ${rows.length} кадров`;
  $("prev").disabled = state.page === 0;
  $("next").disabled = state.page >= pages - 1;
}
function showDetails(id) {
  const f = state.result.frames.find((x) => x.id === id);
  if (!f) return;
  $("modal-title").textContent = f.file;
  $("preview").innerHTML =
    f.preview && /^data:image\/jpeg;base64,[A-Za-z0-9+/=]+$/.test(f.preview)
      ? `<div class="image-wrap"><img src="${f.preview}" alt="Кадр фотоловушки">${f.visible_objects
          .filter((o) => o.bbox)
          .map((o) => {
            const [x, y, w, h] = o.bbox;
            return `<div class="bbox ${o.category}" style="left:${x * 100}%;top:${y * 100}%;width:${w * 100}%;height:${h * 100}%"><span>${esc(categories[o.category])} ${pct(o.score)}</span></div>`;
          })
          .join("")}</div>`
      : '<p class="empty">Изображение отсутствует в импортированных или синтетических данных.</p>';
  $("object-details").innerHTML =
    `<p class="muted">Модель: ${esc(f.model)} · ${esc(f.date || "Дата неизвестна")}</p>` +
    f.objects
      .map(
        (o) =>
          `<div class="object-row"><b>${esc(categories[o.category])}</b> · детекция ${pct(o.score)}${o.category === "animal" ? ` · ${esc(o.taxon.label)} (${esc(o.taxon.scientific || "таксон не определён")}) · классификация ${pct(o.class_score)}` : ""}</div>`,
      )
      .join("");
  $("modal").showModal();
}
function csvCell(value) {
  // Предотвращаем выполнение формул при открытии CSV в Excel.
  let s = String(value ?? "");
  if (/^[\s]*[=+\-@\t\r]/.test(s)) s = "'" + s;
  return '"' + s.replaceAll('"', '""') + '"';
}
$("export").onclick = () => {
  const lines = [
    [
      "source",
      "file",
      "date",
      "camera",
      "status",
      "animal_detections",
      "species",
      "review",
      "model",
      "detection_threshold",
      "classification_threshold",
    ],
    ...state.result.frames.map((f) => [
      state.source,
      f.file,
      f.date,
      f.camera,
      f.status,
      f.failed
        ? 0
        : f.visible_objects.filter((o) => o.category === "animal").length,
      f.species_labels.join("; "),
      f.review,
      f.model,
      state.threshold,
      state.classThreshold,
    ]),
  ];
  const a = document.createElement("a");
  const url = URL.createObjectURL(
    new Blob(
      ["\ufeff" + lines.map((r) => r.map(csvCell).join(",")).join("\r\n")],
      { type: "text/csv;charset=utf-8" },
    ),
  );
  a.href = url;
  a.download = "ecowatch-observations.csv";
  a.click();
  setTimeout(() => URL.revokeObjectURL(url), 1000);
};
$("files").onchange = () => {
  $("file-label").textContent = $("files").files.length
    ? `Выбрано файлов: ${$("files").files.length}`
    : "Выбрать фотографии";
};
$("upload-form").onsubmit = async (e) => {
  e.preventDefault();
  const formData = new FormData(e.target);
  busy(true);
  notice("Идёт распознавание. При первом запуске скачиваются веса моделей.");
  try {
    const data = await request("/api/analyze", {
      method: "POST",
      body: formData,
    });
    await load(data);
    notice("Обработка завершена.");
  } catch (e) {
    notice(e.message, true);
  } finally {
    busy(false);
  }
};
$("demo").onclick = async () => {
  busy(true);
  try {
    await load(await request("/api/demo"));
    notice("Загружены демонстрационные данные.");
  } catch (e) {
    notice(e.message, true);
  } finally {
    busy(false);
  }
};
$("import").onchange = async () => {
  const file = $("import").files[0];
  if (!file) return;
  const data = new FormData();
  data.append("file", file);
  busy(true);
  try {
    await load(await request("/api/import", { method: "POST", body: data }));
    notice("Результаты импортированы.");
  } catch (e) {
    notice(e.message, true);
  } finally {
    busy(false);
    $("import").value = "";
  }
};
let debounce;
for (const id of ["det", "cls"])
  $(id).oninput = () => {
    $(id + "-value").textContent = $(id).value + "%";
    clearTimeout(debounce);
    debounce = setTimeout(() => {
      state.page = 0;
      refresh().catch((e) => notice(e.message, true));
    }, 160);
  };
$("filter").onchange = () => {
  state.page = 0;
  renderTable();
};
$("prev").onclick = () => {
  state.page--;
  renderTable();
};
$("next").onclick = () => {
  state.page++;
  renderTable();
};
$("frames").onclick = (e) => {
  const b = e.target.closest(".details");
  if (b) showDetails(b.dataset.id);
};
$("close").onclick = () => $("modal").close();
$("demo").click();

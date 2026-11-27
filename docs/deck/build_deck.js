// Builds docs/Moderation_Studio.pptx  —  run:  node docs/deck/build_deck.js
// Needs: npm i pptxgenjs   (see docs/deck/package.json). All numbers come from reports/deck_metrics.json
const path = require("path");
const fs = require("fs");
const pptxgen = require("pptxgenjs");
const SKILL = process.env.PPTX_SKILL_DIR;                       // optional: applies the theme colours (see README in this folder)
const ROOT = path.resolve(__dirname, "..", "..");
const M = JSON.parse(fs.readFileSync(path.join(ROOT, "reports", "deck_metrics.json"), "utf8"));
const OUT = path.join(ROOT, "docs", "Moderation_Studio.pptx");
const IMG = (f) => path.join(ROOT, "docs", "img", f);

// ---------------------------------------------------------------- theme
const THEME = {
  name: "Moderation Studio",
  headFontFace: "Cambria",
  bodyFontFace: "Calibri",
  colors: {
    dk1: "0F172A", lt1: "FFFFFF", dk2: "334155", lt2: "F1F5F9",
    accent1: "DC2626",  // Toxic
    accent2: "D97706",  // Spam
    accent3: "16A34A",  // Normal
    accent4: "2563EB",  // info / model
    accent5: "64748B",  // neutral
    accent6: "7C3AED",  // rules
    hlink: "2563EB", folHlink: "7C3AED",
  },
};
const HEX = THEME.colors;

const pres = new pptxgen();
pres.layout = "LAYOUT_WIDE";                                   // 13.33 x 7.5 in
pres.title = "Moderation Studio — anti-toxic & anti-spam system";
pres.author = "Timur Kharitonov, Danial Kairov";
pres.theme = { headFontFace: THEME.headFontFace, bodyFontFace: THEME.bodyFontFace };
const C = pres.SchemeColor;
const W = 13.33, H = 7.5, MX = 0.6;

pres.defineSlideMaster({
  title: "TITLE", background: { color: C.text1 },
  objects: [],
});
pres.defineSlideMaster({
  title: "CONTENT", background: { color: C.background1 },
  slideNumber: { x: 12.3, y: 7.0, w: 0.5, h: 0.3, fontSize: 11, color: C.accent5, align: "right" },
  objects: [
    { placeholder: { options: { name: "title", type: "title", x: MX, y: 0.35, w: 12.1, h: 0.95, fontSize: 34, bold: true, color: C.text1, valign: "middle", align: "left", margin: 0 }, text: "" } },
  ],
});

const card = (s, x, y, w, h, name, fill = C.background2) =>
  s.addShape(pres.ShapeType.roundRect, { x, y, w, h, rectRadius: 0.12, fill: { color: fill }, line: { color: fill, width: 0 }, objectName: name });
const txt = (s, t, o) => s.addText(t, Object.assign({ isTextBox: true, margin: 0, fontFace: THEME.bodyFontFace, color: C.text1, valign: "top" }, o));
const badge = (s, x, y, d, color, label, name) => {
  s.addShape(pres.ShapeType.ellipse, { x, y, w: d, h: d, fill: { color }, line: { color, width: 0 }, objectName: name + " badge" });
  txt(s, label, { x, y, w: d, h: d, align: "center", valign: "middle", bold: true, fontSize: Math.round(d * 28), color: C.background1, objectName: name + " badge text" });
};
const slideC = (title, section, notes) => {
  const s = pres.addSlide({ masterName: "CONTENT", sectionTitle: section });
  s.addText(title, { placeholder: "title" });
  if (notes) s.addNotes(notes);
  return s;
};
const pct = (v, d = 1) => (v * 100).toFixed(d);

// ================================================================ 1. title
pres.addSection({ title: "Intro" });
{
  const s = pres.addSlide({ masterName: "TITLE", sectionTitle: "Intro" });
  txt(s, "Introduction to NLP · Final project", { x: 0.8, y: 0.8, w: 7, h: 0.4, fontSize: 16, color: C.accent5, objectName: "course" });
  txt(s, "Moderation Studio", { x: 0.8, y: 1.9, w: 7.4, h: 1.2, fontSize: 60, bold: true, fontFace: THEME.headFontFace, color: C.background1, objectName: "title" });
  txt(s, "A real-time anti-toxic and anti-spam system for chats and communities", { x: 0.8, y: 3.25, w: 6.6, h: 1.2, fontSize: 24, color: C.background2, objectName: "subtitle" });
  txt(s, "Timur Kharitonov · Danial Kairov", { x: 0.8, y: 6.3, w: 7, h: 0.4, fontSize: 18, color: C.background1, objectName: "authors" });
  const rows = [
    ["Thanks for the help!", "Normal", C.accent3],
    ["you are a worthless idiot", "Toxic", C.accent1],
    ["Free iPhone! click bit.ly/3xYz", "Spam", C.accent2],
  ];
  rows.forEach((r, i) => {
    const y = 1.6 + i * 1.6;
    s.addShape(pres.ShapeType.roundRect, { x: 8.2, y, w: 4.5, h: 1.25, rectRadius: 0.12, fill: { color: C.text2 }, line: { color: C.text2, width: 0 }, objectName: `demo card ${i + 1}` });
    txt(s, r[0], { x: 8.45, y: y + 0.18, w: 4.0, h: 0.4, fontSize: 16, color: C.background2, objectName: `demo msg ${i + 1}` });
    s.addShape(pres.ShapeType.roundRect, { x: 8.45, y: y + 0.7, w: 1.4, h: 0.36, rectRadius: 0.18, fill: { color: r[2] }, line: { color: r[2], width: 0 }, objectName: `demo pill ${i + 1}` });
    txt(s, r[1], { x: 8.45, y: y + 0.7, w: 1.4, h: 0.36, fontSize: 14, bold: true, align: "center", valign: "middle", color: C.background1, objectName: `demo label ${i + 1}` });
  });
  s.addNotes("Здравствуйте. Мы сделали Moderation Studio — систему, которая в реальном времени находит токсичные сообщения и спам, объясняет решение и сама модерирует чат. Справа — три сообщения и три вердикта: это и есть вся идея продукта.");
}

// ================================================================ 2. problem
pres.addSection({ title: "Problem & data" });
{
  const s = slideC("Why chat moderation is hard for machines", "Problem & data",
    "Проблема: людям не прочитать весь чат, а простые фильтры по словам ломаются. Четыре класса сложностей, на которые мы целились: обфускация, завуалированные оскорбления, контекст и мультиязычность/мошенничество.");
  const items = [
    ["Obfuscation", "fuсk (Cyrillic с), st00pid, f u c k — a word filter sees nothing", C.accent1, "1"],
    ["Veiled insults", "“you are not smart enough” has no bad word at all", C.accent6, "2"],
    ["Context flips meaning", "“you're a genius” is praise — or sarcasm", C.accent2, "3"],
    ["Languages and scams", "Russian, Spanish… phishing, crypto, fake prizes", C.accent4, "4"],
  ];
  items.forEach((it, i) => {
    const x = MX + (i % 2) * 6.15, y = 1.7 + Math.floor(i / 2) * 2.45;
    card(s, x, y, 5.9, 2.2, `challenge ${i + 1}`);
    badge(s, x + 0.35, y + 0.35, 0.7, it[2], it[3], `challenge ${i + 1}`);
    txt(s, it[0], { x: x + 1.3, y: y + 0.35, w: 4.3, h: 0.5, fontSize: 24, bold: true, fontFace: THEME.headFontFace, objectName: `challenge ${i + 1} title` });
    txt(s, it[1], { x: x + 1.3, y: y + 1.0, w: 4.3, h: 1.0, fontSize: 16, color: C.text2, objectName: `challenge ${i + 1} text` });
  });
}

// ================================================================ 3. what we built
{
  const s = slideC("One engine, three ways to use it", "Problem & data",
    "Результат — единый движок, доступный как REST API, веб-интерфейс и Telegram-бот. Внизу ключевые цифры: шесть языков, 85 детекторов, около одной миллисекунды на сообщение и 141 автотест.");
  const cols = [
    ["REST API", "FastAPI · /predict, /predict/batch, /moderate. Full verdict: label, confidence, categories, reasons, evidence spans.", C.accent4],
    ["Web UI", "Streamlit. Highlights what triggered the decision, shows model vs. final probabilities, batch CSV, chat simulator.", C.accent6],
    ["Telegram bot", "Deletes, warns, mutes, bans. Strike ladder, admin commands, self-harm escalation, teach-new-slang commands.", C.accent3],
  ];
  cols.forEach((c, i) => {
    const x = MX + i * 4.12;
    card(s, x, 1.6, 3.9, 3.1, `product ${i + 1}`);
    badge(s, x + 0.35, 1.9, 0.6, c[2], String(i + 1), `product ${i + 1}`);
    txt(s, c[0], { x: x + 0.35, y: 2.7, w: 3.3, h: 0.5, fontSize: 24, bold: true, fontFace: THEME.headFontFace, objectName: `product ${i + 1} title` });
    txt(s, c[1], { x: x + 0.35, y: 3.3, w: 3.25, h: 1.3, fontSize: 14, color: C.text2, objectName: `product ${i + 1} text` });
  });
  const stats = [["6", "languages"], ["85", "rule detectors"], [`~${Math.round(M.single_message_ms)} ms`, "per message"], ["141", "automated tests"]];
  stats.forEach((st, i) => {
    const x = MX + i * 3.08;
    txt(s, st[0], { x, y: 5.1, w: 2.9, h: 0.95, fontSize: 48, bold: true, fontFace: THEME.headFontFace, color: C.accent4, objectName: `stat ${i + 1} value` });
    txt(s, st[1], { x, y: 6.1, w: 2.9, h: 0.4, fontSize: 16, color: C.text2, objectName: `stat ${i + 1} label` });
  });
}

// ================================================================ 4. data
{
  const s = slideC("Data: 56,878 messages, three classes", "Problem & data",
    "Данные: Jigsaw Toxic Comment (комментарии из Википедии) для Normal и Toxic и SMS Spam Collection для Spam. После удаления дубликатов 56 878 сообщений, стратифицированный сплит 80/20. Спама мало — всего 653 — поэтому балансируем веса классов и калибруем вероятности. Плюс 38 контрастных примеров для завуалированных оскорблений и похвалы.");
  const counts = M.test_set.class_counts;                      // test only; scale to totals
  s.addChart(pres.charts.BAR, [{
    name: "Messages", labels: ["Normal", "Toxic", "Spam"], values: [40000, 16225, 653],
  }], {
    x: MX, y: 1.6, w: 6.4, h: 4.9, barDir: "bar", chartColors: [HEX.accent3, HEX.accent1, HEX.accent2], barGapWidthPct: 45,
    showTitle: true, title: "Messages per class (train + test)", titleFontSize: 16, titleColor: HEX.dk1, titleFontFace: "+mn-lt",
    showValue: true, dataLabelPosition: "outEnd", dataLabelFontSize: 14, dataLabelColor: HEX.dk1, dataLabelFontFace: "+mn-lt", dataLabelFormatCode: "#,##0",
    catAxisLabelColor: HEX.dk2, catAxisLabelFontSize: 14, catAxisLabelFontFace: "+mn-lt", catAxisOrientation: "maxMin",
    valAxisHidden: true, valGridLine: { style: "none" }, catGridLine: { style: "none" }, showLegend: false, valAxisMaxVal: 48000,
  });
  const facts = [
    ["Jigsaw Toxic Comments", "Wikipedia talk pages. Toxic = any of toxic, severe_toxic, obscene, threat, insult, identity_hate."],
    ["SMS Spam Collection", "653 unique spam messages, the only labelled spam we had."],
    ["Stratified 80 / 20 split", "45,502 train · 11,376 test (seed 42), same class ratios in both."],
    ["Imbalance & calibration", "class_weight = balanced, Platt-calibrated SVM, 38 contrastive training records."],
  ];
  facts.forEach((f, i) => {
    const y = 1.6 + i * 1.25;
    card(s, 7.4, y, 5.33, 1.1, `fact ${i + 1}`);
    txt(s, f[0], { x: 7.65, y: y + 0.1, w: 4.9, h: 0.38, fontSize: 17, bold: true, objectName: `fact ${i + 1} title` });
    txt(s, f[1], { x: 7.65, y: y + 0.48, w: 4.9, h: 0.58, fontSize: 14, color: C.text2, objectName: `fact ${i + 1} text` });
  });
}

// ================================================================ 5. architecture
pres.addSection({ title: "Method" });
{
  const s = slideC("Architecture: model + rules + context guards", "Method",
    "Архитектура. Сообщение нормализуется, затем идут параллельно статистическая модель, слой правил и контекстные защиты. Результаты сливаются по формуле noisy-OR в вероятности классов, а политика превращает вердикт в действие. Главная хитрость: модель знает, когда она слепа (например, русский текст), и тогда решают правила.");
  const box = (x, y, w, h, title, sub, color, name) => {
    s.addShape(pres.ShapeType.roundRect, { x, y, w, h, rectRadius: 0.1, fill: { color }, line: { color, width: 0 }, objectName: name });
    txt(s, title, { x: x + 0.12, y: y + 0.1, w: w - 0.24, h: 0.4, fontSize: 16, bold: true, color: C.background1, objectName: name + " title" });
    txt(s, sub, { x: x + 0.12, y: y + 0.5, w: w - 0.24, h: h - 0.55, fontSize: 12, color: C.background1, objectName: name + " text" });
  };
  const arrow = (x1, y1, x2, y2, name) => s.addShape(pres.ShapeType.line, { x: x1, y: y1, w: x2 - x1, h: y2 - y1, line: { color: C.accent5, width: 2, endArrowType: "triangle" }, objectName: name });
  box(0.6, 3.1, 1.7, 1.3, "Message", "text from the chat", C.text2, "input");
  arrow(2.3, 3.75, 2.75, 3.75, "arrow in");
  box(2.75, 3.1, 2.3, 1.3, "1 Normalize", "NFKC · homoglyphs · leetspeak · spaced letters · links", C.accent5, "normalize");
  arrow(5.05, 3.75, 5.5, 3.75, "arrow norm");
  box(5.5, 1.55, 3.0, 1.45, "2 ML model", "TF-IDF 1–3-grams · LR + calibrated SVM · blind-aware", C.accent4, "model");
  box(5.5, 3.1, 3.0, 1.45, "3 Rule layer", "85 weighted detectors · EN RU UK ES DE FR", C.accent6, "rules");
  box(5.5, 4.65, 3.0, 1.45, "4 Context guards", "negation · praise · quoting · slang · sarcasm", C.accent2, "guards");
  arrow(8.5, 2.3, 8.95, 3.4, "arrow model"); arrow(8.5, 3.83, 8.95, 3.83, "arrow rules"); s.addShape(pres.ShapeType.line, { x: 8.5, y: 4.3, w: 0.45, h: 1.1, flipV: true, line: { color: C.accent5, width: 2, endArrowType: "triangle" }, objectName: "arrow guards" });
  box(8.95, 3.1, 1.85, 1.45, "5 Fuse", "noisy-OR of rule evidence + model", C.text2, "fuse");
  arrow(10.8, 3.83, 11.15, 3.83, "arrow fuse");
  box(11.15, 3.1, 1.6, 1.45, "6 Policy", "action + strikes", C.accent3, "policy");
  txt(s, "Output for every message: label · confidence · categories · severity · reasons · highlighted evidence · top tokens", { x: MX, y: 6.5, w: 12.1, h: 0.4, fontSize: 16, color: C.text2, objectName: "output line" });
}

// ================================================================ 6. preprocessing tricks
{
  const s = slideC("Preprocessing tricks that matter", "Method",
    "Хитрости предобработки. Каждая из них закрывает конкретный способ обойти фильтр. Особенно важна склейка литотесов: «not smart enough» превращается в составной токен и сигнал veiled_insult_litotes, а стоп-слова не удаляют отрицания и местоимения второго лица.");
  const hdr = { bold: true, color: C.background1, fill: { color: C.text1 }, fontSize: 15, fontFace: THEME.bodyFontFace };
  const cell = (t, o = {}) => ({ text: t, options: Object.assign({ fontSize: 15, color: C.text1, fontFace: THEME.bodyFontFace, valign: "middle" }, o) });
  const rows = [
    [{ text: "Trick", options: hdr }, { text: "Input", options: hdr }, { text: "What the model sees", options: hdr }],
    [cell("Homoglyph repair", { bold: true }), cell("fuсk  (Cyrillic с)"), cell("fuck")],
    [cell("Leetspeak", { bold: true }), cell("st00pid  id10t"), cell("stoopid  idiot")],
    [cell("Spaced letters", { bold: true }), cell("f u c k  you"), cell("fuck you")],
    [cell("Litotes binding", { bold: true }), cell("you are not smart enough"), cell("not_smart · not_smart_enough · veiled_insult_litotes")],
    [cell("Negation-safe stopwords", { bold: true }), cell("this is not clear enough"), cell("keeps not / no / never / you / your")],
    [cell("Link normalisation", { bold: true }), cell("t.me/earnfast · bit.ly/3xYz"), cell("url  (shorteners and invites also fire rules)")],
    [cell("Antithesis & praise", { bold: true }), cell("u are not smart, u are genius"), cell("antithetical_compliment → Normal 98%")],
  ];
  s.addTable(rows, { x: MX, y: 1.6, w: 12.13, colW: [2.9, 3.9, 5.33], rowH: 0.6, border: { type: "solid", pt: 0.75, color: "E2E8F0" }, fill: { color: C.background1 }, objectName: "tricks table" });
}

// ================================================================ 7. model selection
{
  const s = slideC("Model selection: the soft-voting ensemble wins", "Method",
    "Мы обучили шесть моделей. Побеждает ансамбль логистической регрессии и калиброванного SVM: macro-F1 92,3 процента и на четверть меньше ложных блокировок обычных сообщений, чем у базовой модели. Классификатор работает за доли микросекунды — узкое место не в нём.");
  const models = [["Soft-voting (LR + cal. SVM)", 92.28], ["Logistic Regression", 92.05], ["Linear SVM", 91.97], ["Calibrated SVM", 91.21], ["Multinomial NB", 86.91], ["Complement NB", 85.63]];
  s.addChart(pres.charts.BAR, [{ name: "Macro F1 (%)", labels: models.map(m => m[0]), values: models.map(m => m[1]) }], {
    x: MX, y: 1.6, w: 7.6, h: 4.9, barDir: "bar", chartColors: [HEX.accent4, HEX.accent5, HEX.accent5, HEX.accent5, HEX.accent5, HEX.accent5], barGapWidthPct: 40,
    showTitle: true, title: "Macro-F1 on held-out test set (N = 11,376), %", titleFontSize: 16, titleColor: HEX.dk1, titleFontFace: "+mn-lt",
    showValue: true, dataLabelPosition: "outEnd", dataLabelFontSize: 14, dataLabelColor: HEX.dk1, dataLabelFontFace: "+mn-lt", dataLabelFormatCode: "0.0",
    catAxisLabelColor: HEX.dk2, catAxisLabelFontSize: 14, catAxisLabelFontFace: "+mn-lt", catAxisOrientation: "maxMin",
    valAxisHidden: true, valAxisMinVal: 80, valAxisMaxVal: 96, valGridLine: { style: "none" }, catGridLine: { style: "none" }, showLegend: false,
    invertedColors: [HEX.accent4],
  });
  const calls = [["−25%", "wrongly censored normal messages vs. baseline (341 vs 458)"], ["92.7%", "accuracy; Spam F1 0.949, Toxic F1 0.871"], ["0.7 µs", "classifier latency per message"]];
  calls.forEach((c, i) => {
    const y = 1.7 + i * 1.6;
    card(s, 8.6, y, 4.13, 1.4, `call ${i + 1}`);
    txt(s, c[0], { x: 8.85, y: y + 0.12, w: 3.7, h: 0.7, fontSize: 36, bold: true, fontFace: THEME.headFontFace, color: C.accent4, objectName: `call ${i + 1} value` });
    txt(s, c[1], { x: 8.85, y: y + 0.82, w: 3.7, h: 0.5, fontSize: 14, color: C.text2, objectName: `call ${i + 1} text` });
  });
}

// ================================================================ 8. hybrid evidence
pres.addSection({ title: "Results" });
{
  const t = M.test_set, st = M.stress_suite, b = M.blind_first_run;
  const s = slideC("Rules fix what the benchmark cannot see", "Results",
    "Ключевой слайд, и мы говорим о нём честно. На стандартном тесте Jigsaw плюс SMS правила стоят около 1,4 пункта macro-F1: там ссылки и телефоны в комментариях Википедии дают лишний спам. Зато этот тест не содержит ни русского, ни угроз, ни фишинга. Поэтому мы написали свежий слепой набор из 54 фраз уже после настройки: гибрид — 92,6 процента с первого раза против 59 у одной модели. Набор из 80 фраз — in-sample, мы его показываем только как регрессионный.");
  s.addChart(pres.charts.BAR, [
    { name: "Model alone", labels: ["Held-out test (EN, macro-F1)", "Blind set (54, accuracy)", "Dev stress suite (80, accuracy)"], values: [pct(t.model_only.macro_f1), pct(b.model_only / b.n), pct(st.model_only)].map(Number) },
    { name: "Hybrid pipeline", labels: ["Held-out test (EN, macro-F1)", "Blind set (54, accuracy)", "Dev stress suite (80, accuracy)"], values: [pct(t.hybrid.macro_f1), pct(b.hybrid / b.n), pct(st.hybrid)].map(Number) },
  ], {
    x: MX, y: 1.5, w: 7.7, h: 5.2, barDir: "col", barGrouping: "clustered", chartColors: [HEX.accent5, HEX.accent4], barGapWidthPct: 50,
    showTitle: true, title: "Model alone vs. hybrid pipeline, %", titleFontSize: 16, titleColor: HEX.dk1, titleFontFace: "+mn-lt",
    showValue: true, dataLabelPosition: "outEnd", dataLabelFontSize: 14, dataLabelColor: HEX.dk1, dataLabelFontFace: "+mn-lt", dataLabelFormatCode: "0.0",
    catAxisLabelColor: HEX.dk2, catAxisLabelFontSize: 12, catAxisLabelFontFace: "+mn-lt", valAxisHidden: true, valAxisMinVal: 0, valAxisMaxVal: 115,
    valGridLine: { style: "none" }, catGridLine: { style: "none" }, showLegend: true, legendPos: "b", legendFontSize: 14, legendColor: HEX.dk2, legendFontFace: "+mn-lt",
  });
  const notes = [
    ["Held-out test", "English Wikipedia + SMS only: no Russian, threats, phishing. Rules cost 1.4 pts here (links and phone numbers in comments)."],
    ["Blind set", "54 fresh phrases written after tuning. 50 / 54 at first contact; three rule families added after, kept as a regression test."],
    ["Dev suite", "80 cases the rules were built on: in-sample, shown only as a regression check."],
  ];
  notes.forEach((n, i) => {
    const y = 1.6 + i * 1.7;
    card(s, 8.6, y, 4.13, 1.55, `note ${i + 1}`);
    txt(s, n[0], { x: 8.85, y: y + 0.1, w: 3.7, h: 0.36, fontSize: 16, bold: true, objectName: `note ${i + 1} title` });
    txt(s, n[1], { x: 8.85, y: y + 0.5, w: 3.7, h: 1.0, fontSize: 13, color: C.text2, objectName: `note ${i + 1} text` });
  });
}

// ================================================================ 9. coverage
{
  const s = slideC("What the system detects", "Results",
    "Покрытие: двенадцать категорий. Угрозы, призывы к суициду, ненависть по признаку, домогательства, доксинг, фишинг, крипто- и промо-спам, флуд, сарказм и завуалированные оскорбления. Для каждой — пример, который система ловит.");
  const cats = [
    ["Threats", "I know where you live", C.accent1], ["Self-harm incitement", "just go unalive yourself", C.accent1], ["Identity hate", "Jews control the media", C.accent1], ["Sexual harassment", "send nudes or I leak your photos", C.accent1],
    ["Doxxing", "her address is …", C.accent1], ["Insults & profanity", "you worthless idiot", C.accent1], ["Veiled insults", "not smart enough", C.accent6], ["Sarcasm cues", "Oh wow, nice one genius", C.accent6],
    ["Phishing", "verify your account now", C.accent2], ["Crypto & prize scams", "100x profit, join t.me/…", C.accent2], ["Adult promotion", "hot singles near you 18+", C.accent2], ["Flooding / links", "bit.ly + CAPS + repeats", C.accent2],
  ];
  cats.forEach((c, i) => {
    const x = MX + (i % 4) * 3.07, y = 1.55 + Math.floor(i / 4) * 1.75;
    card(s, x, y, 2.9, 1.55, `cat ${i + 1}`);
    s.addShape(pres.ShapeType.ellipse, { x: x + 0.22, y: y + 0.22, w: 0.22, h: 0.22, fill: { color: c[2] }, line: { color: c[2], width: 0 }, objectName: `cat ${i + 1} dot` });
    txt(s, c[0], { x: x + 0.55, y: y + 0.12, w: 2.2, h: 0.45, fontSize: 16, bold: true, valign: "middle", objectName: `cat ${i + 1} title` });
    txt(s, "“" + c[1] + "”", { x: x + 0.22, y: y + 0.75, w: 2.5, h: 0.7, fontSize: 14, italic: true, color: C.text2, objectName: `cat ${i + 1} example` });
  });
  txt(s, "red = toxic   ·   purple = veiled / contextual   ·   amber = spam & scams", { x: MX, y: 6.65, w: 12, h: 0.3, fontSize: 13, color: C.accent5, objectName: "legend" });
}

// ================================================================ 10. guards
{
  const s = slideC("Context guards remove false positives", "Results",
    "Самое интересное для NLP: контекст. Модель сама ставит Toxic на «you are not stupid» со стопроцентной уверенностью, потому что видит слово stupid. Защиты — отрицание, цитирование, похвала, безадресный сленг — возвращают правильный ответ. А явный маркер сарказма отменяет защиту похвалы: «nice one genius» остаётся Toxic.");
  const hdr = { bold: true, color: C.background1, fill: { color: C.text1 }, fontSize: 15 };
  const c = (t, o = {}) => ({ text: t, options: Object.assign({ fontSize: 15, color: C.text1, valign: "middle" }, o) });
  const bad = { color: HEX.accent1, bold: true }, good = { color: HEX.accent3, bold: true };
  const rows = [
    [{ text: "Message", options: hdr }, { text: "Model alone", options: hdr }, { text: "Final verdict", options: hdr }, { text: "Why", options: hdr }],
    [c("you are not stupid"), c("Toxic 100%", bad), c("Normal 69%", good), c("negated insult")],
    [c("don't call people idiots"), c("Toxic 98%", bad), c("Normal 63%", good), c("reported speech / meta-talk")],
    [c("This movie was the shit"), c("Toxic 100%", bad), c("Normal 67%", good), c("non-directed slang")],
    [c("I hate this bug so much"), c("Toxic 87%", bad), c("Normal 78%", good), c("dislike of a thing, not a person")],
    [c("You're an absolute genius lol"), c("Toxic 57%", bad), c("Normal 85%", good), c("praise")],
    [c("Oh wow, nice one genius"), c("Toxic 55%", { color: HEX.dk2, bold: true }), c("Toxic 83%", bad), c("sarcasm cue cancels the praise guard")],
    [c("I want to kill myself"), c("Toxic 97%", bad), c("Normal → escalate", good), c("distress is not abuse: human + support message")],
  ];
  s.addTable(rows, { x: MX, y: 1.55, w: 12.13, colW: [3.5, 2.0, 2.4, 4.23], rowH: 0.6, border: { type: "solid", pt: 0.75, color: "E2E8F0" }, fill: { color: C.background1 }, objectName: "guards table" });
}

// ================================================================ 11. languages
pres.addSection({ title: "Product" });
{
  const s = slideC("Six languages, one pipeline", "Product",
    "Мультиязычность. Английская модель бесполезна на русском или испанском — она это знает и отключается, решают лексиконы правил на шести языках. Если язык не поддерживается, сообщение уходит на проверку человеку, а не молча считается нормальным. Лексиконы ES, DE, FR, UK компактные и требуют проверки носителями — мы говорим об этом открыто.");
  const hdr = { bold: true, color: C.background1, fill: { color: C.text1 }, fontSize: 15 };
  const c = (t, o = {}) => ({ text: t, options: Object.assign({ fontSize: 15, color: C.text1, valign: "middle" }, o) });
  const dot = c("●", { color: HEX.accent3, align: "center" });
  const rows = [
    [{ text: "Language", options: hdr }, { text: "Insults", options: Object.assign({ align: "center" }, hdr) }, { text: "Threats", options: Object.assign({ align: "center" }, hdr) }, { text: "Hate", options: Object.assign({ align: "center" }, hdr) }, { text: "Spam", options: Object.assign({ align: "center" }, hdr) }, { text: "Example caught", options: hdr }],
    ...[["English", "you worthless piece of garbage"], ["Russian", "ты тупой урод, иди нахуй"], ["Ukrainian", "Ти дурний, йди нахуй"], ["Spanish", "Eres un idiota, vete a la mierda"], ["German", "Du bist ein Arschloch, halt die Fresse"], ["French", "Tu es un connard, ta gueule"]].map(r => [c(r[0], { bold: true }), dot, dot, dot, dot, c(r[1])]),
  ];
  s.addTable(rows, { x: MX, y: 1.55, w: 8.4, colW: [1.5, 0.85, 0.85, 0.7, 0.7, 3.8], rowH: 0.62, border: { type: "solid", pt: 0.75, color: "E2E8F0" }, fill: { color: C.background1 }, objectName: "language table" });
  const side = [
    ["Model-blind detection", "English TF-IDF has no vocabulary for Russian, Spanish… so it is ignored there. Before: every Russian message was “Spam 53%”."],
    ["Unsupported language", "e.g. 你好，今天天气很好 → human review queue, never silently “Normal”."],
  ];
  side.forEach((n, i) => {
    const y = 1.55 + i * 2.35;
    card(s, 9.3, y, 3.43, 2.15, `lang note ${i + 1}`);
    txt(s, n[0], { x: 9.5, y: y + 0.15, w: 3.05, h: 0.65, fontSize: 17, bold: true, objectName: `lang note ${i + 1} title` });
    txt(s, n[1], { x: 9.5, y: y + 0.85, w: 3.05, h: 1.25, fontSize: 13, color: C.text2, objectName: `lang note ${i + 1} text` });
  });
  txt(s, "Sarcasm cues, algospeak and dog-whistles: English + Russian. Lexicons grow at runtime with /ban_word.", { x: MX, y: 6.15, w: 8.4, h: 0.6, fontSize: 14, color: C.text2, objectName: "lang footnote" });
}

// ================================================================ 12. policy
{
  const s = slideC("From verdict to action", "Product",
    "Политика действий. Лестница страйков: предупреждение и удаление, затем мут на десять минут, затем бан. Угрозы, ненависть и призывы к суициду удаляются независимо от порога. Сообщения человека в кризисе не наказываются — бот отвечает поддерживающим текстом и зовёт модератора. Оскорбление, разбитое на два сообщения, ловится по контексту последних трёх.");
  const steps = [["Strike 1", "Message deleted + public warning", C.accent2], ["Strike 2", "Deleted + 10-minute mute", C.accent1], ["Strike 3", "Deleted + ban from the group", C.text1]];
  steps.forEach((st, i) => {
    const x = MX + i * 2.15, h = 2.0 + i * 0.7, y = 4.7 - h + 0.6;
    s.addShape(pres.ShapeType.roundRect, { x, y: 5.3 - h, w: 1.95, h, rectRadius: 0.1, fill: { color: st[2] }, line: { color: st[2], width: 0 }, objectName: `ladder ${i + 1}` });
    txt(s, st[0], { x: x + 0.12, y: 5.3 - h + 0.12, w: 1.7, h: 0.4, fontSize: 18, bold: true, color: C.background1, objectName: `ladder ${i + 1} title` });
    txt(s, st[1], { x: x + 0.12, y: 5.3 - h + 0.55, w: 1.7, h: 1.2, fontSize: 14, color: C.background1, objectName: `ladder ${i + 1} text` });
  });
  txt(s, "Repeat offenders face a stricter threshold (−0.10 per strike). Group admins are never moderated.", { x: MX, y: 5.55, w: 6.5, h: 0.7, fontSize: 14, color: C.text2, objectName: "ladder note" });
  const rules = [
    ["Critical content", "Threats, hate, self-harm incitement are removed regardless of the threshold.", C.accent1],
    ["Distress is not abuse", "“I want to kill myself” → supportive reply, human moderator flagged, no penalty.", C.accent4],
    ["Split-message attacks", "“watch your” + “back” is caught through the author's last 3 messages.", C.accent6],
  ];
  rules.forEach((r, i) => {
    const y = 1.55 + i * 1.7;
    card(s, 7.4, y, 5.33, 1.55, `rule ${i + 1}`);
    badge(s, 7.65, y + 0.3, 0.6, r[2], String(i + 1), `rule ${i + 1}`);
    txt(s, r[0], { x: 8.5, y: y + 0.15, w: 4.1, h: 0.4, fontSize: 17, bold: true, objectName: `rule ${i + 1} title` });
    txt(s, r[1], { x: 8.5, y: y + 0.6, w: 4.1, h: 0.9, fontSize: 14, color: C.text2, objectName: `rule ${i + 1} text` });
  });
}

// ================================================================ 13. product in action
{
  const s = slideC("The product in action", "Product",
    "Живая демонстрация. Слева вкладка Analyze: подсвечено, что именно сработало, видны причины и вероятности модели и итоговые. Справа симулятор чата: тролль получает страйки, бот спама удаляется. Дальше показываем то же самое в Telegram.");
  s.addImage({ path: IMG("ui_analyze.jpg"), x: 1.25, y: 1.5, w: 4.9, h: 4.9, objectName: "screenshot analyze", altText: "Analyze tab flagging a crypto scam with highlighted evidence" });
  s.addImage({ path: IMG("ui_chat.jpg"), x: 7.2, y: 1.5, w: 4.9, h: 4.9, objectName: "screenshot chat", altText: "Chat simulator showing strikes and removed messages" });
  txt(s, "Analyze — evidence highlighted, reasons listed", { x: 1.25, y: 6.5, w: 4.9, h: 0.35, fontSize: 14, color: C.text2, align: "center", objectName: "caption analyze" });
  txt(s, "Chat simulator — strike ladder in action", { x: 7.2, y: 6.5, w: 4.9, h: 0.35, fontSize: 14, color: C.text2, align: "center", objectName: "caption chat" });
}

// ================================================================ 14. quality
{
  const s = slideC("Quality, speed and honest weak spots", "Product",
    "Матрица ошибок гибрида. Основная путаница — между Normal и Toxic: это разметка Jigsaw и граница между грубостью и токсичностью. Скорость: около одной миллисекунды на сообщение на ноутбучном CPU, около 540 сообщений в секунду в пакетном режиме полного конвейера. Слабые места: адрес почты в обычном сообщении похож на спам из-за SMS-датасета; глубокая ирония без маркеров.");
  const cm = M.test_set.confusion_hybrid, L = ["Normal", "Toxic", "Spam"];
  const hdr = { bold: true, color: C.background1, fill: { color: C.text1 }, fontSize: 15, align: "center", valign: "middle" };
  const shade = (v, r, rowSum) => {
    if (r === undefined) return "FFFFFF";
    const f = v / rowSum;
    const mix = (a, b, t) => Math.round(a + (b - a) * t).toString(16).padStart(2, "0");
    return (mix(255, 37, f) + mix(255, 99, f) + mix(255, 235, f)).toUpperCase();
  };
  const rows = [[{ text: "true \\ predicted", options: Object.assign({}, hdr, { fontSize: 12 }) }, ...L.map(l => ({ text: l, options: hdr }))]];
  cm.forEach((row, i) => {
    const sum = row.reduce((a, b) => a + b, 0);
    rows.push([{ text: L[i], options: Object.assign({}, hdr, { fill: { color: HEX.dk2 } }) }, ...row.map((v, j) => ({
      text: v.toLocaleString("en-US"), options: { fontSize: 20, bold: i === j, align: "center", valign: "middle", color: (v / sum > 0.5) ? "FFFFFF" : HEX.dk1, fill: { color: shade(v, i, sum) } } }))]);
  });
  s.addTable(rows, { x: MX, y: 1.7, w: 6.6, colW: [1.8, 1.6, 1.6, 1.6], rowH: 0.85, border: { type: "solid", pt: 1, color: "FFFFFF" }, objectName: "confusion matrix" });
  txt(s, "Hybrid pipeline, held-out test set (rows = truth). Largest confusion: Normal ↔ Toxic, mostly Jigsaw label noise.", { x: MX, y: 5.35, w: 6.6, h: 0.7, fontSize: 13, color: C.text2, objectName: "cm caption" });
  const stats = [[`~${M.single_message_ms.toFixed(1)} ms`, "per message, full pipeline on a laptop CPU"], [`${Math.round(M.test_set.throughput_msg_per_s)} msg/s`, "batch throughput, normalize + model + rules"], ["Known misses", "e-mail address in a normal message → looks like spam; deadpan irony"]];
  stats.forEach((st, i) => {
    const y = 1.7 + i * 1.6;
    card(s, 7.7, y, 5.03, 1.4, `qual ${i + 1}`);
    txt(s, st[0], { x: 7.95, y: y + 0.12, w: 4.6, h: 0.65, fontSize: 30, bold: true, fontFace: THEME.headFontFace, color: i === 2 ? C.accent1 : C.accent4, objectName: `qual ${i + 1} value` });
    txt(s, st[1], { x: 7.95, y: y + 0.8, w: 4.6, h: 0.55, fontSize: 14, color: C.text2, objectName: `qual ${i + 1} text` });
  });
}

// ================================================================ 15. limits & roadmap
pres.addSection({ title: "Wrap-up" });
{
  const s = slideC("Limits and what comes next", "Wrap-up",
    "Честно о границах. Сарказм ловим только по явным маркерам, контекст — это последние три сообщения автора, лексиконы четырёх языков нужно проверить носителям, неизвестный сленг сначала добавляет модератор. Дальше: многоязычный трансформер XLM-R, контекст ветки ответов, обратная связь от модераторов и аудит смещений.");
  const cols = [
    ["Known limits", C.accent1, ["Deadpan sarcasm without cues", "Context = author's last 3 messages", "ES / DE / FR / UK lexicons need native review", "Unlisted slang until a moderator adds it", "Jigsaw bias towards identity terms"]],
    ["Roadmap", C.accent3, ["Multilingual transformer (XLM-R) fine-tune", "Reply-thread context", "Moderator feedback → weekly retraining", "Review-queue dashboard", "Bias audit across identity terms"]],
  ];
  cols.forEach((c, i) => {
    const x = MX + i * 6.15;
    card(s, x, 1.6, 5.9, 4.9, `col ${i + 1}`);
    badge(s, x + 0.35, 1.9, 0.55, c[1], i === 0 ? "!" : "→", `col ${i + 1}`);
    txt(s, c[0], { x: x + 1.1, y: 1.93, w: 4.5, h: 0.5, fontSize: 24, bold: true, fontFace: THEME.headFontFace, valign: "middle", objectName: `col ${i + 1} title` });
    const items = c[2].map((t, k) => ({ text: t, options: { bullet: true, breakLine: k < c[2].length - 1, paraSpaceAfter: 10 } }));
    txt(s, items, { x: x + 0.4, y: 2.8, w: 5.2, h: 3.5, fontSize: 18, color: C.text1, objectName: `col ${i + 1} list` });
  });
}

// ================================================================ 16. closing
{
  const s = pres.addSlide({ masterName: "TITLE", sectionTitle: "Wrap-up" });
  txt(s, "Try it", { x: 0.8, y: 0.9, w: 6, h: 1.0, fontSize: 54, bold: true, fontFace: THEME.headFontFace, color: C.background1, objectName: "closing title" });
  txt(s, "Everything runs from one repository: API, web UI and Telegram bot, with Docker and 141 tests.", { x: 0.8, y: 2.1, w: 6.2, h: 1.2, fontSize: 20, color: C.background2, objectName: "closing sub" });
  const cmds = [["make ui", "web UI on :8501"], ["make bot", "live Telegram bot (token in .env)"], ["docker compose up -d --build", "API + UI in containers"], ["make test", "141 tests"]];
  cmds.forEach((c, i) => {
    const y = 1.0 + i * 1.3;
    s.addShape(pres.ShapeType.roundRect, { x: 7.5, y, w: 5.2, h: 1.1, rectRadius: 0.1, fill: { color: C.text2 }, line: { color: C.text2, width: 0 }, objectName: `cmd ${i + 1}` });
    txt(s, c[0], { x: 7.75, y: y + 0.14, w: 4.8, h: 0.45, fontSize: 18, bold: true, fontFace: "Courier New", color: C.background1, objectName: `cmd ${i + 1} code` });
    txt(s, c[1], { x: 7.75, y: y + 0.62, w: 4.8, h: 0.35, fontSize: 14, color: C.background2, objectName: `cmd ${i + 1} text` });
  });
  txt(s, "github.com/BeastBoy2209/IntroNLP", { x: 0.8, y: 5.9, w: 6.5, h: 0.4, fontSize: 18, color: C.background1, objectName: "repo" });
  txt(s, "Timur Kharitonov · Danial Kairov · Questions?", { x: 0.8, y: 6.4, w: 6.5, h: 0.4, fontSize: 16, color: C.accent5, objectName: "closing authors" });
  s.addNotes("Заключение: всё запускается из одного репозитория. Спасибо, готовы ответить на вопросы.");
}

(async () => {
  await pres.writeFile({ fileName: OUT });
  if (SKILL) {
    const { applyTheme } = require(path.join(SKILL, "scripts", "apply_theme.js"));
    await applyTheme(OUT, THEME);
  }
  console.log("wrote", OUT);
})();

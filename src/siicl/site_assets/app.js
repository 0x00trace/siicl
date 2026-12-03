/* The SIICL progress page. It draws everything from the JSON in #siicl-data, which siicl site writes
   from docs/roadmap.md and the history of the branch it is built on (main, for the deployed site). No framework,
   no requests: every value is in the page. */
"use strict";

(() => {
  const data = JSON.parse(document.getElementById("siicl-data").textContent);
  const theme = new URLSearchParams(location.search).get("theme");
  if (theme === "light" || theme === "dark") document.documentElement.dataset.theme = theme;

  const SVG_NS = "http://www.w3.org/2000/svg";
  const STATUS = {
    Done: { key: "done", text: "Done", lower: "done" },
    "In progress": { key: "progress", text: "In progress", lower: "in progress" },
    Planned: { key: "planned", text: "Planned", lower: "planned" },
  };
  const statusOf = (name) => STATUS[name] || STATUS.Planned;
  const MONTHS = [
    "January", "February", "March", "April", "May", "June",
    "July", "August", "September", "October", "November", "December",
  ];
  const reducedMotion = window.matchMedia("(prefers-reduced-motion: reduce)").matches;

  /* DOM helpers. Text always goes in as text nodes, never as HTML. */
  function fill(node, props, children) {
    for (const [k, v] of Object.entries(props || {})) {
      if (v == null || v === false) continue;
      if (k === "class") node.setAttribute("class", v);
      else if (k === "style") for (const [p, val] of Object.entries(v)) node.style.setProperty(p, String(val));
      else if (k.startsWith("on")) node.addEventListener(k.slice(2), v);
      else node.setAttribute(k, v === true ? "" : String(v));
    }
    for (const c of children.flat(Infinity)) {
      if (c == null || c === false) continue;
      node.append(c instanceof Node ? c : document.createTextNode(String(c)));
    }
    return node;
  }
  const h = (tag, props, ...children) => fill(document.createElement(tag), props, children);
  const s = (tag, props, ...children) => fill(document.createElementNS(SVG_NS, tag), props, children);
  const $ = (id) => document.getElementById(id);
  const add = (node, ...children) => fill(node, null, children);
  const replace = (node, ...children) => { node.replaceChildren(); return fill(node, null, children); };

  /* Dates, in the reader's time zone, as GitHub shows them. */
  const instant = (iso) => Date.parse(iso);
  const shortDay = (d) => MONTHS[d.getMonth()].slice(0, 3) + " " + d.getDate();
  const shortDate = (iso) => shortDay(new Date(iso));
  const longDate = (iso) => { const d = new Date(iso); return shortDay(d) + ", " + d.getFullYear(); };
  const monthTitle = (iso) => { const d = new Date(iso); return MONTHS[d.getMonth()] + " " + d.getFullYear(); };
  const number = (v) => (v >= 10000 ? +(v / 1000).toFixed(1) + "K" : v.toLocaleString("en-US"));
  const shortSha = (sha) => sha.slice(0, 7);
  /* The branch whose history the page shows: main, unless the site was built elsewhere. */
  const branch = data.built.ref;

  /* Links into the repository. Without a repository address, references are plain text. */
  const repo = data.repo;
  const urls = {
    pr: (n) => repo && repo + "/pull/" + n,
    commit: (sha) => repo && repo + "/commit/" + sha,
    doc: (path, anchor) => repo && repo + "/blob/" + data.built.sha + "/" + path + (anchor ? "#" + anchor : ""),
  };
  const link = (href, text, props) => (href ? h("a", { href, ...props }, text) : h("span", props, text));
  const ref = (item) =>
    item.pr != null
      ? link(urls.pr(item.pr), "#" + item.pr, { class: "ref", "aria-label": "Pull request " + item.pr })
      : link(urls.commit(item.sha), shortSha(item.sha), { class: "ref", "aria-label": "Commit " + shortSha(item.sha) });
  const slug = (text) => text.toLowerCase().replace(/[^\p{L}\p{N}\s_-]/gu, "").trim().replace(/\s/g, "-");

  /* Status: a glyph (filled with a check, half filled, empty ring) and a word, never color alone. */
  function glyph(status) {
    const key = statusOf(status).key;
    const icon = s("svg", { class: "glyph glyph-" + key, viewBox: "0 0 16 16", "aria-hidden": "true", focusable: "false" });
    if (key === "done") {
      icon.append(s("circle", { class: "g-fill", cx: 8, cy: 8, r: 7 }), s("path", { class: "g-check", d: "M4.7 8.2l2.2 2.2 4.4-4.6" }));
    } else if (key === "progress") {
      icon.append(s("circle", { class: "g-ring", cx: 8, cy: 8, r: 6.25 }), s("path", { class: "g-fill", d: "M8 1.75a6.25 6.25 0 0 1 0 12.5z" }));
    } else {
      icon.append(s("circle", { class: "g-ring", cx: 8, cy: 8, r: 6.25 }));
    }
    return icon;
  }
  const chip = (status) => h("span", { class: "chip chip-" + statusOf(status).key }, glyph(status), statusOf(status).text);
  const count = (m, status) => m.stages.filter((st) => st.status === status).length;
  function countsText(m) {
    const parts = [count(m, "Done") + " of " + m.stages.length + " stages done"];
    if (count(m, "In progress")) parts.push(count(m, "In progress") + " in progress");
    if (count(m, "Planned") && count(m, "Done")) parts.push(count(m, "Planned") + " planned");
    return parts.join(", ");
  }

  const milestones = data.milestones;
  const current = milestones.find((m) => m.number === data.current) || milestones[0];
  const allStages = milestones.flatMap((m) => m.stages);
  const allDone = allStages.filter((st) => st.status === "Done").length;

  /* A tooltip that follows an anchor inside a positioned box, kept inside the box. */
  function placeTip(tip, box, x, y, side) {
    tip.hidden = false;
    const width = tip.offsetWidth;
    const height = tip.offsetHeight;
    const centered = () => Math.max(0, Math.min(x - width / 2, box.clientWidth - width));
    let left = x + 14;
    let top = y;
    if (side === "center") {
      left = centered();
      top = y - height - 10;
    } else if (left + width > box.clientWidth) {
      left = x - 14 - width;
      if (left < 0) {
        left = centered();
        top = -height - 8;
      }
    }
    tip.style.setProperty("left", left + "px");
    tip.style.setProperty("top", top + "px");
  }

  function renderTop() {
    add($("updated"),
      "Updated ", h("time", { datetime: data.built.date }, longDate(data.built.date)), ", commit ",
      link(urls.commit(data.built.sha), shortSha(data.built.sha), { class: "ref" }),
    );
  }

  function renderHero() {
    const m = current;
    const inProgress = m.stages.filter((st) => st.status === "In progress");
    const latest = data.progress.length ? data.progress[data.progress.length - 1] : null;
    const note = m.progress || (latest && latest.text);
    const [summary, ...account] = note ? paragraphsOf(note) : [];
    add($("hero"),
      h("p", { class: "hero-over" }, "Milestone " + m.number),
      h("h1", { class: "hero-title", id: "hero-title" }, m.name),
      m.goal && h("p", { class: "hero-goal" }, m.goal),
      stageTrack(m),
      h("div", { class: "hero-stats" },
        h("p", { class: "stat" }, h("strong", {}, count(m, "Done")), " of " + m.stages.length + " stages done in this milestone"),
        h("p", { class: "stat" }, h("strong", {}, allDone), " of " + allStages.length + " across the roadmap's " + milestones.length + " milestones"),
        legend(),
      ),
      note && h("section", { class: "now", "aria-labelledby": "now-title" },
        h("div", { class: "now-head" },
          h("h2", { id: "now-title" }, "How far the boot gets"),
          inProgress.map((st) => h("p", { class: "now-stage" }, glyph(st.status), "Working on stage " + st.number + ": " + st.name)),
        ),
        h("p", { class: "now-text" }, summary),
        account.length > 0 && accountOf(account.map((p) => h("p", {}, p)), "Read the whole account"),
        latest && latest.text === note &&
          h("p", { class: "now-meta" }, "Last moved on " + longDate(latest.date) + ", in ", ref(latest)),
      ),
    );
  }

  function legend() {
    return h("ul", { class: "legend", "aria-label": "Stage status" },
      Object.keys(STATUS).map((name) => h("li", {}, glyph(name), statusOf(name).text)));
  }

  function stageTrack(m) {
    const wrap = h("div", { class: "track-wrap" });
    const tip = h("div", { class: "tip", "aria-hidden": "true", hidden: true });
    let pinned = null;
    const show = (button, st) => {
      tip.replaceChildren(
        h("span", { class: "tip-over" }, "Stage " + st.number),
        h("strong", { class: "tip-title" }, st.name),
        chip(st.status),
      );
      const bar = button.querySelector(".seg-bar");
      placeTip(tip, wrap, bar.offsetLeft + bar.offsetWidth / 2, bar.offsetTop, "center");
    };
    const hide = () => { tip.hidden = true; pinned = null; };
    const list = h("ol", {
      class: "track",
      "aria-label": "The " + m.stages.length + " stages of milestone " + m.number,
      style: { "--n": m.stages.length },
    });
    m.stages.forEach((st, i) => {
      const key = statusOf(st.status).key;
      const button = h("button", {
        type: "button",
        class: "seg seg-" + key,
        style: { "--i": i },
        "aria-label": "Stage " + st.number + ", " + st.name + ": " + statusOf(st.status).lower,
      },
      h("span", { class: "seg-bar" }, h("span", { class: "seg-fill" })),
      h("span", { class: "seg-num", "aria-hidden": "true" }, st.number));
      button.addEventListener("pointerenter", (e) => { if (e.pointerType === "mouse") show(button, st); });
      button.addEventListener("pointerleave", (e) => { if (e.pointerType === "mouse" && pinned !== button) hide(); });
      button.addEventListener("focus", () => show(button, st));
      button.addEventListener("blur", hide);
      button.addEventListener("click", () => { pinned = button; show(button, st); });
      list.append(h("li", {}, button));
    });
    document.addEventListener("pointerdown", (e) => { if (!wrap.contains(e.target)) hide(); });
    document.addEventListener("keydown", (e) => { if (e.key === "Escape") hide(); });
    wrap.append(list, tip);
    return wrap;
  }

  function renderMilestones() {
    $("milestones-sub").textContent =
      milestones.length + " milestones, numbered from " + milestones[0].number +
      " in the order they are expected to finish. Choose one to see its stages.";
    const tablist = $("tiles");
    const panel = $("milestone-panel");
    const scroller = tablist.parentElement;
    const tabs = milestones.map((m, i) => {
      const progress = count(m, "In progress");
      const label = "Milestone " + m.number + ", " + m.name + ": " + count(m, "Done") + " of " + m.stages.length +
        " stages done" + (progress ? ", " + progress + " in progress" : "") + (m === current ? ". The current milestone" : "");
      const tab = h("button", {
        type: "button",
        role: "tab",
        id: "milestone-tab-" + m.number,
        class: "tile" + (m === current ? " tile-is-current" : ""),
        "aria-controls": "milestone-panel",
        "aria-selected": "false",
        "aria-label": label,
        tabindex: "-1",
      },
      h("span", { class: "tile-top" },
        h("span", { class: "tile-num" }, m.number),
        m === current && h("span", { class: "tile-current" }, "Current")),
      h("span", { class: "tile-name" }, m.name),
      h("span", { class: "tile-foot" },
        h("span", { class: "tile-dots" }, m.stages.map((st) => h("span", { class: "dot dot-" + statusOf(st.status).key }))),
        h("span", { class: "tile-count" }, count(m, "Done") + " of " + m.stages.length + " done")));
      tab.addEventListener("click", () => select(i, true));
      tab.addEventListener("keydown", (e) => {
        const next = { ArrowRight: i + 1, ArrowDown: i + 1, ArrowLeft: i - 1, ArrowUp: i - 1, Home: 0, End: tabs.length - 1 }[e.key];
        if (next === undefined) return;
        e.preventDefault();
        select((next + tabs.length) % tabs.length, true);
      });
      return tab;
    });
    tablist.append(...tabs);
    /* While a smooth scroll runs, the next key press measures from where it will end. */
    let aim = null;
    scroller.addEventListener("scrollend", () => { aim = null; });

    function select(i, byUser) {
      tabs.forEach((tab, j) => {
        tab.setAttribute("aria-selected", String(i === j));
        tab.setAttribute("tabindex", i === j ? "0" : "-1");
      });
      panel.setAttribute("aria-labelledby", tabs[i].id);
      renderPanel(panel, milestones[i]);
      const smooth = byUser && !reducedMotion;
      const target = snapTarget(tabs[i], aim ?? scroller.scrollLeft);
      if (target !== scroller.scrollLeft) scroller.scrollTo({ left: target, behavior: smooth ? "smooth" : "auto" });
      aim = smooth && target !== scroller.scrollLeft ? target : null;
      if (byUser) tabs[i].focus({ preventScroll: true });
    }

    /* Where to scroll the row so that a tile is wholly in view: no scroll when it already is, else the
       nearest snap position (a tile's start, less the scroll padding) that shows it. The row snaps to those
       positions, so scrolling anywhere between them would be undone. */
    function snapTarget(tab, now) {
      const style = getComputedStyle(scroller);
      const padLeft = parseFloat(style.scrollPaddingLeft) || 0;
      const padRight = parseFloat(style.scrollPaddingRight) || 0;
      const box = scroller.getBoundingClientRect();
      const max = scroller.scrollWidth - scroller.clientWidth;
      const start = (el) => el.getBoundingClientRect().left - box.left - scroller.clientLeft + scroller.scrollLeft;
      const left = start(tab);
      const right = left + tab.getBoundingClientRect().width;
      const view = scroller.clientWidth;
      const own = Math.max(0, Math.min(max, left - padLeft));
      if (left - padLeft < now - 0.5) return own;
      if (right + padRight <= now + view + 0.5) return now;
      const snaps = tabs.map((t) => Math.max(0, Math.min(max, start(t) - padLeft)));
      const fits = snaps.find((p) => p + view + 0.5 >= right + padRight);
      return Math.min(fits === undefined ? max : fits, own);
    }
    select(milestones.indexOf(current), false);
  }

  function renderPanel(panel, m) {
    const doc = urls.doc(data.roadmap_path, slug("Milestone " + m.number + " " + m.name));
    replace(panel,
      h("div", { class: "panel-head" },
        h("div", {},
          h("h3", {}, "Milestone " + m.number + ": " + m.name),
          m.goal && h("p", { class: "panel-goal" }, m.goal)),
        h("p", { class: "panel-counts" }, countsText(m))),
      m.progress && m !== current && panelNote(m.progress),
      h("ol", { class: "stages" }, m.stages.map((st) => stageRow(st))),
      doc && h("p", { class: "panel-more" }, link(doc, "Read milestone " + m.number + " in docs/roadmap.md")),
    );
  }

  function panelNote(note) {
    const [summary, ...account] = paragraphsOf(note);
    return h("div", { class: "panel-note" },
      h("p", {}, h("strong", {}, "Progress on the sample: "), summary),
      account.length > 0 && accountOf(account.map((p) => h("p", {}, p)), "Read the whole account"));
  }

  function stageRow(st) {
    const head = [
      h("span", { class: "stage-num" }, h("span", { class: "vh" }, "Stage "), st.number),
      h("span", { class: "stage-name" }, st.name),
      chip(st.status),
    ];
    if (!st.work && !st.done_when) return h("li", { class: "stage" }, h("div", { class: "stage-row" }, head));
    return h("li", { class: "stage" },
      h("details", {},
        h("summary", { class: "stage-row" }, head, h("span", { class: "chev", "aria-hidden": "true" })),
        h("div", { class: "stage-body" },
          st.work && h("div", {}, h("h4", {}, "Work"), h("p", {}, st.work)),
          st.done_when && h("div", {}, h("h4", {}, "Done when"), h("p", {}, st.done_when)))));
  }

  /* Charts: small multiples on one time axis, the whole history of main. */
  function niceTicks(max) {
    const rough = Math.max(max, 1) / 4;
    const mag = Math.pow(10, Math.floor(Math.log10(rough)));
    const step = Math.max(1, [1, 2, 2.5, 5, 10].map((f) => f * mag).find((v) => v >= rough));
    const top = Math.max(step, Math.ceil(max / step) * step);
    const ticks = [];
    for (let v = 0; v <= top + step / 2; v += step) ticks.push(v);
    return ticks;
  }

  /* Ticks on a time axis at local hours, days or months, at most `most` of them. */
  function timeTicks(t0, t1, most) {
    const HOUR = 3600e3, DAY = 24 * HOUR;
    const size = { hour: HOUR, day: DAY, month: 30.44 * DAY };
    const units = [["hour", 1], ["hour", 3], ["hour", 6], ["hour", 12], ["day", 1], ["day", 2], ["day", 7], ["day", 14],
      ["month", 1], ["month", 2], ["month", 3], ["month", 6], ["month", 12], ["month", 60]];
    let ticks = [];
    const pick = units.find(([unit, n]) => (t1 - t0) / (size[unit] * n) <= most);
    if (t1 > t0 && pick) {
      const [unit, n] = pick;
      const d = new Date(t0);
      if (unit === "hour") d.setMinutes(0, 0, 0);
      else d.setHours(0, 0, 0, 0);
      if (unit === "month") d.setDate(1);
      for (let guard = 0; d.getTime() <= t1 && guard < 5000; guard++) {
        const t = d.getTime();
        const on = unit === "hour" ? d.getHours() % n === 0 : unit === "month" ? d.getMonth() % n === 0 : true;
        if (t >= t0 && on) {
          const label = unit === "hour"
            ? String(d.getHours()).padStart(2, "0") + ":00"
            : unit === "day"
              ? shortDay(d)
              : MONTHS[d.getMonth()].slice(0, 3) + (d.getMonth() === 0 || !ticks.length ? " " + d.getFullYear() : "");
          ticks.push({ t, label });
        }
        if (unit === "hour") d.setHours(d.getHours() + 1);
        else if (unit === "day") d.setDate(d.getDate() + (ticks.length ? n : 1));
        else d.setMonth(d.getMonth() + 1);
      }
    }
    if (ticks.length < 2) {
      ticks = [{ t: t0, label: shortDay(new Date(t0)) }];
      if (shortDay(new Date(t1)) !== ticks[0].label) ticks.push({ t: t1, label: shortDay(new Date(t1)) });
    }
    return ticks;
  }

  const stepPath = (pts) => pts.map(([x, y], i) => (i ? "H" + x.toFixed(1) + "V" + y.toFixed(1) : "M" + x.toFixed(1) + " " + y.toFixed(1))).join("");
  const linePath = (pts) => pts.map(([x, y], i) => (i ? "L" : "M") + x.toFixed(1) + " " + y.toFixed(1)).join("");

  function renderCharts() {
    $("history-sub").textContent =
      "Each point is a commit on " + branch + ". Point at a chart, or focus it and use the arrow keys, to read the commits.";
    const commits = data.commits;
    // First-parent order is not the order of the dates, so the time axis spans the earliest to the latest.
    // The rows keep their order, which the arrow keys follow.
    const span = (rows) => rows.map((c) => instant(c.date)).reduce(([lo, hi], t) => [Math.min(lo, t), Math.max(hi, t)], [Infinity, -Infinity]);
    const domain = span(commits);
    const planned = commits.filter((c) => c.done != null);
    const last = commits[commits.length - 1];
    const root = $("charts");
    if (planned.length) {
      const end = planned[planned.length - 1];
      root.append(chartCard({
        id: "stages",
        title: "Stages done",
        sub: "From the first roadmap that records the status of each stage, beside all the stages it plans",
        figure: [number(end.done), "of " + end.total + " stages done"],
        rows: planned,
        domain,
        start: span(planned)[0],
        series: [
          { key: "total", name: "Stages in all", end: "in all", cls: "ref", step: true },
          { key: "done", name: "Stages done", end: "done", cls: "main", step: true, area: true },
        ],
      }));
    }
    root.append(chartCard({
      id: "tests",
      title: "Tests",
      sub: "Test functions in tests/, at each commit",
      figure: [number(last.tests), last.tests === 1 ? "test" : "tests"],
      rows: commits,
      domain,
      series: [{ key: "tests", name: "Tests", end: "", cls: "main", area: true }],
    }));
  }

  function chartCard(spec) {
    const titleId = "chart-" + spec.id + "-title";
    const box = h("div", {
      class: "chart",
      tabindex: "0",
      role: "group",
      "aria-labelledby": titleId,
      "aria-describedby": "chart-" + spec.id + "-help",
    });
    const tip = h("div", { class: "tip chart-tip", "aria-hidden": "true", hidden: true });
    const live = h("p", { class: "vh", "aria-live": "polite" });
    const help = h("p", { class: "vh", id: "chart-" + spec.id + "-help" }, "Use the left and right arrow keys to read each commit.");
    const card = h("figure", { class: "chart-card" },
      h("figcaption", {},
        h("h3", { id: titleId }, spec.title),
        h("p", { class: "chart-sub" }, spec.sub)),
      h("p", { class: "chart-figure" }, h("strong", {}, spec.figure[0]), h("span", {}, spec.figure[1])),
      box, help, live, tableView(spec));
    const state = { spec, box, tip, live, active: -1, width: 0 };
    box.append(tip);
    const observer = new ResizeObserver(() => {
      if (box.clientWidth !== state.width) drawChart(state);
    });
    observer.observe(box);
    attachChartEvents(state);
    return card;
  }

  function drawChart(state) {
    const { spec, box } = state;
    const W = Math.max(260, box.clientWidth);
    const H = W < 420 ? 200 : 232;
    const m = { top: 12, right: 72, bottom: 30, left: 44 };
    const pw = W - m.left - m.right;
    const ph = H - m.top - m.bottom;
    const [t0, t1] = spec.domain;
    const x = (t) => (t1 === t0 ? m.left + pw : m.left + ((t - t0) / (t1 - t0)) * pw);
    const max = Math.max(...spec.rows.flatMap((r) => spec.series.map((sr) => r[sr.key])));
    const yTicks = niceTicks(max);
    const top = yTicks[yTicks.length - 1];
    const y = (v) => m.top + ph - (v / top) * ph;
    const label = spec.title + ", " + longDate(spec.rows[0].date) + " to " + longDate(spec.rows[spec.rows.length - 1].date) +
      ": from " + number(spec.rows[0][spec.series[spec.series.length - 1].key]) + " to " +
      number(spec.rows[spec.rows.length - 1][spec.series[spec.series.length - 1].key]) + ".";
    const svg = s("svg", { viewBox: "0 0 " + W + " " + H, width: W, height: H, role: "img", "aria-label": label },
      s("title", {}, label));

    if (spec.start != null && x(spec.start) - m.left > 1) {
      const wide = x(spec.start) - m.left;
      svg.append(s("rect", { class: "c-before", x: m.left, y: m.top, width: wide, height: ph, rx: 6 }));
      if (wide > 240) svg.append(s("text", { class: "c-note", x: m.left + wide / 2, y: m.top + ph / 2 + 4, "text-anchor": "middle" }, "Before stage counts were recorded"));
    }
    for (const v of yTicks) {
      svg.append(
        s("line", { class: v === 0 ? "c-axis" : "c-grid", x1: m.left, x2: m.left + pw, y1: y(v), y2: y(v) }),
        s("text", { class: "c-tick", x: m.left - 8, y: y(v) + 4, "text-anchor": "end" }, number(v)),
      );
    }
    const xTicks = timeTicks(t0, t1, Math.max(2, Math.floor(pw / 80)));
    xTicks.forEach((tick, i) => {
      const anchor = xTicks.length > 1 && i === xTicks.length - 1 && x(tick.t) > m.left + pw - 24 ? "end" : x(tick.t) < m.left + 24 ? "start" : "middle";
      svg.append(
        s("line", { class: "c-axis", x1: x(tick.t), x2: x(tick.t), y1: m.top + ph, y2: m.top + ph + 5 }),
        s("text", { class: "c-tick", x: x(tick.t), y: H - 8, "text-anchor": anchor }, tick.label),
      );
    });

    const ends = [];
    for (const sr of spec.series) {
      const pts = spec.rows.map((r) => [x(instant(r.date)), y(r[sr.key])]);
      const d = sr.step ? stepPath(pts) : linePath(pts);
      if (sr.area && pts.length > 1) {
        svg.append(s("path", { class: "c-area", d: d + "V" + (m.top + ph) + "H" + pts[0][0].toFixed(1) + "Z" }));
      }
      svg.append(s("path", { class: "c-line c-line-" + sr.cls, d }));
      const [ex, ey] = pts[pts.length - 1];
      svg.append(s("circle", { class: "c-dot c-dot-" + sr.cls, cx: ex, cy: ey, r: 4 }));
      const v = spec.rows[spec.rows.length - 1][sr.key];
      ends.push({ y: ey, text: number(v) + (sr.end ? " " + sr.end : ""), cls: sr.cls, x: ex });
    }
    ends.sort((a, b) => a.y - b.y);
    for (let i = 1; i < ends.length; i++) ends[i].y = Math.max(ends[i].y, ends[i - 1].y + 15);
    for (const e of ends) {
      svg.append(s("text", { class: "c-end c-end-" + e.cls, x: e.x + 9, y: e.y + 4 }, e.text));
    }

    const cross = s("line", { class: "c-cross", y1: m.top, y2: m.top + ph, x1: 0, x2: 0, visibility: "hidden" });
    const markers = spec.series.map((sr) => s("circle", { class: "c-dot c-dot-" + sr.cls + " c-hover", r: 4.5, cx: 0, cy: 0, visibility: "hidden" }));
    svg.append(cross, ...markers);

    const old = box.querySelector("svg");
    if (old) old.replaceWith(svg); else box.prepend(svg);
    Object.assign(state, { W, x, y, m, cross, markers, svg, width: box.clientWidth, xs: spec.rows.map((r) => x(instant(r.date))) });
    if (state.active >= 0) showPoint(state, state.active, false);
  }

  function showPoint(state, i, announce) {
    const { spec, tip, box } = state;
    state.active = i;
    const r = spec.rows[i];
    const px = state.xs[i];
    state.cross.setAttribute("x1", px);
    state.cross.setAttribute("x2", px);
    state.cross.setAttribute("visibility", "visible");
    spec.series.forEach((sr, j) => {
      state.markers[j].setAttribute("cx", px);
      state.markers[j].setAttribute("cy", state.y(r[sr.key]));
      state.markers[j].setAttribute("visibility", "visible");
    });
    const values = [...spec.series].reverse().map((sr) =>
      h("span", { class: "tip-row" }, h("span", { class: "tip-key tip-key-" + sr.cls }), h("strong", {}, number(r[sr.key])), " " + sr.name.toLowerCase()));
    tip.replaceChildren(
      ...values,
      h("span", { class: "tip-date" }, longDate(r.date)),
      h("span", { class: "tip-commit" }, (r.pr != null ? "#" + r.pr : shortSha(r.sha)) + " " + r.title),
    );
    const scale = box.clientWidth / state.W;
    placeTip(tip, box, px * scale, state.m.top, "side");
    if (announce) {
      state.live.textContent = spec.series.map((sr) => number(r[sr.key]) + " " + sr.name.toLowerCase()).join(", ") +
        ", " + longDate(r.date) + ", " + (r.pr != null ? "pull request " + r.pr : "commit " + shortSha(r.sha)) + ": " + r.title;
    }
  }

  function hidePoint(state) {
    state.active = -1;
    state.tip.hidden = true;
    if (!state.cross) return;
    state.cross.setAttribute("visibility", "hidden");
    state.markers.forEach((mk) => mk.setAttribute("visibility", "hidden"));
  }

  function attachChartEvents(state) {
    const { box } = state;
    const nearest = (clientX) => {
      const rect = state.svg.getBoundingClientRect();
      const px = ((clientX - rect.left) * state.W) / rect.width;
      let best = 0;
      state.xs.forEach((x, i) => { if (Math.abs(x - px) <= Math.abs(state.xs[best] - px)) best = i; });
      return best;
    };
    box.addEventListener("pointermove", (e) => showPoint(state, nearest(e.clientX), false));
    box.addEventListener("pointerdown", (e) => showPoint(state, nearest(e.clientX), false));
    box.addEventListener("pointerleave", (e) => { if (e.pointerType === "mouse" && document.activeElement !== box) hidePoint(state); });
    document.addEventListener("pointerdown", (e) => { if (!box.contains(e.target)) hidePoint(state); });
    box.addEventListener("focus", () => showPoint(state, state.active >= 0 ? state.active : state.spec.rows.length - 1, true));
    box.addEventListener("blur", () => hidePoint(state));
    box.addEventListener("keydown", (e) => {
      const n = state.spec.rows.length;
      const at = state.active >= 0 ? state.active : n - 1;
      const next = { ArrowRight: at + 1, ArrowLeft: at - 1, Home: 0, End: n - 1 }[e.key];
      if (e.key === "Escape") { hidePoint(state); return; }
      if (next === undefined) return;
      e.preventDefault();
      showPoint(state, Math.max(0, Math.min(n - 1, next)), true);
    });
  }

  function tableView(spec) {
    const rows = [...spec.rows].reverse();
    const series = [...spec.series].reverse();
    return h("details", { class: "table-view" },
      h("summary", {}, "Show the numbers as a table"),
      h("div", { class: "table-scroll" },
        h("table", {},
          h("caption", { class: "vh" }, spec.title + ", by commit, newest first"),
          h("thead", {}, h("tr", {},
            h("th", { scope: "col" }, "Date"),
            series.map((sr) => h("th", { scope: "col", class: "num" }, sr.name)),
            h("th", { scope: "col" }, "Commit"))),
          h("tbody", {}, rows.map((r) => h("tr", {},
            h("td", { class: "nowrap" }, longDate(r.date)),
            series.map((sr) => h("td", { class: "num" }, number(r[sr.key]))),
            h("td", {}, ref(r), " ", r.title)))))));
  }

  /* Progress notes. A note's first paragraph sums up how far the boot gets; the paragraphs after it give the
     account, behind a disclosure so that the summary reads at a glance. */
  const paragraphsOf = (note) => note.split("\n\n");
  const accountOf = (paragraphs, label) =>
    h("details", { class: "account" },
      h("summary", {}, label),
      h("div", { class: "account-body" }, paragraphs));

  /* A paragraph of an update, given as runs of its words: the runs new in the update are marked. */
  const markedParagraph = (runs, props) =>
    h("p", props, runs.map((run, i) => [i ? " " : null, run.new ? h("ins", {}, run.text) : run.text]));

  function renderUpdates() {
    const root = $("updates");
    const updates = [...data.progress].reverse();
    if (!updates.length) {
      root.append(h("p", { class: "empty" }, "The roadmap has no progress note yet."));
      return;
    }
    const SHOWN = 3;
    const list = h("ol", { class: "updates", id: "update-list" });
    updates.forEach((u, i) => {
      // A page cached from before the data had paragraphs gives the note's text alone.
      const [summary, ...account] = u.paragraphs || [[{ text: u.text, new: false }]];
      const label = "Read the whole account" + (account.flat().some((run) => run.new) ? ", its changes underlined" : "");
      list.append(h("li", { class: "update", hidden: i >= SHOWN },
        h("p", { class: "update-meta" },
          h("time", { datetime: u.date }, longDate(u.date)),
          h("span", {}, "Milestone " + u.milestone),
          h("span", {}, u.pr != null ? "Pull request " : "Commit ", ref(u)),
          i === 0 && h("span", { class: "update-latest" }, "Latest")),
        markedParagraph(summary, { class: "update-text" }),
        account.length > 0 && accountOf(account.map((p) => markedParagraph(p)), label)));
    });
    root.append(list);
    if (updates.length > SHOWN) {
      const button = h("button", { type: "button", class: "more", "aria-expanded": "false", "aria-controls": "update-list" },
        "Show all " + updates.length + " updates");
      button.addEventListener("click", () => {
        const open = button.getAttribute("aria-expanded") !== "true";
        [...list.children].forEach((li, i) => { li.hidden = !open && i >= SHOWN; });
        button.setAttribute("aria-expanded", String(open));
        button.textContent = open ? "Show the newest " + SHOWN : "Show all " + updates.length + " updates";
      });
      root.append(button);
    }
  }

  /* Timeline: every first-parent commit, newest first, by month, with the stage changes it made. */
  function stageEvents(events, planned) {
    if (planned) {
      const done = events.filter((e) => e.status === "Done").length;
      return [{ status: null, text: "The roadmap was planned: " + events.length + " stages" + (done ? ", " + done + " of them already done" : "") }];
    }
    const out = [];
    for (const e of events.filter((ev) => ev.kind === "status")) {
      const again = e.status === "Planned" ? " again" : "";
      out.push({ status: e.status, text: "Milestone " + e.milestone + ", stage " + e.stage + " is " + statusOf(e.status).lower + again + ": " + e.name });
    }
    const added = events.filter((ev) => ev.kind === "added");
    if (added.length > 3) out.push({ status: null, text: added.length + " stages were added to the roadmap" });
    else for (const e of added) out.push({ status: null, text: "Milestone " + e.milestone + ", stage " + e.stage + " was added: " + e.name });
    for (const e of events.filter((ev) => ev.kind === "removed")) {
      out.push({ status: null, text: "Milestone " + e.milestone + ", stage " + e.stage + " was removed: " + e.name });
    }
    return out;
  }

  function renderTimeline() {
    $("timeline-sub").textContent =
      "Every commit on " + branch + ", newest first, with the changes it made to the stages of the roadmap.";
    const root = $("timeline-body");
    const bySha = new Map();
    for (const e of data.events) {
      if (!bySha.has(e.sha)) bySha.set(e.sha, []);
      bySha.get(e.sha).push(e);
    }
    const first = data.commits.find((c) => c.total != null);
    const entries = [];
    for (const c of [...data.commits].reverse()) {
      entries.push({ c, event: null });
      for (const event of stageEvents(bySha.get(c.sha) || [], first && c.sha === first.sha)) entries.push({ c, event });
    }
    const FILTERS = [
      ["all", "All", () => true],
      ["features", "Features", (e) => !e.event && e.c.kind === "Feature"],
      ["fixes", "Fixes", (e) => !e.event && e.c.kind === "Fix"],
      ["roadmap", "Roadmap", (e) => e.event || e.c.roadmap || e.c.scope === "roadmap"],
    ];
    const PAGE = 60;
    let filter = FILTERS[0];
    let limit = PAGE;
    const chips = FILTERS.map((f) => {
      const button = h("button", { type: "button", class: "filter", "aria-pressed": String(f === filter) }, f[1]);
      button.addEventListener("click", () => {
        filter = f;
        limit = PAGE;
        chips.forEach((c, i) => c.setAttribute("aria-pressed", String(FILTERS[i] === f)));
        draw();
      });
      return button;
    });
    const list = h("div", { class: "months" });
    const status = h("p", { class: "vh", "aria-live": "polite" });
    const more = h("button", { type: "button", class: "more" });
    more.addEventListener("click", () => { limit += PAGE; draw(); });
    root.append(h("div", { class: "filters", role: "group", "aria-label": "Show" }, chips), status, list, more);

    function entryNode({ c, event }) {
      if (event) {
        const key = event.status ? statusOf(event.status).key : "note";
        return h("li", { class: "entry entry-event entry-" + key },
          h("span", { class: "entry-meta" }, h("span", { class: "entry-date" }), h("span", { class: "entry-kind" }, "Roadmap")),
          h("span", { class: "entry-mark", "aria-hidden": "true" }),
          h("span", { class: "entry-title" }, event.text),
          h("span", { class: "entry-link" }));
      }
      return h("li", { class: "entry entry-commit" },
        h("span", { class: "entry-meta" },
          h("time", { class: "entry-date", datetime: c.date }, shortDate(c.date)),
          h("span", { class: "entry-kind" }, c.kind)),
        h("span", { class: "entry-mark", "aria-hidden": "true" }),
        h("span", { class: "entry-title" }, c.title),
        h("span", { class: "entry-link" }, ref(c)));
    }

    function draw() {
      const shown = entries.filter(filter[2]);
      const visible = shown.slice(0, limit);
      const groups = [];
      for (const e of visible) {
        const title = monthTitle(e.c.date);
        if (!groups.length || groups[groups.length - 1].title !== title) groups.push({ title, items: [] });
        groups[groups.length - 1].items.push(e);
      }
      list.replaceChildren(...groups.map((g) =>
        h("section", { class: "month", "aria-label": g.title },
          h("h3", {}, g.title),
          h("ol", { class: "entries" }, g.items.map(entryNode)))));
      if (!visible.length) list.append(h("p", { class: "empty" }, "No entries of this kind yet."));
      more.hidden = shown.length <= limit;
      more.textContent = "Show older entries";
      status.textContent = "Showing " + visible.length + " of " + shown.length + " entries";
    }
    draw();
  }

  function renderFooter() {
    const doc = urls.doc(data.roadmap_path);
    add($("footer"),
      h("p", {}, "Built from ", link(doc, data.roadmap_path), " and the history of " + branch,
        branch === "main" ? " each time a pull request is merged." : ".", " The site holds no game content."),
      repo && h("p", { class: "footer-links" }, link(repo, "The repository"), link(doc, "The roadmap")),
    );
  }

  renderTop();
  renderHero();
  renderMilestones();
  renderCharts();
  renderUpdates();
  renderTimeline();
  renderFooter();
})();

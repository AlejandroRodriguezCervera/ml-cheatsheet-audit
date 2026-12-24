import { COPY } from './copy.js'

const $ = (s) => document.querySelector(s)
const el = (tag, props = {}, ...kids) => {
  const n = Object.assign(document.createElement(tag), props)
  n.append(...kids.flat().filter((k) => k != null))
  return n
}
const svg = (tag, attrs = {}, ...kids) => {
  const n = document.createElementNS('http://www.w3.org/2000/svg', tag)
  for (const k in attrs) n.setAttribute(k, attrs[k])
  n.append(...kids.flat())
  return n
}
const num = (v, d = 0) => v.toLocaleString('es-ES', { minimumFractionDigits: d, maximumFractionDigits: d })
const signed = (v, d = 0) => (Math.abs(v) < 0.5 / 10 ** d ? '' : v > 0 ? '+' : '−') + num(Math.abs(v), d)
const COLOUR = { linear: '--s1', xgboost: '--s2', forest: '--s3', tabicl: '--s4', ridge: '--s1', arima: '--s1', prophet: '--s2', lstm: '--s3', chronos: '--s4' }
const colour = (m) => `var(${COLOUR[m] ?? '--rest'})`
const wide = () => innerWidth > 760

const tip = $('#tip')
function hint(node, text) {
  node.setAttribute('aria-label', text)
  node.dataset.tip = text
  return node
}
const place = (e) => {
  const t = e.target.closest?.('[data-tip]')
  if (!t) return void (tip.style.opacity = 0)
  tip.textContent = t.dataset.tip
  tip.style.opacity = 1
  const box = tip.getBoundingClientRect()
  tip.style.left = Math.max(6, Math.min(innerWidth - box.width - 6, e.clientX - box.width / 2)) + 'px'
  tip.style.top = (e.clientY - box.height - 14 < 4 ? e.clientY + 18 : e.clientY - box.height - 14) + 'px'
}
addEventListener('pointermove', place)
addEventListener('pointerdown', place)
addEventListener('scroll', () => (tip.style.opacity = 0), { passive: true })

// ---------------------------------------------------------------- the exam

const STROKES = {
  confirmed: ['M12 52 C20 60 27 70 33 80 C45 50 62 26 88 10'],
  busted: ['M16 16 C38 38 62 60 84 86', 'M84 14 C62 38 38 62 14 84'],
  tie: ['M12 40 C28 24 42 24 52 36 C62 48 76 46 88 32', 'M12 66 C28 50 42 50 52 62 C62 74 76 72 88 58'],
  unproven: ['M26 30 C28 8 74 6 74 32 C74 52 50 48 50 68', 'M50 86 L50.5 87'],
}
const mark = (v) => svg('svg', { class: 'mark', viewBox: '0 0 100 100', 'aria-hidden': true }, STROKES[v].map((d) => svg('path', { d, pathLength: 1 })))

function strip(rule, labels) {
  const c = COPY.rules[rule.id], W = 460, H = 118, mid = 62
  const logs = rule.unit === 'series' || rule.unit === 'short'
  const values = Object.entries(rule.differences)
  const cap = logs ? 0.7 : rule.unit === 'synthetic' ? 1.5 : 0.6
  const span = Math.min(cap, Math.max(...values.map((v) => Math.abs(v[1])), Math.abs(rule.low), Math.abs(rule.high), 0.08)) * 1.05
  const x = (v) => W / 2 + (Math.max(-span, Math.min(span, v)) / span) * (W / 2 - 10)
  const g = svg('svg', { viewBox: `0 0 ${W} ${H}`, role: 'img', 'aria-label': `${c.left} contra ${c.right}: media ${signed(rule.mean, 2)}, intervalo de ${signed(rule.low, 2)} a ${signed(rule.high, 2)}` })
  g.append(svg('line', { x1: W / 2, x2: W / 2, y1: 24, y2: 100, stroke: 'var(--axis)', 'stroke-width': 1.5 }))
  g.append(svg('text', { x: 4, y: 14, class: 'k' }, '← ' + c.left), svg('text', { x: W - 4, y: 14, 'text-anchor': 'end', class: 'k' }, c.right + ' →'))
  // Dots pile up around the middle line; the pile shrinks when many problems land on the same spot.
  const step = values.length > 60 ? 5 : 9, column = (v) => Math.round(x(v) / step), piles = {}
  for (const [, v] of values) piles[column(v)] = (piles[column(v)] ?? 0) + 1
  const pitch = Math.min(9, 72 / Math.max(...Object.values(piles))), rows = {}
  for (const [name, v] of values.sort((a, b) => a[1] - b[1])) {
    const px = column(v), k = (rows[px] = (rows[px] ?? -1) + 1)
    const y = mid + (k % 2 ? -1 : 1) * Math.ceil(k / 2) * pitch
    const label = labels.tasks[name] ?? labels.series[name] ?? `Mundo inventado n.º ${+name + 1}`
    const who = Math.abs(v) < 0.005 ? 'Empate' : `Mejor: ${v > 0 ? c.right : c.left}`
    g.append(hint(svg('circle', { cx: px * step, cy: y, r: Math.max(2, Math.min(5, pitch * 0.6)), fill: 'var(--bic)', 'fill-opacity': 0.62, stroke: '#fff', 'stroke-width': 1 }), `${label}\n${who}`))
  }
  g.append(svg('line', { x1: x(rule.low), x2: x(rule.high), y1: 106, y2: 106, stroke: 'var(--red)', 'stroke-width': 4, 'stroke-linecap': 'round' }))
  g.append(hint(svg('circle', { cx: x(rule.mean), cy: 106, r: 6.5, fill: 'var(--red)', stroke: '#fff', 'stroke-width': 2 }), 'Media de todos los problemas.\nLa raya es el margen de duda (95 %).'))
  return g
}

const link = (s) => el('a', { href: s.url, textContent: s.text, rel: 'noopener' })
function origin(sources) {
  if (!sources) return el('p', { className: 'src', textContent: COPY.own })
  const items = sources.flatMap((s, i) => [i ? ' · ' : null, link(s), s.caveat ? ` (${s.caveat})` : null])
  return el('p', { className: 'src' }, sources.length > 1 ? 'Fuentes: ' : 'Fuente: ', items)
}

function question(rule, i, labels) {
  const c = COPY.rules[rule.id]
  const q = el('li', { className: 'q' }, mark(rule.verdict),
    el('div', {}, el('h3', {}, i == null ? null : el('b', { textContent: `${i + 1}.` }), rule.regla), el('p', { className: 'note', textContent: `${COPY.verdict[rule.verdict]} ${c.note}` }), origin(c.sources)),
    el('div', { className: 'strip' }, strip(rule, labels)))
  return q
}

function exam(d) {
  const rules = d.rules.filter((r) => r.group === 'rules'), good = rules.filter((r) => r.verdict === 'confirmed').length
  $('#lead').textContent = COPY.lead
  $('#exam').append(...rules.map((r, i) => question(r, i, d.labels)))
  $('#extra').append(...d.rules.filter((r) => r.group === 'bonus').map((r) => question(r, null, d.labels)))
  $('#key').textContent = COPY.key
  const g = $('#grade')
  g.setAttribute('aria-label', `Nota: ${good} sobre 10`)
  g.append(svg('svg', { viewBox: '0 0 270 220' }, svg('path', { pathLength: 1, d: 'M150 18 C60 10 14 70 24 124 C36 190 130 212 198 184 C262 156 262 74 206 38 C170 16 110 18 78 38' }),
    svg('text', { x: 118, y: 150, 'text-anchor': 'middle', 'font-size': 120, style: `font-size:${good > 9 ? 100 : 130}px` }, String(good)), svg('text', { x: 158, y: 152, style: 'font-size:44px' }, '/10')))
  const seen = new IntersectionObserver((es) => es.forEach((e) => { if (e.isIntersecting) { e.target.classList.add('on'); seen.unobserve(e.target) } }), { threshold: 0.35 })
  document.querySelectorAll('.q, #grade').forEach((n) => seen.observe(n))
}

// ---------------------------------------------------------------- shared charts

/** Horizontal dot with interval; optional hollow dot for a second value. */
function ranges(rows, { x0, x1, ticks, fmt, zero, zeroLabel }) {
  const W = wide() ? 1000 : 420, L = wide() ? 210 : 146, R = wide() ? 60 : 46, h = 34, H = rows.length * h + 44
  const x = (v) => L + ((Math.max(x0, Math.min(x1, v)) - x0) / (x1 - x0)) * (W - L - R)
  const g = svg('svg', { viewBox: `0 0 ${W} ${H}`, role: 'img' })
  for (const t of ticks) g.append(svg('line', { x1: x(t), x2: x(t), y1: 6, y2: H - 30, stroke: 'var(--line)' }), svg('text', { x: x(t), y: H - 8, 'text-anchor': 'middle' }, fmt(t)))
  if (zero != null) g.append(svg('line', { x1: x(zero), x2: x(zero), y1: 0, y2: H - 30, stroke: 'var(--soft)', 'stroke-width': 1.5, 'stroke-dasharray': '6 4' }), svg('text', { x: x(zero) - 6, y: 10, 'text-anchor': 'end' }, zeroLabel))
  rows.forEach((r, i) => {
    const y = i * h + 28
    const row = hint(svg('g', { tabindex: 0 }), r.tip)
    row.append(svg('rect', { x: 0, y: y - h / 2, width: W, height: h, fill: 'transparent' }), svg('text', { x: 0, y: y + 5, class: 'k' }, r.label),
      svg('line', { x1: x(r.low), x2: x(r.high), y1: y, y2: y, stroke: r.colour, 'stroke-width': 3, 'stroke-linecap': 'round', opacity: 0.55 }))
    if (r.other != null) row.append(svg('circle', { cx: x(r.other), cy: y, r: 5, fill: '#fff', stroke: r.colour, 'stroke-width': 2 }))
    row.append(svg('circle', { cx: x(r.value), cy: y, r: 7, fill: r.colour, stroke: '#fff', 'stroke-width': 2 }), svg('text', { x: W, y: y + 5, 'text-anchor': 'end', class: 'k' }, r.text))
    g.append(row)
  })
  return g
}

function head(id) {
  const c = COPY.sections[id]
  $(`#s-${id} h2`).textContent = c.title
  $(`#s-${id} .say`).textContent = c.text
  return $(`#s-${id} .viz`)
}
function chips(items, current, pick) {
  const box = el('div', { className: 'chips' })
  const draw = (now) => box.replaceChildren(...items.map(([id, text]) => {
    const b = el('button', { textContent: text, onclick: () => { draw(id); pick(id) } })
    b.setAttribute('aria-pressed', id === now)
    return b
  }))
  draw(current)
  return box
}

// ---------------------------------------------------------------- tables

function models(d) {
  const box = head('models'), names = d.labels.models
  const rows = Object.entries(d.tabular.models).sort((a, b) => b[1].skill - a[1].skill).map(([m, v]) => ({
    label: names[m], value: v.skill * 100, low: v.low * 100, high: v.high * 100, colour: m === 'sklearn_map' ? 'var(--red)' : 'var(--s1)',
    other: v.trials && m !== 'sklearn_map' ? v.default * 100 : null, text: num(v.skill * 100),
    tip: `${names[m]}: ${num(v.skill * 100)} puntos\nSin tocar: ${v.default == null || m === 'sklearn_map' ? 'no aplica' : num(v.default * 100)}\n${m === 'sklearn_map' ? '' : `Gana en ${v.wins} problemas`}`,
  }))
  const x0 = Math.floor(Math.min(...rows.flatMap((r) => [r.low, r.other ?? 100])) / 20) * 20, ticks = []
  for (let t = Math.max(0, x0); t <= 100; t += 20) ticks.push(t)
  box.append(el('div', { className: 'lg' }, el('span', {}, el('i', { style: 'background:var(--s1)' }), 'Ajustado 20 segundos'), el('span', {}, el('i', { style: 'border:2px solid var(--s1)' }), 'Tal como viene'), el('span', {}, el('i', { style: 'background:var(--red)' }), 'Seguir el mapa de scikit-learn')),
    ranges(rows, { x0: Math.max(0, x0), x1: 100, ticks, fmt: (t) => num(t) }))
}

// Three significant digits: 145.7 passengers and 0.42 euros are both readable.
const amount = (v) => num(v, v >= 100 ? 0 : v >= 10 ? 1 : 2)
const inUnits = (e, m) => (e ? `\nRMSE: ${amount(e.rmse[m])} ${e.unit}\nMAE: ${amount(e.mae[m])} ${e.unit}` : '')

function map(d) {
  const box = head('map'), names = d.labels.models, T = d.tabular
  const order = Object.entries(T.models).filter(([m]) => m !== 'sklearn_map').sort((a, b) => b[1].skill - a[1].skill).map(([m]) => m)
  const tasks = Object.entries(T.tasks).filter(([, t]) => t.skill).sort((a, b) => order.indexOf(a[1].winner) - order.indexOf(b[1].winner))
  const steps = ['#eef4fc', '#cce3fd', '#9dc8f7', '#6aabf1', '#338ced', '#1b64be', '#0e3d7e']
  const g = el('div', { className: 'map', style: `grid-template-columns:minmax(0,${wide() ? '1.1fr' : '1.3fr'}) repeat(${order.length},minmax(0,1fr))`.replace(/repeat\((\d+),minmax\(0,1fr\)\)/, (_, n) => `repeat(${n},${wide() ? '44px' : 'minmax(0,17px)'})`) }, el('span'), order.map((m) => el('span', { className: 'h', textContent: names[m] })))
  for (const [id, t] of tasks) {
    g.append(el('span', { className: 'n', textContent: d.labels.tasks[id], title: d.labels.tasks[id] }))
    for (const m of order) {
      const s = t.skill[m]
      g.append(hint(el('button', { className: 'c' + (t.winner === m ? ' w' : ''), style: `background:${steps[Math.max(0, Math.min(6, Math.floor((s ?? 0) * 7)))]}` }), `${d.labels.tasks[id]}\n${names[m]}: ${t.kind === 'clf' ? 'AUC' : 'R²'} ${num(t.scores[m], 2)}${t.winner === m ? ' (el mejor)' : ''}${inUnits(d.errors[id], m)}`))
    }
  }
  box.append(el('div', { className: 'lg' }, el('span', {}, 'Peor '), steps.map((c) => el('i', { style: `background:${c};border-radius:3px;margin:6px 0 0` })), el('span', {}, 'Mejor'), el('span', {}, el('i', { style: 'border:2px solid var(--s2);border-radius:3px' }), 'Ganador')), g)
}

// ---------------------------------------------------------------- the lab

function lab(d) {
  const box = head('lab'), F = d.labels.factors, ids = COPY.lab.order
  let factor = ids[0], level = 0
  const dial = el('div', { className: 'dial' }), bars = el('div', { className: 'bars' }), say = el('p', { className: 'say' })
  const nodes = {}
  const models_ = Object.keys(d.synthetic[factor].models)
  bars.style.height = models_.length * 38 + 'px'
  for (const m of models_) bars.append((nodes[m] = el('div', { className: 'bar' }, el('span', { textContent: d.labels.models[m] }), el('div', {}, el('i'), el('b')))))
  const auc = () => factor === 'positives'
  const pretty = (v) => (['rows', 'useless'].includes(factor) ? num(v) : factor === 'stretch' ? num(v, 1) : num(v * 100) + ' %')
  function move() {
    const s = d.synthetic[factor], score = (m) => s.models[m][level] ?? -9
    dial.querySelector('output').textContent = pretty(s.levels[level])
    models_.slice().sort((a, b) => score(b) - score(a)).forEach((m, i) => {
      const v = score(m), share = auc() ? (v - 0.5) * 2 : v, n = nodes[m]
      n.style.transform = `translateY(${i * 38}px)`
      n.classList.toggle('bad', share <= 0)
      n.querySelector('i').style.width = Math.max(0.5, share * 78) + '%'
      n.querySelector('b').textContent = share <= 0 ? 'peor que no predecir' : num(share * 100)
    })
  }
  function pick(f) {
    factor = f
    const s = d.synthetic[f], input = el('input', { type: 'range', min: 0, max: s.levels.length - 1, step: 1, id: 'dial' })
    level = COPY.lab.start[f] ?? 0
    input.value = level
    input.oninput = () => { level = +input.value; move() }
    dial.replaceChildren(el('label', { htmlFor: 'dial', textContent: F[f][1] }), input, el('output'))
    say.textContent = COPY.lab.notes[f]
    move()
  }
  box.append(chips(ids.map((f) => [f, F[f][0]]), factor, pick), dial, bars, say)
  say.style.marginTop = '18px'
  pick(factor)
}

function rowsChart(d) {
  const box = head('rows'), c = d.curve, W = wide() ? 1000 : 420, H = wide() ? 440 : 380, L = 38, R = wide() ? 130 : 104, B = 48
  const all = Object.values(c.models).flat(), y0 = Math.max(-0.2, Math.floor(Math.min(...all) * 5) / 5)
  const lx = c.rows.map(Math.log), x = (i) => L + ((lx[i] - lx[0]) / (lx.at(-1) - lx[0])) * (W - L - R), y = (v) => 10 + ((1 - Math.max(y0, v)) / (1 - y0)) * (H - B - 10)
  const g = svg('svg', { viewBox: `0 0 ${W} ${H}`, role: 'img', 'aria-label': COPY.sections.rows.title })
  for (let v = y0; v <= 1.001; v += 0.2) g.append(svg('line', { x1: L, x2: W - R, y1: y(v), y2: y(v), stroke: 'var(--line)' }), svg('text', { x: L - 6, y: y(v) + 5, 'text-anchor': 'end' }, num(v * 100)))
  c.rows.forEach((r, i) => g.append(svg('text', { x: x(i), y: H - 24, 'text-anchor': 'middle' }, num(r))))
  g.append(svg('text', { x: (L + W - R) / 2, y: H - 4, 'text-anchor': 'middle' }, 'Filas de entrenamiento'))
  const main = ['linear', 'xgboost', 'forest', 'tabicl'], ms = Object.keys(c.models).sort((a, b) => main.includes(a) - main.includes(b))
  for (const m of ms) g.append(svg('path', { d: c.models[m].map((v, i) => `${i ? 'L' : 'M'}${x(i)} ${y(v)}`).join(''), fill: 'none', stroke: colour(m), 'stroke-width': main.includes(m) ? 3 : 2, 'stroke-linejoin': 'round' }))
  const ends = main.map((m) => [m, y(c.models[m].at(-1))]).sort((a, b) => a[1] - b[1])
  ends.forEach((e, i) => { e[2] = i ? Math.max(e[1], ends[i - 1][2] + 19) : e[1] })
  for (const [m, at, to] of ends) g.append(svg('path', { d: `M${W - R + 4} ${at}L${W - R + 14} ${to}`, stroke: colour(m), 'stroke-width': 2 }), svg('text', { x: W - R + 18, y: to + 5, class: 'k' }, d.labels.models[m]))
  c.rows.forEach((r, i) => {
    const left = i ? (x(i) + x(i - 1)) / 2 : L, right = i < lx.length - 1 ? (x(i) + x(i + 1)) / 2 : W - R
    const text = Object.entries(c.models).sort((a, b) => b[1][i] - a[1][i]).map(([m, v]) => `${d.labels.models[m]}: ${num(v[i] * 100)}`).join('\n')
    g.append(hint(svg('rect', { x: left, y: 0, width: right - left, height: H - B, fill: 'transparent', tabindex: 0 }), `${num(r)} filas\n${text}`))
  })
  box.append(el('div', { className: 'lg' }, main.map((m) => el('span', {}, el('i', { style: `background:${colour(m)}` }), d.labels.models[m])), el('span', {}, el('i', { style: 'background:var(--rest)' }), 'LightGBM, CatBoost y red neuronal')), g)
}

// ---------------------------------------------------------------- series

function series(d) {
  const box = head('series'), S = d.series, names = d.labels.forecasters
  const rows = Object.entries(S.models).filter(([m]) => m !== 'naive').sort((a, b) => a[1].error - b[1].error).map(([m, v]) => ({
    label: wide() ? names[m] : names[m].replace(' con retardos', ''), value: (v.error - 1) * 100, low: (v.low - 1) * 100, high: (v.high - 1) * 100, colour: 'var(--s1)', text: signed((v.error - 1) * 100) + ' %',
    tip: `${names[m]}: ${signed((v.error - 1) * 100)} % de error\nfrente a repetir el ciclo anterior\nEl mejor en ${v.wins} series`,
  }))
  const lo = Math.floor(Math.min(...rows.map((r) => r.low), -10) / 10) * 10, hi = Math.min(40, Math.ceil(Math.max(...rows.map((r) => r.high), 5) / 10) * 10), ticks = []
  for (let t = lo; t <= hi; t += wide() ? 10 : 20) ticks.push(t)
  let name = COPY.series.start, model = COPY.series.model
  const holder = el('div'), pick = el('select', { ariaLabel: 'Serie' }, Object.entries(d.labels.series).filter(([s]) => S.examples[s]).sort((a, b) => a[1].localeCompare(b[1], 'es')).map(([s, t]) => el('option', { value: s, textContent: t, selected: s === name })))
  pick.onchange = () => { name = pick.value; draw() }
  function draw() {
    const e = S.examples[name], f = e.models[model], W = wide() ? 1000 : 420, H = wide() ? 360 : 300, L = 56, B = 30, n = e.past.length + e.actual.length
    const vals = [...e.past, ...e.actual, ...f.median, ...f.low, ...f.high]
    let lo = Math.min(...vals), hi = Math.max(...vals)
    const pad = (hi - lo) * 0.06, big = Math.max(Math.abs(lo), Math.abs(hi)), dec = big < 5 ? 1 : 0
    lo -= pad; hi += pad
    const x = (i) => L + (i / (n - 1)) * (W - L - 6), y = (v) => 8 + ((hi - v) / (hi - lo)) * (H - B - 8), k = e.past.length
    const line = (v, from) => v.map((q, i) => `${i ? 'L' : 'M'}${x(i + from)} ${y(q)}`).join('')
    const g = svg('svg', { viewBox: `0 0 ${W} ${H}`, role: 'img', 'aria-label': `${d.labels.series[name]}: realidad y predicción de ${names[model]}` })
    const rough = (hi - lo) / 4, mag = 10 ** Math.floor(Math.log10(rough)), step = [1, 2, 5, 10].map((q) => q * mag).find((q) => q >= rough)
    for (let t = Math.ceil(lo / step) * step; t <= hi; t += step) g.append(svg('line', { x1: L, x2: W, y1: y(t), y2: y(t), stroke: 'var(--line)' }), svg('text', { x: L - 6, y: y(t) + 5, 'text-anchor': 'end' }, big >= 1e4 ? num(t / 1000) + ' mil' : num(t, step < 1 ? 1 : 0)))
    g.append(svg('rect', { x: x(k - 0.5), y: 0, width: W - x(k - 0.5), height: H - B, fill: '#f5f7fa' }))
    g.append(svg('path', { d: line(f.high, k) + f.low.map((q, i) => `L${x(k + f.low.length - 1 - i)} ${y(f.low[f.low.length - 1 - i])}`).join('') + 'Z', fill: 'var(--s2)', 'fill-opacity': 0.16 }))
    g.append(svg('path', { d: line([...e.past, ...e.actual], 0), fill: 'none', stroke: 'var(--ink)', 'stroke-width': 2, 'stroke-linejoin': 'round' }), svg('path', { d: line(f.median, k), fill: 'none', stroke: 'var(--s2)', 'stroke-width': 3, 'stroke-linejoin': 'round' }))
    const when = (i) => { const t = new Date(e.start); const j = i - k; if (e.freq === 'h') t.setHours(t.getHours() + j); else if (e.freq === 'D') t.setDate(t.getDate() + j); else t.setMonth(t.getMonth() + j); return t.toLocaleDateString('es-ES', e.freq === 'MS' ? { month: 'short', year: 'numeric' } : e.freq === 'h' ? { day: 'numeric', month: 'short', hour: '2-digit' } : { day: 'numeric', month: 'short' }) }
    g.append(svg('text', { x: L, y: H - 6 }, when(0)), svg('text', { x: Math.min(x(k), W - 150), y: H - 6 }, when(k)), svg('text', { x: W, y: H - 6, 'text-anchor': 'end' }, when(n - 1)))
    for (let i = 0; i < n; i++) g.append(hint(svg('rect', { x: x(i - 0.5), y: 0, width: x(1) - x(0), height: H - B, fill: 'transparent' }), `${when(i)}\nReal: ${num(i < k ? e.past[i] : e.actual[i - k], dec)}${i < k ? '' : `\n${names[model]}: ${num(f.median[i - k], dec)}`}`))
    holder.replaceChildren(g)
  }
  const list = Object.keys(S.models).map((m) => [m, names[m].replace(' con retardos', '')])
  box.append(ranges(rows, { x0: lo, x1: hi, ticks, fmt: (t) => signed(t) + ' %', zero: 0, zeroLabel: 'repetir el ciclo anterior' }),
    el('h3', { textContent: COPY.series.title, style: 'margin:44px 0 12px;font-size:24px' }), el('div', { className: 'ctl' }, pick), chips(list, model, (m) => { model = m; draw() }),
    el('div', { className: 'lg' }, el('span', {}, el('i', { style: 'background:var(--ink)' }), 'Lo que pasó'), el('span', {}, el('i', { style: 'background:var(--s2)' }), 'Lo que dijo el modelo'), el('span', {}, el('i', { style: 'background:#fde3d5' }), 'Margen del 80 %')), holder)
  draw()
}

// ---------------------------------------------------------------- does it depend on the data?

function groups(d) {
  const box = head('groups'), C = COPY.groups
  const cell = (v) => el('td', {}, v ? [el('span', { className: 'v ' + v.verdict, textContent: COPY.errors.verdict[v.verdict] }), el('small', { textContent: `${signed(v.mean, 2)} · ${v.n} casos` })] : '–')
  for (const [title, columns, units] of C.tables) {
    const rules = d.rules.filter((r) => units.includes(r.unit) && d.groups[r.id])
    box.append(el('h3', { textContent: title, style: 'margin:36px 0 8px;font-size:22px' }), el('div', { className: 'scroll' }, el('table', { className: 't g' },
      el('thead', {}, el('tr', {}, ['Regla', ...columns.map(([, t]) => t)].map((h) => el('th', { textContent: h, scope: 'col' })))),
      el('tbody', {}, rules.map((r) => el('tr', {}, el('td', { textContent: r.regla }), columns.map(([g]) => cell(g === 'all' ? r : d.groups[r.id][g]))))))))
  }
  box.append(el('p', { className: 'src', textContent: C.foot, style: 'max-width:80ch' }))
}

// ---------------------------------------------------------------- errors in real units

function errors(d) {
  const box = head('errors'), names = d.labels.models, C = COPY.errors, body = el('tbody')
  const table = (heads, ...rest) => el('div', { className: 'scroll' }, el('table', { className: 't' }, el('thead', {}, el('tr', {}, heads.map((h) => el('th', { textContent: h, scope: 'col' })))), ...rest))
  const show = (m) => body.replaceChildren(...Object.entries(d.errors).map(([id, e]) => el('tr', {}, [d.labels.tasks[id], amount(e.rmse[m]), amount(e.mae[m]), e.unit, amount(e.rmse.dummy)].map((v) => el('td', { textContent: v })))))
  const order = Object.entries(d.tabular.models).filter(([m]) => m !== 'sklearn_map').sort((a, b) => b[1].skill - a[1].skill).map(([m]) => [m, names[m]])
  show('xgboost')
  const rules = d.rules.filter((r) => d.metrics[r.id]), ms = Object.keys(C.metrics)
  box.append(chips(order, 'xgboost', show), table(['Pregunta', 'RMSE', 'MAE', 'Unidad', 'Sin modelo'], body),
    el('h3', { textContent: C.title, style: 'margin:52px 0 0;font-size:24px' }), el('p', { className: 'say', textContent: C.text, style: 'margin-bottom:16px' }),
    table(['Regla', ...ms.map((m) => C.metrics[m])], el('tbody', {}, rules.map((r) => el('tr', {}, el('td', { textContent: r.regla }), ms.map((m) => {
      const v = d.metrics[r.id][m]
      return el('td', { textContent: v ? C.verdict[v.verdict] : '–', style: v && v.verdict !== r.verdict ? 'font-weight:750' : '' })
    }))))),
    el('p', { className: 'src', textContent: C.foot, style: 'max-width:80ch' }))
}

// ---------------------------------------------------------------- beyond accuracy

function beyond(d) {
  const box = head('beyond'), M = Object.entries(d.tabular.models).filter(([m]) => m !== 'sklearn_map').sort((a, b) => b[1].skill - a[1].skill)
  const cols = [['Puntos', (v) => v.skill * 100, 0, 1], ['Error al decir su seguridad', (v) => v.ece * 100, 1, -1], ['Cambia de idea al reentrenar', (v) => v.wobble * 100, 1, -1], ['Segundos en aprender y responder', (v) => v.seconds, 2, -1]]
  const best = cols.map(([, f, , s]) => Math.max(...M.map(([, v]) => (f(v) || null) == null ? -1e9 : s * f(v))))
  const has = (v, i) => !(i === 1 && v.ece == null) && !(i === 2 && v.wobble == null)
  box.append(el('div', { className: 'scroll' }, el('table', { className: 't' }, el('thead', {}, el('tr', {}, el('th', { textContent: 'Modelo' }), cols.map((c) => el('th', { textContent: c[0], scope: 'col' })))),
    el('tbody', {}, M.map(([m, v]) => el('tr', {}, el('td', { textContent: d.labels.models[m] }), cols.map(([, f, dec, s], i) => el('td', { className: has(v, i) && s * f(v) === best[i] ? 'best' : '', textContent: has(v, i) ? num(f(v), dec) + (i === 1 || i === 2 ? ' %' : '') : '–' }))))))))
}

function liga(L) {
  const s = L.seasons.findLast((q) => q.table.some((r) => r.played)) ?? L.seasons[0]
  $('#liga').append(el('div', {}, el('div', {}, el('h2', { textContent: 'LIGA DE MODELOS' }), el('p', { textContent: 'Doce modelos predicen cada día cómo será mañana en Madrid: avisos de vecinos, aparcamientos y tiempo. Quien falla menos mete gol.' }), el('p', {}, el('span', { className: 'go', textContent: 'Ver la jornada' }))),
    el('table', {}, el('tbody', {}, s.table.slice(0, 5).map((r, i) => el('tr', {}, [i + 1, L.teams[r.team], r.points].map((v) => el('td', { textContent: v }))))))))
}

const get = (u) => fetch(u).then((r) => (r.ok ? r.json() : Promise.reject(new Error(u))))
get('data/results.json').then((d) => {
  exam(d)
  models(d); lab(d); rowsChart(d); series(d); map(d); groups(d); errors(d); beyond(d)
  $('#method').append(...COPY.method.map((t) => el('p', { textContent: t })))
}).catch((e) => { $('#lead').textContent = 'No se han podido cargar los resultados. Prueba a recargar la página.'; console.error(e) })
get('data/league.json').then(liga).catch(() => $('#liga').remove())

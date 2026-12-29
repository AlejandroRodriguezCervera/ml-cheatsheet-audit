import { COPY } from './copy.js'
import { $, chips, el, exam, head, hint, num, ranges, signed, svg, wide } from './lib.js'
import { part, speed } from './large.js'

const COLOUR = { linear: '--s1', xgboost: '--s2', forest: '--s3', tabicl: '--s4', ridge: '--s1', arima: '--s1', prophet: '--s2', lstm: '--s3', chronos: '--s4' }
const colour = (m) => `var(${COLOUR[m] ?? '--rest'})`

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
  $('#liga').append(el('div', {}, el('div', {}, el('h2', { textContent: 'LIGA DE MODELOS' }), el('p', { textContent: 'Trece modelos responden cada día ocho preguntas sobre mañana en Madrid: el tiempo, los avisos de cada distrito, qué parkings se llenarán. Quien falla menos mete gol.' }), el('p', {}, el('span', { className: 'go', textContent: 'Ver la jornada' }))),
    el('table', {}, el('tbody', {}, s.table.slice(0, 5).map((r, i) => el('tr', {}, [i + 1, L.teams[r.team], r.points].map((v) => el('td', { textContent: v }))))))))
}

const get = (u) => fetch(u).then((r) => (r.ok ? r.json() : Promise.reject(new Error(u))))
Promise.all([get('data/results.json'), get('data/second.json')]).then(([d, more]) => {
  const bonus = d.rules.filter((r) => r.group === 'bonus'), tasks = { ...d.labels.tasks, ...more.labels.tasks }
  exam({ rules: [...d.rules.filter((r) => r.group === 'rules'), ...more.rules, ...bonus], labels: { ...d.labels, tasks } })
  models(d); lab(d); rowsChart(d); series(d)
  for (const id of ['images', 'texts', 'big']) part(more, id)
  speed(more)
  map(d); groups(d); errors(d); beyond(d)
  $('#method').append(...COPY.method.map((t) => el('p', { textContent: t })))
}).catch((e) => { $('#lead').textContent = 'No se han podido cargar los resultados. Prueba a recargar la página.'; console.error(e) })
get('data/league.json').then(liga).catch(() => $('#liga').remove())

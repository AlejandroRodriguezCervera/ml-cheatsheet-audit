import { COPY } from './copy.js'
import { $, el, exam, head, hint, num, svg, use, wide } from '../lib.js'

use(COPY)
const COLOUR = {
  images: { resnet18: '--s1', xgboost: '--s2', cnn: '--s3', dinov2: '--s4' },
  texts: { tfidf: '--s1', frozen: '--s2', bayes: '--s3', finetuned: '--s4' },
  big: { sgd: '--s1', xgboost: '--s2', mlp: '--s3', lightgbm: '--s4' },
}

/** Average points of each model as the training sample grows. */
function lines(d, id) {
  const c = d[id], names = d.labels.models, main = Object.keys(COLOUR[id]).filter((m) => c.models[m])
  const colour = (m) => (COLOUR[id][m] ? `var(${COLOUR[id][m]})` : 'var(--rest)')
  const W = wide() ? 1000 : 420, H = wide() ? 420 : 380, L = 38, R = wide() ? 230 : 128, B = 48
  const value = (m, i) => c.models[m][i][0]
  const all = Object.keys(c.models).flatMap((m) => c.rows.map((_, i) => value(m, i))), y0 = Math.max(0, Math.floor(Math.min(...all) * 5) / 5)
  const lx = c.rows.map(Math.log), x = (i) => L + 10 + ((lx[i] - lx[0]) / (lx.at(-1) - lx[0])) * (W - L - R - 10), y = (v) => 10 + ((1 - Math.max(y0, v)) / (1 - y0)) * (H - B - 10)
  const g = svg('svg', { viewBox: `0 0 ${W} ${H}`, role: 'img', 'aria-label': COPY.sections[id].title })
  for (let v = y0; v <= 1.001; v += 0.2) g.append(svg('line', { x1: L, x2: W - R, y1: y(v), y2: y(v), stroke: 'var(--line)' }), svg('text', { x: L - 6, y: y(v) + 5, 'text-anchor': 'end' }, num(v * 100)))
  c.rows.forEach((r, i) => g.append(svg('text', { x: x(i), y: H - 24, 'text-anchor': i === 0 ? 'start' : i === c.rows.length - 1 ? 'end' : 'middle' }, num(r))))
  g.append(svg('text', { x: (L + W - R) / 2, y: H - 4, 'text-anchor': 'middle' }, COPY.axis[id]))
  for (const m of Object.keys(c.models).sort((a, b) => main.includes(a) - main.includes(b))) {
    g.append(svg('path', { d: c.rows.map((_, i) => `${i ? 'L' : 'M'}${x(i)} ${y(value(m, i))}`).join(''), fill: 'none', stroke: colour(m), 'stroke-width': main.includes(m) ? 3 : 2, 'stroke-linejoin': 'round' }))
    c.rows.forEach((_, i) => g.append(svg('circle', { cx: x(i), cy: y(value(m, i)), r: main.includes(m) ? 5 : 3.5, fill: colour(m), stroke: '#fff', 'stroke-width': 1.5 })))
  }
  const ends = main.map((m) => [m, y(value(m, c.rows.length - 1))]).sort((a, b) => a[1] - b[1])
  ends.forEach((e, i) => { e[2] = i ? Math.max(e[1], ends[i - 1][2] + 19) : e[1] })
  for (const [m, at, to] of ends) g.append(svg('path', { d: `M${W - R + 7} ${at}L${W - R + 15} ${to}`, stroke: colour(m), 'stroke-width': 2 }), svg('text', { x: W - R + 19, y: to + 5, class: 'k' }, wide() ? names[m] : COPY.short[m] ?? names[m]))
  c.rows.forEach((r, i) => {
    const left = i ? (x(i) + x(i - 1)) / 2 : L, right = i < lx.length - 1 ? (x(i) + x(i + 1)) / 2 : W - R
    const text = Object.keys(c.models).sort((a, b) => value(b, i) - value(a, i)).map((m) => `${names[m]}: ${num(value(m, i) * 100)}`).join('\n')
    g.append(hint(svg('rect', { x: left, y: 0, width: right - left, height: H - B, fill: 'transparent', tabindex: 0 }), `${num(r)} ${COPY.noun[id]}\n${text}`))
  })
  const rest = Object.keys(c.models).filter((m) => !main.includes(m)).map((m) => names[m])
  return [el('div', { className: 'lg' }, main.map((m) => el('span', {}, el('i', { style: `background:${colour(m)}` }), names[m])), rest.length ? el('span', {}, el('i', { style: 'background:var(--rest)' }), rest.join(' y ')) : null), g]
}

/** One row per dataset, one column per model, at the largest size. */
function table(d, id) {
  const c = d[id], names = d.labels.models, last = c.rows.length - 1
  const order = Object.keys(c.models).sort((a, b) => c.models[b][last][0] - c.models[a][last][0])
  const rows = Object.entries(c.tasks).sort((a, b) => d.labels.tasks[a[0]].localeCompare(d.labels.tasks[b[0]], 'es'))
  const body = rows.map(([t, v]) => {
    const top = Math.max(...order.map((m) => v.scores[m] ?? -9))
    const cell = (m) => (v.scores[m] == null ? '–' : num(Math.max(-0.99, v.scores[m]) * 100))
    const picture = id === 'images' ? el('img', { src: `img/${t}.jpg`, width: 48, height: 48, alt: '', loading: 'lazy' }) : null
    return el('tr', {}, el('td', {}, el('span', { className: 'what' }, picture, el('span', {}, d.labels.tasks[t], el('small', { textContent: d.labels.sources[t].from })))),
      order.map((m) => el('td', { className: v.scores[m] === top ? 'best' : '', textContent: cell(m) })))
  })
  return el('div', { className: 'scroll' }, el('table', { className: 't' }, el('thead', {}, el('tr', {}, [COPY.first[id], ...order.map((m) => names[m])].map((h) => el('th', { textContent: h, scope: 'col' })))), el('tbody', {}, body)))
}

function part(d, id) {
  head(id).append(...lines(d, id), el('p', { className: 'src', textContent: COPY.scale[id], style: 'max-width:80ch;margin:28px 0 8px' }), table(d, id))
}

/** Seconds of both libraries on every table, joined by a line. */
function speed(d) {
  const S = Object.entries(d.speed.seconds).sort((a, b) => b[1].xgboost / b[1].lightgbm - a[1].xgboost / a[1].lightgbm)
  const top = Math.max(...S.flatMap(([, v]) => [v.xgboost, v.lightgbm])), step = [1, 2, 5, 10, 20, 50].find((q) => top / q <= 6) ?? 100
  const W = wide() ? 1000 : 420, L = wide() ? 370 : 8, R = 20, h = wide() ? 38 : 56, H = S.length * h + 40, x = (v) => L + (v / (Math.ceil(top / step) * step)) * (W - L - R)
  const g = svg('svg', { viewBox: `0 0 ${W} ${H}`, role: 'img', 'aria-label': COPY.sections.speed.title })
  for (let t = 0; t <= Math.ceil(top / step) * step; t += step) g.append(svg('line', { x1: x(t), x2: x(t), y1: 0, y2: H - 30, stroke: 'var(--line)' }), svg('text', { x: x(t), y: H - 8, 'text-anchor': 'middle' }, `${num(t)} s`))
  S.forEach(([t, v], i) => {
    const y = i * h + (wide() ? 20 : 38), a = v.lightgbm, b = v.xgboost
    const row = hint(svg('g', { tabindex: 0 }), `${d.labels.tasks[t]}\nLightGBM: ${num(a, 1)} s\nXGBoost: ${num(b, 1)} s`)
    row.append(svg('rect', { x: 0, y: i * h, width: W, height: h, fill: 'transparent' }), svg('text', { x: 0, y: wide() ? y + 5 : y - 18, class: 'k' }, d.labels.tasks[t]),
      svg('line', { x1: x(a), x2: x(b), y1: y, y2: y, stroke: 'var(--axis)', 'stroke-width': 3 }),
      svg('circle', { cx: x(b), cy: y, r: 7, fill: 'var(--s2)', stroke: '#fff', 'stroke-width': 2 }), svg('circle', { cx: x(a), cy: y, r: 7, fill: 'var(--s4)', stroke: '#fff', 'stroke-width': 2 }))
    g.append(row)
  })
  head('speed').append(el('div', { className: 'lg' }, el('span', {}, el('i', { style: 'background:var(--s4)' }), 'LightGBM'), el('span', {}, el('i', { style: 'background:var(--s2)' }), 'XGBoost')), g)
}

fetch('../data/second.json').then((r) => (r.ok ? r.json() : Promise.reject(new Error(r.status)))).then((d) => {
  exam(d)
  for (const id of ['images', 'texts', 'big']) part(d, id)
  speed(d)
  $('#method').append(...COPY.method.map((t) => el('p', { textContent: t })))
  const seen = {}
  for (const s of Object.values(d.labels.sources)) seen[s.from] = s.licence
  $('#credits').textContent = `Origen y licencia de los datos: ${Object.entries(seen).map(([k, v]) => `${k} (${v})`).join(', ')}.`
}).catch((e) => { $('#lead').textContent = 'No se han podido cargar los resultados. Prueba a recargar la página.'; console.error(e) })

/** Pieces shared by the sections of the page. */
import { COPY } from './copy.js'

export const $ = (s) => document.querySelector(s)
export const el = (tag, props = {}, ...kids) => {
  const n = Object.assign(document.createElement(tag), props)
  n.append(...kids.flat().filter((k) => k != null))
  return n
}
export const svg = (tag, attrs = {}, ...kids) => {
  const n = document.createElementNS('http://www.w3.org/2000/svg', tag)
  for (const k in attrs) n.setAttribute(k, attrs[k])
  n.append(...kids.flat())
  return n
}
export const num = (v, d = 0) => v.toLocaleString('es-ES', { minimumFractionDigits: d, maximumFractionDigits: d })
export const signed = (v, d = 0) => (Math.abs(v) < 0.5 / 10 ** d ? '' : v > 0 ? '+' : '−') + num(Math.abs(v), d)
export const wide = () => innerWidth > 760

const tip = $('#tip')
export function hint(node, text) {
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
export const mark = (v) => svg('svg', { class: 'mark', viewBox: '0 0 100 100', 'aria-hidden': true }, STROKES[v].map((d) => svg('path', { d, pathLength: 1 })))

export function strip(rule, labels) {
  const c = COPY.rules[rule.id], W = 460, H = 118, mid = 62
  const logs = rule.unit === 'series' || rule.unit === 'short'
  const values = Object.entries(rule.differences)
  const cap = logs ? 0.7 : rule.unit === 'speed' ? 1.4 : rule.unit === 'synthetic' ? 1.5 : 0.6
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

export const link = (s) => el('a', { href: s.url, textContent: s.text, rel: 'noopener' })
export function origin(sources) {
  if (!sources) return el('p', { className: 'src', textContent: COPY.own })
  const items = sources.flatMap((s, i) => [i ? ' · ' : null, link(s), s.caveat ? ` (${s.caveat})` : null])
  return el('p', { className: 'src' }, sources.length > 1 ? 'Fuentes: ' : 'Fuente: ', items)
}

export function question(rule, i, labels) {
  const c = COPY.rules[rule.id]
  const q = el('li', { className: 'q' }, mark(rule.verdict),
    el('div', {}, el('h3', {}, i == null ? null : el('b', { textContent: `${i + 1}.` }), rule.regla), el('p', { className: 'note', textContent: `${COPY.verdict[rule.verdict]} ${c.note}` }), origin(c.sources)),
    el('div', { className: 'strip' }, strip(rule, labels)))
  return q
}

export function exam(d) {
  const rules = d.rules.filter((r) => r.group === 'rules'), good = rules.filter((r) => r.verdict === 'confirmed').length
  $('#lead').textContent = COPY.lead
  $('#exam').append(...rules.flatMap((r, i) => {
    const theme = COPY.themes[r.id]
    return [theme ? el('li', { className: 'theme' }, el('h2', { className: 'hand', textContent: theme })) : null, question(r, i, d.labels)].filter(Boolean)
  }))
  $('#extra').append(...d.rules.filter((r) => r.group === 'bonus').map((r) => question(r, null, d.labels)))
  $('#key').textContent = COPY.key
  const g = $('#grade'), points = (10 * good) / rules.length, grade = num(points, points % 1 ? 1 : 0)
  g.setAttribute('aria-label', `Nota: ${grade} sobre 10`)
  g.append(svg('svg', { viewBox: '0 0 270 220' }, svg('path', { pathLength: 1, d: 'M150 18 C60 10 14 70 24 124 C36 190 130 212 198 184 C262 156 262 74 206 38 C170 16 110 18 78 38' }),
    svg('text', { x: grade.length > 1 ? 104 : 118, y: 150, 'text-anchor': 'middle', style: `font-size:${grade.length > 1 ? 92 : 130}px` }, grade), svg('text', { x: grade.length > 1 ? 176 : 158, y: 152, style: `font-size:${grade.length > 1 ? 34 : 44}px` }, '/10')))
  const seen = new IntersectionObserver((es) => es.forEach((e) => { if (e.isIntersecting) { e.target.classList.add('on'); seen.unobserve(e.target) } }), { threshold: 0.35 })
  document.querySelectorAll('.q, #grade').forEach((n) => seen.observe(n))
}

// ---------------------------------------------------------------- shared charts

/** Horizontal dot with interval; optional hollow dot for a second value. */
export function ranges(rows, { x0, x1, ticks, fmt, zero, zeroLabel }) {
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

export function head(id) {
  const c = COPY.sections[id]
  $(`#s-${id} h2`).textContent = c.title
  $(`#s-${id} .say`).textContent = c.text
  return $(`#s-${id} .viz`)
}
export function chips(items, current, pick) {
  const box = el('div', { className: 'chips' })
  const draw = (now) => box.replaceChildren(...items.map(([id, text]) => {
    const b = el('button', { textContent: text, onclick: () => { draw(id); pick(id) } })
    b.setAttribute('aria-pressed', id === now)
    return b
  }))
  draw(current)
  return box
}

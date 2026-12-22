const $ = (s) => document.querySelector(s)
const el = (tag, props = {}, ...kids) => {
  const n = Object.assign(document.createElement(tag), props)
  for (const k of kids.flat()) if (k != null) n.append(k)
  return n
}
const svg = (tag, attrs, text) => {
  const n = document.createElementNS('http://www.w3.org/2000/svg', tag)
  for (const k in attrs) n.setAttribute(k, attrs[k])
  if (text != null) n.textContent = text
  return n
}
const num = (v, d = 0) => v.toLocaleString('es-ES', { minimumFractionDigits: d, maximumFractionDigits: d })
const day = (iso) => {
  const d = new Date(iso + 'T12:00')
  return d.toLocaleDateString('es-ES', { weekday: 'short', day: 'numeric', month: 'short' }).replace(',', '')
}
const UNITS = {
  parked_noon: ['% de plazas ocupadas', 1, 0], parked_night: ['% de plazas ocupadas', 1, 0], complaints: ['avisos', 1, 0],
  complaints_furniture: ['avisos', 1, 0], complaints_bins: ['avisos', 1, 0], temperature: ['°C', 1, 1], wind_speed: ['m/s', 1, 1],
}
let data, season, matchday, stadium = 'complaints', star = 'chronos'

const live = () => data.seasons.some((s) => s.phase === 'live' && s.table.some((r) => r.played))
function banner() {
  const s = data.seasons[season]
  return s.phase === 'live'
    ? el('p', { className: 'band live', textContent: `TEMPORADA ${s.number} · EN DIRECTO` })
    : el('p', { className: 'band', textContent: 'PRETEMPORADA · jugada a toro pasado' })
}
function seasonTabs() {
  if (data.seasons.length < 2) return null
  return el('div', { className: 'tabs' }, data.seasons.map((s, i) => {
    const b = el('button', { textContent: s.phase === 'live' ? `Temporada ${s.number}` : 'Pretemporada', onclick: () => { season = i; matchday = null; show() } })
    b.setAttribute('aria-pressed', i === season)
    return b
  }))
}

function standings() {
  const s = data.seasons[season], rows = s.table
  const head = ['', 'Equipo', 'PJ', 'G', 'E', 'P', 'GF', 'GC', 'Pt']
  const widths = [3, 14, 3, 3, 3, 3, 3, 4, 4]
  const t = el('table', {}, el('colgroup', {}, widths.map((w) => { const c = el('col'); c.style.width = w + 'ch'; return c })),
    el('thead', {}, el('tr', {}, head.map((h, i) => el('th', { textContent: h, className: i === 1 ? 'n' : '', scope: 'col' })))),
    el('tbody', {}, rows.map((r, i) => el('tr', { className: i === 0 ? 'lead' : i < 4 ? 'top' : i > 8 ? 'low' : '' },
      [i + 1, data.teams[r.team], r.played, r.won, r.drawn, r.lost, r.gf, r.ga, r.points].map((v, j) => el('td', { textContent: v, className: j === 1 ? 'n' : '' }))))))
  const played = s.days.filter((d) => d.played).length
  const lead = rows[0], out = [el('h1', { textContent: 'LIGA DE MODELOS' }), banner(), seasonTabs(), t]
  out.push(el('h2', { textContent: played ? `Tras ${played} de ${data.matchdays} jornadas` : 'La primera jornada se juega pronto' }))
  if (played) out.push(el('p', {}, `Manda ${data.teams[lead.team]} con ${lead.points} puntos. `, el('span', { className: 'y', textContent: 'Líder' }), ', ', el('span', { className: 'c', textContent: 'Champions' }), ' y ', el('span', { className: 'r', textContent: 'descenso' }), '.'))
  return out
}

function results() {
  const s = data.seasons[season]
  matchday ??= Math.max(0, s.days.findLastIndex((d) => d.played))
  const d = s.days[matchday], out = [el('h1', { textContent: `JORNADA ${d.day}` }), banner(), seasonTabs(), el('h2', { textContent: `Predicciones para el ${day(d.date)}` })]
  if (!d.played) out.push(el('p', { textContent: 'Aún no se sabe qué pasó ese día. El marcador se abre cuando lleguen los datos.' }))
  for (const m of d.matches) {
    const h = m.home_goals?.length, a = m.away_goals?.length
    const detail = el('div', { className: 'goals', hidden: true })
    if (d.played) for (const [team, g] of [[m.home, m.home_goals], [m.away, m.away_goals]])
      detail.append(el('div', { textContent: `${data.teams[team]}: ${g.map((x) => data.stadiums[x].label).join(', ') || 'sin goles'}` }))
    const b = el('button', { className: 'match', onclick: () => { detail.hidden = !detail.hidden; b.setAttribute('aria-expanded', !detail.hidden) } },
      el('span', { textContent: data.teams[m.home], className: h > a ? 'won' : '' }), el('span', { textContent: d.played ? `${h} - ${a}` : 'v' }), el('span', { textContent: data.teams[m.away], className: a > h ? 'won' : '' }))
    b.setAttribute('aria-expanded', false)
    out.push(b, detail)
  }
  const move = (k, text) => el('button', { textContent: text, disabled: !s.days[matchday + k], onclick: () => { matchday += k; show() } })
  out.push(el('div', { className: 'pn' }, move(-1, '< Anterior'), move(1, 'Siguiente >')))
  if (d.played) out.push(el('p', { textContent: 'Pulsa un partido para ver los goles.' }))
  return out
}

function chart() {
  const s = data.stadiums[stadium], [unit, k, dec] = UNITS[stadium]
  const from = s.forecasts[star]?.[0]?.[0] ?? s.actual[0][0]
  const actual = s.actual.filter((p) => p[0] >= from), mine = s.forecasts[star] ?? []
  const days = [...new Set([...actual, ...mine].map((p) => p[0]))].sort()
  const all = [...actual, ...mine].map((p) => p[1] * k), top = Math.max(...all) * 1.08, low = Math.min(0, ...all)
  const W = 640, H = 260, L = 76, B = 32, x = (d) => L + ((days.indexOf(d) + 0.5) / days.length) * (W - L), y = (v) => 12 + (1 - (v * k - low) / (top - low)) * (H - B - 12)
  const g = svg('svg', { viewBox: `0 0 ${W} ${H}`, role: 'img', 'aria-label': `${s.label}: valor real y predicción de ${data.teams[star]}` })
  const rough = (top - low) / 3, mag = 10 ** Math.floor(Math.log10(rough)), step = [1, 2, 5, 10].map((m) => m * mag).find((m) => m >= rough)
  for (let v = Math.ceil(low / step) * step; v <= top; v += step) {
    g.append(svg('line', { x1: L, x2: W, y1: y(v / k), y2: y(v / k), stroke: '#444' }), svg('text', { x: L - 8, y: y(v / k) + 9, 'text-anchor': 'end' }, num(v, dec)))
  }
  const w = (W - L) / days.length
  for (const [d, v] of actual) g.append(svg('rect', { x: x(d) - w / 2 + 1.5, width: w - 3, y: y(v), height: Math.max(1, y(low / k) - y(v)), fill: '#0000d8', stroke: '#5c5cff' }))
  g.append(svg('path', { d: mine.map((p, i) => `${i ? 'H' : 'M'}${x(p[0]) - w / 2}${i ? '' : ' ' + y(p[1])}${i ? `V${y(p[1])}` : ''}`).join('') + `h${w}`, fill: 'none', stroke: '#ffff00', 'stroke-width': 4 }))
  g.append(svg('text', { x: L, y: H - 4 }, day(days[0])), svg('text', { x: W, y: H - 4, 'text-anchor': 'end' }, day(days.at(-1))))
  return [g, el('p', {}, el('span', { textContent: '■ ', style: 'color:#5c5cff' }), `Real en ${unit}  `, el('span', { className: 'y', textContent: '■ ' }), data.teams[star])]
}

function tomorrow() {
  const s = data.stadiums[stadium], [unit, k, dec] = UNITS[stadium]
  const last = Object.values(s.forecasts).flat().map((p) => p[0]).sort().at(-1)
  const tabs = el('div', { className: 'tabs' }, Object.entries(data.stadiums).map(([id, q]) => {
    const b = el('button', { textContent: q.label, onclick: () => { stadium = id; show() } })
    b.setAttribute('aria-pressed', id === stadium)
    return b
  }))
  const known = s.actual.find((p) => p[0] === last)
  const list = Object.keys(data.teams).map((t) => [t, s.forecasts[t]?.find((p) => p[0] === last)?.[1]]).filter((r) => r[1] != null).sort((a, b) => b[1] - a[1])
  return [el('h1', { textContent: 'QUÉ DICEN' }), el('h2', { textContent: `${s.label}, ${day(last)}${known ? `: fue ${num(known[1] * k, dec)}` : ''} (${unit})` }), tabs,
    el('ul', { className: 'two' }, list.map(([t, v]) => {
      const b = el('button', { textContent: data.teams[t], onclick: () => { star = t; show() } })
      b.setAttribute('aria-pressed', t === star)
      return el('li', {}, b, el('span', { textContent: num(v * k, dec) }))
    })), ...chart()]
}

const rules = () => [el('h1', { textContent: 'REGLAMENTO' }),
  ...[['y', 'Cada mañana 12 modelos predicen el día siguiente con datos hasta ayer.'],
    ['c', `Hay ${Object.keys(data.stadiums).length} estadios: ${Object.values(data.stadiums).map((s) => s.label).join(', ')}.`],
    ['y', 'En cada estadio marca gol quien falla menos que su rival. Si la diferencia es menor del 5 %, nadie marca.'],
    ['c', 'Ganar da 3 puntos y empatar 1. Todos contra todos, ida y vuelta: 22 días.'],
    ['y', '«Semana pasada» repite el dato de hace 7 días. Quien quede por debajo tiene un problema.'],
    ['c', '«Combinado» es la mediana de los otros once.'],
    ['r', 'La pretemporada se calculó después de los hechos, aunque sin mirar el futuro. La temporada se predice antes y queda fechada en GitHub.'],
  ].map(([c, t]) => el('p', { className: c, textContent: t })),
  el('p', { textContent: 'Datos: Ayuntamiento de Madrid y EMT.' })]

const PAGES = { 201: standings, 202: results, 203: tomorrow, 205: rules }
function show() {
  const n = PAGES[location.hash.slice(1)] ? location.hash.slice(1) : '201'
  $('#num').textContent = 'P' + n
  $('#page').replaceChildren(...PAGES[n]().filter(Boolean))
  document.querySelectorAll('#keys a').forEach((a) => (a.hash === '#' + n ? a.setAttribute('aria-current', 'page') : a.removeAttribute('aria-current')))
}
const tick = () => {
  const d = new Date()
  $('#clock').textContent = d.toLocaleDateString('es-ES', { weekday: 'short', day: '2-digit', month: 'short' }).replace(/[.,]/g, '') + ' ' + d.toLocaleTimeString('es-ES')
}
tick()
setInterval(tick, 1000)
$('#go').addEventListener('input', (e) => { if (PAGES[e.target.value]) { location.hash = e.target.value; e.target.value = ''; e.target.blur() } })
fetch('../data/league.json').then((r) => (r.ok ? r.json() : Promise.reject(r.status))).then((d) => {
  data = d
  season = live() ? data.seasons.length - 1 : 0
  addEventListener('hashchange', () => { show(); scrollTo(0, 0) })
  show()
}).catch(() => { $('#page').textContent = 'Página no disponible. Prueba a recargar.' })

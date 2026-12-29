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
let data, season, matchday, stadium = 'lots', place = null, star = 'chronos'

const ids = () => Object.keys(data.teams)
const some = (s) => s.days.some((d) => d.played)
const band = (text, on) => el('p', { className: on ? 'band live' : 'band', textContent: text })
/** The red band means the answers were computed after the fact; the green one, that they were published before. */
function banner(d) {
  const s = data.seasons[season], name = s.number ? `TEMPORADA ${s.number}` : 'PRETEMPORADA'
  if (d) return band(d.simulated ? `${name} · jornada simulada` : `${name} · EN DIRECTO`, !d.simulated)
  const fake = s.days.filter((q) => q.simulated).length, first = s.days.find((q) => !q.simulated)
  if (!first) return band(`${name} · simulada`, false)
  return band(fake ? `${name} · EN DIRECTO desde la ${first.day}` : `${name} · EN DIRECTO`, true)
}
function pick(items, current, set) {
  return el('div', { className: 'tabs' }, items.map(([id, text]) => {
    const b = el('button', { textContent: text, onclick: () => { set(id); show() } })
    b.setAttribute('aria-pressed', id === current)
    return b
  }))
}
const seasonTabs = () => data.seasons.length < 2 ? null
  : pick(data.seasons.map((s, i) => [i, s.number ? `Temporada ${s.number}` : 'Pretemporada']), season, (i) => { season = i; matchday = null })

function standings() {
  const s = data.seasons[season], rows = s.table
  const head = ['', 'Equipo', 'PJ', 'G', 'E', 'P', 'Dif', 'Pt']
  const widths = [3, 14, 4, 4, 3, 4, 4, 4]
  const t = el('table', {}, el('colgroup', {}, widths.map((w) => { const c = el('col'); c.style.width = w + 'ch'; return c })),
    el('thead', {}, el('tr', {}, head.map((h, i) => el('th', { textContent: h, className: i === 1 ? 'n' : '', scope: 'col' })))),
    el('tbody', {}, rows.map((r, i) => el('tr', { className: i === 0 ? 'lead' : i < 4 ? 'top' : i > rows.length - 4 ? 'low' : '' },
      [i + 1, data.teams[r.team], r.played, r.won, r.drawn, r.lost, r.gf - r.ga, r.points].map((v, j) => el('td', { textContent: String(v).replace('-', '−'), className: j === 1 ? 'n' : '' }))))))
  const played = s.days.filter((d) => d.played).length, fake = s.days.filter((d) => d.simulated).length
  const lead = rows[0], out = [el('h1', { textContent: 'LIGA DE MODELOS' }), banner(), seasonTabs(), t]
  out.push(el('h2', { textContent: played ? `Tras ${played} de ${data.matchdays} jornadas` : 'La primera jornada se juega pronto' }))
  if (played) out.push(el('p', {}, `Manda ${data.teams[lead.team]} con ${lead.points} puntos. `, el('span', { className: 'y', textContent: 'Líder' }), ', ', el('span', { className: 'c', textContent: 'Champions' }), ' y ', el('span', { className: 'r', textContent: 'descenso' }), '.'))
  if (s.number && fake) out.push(el('p', { className: 'r', textContent: `Las jornadas 1 a ${fake} son una simulación hecha después.` }))
  return out
}

function results() {
  const s = data.seasons[season]
  matchday ??= Math.max(0, s.days.findLastIndex((d) => d.played))
  const d = s.days[matchday], rest = ids().find((t) => !d.matches.some((m) => m.home === t || m.away === t))
  const out = [el('h1', { textContent: `JORNADA ${d.day}` }), banner(d), seasonTabs(), el('h2', { textContent: `Predicciones para el ${day(d.date)}` })]
  if (!d.played) out.push(el('p', { textContent: 'Aún no se sabe qué pasó ese día. El marcador se abre cuando lleguen los datos.' }))
  for (const m of d.matches) {
    const h = m.home_goals?.length, a = m.away_goals?.length, detail = el('div', { className: 'goals', hidden: true })
    if (d.played) for (const [team, g] of [[m.home, m.home_goals], [m.away, m.away_goals]])
      detail.append(el('div', { textContent: `${data.teams[team]}: ${g.map((x) => data.stadiums[x].label).join(', ') || 'sin goles'}` }))
    const b = el('button', { className: 'match', disabled: !d.played, onclick: () => { detail.hidden = !detail.hidden; b.setAttribute('aria-expanded', !detail.hidden) } },
      el('span', { textContent: data.teams[m.home], className: h > a ? 'won' : '' }), el('span', { textContent: d.played ? `${h} - ${a}` : 'v' }), el('span', { textContent: data.teams[m.away], className: a > h ? 'won' : '' }))
    b.setAttribute('aria-expanded', false)
    out.push(b, detail)
  }
  if (rest) out.push(el('p', { className: 'g', textContent: `Descansa: ${data.teams[rest]}` }))
  const move = (k, text) => el('button', { textContent: text, disabled: !s.days[matchday + k], onclick: () => { matchday += k; show() } })
  out.push(el('div', { className: 'pn' }, move(-1, '< Anterior'), move(1, 'Siguiente >')))
  if (d.played) out.push(el('p', { textContent: 'Pulsa un partido para ver los goles.' }))
  return out
}

/** What is on screen in page 203: one place of one stadium. */
function view() {
  const s = data.stadiums[stadium], p = s.places[place] ?? Object.values(s.places)[0]
  const dec = s.kind === 'yesno' ? 0 : Math.max(...p.actual) > 25 ? 0 : 1
  return { s, p, dec, name: Object.keys(s.places).length > 1 ? `${s.label}, ${p.label}` : s.label }
}

function chart() {
  const { s, p, dec, name } = view(), unit = s.unit
  const pairs = (v) => v.map((q, i) => [data.dates[i], q]).filter((q) => q[1] != null)
  const actual = pairs(p.actual), mine = pairs(p.said[ids().indexOf(star)]), days = data.dates
  if (!mine.length) return [el('p', { textContent: 'Este estadio está cerrado: falta el dato de cada día.' })]
  const all = [...actual, ...mine].map((q) => q[1]), top = s.kind === 'yesno' ? 100 : Math.max(...all) * 1.08, low = Math.min(0, ...all)
  const W = 640, H = 260, L = 76, B = 32, x = (d) => L + ((days.indexOf(d) + 0.5) / days.length) * (W - L), y = (v) => 12 + (1 - (v - low) / (top - low)) * (H - B - 12)
  const g = svg('svg', { viewBox: `0 0 ${W} ${H}`, role: 'img', 'aria-label': `${name}: valor real y predicción de ${data.teams[star]}` })
  const rough = (top - low) / 3, mag = 10 ** Math.floor(Math.log10(rough)), step = [1, 2, 5, 10].map((m) => m * mag).find((m) => m >= rough)
  for (let v = Math.ceil(low / step) * step; v <= top; v += step) {
    g.append(svg('line', { x1: L, x2: W, y1: y(v), y2: y(v), stroke: '#444' }), svg('text', { x: L - 8, y: y(v) + 9, 'text-anchor': 'end' }, num(v, dec)))
  }
  const w = (W - L) / days.length
  for (const [d, v] of actual) g.append(svg('rect', { x: x(d) - w / 2 + 1.5, width: w - 3, y: y(v), height: Math.max(1, y(low) - y(v)), fill: '#0000d8', stroke: '#5c5cff' }))
  g.append(svg('path', { d: mine.map((p, i) => `${i ? 'H' : 'M'}${x(p[0]) - w / 2}${i ? '' : ' ' + y(p[1])}${i ? `V${y(p[1])}` : ''}`).join('') + `h${w}`, fill: 'none', stroke: '#ffff00', 'stroke-width': 4 }))
  g.append(svg('text', { x: L, y: H - 4 }, day(days[0])), svg('text', { x: W, y: H - 4, 'text-anchor': 'end' }, day(days.at(-1))))
  return [g, el('p', {}, el('span', { textContent: '■ ', style: 'color:#5c5cff' }), s.kind === 'yesno' ? 'Ocurrió  ' : `Real, ${unit}  `, el('span', { className: 'y', textContent: '■ ' }), data.teams[star])]
}

function tomorrow() {
  const { s, p, dec, name } = view(), last = data.dates.length - 1, known = p.actual[last]
  const tabs = pick(Object.entries(data.stadiums).map(([id, q]) => [id, q.label]), stadium, (id) => { stadium = id; place = null })
  const spots = Object.entries(s.places), choose = el('select', { ariaLabel: 'Lugar' }, spots.map(([id, q]) => el('option', { value: id, textContent: q.label, selected: q === p })))
  choose.onchange = () => { place = choose.value; show() }
  const list = ids().map((t, i) => [t, p.said[i][last]]).filter((r) => r[1] != null).sort((a, b) => b[1] - a[1])
  const fact = known == null ? '' : `: ${s.kind === 'yesno' ? (known ? 'sí' : 'no') : num(known, dec)}`
  return [el('h1', { textContent: 'QUÉ DICEN' }), tabs, spots.length > 1 ? el('p', {}, 'Lugar: ', choose) : null,
    el('h2', { textContent: `${name}, ${day(data.dates[last])}${fact}` }), el('p', { className: 'g', textContent: `En ${s.unit}` }),
    el('ul', { className: 'two' }, list.map(([t, v]) => {
      const b = el('button', { textContent: data.teams[t], onclick: () => { star = t; show() } })
      b.setAttribute('aria-pressed', t === star)
      return el('li', {}, b, el('span', { textContent: num(v, dec) }))
    })), ...chart()]
}

const rules = () => {
  const kind = (k) => Object.values(data.stadiums).filter((s) => s.kind === k).map((s) => s.label).join(', ')
  return [el('h1', { textContent: 'REGLAMENTO' }),
    ...[['y', `Cada mañana ${ids().length} modelos responden ${Object.keys(data.stadiums).length} preguntas sobre el día siguiente, con datos hasta ayer. Cada pregunta es un estadio.`],
      ['c', `Un número: ${kind('number')}.`],
      ['c', `Una tabla, lugar por lugar: ${kind('table')}.`],
      ['c', `Sí o no, con su probabilidad: ${kind('yesno')}`],
      ['y', 'En cada estadio marca gol quien falla menos que su rival. Si la diferencia es menor del 5 %, nadie marca.'],
      ['c', `Cada día se juega un partido por equipo y uno descansa. En las ${data.matchdays} jornadas todos se enfrentan dos veces. Ganar da 3 puntos y empatar 1.`],
      ['y', 'Quien puede usar los festivos los conoce: Prophet, Chronos-3, Lineal, Random Forest, XGBoost y TabICL.'],
      ['c', '«Semana pasada» repite el dato de hace 7 días. «Combinado» es la mediana de los otros doce.'],
      ['r', 'La pretemporada y las 6 primeras jornadas de la temporada 1 son una simulación: se calcularon el 29 de diciembre, cuando la liga pasó de siete series a este formato. Cada modelo solo vio los datos de antes de cada jornada. Desde la 7 se predice antes y queda fechado en GitHub.'],
    ].map(([c, t]) => el('p', { className: c, textContent: t })),
    el('p', { textContent: 'Datos: Ayuntamiento de Madrid y EMT.' })]
}

const REPO = 'AlejandroRodriguezCervera/ml-cheatsheet-audit', ISSUE = `https://github.com/${REPO}/issues/new?template=`
let wanted
/** Candidates are the issues that have been given the label by hand, so nothing reaches this page unread. */
function signings() {
  const s = data.seasons.at(-1), first = new Date(s.days[0].date + 'T12:00')
  first.setDate(first.getDate() + data.matchdays - (s.days[0].day - 1))
  const list = el('div'), link = (page, text, note) => el('p', {}, el('a', { className: 'key', href: ISSUE + page, textContent: text }), el('br'), note)
  const fill = () => list.replaceChildren(...(wanted.length ? wanted.map((q) => el('a', { className: 'cand', href: q.html_url },
    el('span', { textContent: q.title.replace(/^(Fichaje|Mi modelo):\s*/i, '') }), el('span', { textContent: `${q.reactions?.['+1'] ?? 0} votos` })))
    : [el('p', { textContent: 'Aún no hay ninguno. El primero puede ser el tuyo.' })]))
  if (wanted) fill()
  else fetch(`https://api.github.com/repos/${REPO}/issues?labels=candidato&state=open&per_page=50`).then((r) => (r.ok ? r.json() : Promise.reject(r.status)))
    .then((q) => { wanted = q.sort((a, b) => b.reactions['+1'] - a.reactions['+1']).slice(0, 10); fill() })
    .catch(() => list.replaceChildren(el('p', {}, el('a', { href: `https://github.com/${REPO}/issues?q=label%3Acandidato`, textContent: 'Ver los candidatos en GitHub' }))))
  return [el('h1', { textContent: 'FICHAJES' }),
    el('p', { className: 'y', textContent: `¿Quién falta en la liga? La temporada ${s.number + 1} empieza el ${day(first.toLocaleDateString('sv'))}.` }),
    link('pedir-modelo.yml', 'Pide un modelo', 'Di cuál quieres ver y por qué ganaría.'),
    link('enviar-modelo.yml', 'Envía el tuyo', 'Un archivo de Python, a partir de un ejemplo.'),
    el('p', {}, el('a', { className: 'key', href: '#206', textContent: 'Pruébalo antes' }), el('br'), 'En tu ordenador, contra los trece equipos.'),
    el('h2', { textContent: 'Candidatos' }), list,
    el('p', { className: 'g', textContent: 'Para votar, entra en uno y dale al pulgar arriba. Hace falta una cuenta de GitHub.' })]
}

const trial = () => {
  const step = (text, ...code) => [el('p', { className: 'c', textContent: text }), code.length ? el('pre', { textContent: code.join('\n') }) : null]
  return [el('h1', { textContent: 'PRUEBA' }), el('p', { className: 'y' }, 'Juega con tu modelo contra la liga, en tu ordenador. Necesitas git y ', el('a', { href: 'https://docs.astral.sh/uv/getting-started/installation/', textContent: 'uv' }), '.'),
    ...step('1. Descarga la liga e instálala', `git clone https://github.com/${REPO}`, `cd ${REPO.split('/')[1]}`, 'uv venv', 'uv pip install -e .'),
    ...step('2. Copia el ejemplo y cambia la función forecast', 'cp examples/my_model.py mi_modelo.py'),
    ...step('3. Que juegue los últimos 7 días', 'uv run --no-sync chuleta tryout mi_modelo.py'),
    el('p', { textContent: 'Verás su puesto en cada pregunta y cuántos partidos gana. Si te convence, envíalo.' }),
    el('p', {}, el('a', { className: 'key', href: ISSUE + 'enviar-modelo.yml', textContent: 'Envía el tuyo' }), ' ', el('a', { className: 'key', href: `https://github.com/${REPO}/blob/main/examples/my_model.py`, textContent: 'Ver el ejemplo' }))].filter(Boolean)
}

const PAGES = { 201: standings, 202: results, 203: tomorrow, 204: signings, 205: rules, 206: trial }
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
  season = Math.max(0, data.seasons.findLastIndex(some))
  addEventListener('hashchange', () => { show(); scrollTo(0, 0) })
  show()
}).catch(() => { $('#page').textContent = 'Página no disponible. Prueba a recargar.' })

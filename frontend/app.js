// ClaimGuard UI. All numbers come from the API; nothing is hard-coded here.
const $ = (s) => document.querySelector(s)
const el = (tag, props = {}, ...kids) => { const n = Object.assign(document.createElement(tag), props); n.append(...kids); return n }
const pct = (x, d = 1) => `${(x * 100).toFixed(d)}%`
const MONTHS = 'Jan Feb Mar Apr May Jun Jul Aug Sep Oct Nov Dec'.split(' ')
const DAYS = 'Monday Tuesday Wednesday Thursday Friday Saturday Sunday'.split(' ')
const LABELS = {
  Age: 'Driver age', DriverRating: 'Driver rating (1–4)', Deductible: 'Deductible', AccidentArea: 'Accident area', Fault: 'Who is at fault',
  VehicleCategory: 'Vehicle category', VehiclePrice: 'Vehicle price', BasePolicy: 'Policy type', AgeOfVehicle: 'Vehicle age',
  AgeOfPolicyHolder: 'Policyholder age', Days_Policy_Accident: 'Days: policy to accident', Days_Policy_Claim: 'Days: policy to claim',
  PastNumberOfClaims: 'Past claims', PoliceReportFiled: 'Police report filed', WitnessPresent: 'Witness present', AgentType: 'Agent type',
  NumberOfSuppliments: 'Claim supplements', AddressChange_Claim: 'Address change', NumberOfCars: 'Number of cars',
  Month: 'Accident month', WeekOfMonth: 'Accident week', DayOfWeek: 'Accident day', MonthClaimed: 'Claim month', WeekOfMonthClaimed: 'Claim week',
}
const NUMBERS = { Age: [16, 100], Deductible: [300, 700], DriverRating: [1, 4], WeekOfMonth: [1, 5], WeekOfMonthClaimed: [1, 5] }
const GROUPS = {
  Accident: ['Fault', 'AccidentArea', 'PoliceReportFiled', 'WitnessPresent', 'Month', 'WeekOfMonth', 'DayOfWeek', 'MonthClaimed', 'WeekOfMonthClaimed'],
  'Policy and history': ['BasePolicy', 'Deductible', 'AddressChange_Claim', 'PastNumberOfClaims', 'NumberOfSuppliments', 'Days_Policy_Accident', 'Days_Policy_Claim', 'AgentType', 'NumberOfCars'],
  'Driver and vehicle': ['Age', 'AgeOfPolicyHolder', 'DriverRating', 'Make', 'VehicleCategory', 'VehiclePrice', 'AgeOfVehicle'],
}
// Natural order for banded text values (alphabetical order would be confusing).
const bandKey = (v) => v === 'none' || v === 'new' || v === 'no change' ? -1 : /^(less|under)/.test(v) ? 0 : /^(more|over)/.test(v) ? 1e7 + parseInt(v.replace(/\D/g, '')) : parseInt(v) || 0
const ordered = (list) => list.some((v) => /\d/.test(v)) ? [...list].sort((a, b) => bandKey(a) - bandKey(b)) : list

async function api(path, options) {
  let response
  try { response = await fetch(path, options) } catch { throw new Error('Cannot reach the API. Check that the server is running.') }
  const body = await response.json().catch(() => ({}))
  if (!response.ok) { const e = new Error(typeof body.detail === 'string' ? body.detail : 'Some answers are not valid.'); e.fields = Array.isArray(body.detail) ? body.detail : []; throw e }
  return body
}

function showView() {
  const view = ['dashboard', 'score', 'about'].find((v) => location.hash === `#${v}`) || 'dashboard'
  for (const v of ['dashboard', 'score', 'about']) $(`#view-${v}`).hidden = v !== view
  document.querySelectorAll('nav a').forEach((a) => a.classList.toggle('on', a.dataset.view === view))
  window.scrollTo(0, 0)
}

function bars(target, rows, format) {
  const max = Math.max(...rows.map((r) => r[1]))
  $(target).replaceChildren(...rows.map(([name, value], i) => {
    const bar = el('i'); bar.style.width = `${Math.max(1, value / max * 100)}%`; bar.style.animationDelay = `${i * 70}ms`
    return el('div', { className: 'hbar', title: `${name}: ${format(value)}` }, el('span', { textContent: name }), el('div', { className: 'track' }, bar), el('span', { textContent: format(value) }))
  }))
}
const tableRow = (cells, tag = 'td') => el('tr', {}, ...cells.map((c) => el(tag, { textContent: c })))
const cell = (cls, n, text) => el('div', { className: `cell ${cls}` }, el('b', { textContent: n.toLocaleString() }), el('span', { textContent: text }))

function renderInfo(m) {
  const t = m.metrics, ci = m.metrics_ci95, c = m.confusion, total = c.tp + c.fp + c.fn + c.tn
  const tiles = [[pct(t.recall, 0), 'of fraud is flagged for review', 'var(--caught)'], [pct((c.tp + c.fp) / total, 0), 'of claims need a review', 'var(--blue)'],
    [pct(t.precision, 0), `of flagged claims are fraud (average is ${pct(m.fraud_rate, 0)})`, '#d9822b'], [t.roc_auc.toFixed(3), `ROC-AUC on ${total.toLocaleString()} unseen test claims`, 'var(--ok)']]
  $('#tiles').replaceChildren(...tiles.map(([v, l, color]) => { const n = el('div', { className: 'tile' }, el('b', { textContent: v }), el('span', { textContent: l })); n.style.setProperty('--c', color); return n }))
  bars('#gains', m.gains.map((g) => [`Review ${g.reviewed}`, g.found]), (v) => pct(v, 0))
  bars('#features', m.top_features.slice(0, 6).map((f) => [LABELS[f.feature] || f.feature, Math.max(0, f.importance)]), (v) => v.toFixed(3))
  $('#features').classList.add('warm')
  $('#confusion').replaceChildren(el('span', { className: 'h' }), el('span', { className: 'h', textContent: 'Model: review' }), el('span', { className: 'h', textContent: 'Model: no review' }),
    el('span', { className: 'r', textContent: 'Actually fraud' }), cell('caught', c.tp, 'fraud caught'), cell('missed', c.fn, 'fraud missed'),
    el('span', { className: 'r', textContent: 'Actually not fraud' }), cell('alarm', c.fp, 'false alarms (reviewed, legitimate)'), cell('passed', c.tn, 'correctly passed'))
  $('#threshold-note').textContent = `A claim is flagged at ${pct(m.threshold)} or higher. The threshold assumes a missed fraud costs ${m.cost_ratio} times as much as an unnecessary review.`
  const r = (k) => `${t[k].toFixed(3)} (95% CI ${ci[k][0].toFixed(3)}–${ci[k][1].toFixed(3)})`
  $('#card').replaceChildren(...[['Algorithm', m.model_label], ['Version', m.version], ['Data', `${m.data_source}; ${m.rows.toLocaleString()} claims, ${pct(m.fraud_rate)} fraud`],
    ['Test PR-AUC', `${r('pr_auc')}; no-skill ${m.baseline_pr_auc.toFixed(3)}`], ['Test ROC-AUC', r('roc_auc')], ['Test recall', r('recall')], ['Test precision', r('precision')],
    ['Cross-validation PR-AUC', `${m.cv_pr_auc.toFixed(3)} ± ${m.cv_pr_std.toFixed(3)}`], ['Trained on 1994–95, predicting 1996', `PR-AUC ${m.temporal_pr_auc.toFixed(3)}`], ['scikit-learn', m.sklearn_version]].map((x) => tableRow(x)))
}

function buildForm(s) {
  $('#fields').replaceChildren(...Object.entries(GROUPS).map(([name, fields]) => el('fieldset', {}, el('legend', { textContent: name }),
    el('div', { className: 'fields' }, ...fields.map((f) => {
      let input
      if (NUMBERS[f]) input = el('input', { type: 'number', min: NUMBERS[f][0], max: NUMBERS[f][1], step: f === 'Deductible' ? 100 : 1 })
      else input = el('select', {}, ...(/^Month/.test(f) ? MONTHS : f === 'DayOfWeek' ? DAYS : ordered(s.choices[f])).map((o) => el('option', { value: o, textContent: o })))
      input.name = f
      return el('label', { textContent: LABELS[f] || f }, input)
    })))))
  document.querySelectorAll('#fields legend').forEach((l, i) => { l.dataset.n = i + 1 })
  fill(s.reference)
  $('#examples').replaceChildren(...Object.entries(s.demo_claims).map(([name, d]) => {
    const b = el('button', { type: 'button', textContent: name })
    b.onclick = () => { fill(d.claim); score(d.actual_fraud) }
    return b
  }))
}
function fill(claim) { for (const [k, v] of Object.entries(claim)) { const i = $('#form').elements[k]; if (i) i.value = v === 0 && k === 'Age' ? '' : v } }
function readForm() { const o = {}; for (const [k, v] of new FormData($('#form'))) o[k] = NUMBERS[k] ? (v === '' ? null : Number(v)) : v; return o }

async function score(actual) {
  const button = $('#form .primary'), box = $('#error')
  box.hidden = true; document.querySelectorAll('.invalid').forEach((n) => n.classList.remove('invalid'))
  button.disabled = true; button.textContent = 'Scoring…'
  try {
    renderResult(await api('/predict', { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(readForm()) }), actual)
  } catch (e) {
    $('#result').hidden = true; $('#empty').hidden = false
    const items = (e.fields || []).map((f) => { const name = f.loc[f.loc.length - 1]; $('#form').elements[name]?.classList.add('invalid'); return `${LABELS[name] || name}: ${f.msg.replace('Value error, ', '')}` })
    box.replaceChildren(el('strong', { textContent: e.message }), ...items.map((t) => el('div', { textContent: t }))); box.hidden = false
  } finally { button.disabled = false; button.textContent = 'Score this claim' }
}

// 3D claim map (optional: the page works without it).
const maps = {}
async function loadMap() {
  let data
  try { data = await api('/claim-map') } catch { return }
  if (!window.ClaimMap) return
  $('#map-card').hidden = false
  maps.dashboard = ClaimMap.create($('#map'), data)
  maps.score = ClaimMap.create($('#score-map'), data)
  const v = data.explained_variance.reduce((a, b) => a + b, 0)
  $('#map-note').textContent = `The 3 axes keep ${pct(v, 0)} of the variation in the inputs, so overlap here is partly a projection effect. Fraud claims sitting inside the legitimate cloud is still the main reason this problem is hard (PR-AUC, not accuracy).`
}

// Three-quarter ring gauge. The scale runs to 50% (or the score, if higher),
// because fraud probabilities on this data are small; the scale is labelled.
const SVG = 'http://www.w3.org/2000/svg'
const svg = (tag, attrs) => { const n = document.createElementNS(SVG, tag); for (const [k, v] of Object.entries(attrs)) n.setAttribute(k, v); return n }
function gauge(p, threshold, flagged) {
  const max = Math.max(0.5, p), R = 80, C = 2 * Math.PI * R, arc = 0.75 * C
  const at = (f, r) => { const a = (135 + 270 * f) * Math.PI / 180; return [100 + r * Math.cos(a), 100 + r * Math.sin(a)] }
  const box = svg('svg', { viewBox: '0 0 200 190', role: 'img', 'aria-label': `Fraud probability ${pct(p)}, threshold ${pct(threshold)}` })
  const ring = (stroke, extra) => svg('circle', { cx: 100, cy: 100, r: R, fill: 'none', stroke, 'stroke-width': 14, 'stroke-linecap': 'round', 'stroke-dasharray': `${arc} ${C}`, transform: 'rotate(135 100 100)', ...extra })
  const grad = svg('linearGradient', { id: 'g', x1: 0, x2: 1 })
  const [a, b] = flagged ? ['#ff8f5c', '#e5432b'] : ['#6b9bff', '#2563eb']
  grad.append(svg('stop', { offset: 0, 'stop-color': a }), svg('stop', { offset: 1, 'stop-color': b }))
  const defs = svg('defs', {}); defs.append(grad)
  const value = ring('url(#g)', { class: 'arc', 'stroke-dashoffset': arc })
  const [x1, y1] = at(threshold / max, 70), [x2, y2] = at(threshold / max, 94)
  const tick = svg('line', { x1, y1, x2, y2, stroke: '#0f1b2d', 'stroke-width': 3, 'stroke-linecap': 'round' })
  const label = (f, text) => { const [x, y] = at(f, 80); const t = svg('text', { x, y: y + 24, 'text-anchor': 'middle', 'font-size': 11, fill: '#5b6779' }); t.textContent = text; return t }
  box.append(defs, ring('#eef2f8', {}), value, tick, label(0, '0%'), label(1, pct(max, 0)))
  requestAnimationFrame(() => requestAnimationFrame(() => value.setAttribute('stroke-dashoffset', arc * (1 - p / max))))
  return el('div', { className: 'gauge' }, box, el('div', { className: 'val' }, el('b', { textContent: pct(p) }), el('span', { textContent: 'fraud probability' })))
}

function renderResult(r, actual) {
  const kids = [el('p', { className: 'kicker center', textContent: 'Model result' }), gauge(r.fraud_probability, r.threshold, r.prediction),
    el('div', { className: 'verdict' }, el('span', { className: `badge ${r.prediction ? 'flag' : 'pass'}`, textContent: (r.prediction ? '⚑ ' : '✓ ') + r.label })),
    el('div', { className: 'facts' },
      el('div', {}, el('b', { textContent: `${r.relative_risk}×` }), el('span', { textContent: "the average claim's risk" })),
      el('div', {}, el('b', { textContent: pct(r.threshold) }), el('span', { textContent: 'review threshold (black tick)' })))]
  if (actual === 0 || actual === 1) kids.push(el('p', { className: 'note center', textContent: `Recorded outcome for this test claim: ${actual ? 'fraud' : 'not fraud'}.` }))
  for (const w of r.warnings) kids.push(el('p', { className: 'error', textContent: w }))
  if (r.reasons.length) {
    const top = Math.max(...r.reasons.map((x) => Math.abs(x.effect)))
    kids.push(el('h3', { textContent: 'Why this score' }), el('p', { className: 'note', textContent: 'Change in score compared with a typical answer, one field at a time.' }),
      el('ul', { className: 'reasons' }, ...r.reasons.map((x) => {
        const bar = el('i'); bar.style.width = `${Math.abs(x.effect) / top * 100}%`; bar.style.background = x.effect > 0 ? 'var(--caught)' : 'var(--ok)'
        return el('li', {}, el('span', { textContent: `${LABELS[x.feature] || x.feature}: ${x.value}`, title: `Typical: ${x.typical}` }),
          el('span', { className: x.effect > 0 ? 'up' : 'down', textContent: `${x.effect > 0 ? '▲ +' : '▼ −'}${(Math.abs(x.effect) * 100).toFixed(1)} pts` }), el('div', { className: 'rbar' }, bar))
      })))
  }
  kids.push(el('p', { className: 'note', textContent: r.disclaimer }))
  $('#result').replaceChildren(...kids); $('#result').hidden = false; $('#empty').hidden = true
  if (maps.score && r.map_position) { $('#score-map-card').hidden = false; maps.score.highlight(r.map_position) }
  if (innerWidth <= 860) $('#result').scrollIntoView({ behavior: 'smooth' })
}

function setStatus(text, cls) { $('#status span').textContent = text; $('#status').className = `status ${cls}` }
$('#form').addEventListener('submit', (e) => { e.preventDefault(); score() })
addEventListener('hashchange', showView); showView()
Promise.all([api('/health'), api('/schema'), api('/model-info')]).then(([h, s, m]) => {
  setStatus(`API connected · model v${h.version}`, 'ok'); buildForm(s); renderInfo(m); loadMap()
}).catch((e) => setStatus(e.message, 'bad'))

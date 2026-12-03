// 3D claim map: a small dependency-free canvas renderer (works offline).
// Points: [x, y, z, score, actual, flagged]. Drag to rotate, scroll or pinch to zoom,
// click a legend entry to hide or show that group, hover a point for details.
(() => {
  const GROUPS = [
    { key: 'passed', label: 'Correctly passed', color: '#7f90a8', size: 1.5, test: (a, f) => !a && !f },
    { key: 'alarm', label: 'False alarm', color: '#f6a874', size: 1.8, test: (a, f) => !a && f },
    { key: 'caught', label: 'Fraud caught', color: '#ff5a3c', size: 4.4, shape: 'tri', test: (a, f) => a && f },
    { key: 'missed', label: 'Fraud missed', color: '#ffffff', size: 4.2, shape: 'x', test: (a, f) => a && !f },
  ]
  const reduceMotion = matchMedia('(prefers-reduced-motion: reduce)').matches

  function create(root, data) {
    // Each axis is scaled on its own: its 1st-99th percentile range fills the
    // box, so a few outliers do not squash the main cloud (they are clamped).
    const ranges = [0, 1, 2].map((i) => { const v = data.points.map((p) => p[i]); return [quantile(v, 0.01), quantile(v, 0.99)] })
    const norm = (p) => ranges.map(([lo, hi], i) => clamp(((p[i] - lo) / (hi - lo || 1)) * 2 - 1, -1.15, 1.15))
    const points = data.points.map((p) => {
      const g = GROUPS.find((x) => x.test(p[4], p[5]))
      return { v: norm(p), score: p[3], actual: p[4], group: g }
    })
    const counts = Object.fromEntries(GROUPS.map((g) => [g.key, points.filter((p) => p.group === g).length]))
    const hidden = new Set()
    let highlight = null, yaw = -0.7, pitch = 0.35, zoom = 1, auto = !reduceMotion, drag = null, hover = null, frame = 0

    const canvas = document.createElement('canvas')
    canvas.className = 'map-canvas'
    canvas.setAttribute('role', 'img')
    canvas.setAttribute('aria-label', `3D scatter of ${points.length} test claims: ${GROUPS.map((g) => `${counts[g.key]} ${g.label.toLowerCase()}`).join(', ')}.`)
    const tip = Object.assign(document.createElement('div'), { className: 'map-tip', hidden: true })
    const legend = Object.assign(document.createElement('div'), { className: 'map-legend' })
    for (const g of GROUPS) {
      const b = Object.assign(document.createElement('button'), { type: 'button', title: 'Show or hide' })
      b.setAttribute('aria-pressed', 'true')
      b.innerHTML = `<i style="background:${g.color}"></i>${g.label} <span>${counts[g.key]}</span>`
      b.onclick = () => { hidden.has(g.key) ? hidden.delete(g.key) : hidden.add(g.key); b.setAttribute('aria-pressed', String(!hidden.has(g.key))); request() }
      legend.append(b)
    }
    const youKey = Object.assign(document.createElement('span'), { className: 'map-you', hidden: true, innerHTML: '<i></i>This claim' })
    legend.append(youKey)
    const reset = Object.assign(document.createElement('button'), { type: 'button', className: 'map-reset', textContent: 'Reset view' })
    reset.onclick = () => { yaw = -0.7; pitch = 0.35; zoom = 1; auto = !reduceMotion; request() }
    const stage = Object.assign(document.createElement('div'), { className: 'map-stage' })
    stage.append(canvas, tip, reset)
    root.replaceChildren(stage, legend)

    const ctx = canvas.getContext('2d')
    let W = 0, H = 0
    new ResizeObserver(() => {
      const r = canvas.getBoundingClientRect(), dpr = devicePixelRatio || 1
      W = r.width; H = r.height; canvas.width = W * dpr; canvas.height = H * dpr
      ctx.setTransform(dpr, 0, 0, dpr, 0, 0); request()
    }).observe(canvas)

    function project([x, y, z]) {
      // Data z is drawn upwards; rotate around the vertical axis, then tilt.
      const cy = Math.cos(yaw), sy = Math.sin(yaw), cp = Math.cos(pitch), sp = Math.sin(pitch)
      const x1 = x * cy - y * sy, d1 = x * sy + y * cy
      const up = z * cp - d1 * sp, depth = z * sp + d1 * cp
      const f = 6 / (6 + depth), s = Math.min(W, H) * 0.24 * zoom
      return { x: W / 2 + x1 * s * f, y: H / 2 - up * s * f, depth, f }
    }

    function draw() {
      frame = 0
      if (!W) return
      if (auto && !drag) { yaw += 0.0035; request() }
      ctx.clearRect(0, 0, W, H)
      const css = getComputedStyle(root), line = css.getPropertyValue('--line').trim() || '#dfe2e6', soft = css.getPropertyValue('--soft').trim() || '#5d6268'

      // Bounding box and axis labels.
      const c = [-1.15, 1.15], corners = []
      for (const x of c) for (const y of c) for (const z of c) corners.push(project([x, y, z]))
      ctx.strokeStyle = line; ctx.lineWidth = 1; ctx.beginPath()
      for (let i = 0; i < 8; i++) for (const bit of [1, 2, 4]) if (!(i & bit)) { const a = corners[i], b = corners[i | bit]; ctx.moveTo(a.x, a.y); ctx.lineTo(b.x, b.y) }
      ctx.stroke()
      ctx.fillStyle = soft; ctx.font = '12px system-ui, sans-serif'; ctx.textAlign = 'center'
      const ends = [[1.5, -1.15, -1.15], [-1.15, 1.5, -1.15], [-1.15, -1.15, 1.4]]
      ends.forEach((e, i) => {
        // Keep each axis label fully inside the canvas whatever the rotation.
        const p = project(e), text = `${data.axes[i]} (${Math.round(data.explained_variance[i] * 100)}%)`, half = ctx.measureText(text).width / 2 + 6
        ctx.fillText(text, clamp(p.x, half, W - half), clamp(p.y, 16, H - 8))
      })

      // Far points first, so near ones are drawn on top.
      const shown = points.filter((p) => !hidden.has(p.group.key)).map((p) => ({ p, s: project(p.v) }))
      shown.sort((a, b) => b.s.depth - a.s.depth)
      for (const { p, s } of shown) mark(p.group, s.x, s.y, p.group.size * (0.6 + 0.5 * s.f), p.group.shape ? 1 : 0.6)
      if (hover) { const s = project(hover.v); ctx.strokeStyle = '#4cc9ff'; ctx.lineWidth = 2; ctx.beginPath(); ctx.arc(s.x, s.y, 8, 0, 7); ctx.stroke() }
      if (highlight) {
        const s = project(highlight.v), pulse = reduceMotion ? 0 : (performance.now() / 600) % 1
        ctx.strokeStyle = '#4cc9ff'; ctx.lineWidth = 2
        if (!reduceMotion) { ctx.globalAlpha = 1 - pulse; ctx.beginPath(); ctx.arc(s.x, s.y, 9 + pulse * 18, 0, 7); ctx.stroke(); ctx.globalAlpha = 1; request() }
        ctx.shadowColor = '#4cc9ff'; ctx.shadowBlur = 18; ctx.fillStyle = '#4cc9ff'; star(s.x, s.y, 10); ctx.shadowBlur = 0; ctx.fillStyle = '#fff'; star(s.x, s.y, 3.5)
      }
    }

    function mark(g, x, y, r, alpha) {
      ctx.globalAlpha = alpha; ctx.fillStyle = ctx.strokeStyle = g.color
      if (g.shape === 'tri') { ctx.beginPath(); ctx.moveTo(x, y - r); ctx.lineTo(x + r, y + r * 0.8); ctx.lineTo(x - r, y + r * 0.8); ctx.closePath(); ctx.fill(); ctx.lineWidth = 0.6; ctx.strokeStyle = 'rgba(0,0,0,.45)'; ctx.stroke() }
      else if (g.shape === 'x') { ctx.lineWidth = 2; ctx.beginPath(); ctx.moveTo(x - r, y - r); ctx.lineTo(x + r, y + r); ctx.moveTo(x + r, y - r); ctx.lineTo(x - r, y + r); ctx.stroke() }
      else ctx.fillRect(x - r, y - r, r * 2, r * 2)
      ctx.globalAlpha = 1
    }
    function star(x, y, r) {
      ctx.beginPath()
      for (let i = 0; i < 10; i++) { const a = -Math.PI / 2 + i * Math.PI / 5, q = i % 2 ? r * 0.45 : r; ctx.lineTo(x + q * Math.cos(a), y + q * Math.sin(a)) }
      ctx.closePath(); ctx.fill()
    }
    function request() { if (!frame) frame = requestAnimationFrame(draw) }

    // Interaction: pointer drag rotates, wheel / two-finger pinch zooms.
    const pointers = new Map()
    canvas.addEventListener('pointerdown', (e) => { canvas.setPointerCapture(e.pointerId); pointers.set(e.pointerId, e); drag = { x: e.clientX, y: e.clientY, dist: pinch() }; auto = false; tip.hidden = true })
    canvas.addEventListener('pointermove', (e) => {
      if (!drag) return hoverAt(e)
      pointers.set(e.pointerId, e)
      if (pointers.size > 1) { const d = pinch(); zoom = clamp(zoom * d / (drag.dist || d), 0.5, 4); drag.dist = d }
      else { yaw += (e.clientX - drag.x) * 0.008; pitch = clamp(pitch + (e.clientY - drag.y) * 0.008, -1.5, 1.5) }
      drag.x = e.clientX; drag.y = e.clientY; request()
    })
    const end = (e) => { pointers.delete(e.pointerId); if (!pointers.size) drag = null }
    canvas.addEventListener('pointerup', end); canvas.addEventListener('pointercancel', end)
    canvas.addEventListener('pointerleave', () => { if (!drag) { hover = null; tip.hidden = true; request() } })
    canvas.addEventListener('wheel', (e) => { e.preventDefault(); zoom = clamp(zoom * Math.exp(-e.deltaY * 0.0015), 0.5, 4); auto = false; request() }, { passive: false })
    function pinch() { const [a, b] = [...pointers.values()]; return b ? Math.hypot(a.clientX - b.clientX, a.clientY - b.clientY) : 0 }

    function hoverAt(e) {
      const r = canvas.getBoundingClientRect(), mx = e.clientX - r.left, my = e.clientY - r.top
      let best = null, bestD = 64
      for (const p of points) {
        if (hidden.has(p.group.key)) continue
        const s = project(p.v), d = (s.x - mx) ** 2 + (s.y - my) ** 2
        if (d < bestD) { best = p; bestD = d }
      }
      if (best === hover) return
      hover = best; tip.hidden = !best
      if (best) {
        tip.textContent = `${best.group.label} · model score ${(best.score * 100).toFixed(1)}% · outcome: ${best.actual ? 'fraud' : 'not fraud'}`
        tip.style.left = `${Math.min(mx + 14, W - 230)}px`; tip.style.top = `${my + 14}px`
      }
      request()
    }

    return {
      // Show a newly scored claim as a star on the map.
      highlight(position) {
        highlight = position ? { v: norm(position) } : null
        youKey.hidden = !highlight; request()
      },
      redraw: request,
    }
  }

  const clamp = (v, lo, hi) => Math.min(hi, Math.max(lo, v))
  function quantile(values, q) { const s = [...values].sort((a, b) => a - b); return s[Math.floor(q * (s.length - 1))] }

  window.ClaimMap = { create }
})()

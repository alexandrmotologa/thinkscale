(() => {
  const state = {
    sessions: [],
    selectedSessionId: null,
    selectedBranchId: null,
    selectedStepId: null,
    searchQuery: '',
    activeFilter: 'all',
    zoom: 1.0,
    pareto: [],
    paretoSource: 'live_sessions',
    lastBenchmark: null,
    lastPlaygroundSessionId: null,
    policy: null,
  };

  const $ = (id) => document.getElementById(id);

  // Tab navigation
  document.querySelectorAll('.tab-btn').forEach((btn) => {
    btn.addEventListener('click', () => activateTab(btn.dataset.tab));
  });

  document.querySelectorAll('[data-jump-tab]').forEach((btn) => {
    btn.addEventListener('click', () => activateTab(btn.dataset.jumpTab));
  });

  function activateTab(tabName) {
    document.querySelectorAll('.tab-btn').forEach((b) => {
      const on = b.dataset.tab === tabName;
      b.classList.toggle('active', on);
      b.setAttribute('aria-selected', on ? 'true' : 'false');
    });
    document.querySelectorAll('.tab-panel').forEach((panel) => {
      panel.hidden = panel.id !== `tab-${tabName}`;
    });
    if (tabName === 'pareto') {
      renderPareto();
    }
  }

  async function api(url, opts = {}) {
    const res = await fetch(url, {
      headers: { 'Content-Type': 'application/json', ...(opts.headers || {}) },
      ...opts,
    });
    const data = await res.json().catch(() => ({}));
    if (!res.ok) {
      throw new Error(data?.error?.message || `HTTP ${res.status}`);
    }
    return data;
  }

  async function refreshOverview() {
    try {
      const data = await api('/api/overview');
      const st = data.stats || {};
      $('kpi-savings-pct').textContent = `${(st.token_savings_pct ?? 0).toFixed(1)}%`;
      $('kpi-saved-tokens').textContent = `${(st.total_saved_tokens ?? 0).toLocaleString()} tokens saved`;
      $('kpi-saved-usd').textContent = `$${(st.total_saved_usd ?? 0).toFixed(4)}`;
      $('kpi-spent-usd').textContent = `$${(st.total_cost_usd ?? 0).toFixed(4)} spent`;
      $('kpi-requests').textContent = `${st.total_requests ?? 0}`;
      $('kpi-tier-split').textContent = `${st.direct_requests ?? 0} direct / ${st.adaptive_requests ?? 0} adaptive / ${st.multipath_requests ?? 0} tree`;
      $('kpi-pruned').textContent = `${st.pruned_branches ?? 0}`;
      $('kpi-consensus').textContent = `${st.consensus_exits ?? 0} consensus | ${st.cache_hits ?? 0} cache hits`;
      $('kpi-routing-ms').textContent = `${(st.avg_routing_ms ?? 0).toFixed(2)} ms`;
      $('kpi-p95-ms').textContent = `P95: ${(st.p95_routing_ms ?? 0).toFixed(2)} ms`;

      const memMB = (st.sys_mem_mb ?? st.heap_alloc_mb ?? 0).toFixed(1);
      $('memory-pill').textContent = `RAM: ${memMB} MB`;
      $('upstream-pill').textContent = data.upstream_url ? `Upstream: ${data.upstream_url}` : 'Upstream: trace-only';

      if (data.policy) {
        state.policy = data.policy;
        populatePolicyForm(data.policy);
      }
    } catch (err) {
      console.error('overview error', err);
    }
  }

  async function refreshSessions(selectNewest = false) {
    try {
      const data = await api('/api/sessions?limit=100');
      state.sessions = data.sessions || [];
      if (selectNewest && state.sessions.length > 0) {
        state.selectedSessionId = state.sessions[0].id;
        state.selectedBranchId = null;
        state.selectedStepId = null;
      } else if (!state.selectedSessionId && state.sessions.length > 0) {
        state.selectedSessionId = state.sessions[0].id;
      }
      renderSessionList();
      renderSelectedTree();
    } catch (err) {
      console.error('sessions error', err);
    }
  }

  async function refreshPareto() {
    try {
      const data = await api('/api/pareto');
      state.pareto = data.points || [];
      state.paretoSource = data.source || 'live_sessions';
      renderPareto();
    } catch (err) {
      console.error('pareto error', err);
    }
  }

  // Search & Filter controls
  $('session-search').addEventListener('input', (e) => {
    state.searchQuery = e.target.value.toLowerCase().trim();
    renderSessionList();
  });

  document.querySelectorAll('.filter-pill').forEach((pill) => {
    pill.addEventListener('click', () => {
      document.querySelectorAll('.filter-pill').forEach((p) => p.classList.remove('active'));
      pill.classList.add('active');
      state.activeFilter = pill.dataset.filter || 'all';
      renderSessionList();
    });
  });

  function filteredSessions() {
    return state.sessions.filter((s) => {
      if (state.activeFilter === 'mcts' && s.strategy !== 'mcts') return false;
      if (state.activeFilter === 'pruned' && !(s.pruned_count > 0)) return false;
      if (state.activeFilter === 'consensus' && !s.consensus_reached) return false;
      if (state.activeFilter === 'cached' && !s.cache_hit) return false;
      if (state.searchQuery) {
        const hay = `${s.prompt || ''} ${s.model || ''} ${s.target_model || ''} ${s.id || ''}`.toLowerCase();
        if (!hay.includes(state.searchQuery)) return false;
      }
      return true;
    });
  }

  function renderSessionList() {
    const container = $('session-list');
    container.innerHTML = '';
    const rows = filteredSessions();
    if (rows.length === 0) {
      container.innerHTML = '<p class="muted-note" style="padding:12px;">No matching sessions.</p>';
      return;
    }
    rows.forEach((sess) => {
      const btn = document.createElement('button');
      btn.type = 'button';
      btn.className = `session-row${sess.id === state.selectedSessionId ? ' selected' : ''}`;
      const cacheTag = sess.cache_hit ? ' | HIT' : '';
      btn.innerHTML = `
        <div class="session-prompt" title="${escapeHTML(sess.prompt)}">${escapeHTML(sess.prompt || '(empty prompt)')}</div>
        <div class="session-row-meta">
          <span class="strat-pill strat-${escapeHTML(sess.strategy)}">${escapeHTML(sess.strategy)}${cacheTag}</span>
          <span class="tabular">H=${(sess.hardness ?? 0).toFixed(2)} | -${sess.saved_tokens ?? 0} tok</span>
        </div>
      `;
      btn.addEventListener('click', () => {
        state.selectedSessionId = sess.id;
        state.selectedBranchId = null;
        state.selectedStepId = null;
        $('branch-diff-panel').hidden = true;
        renderSessionList();
        renderSelectedTree();
      });
      container.appendChild(btn);
    });
  }

  // Zoom controls
  function applyZoom() {
    $('tree-zoom-stage').style.transform = `scale(${state.zoom})`;
    $('btn-zoom-reset').textContent = `${Math.round(state.zoom * 100)}%`;
  }
  $('btn-zoom-in').addEventListener('click', () => {
    state.zoom = Math.min(1.8, Math.round((state.zoom + 0.15) * 100) / 100);
    applyZoom();
  });
  $('btn-zoom-out').addEventListener('click', () => {
    state.zoom = Math.max(0.55, Math.round((state.zoom - 0.15) * 100) / 100);
    applyZoom();
  });
  $('btn-zoom-reset').addEventListener('click', () => {
    state.zoom = 1.0;
    applyZoom();
  });

  function renderSelectedTree() {
    const svg = $('tree-svg');
    const empty = $('tree-empty');
    const badges = $('active-session-badges');
    const compareBtn = $('btn-compare-branches');
    const sess = state.sessions.find((s) => s.id === state.selectedSessionId);

    if (!sess) {
      svg.innerHTML = '';
      svg.style.display = 'none';
      empty.hidden = false;
      compareBtn.disabled = true;
      $('active-session-title').textContent = 'Reasoning Tree';
      badges.innerHTML = '';
      $('btn-prune-branch').disabled = true;
      return;
    }

    svg.style.display = 'block';
    empty.hidden = true;
    $('active-session-title').textContent = sess.id;
    const modelNote = sess.target_model && sess.target_model !== sess.model ? `Model=${sess.target_model}` : `Model=${sess.model}`;
    const cacheBadge = sess.cache_hit ? `<span class="meta-pill accent-emerald">Cache HIT</span>` : '';
    badges.innerHTML = `
      <span class="strat-pill strat-${escapeHTML(sess.strategy)}">${escapeHTML(sess.strategy)}</span>
      <span class="meta-pill tabular">H(Q)=${(sess.hardness ?? 0).toFixed(3)}</span>
      <span class="meta-pill tabular">Budget=${sess.budget}</span>
      <span class="meta-pill">${escapeHTML(modelNote)}</span>
      ${cacheBadge}
    `;

    const branches = sess.branches || [];
    compareBtn.disabled = branches.length < 2;

    if (sess.cache_hit && branches.length === 0) {
      svg.setAttribute('viewBox', '0 0 680 280');
      svg.setAttribute('width', 680);
      svg.setAttribute('height', 280);
      svg.innerHTML =
        `<line x1="170" y1="140" x2="360" y2="140" stroke="#34d399" stroke-width="2" stroke-dasharray="5 3" />` +
        renderSVGNode({ x: 115, y: 140, w: 120, h: 52, title: 'Prompt', sub: `H=${(sess.hardness ?? 0).toFixed(2)}`, color: '#38bdf8', selected: false, dataAttr: '' }) +
        renderSVGNode({ x: 430, y: 140, w: 150, h: 52, title: 'Cache HIT', sub: `Saved ${sess.saved_tokens} tok`, color: '#34d399', selected: false, dataAttr: '' });
      renderInspector(sess);
      return;
    }

    const maxSteps = Math.max(1, ...branches.map((b) => (b.steps ? b.steps.length + (b.depth || 0) : 0)));
    const colWidth = 175;
    const rowHeight = 96;
    const padX = 40;
    const padY = 44;

    const width = Math.max(680, padX * 2 + (maxSteps + 3) * colWidth);
    const height = Math.max(420, padY * 2 + Math.max(1, branches.length) * rowHeight);
    svg.setAttribute('viewBox', `0 0 ${width} ${height}`);
    svg.setAttribute('width', width);
    svg.setAttribute('height', height);

    const rootX = padX + 55;
    const rootY = height / 2;
    const stepCoords = new Map();

    const edgeParts = [];
    const nodeParts = [];
    branches.forEach((br, bi) => {
      const by = padY + bi * rowHeight + rowHeight / 2;
      const brColor = statusColor(br.status);
      const depthOffset = (br.depth || 0) * colWidth;
      const startX = padX + colWidth + depthOffset;

      let fromX = rootX + 55;
      let fromY = rootY;
      let isForkEdge = false;
      if (br.fork_from_step_id && stepCoords.has(br.fork_from_step_id)) {
        const anchor = stepCoords.get(br.fork_from_step_id);
        fromX = anchor.x;
        fromY = anchor.y + 24;
        isForkEdge = true;
      }

      if (isForkEdge) {
        edgeParts.push(`<path d="M ${fromX} ${fromY} C ${fromX} ${by}, ${(fromX + startX) / 2} ${by}, ${startX - 58} ${by}" fill="none" stroke="${brColor}" stroke-opacity="0.65" stroke-width="2" stroke-dasharray="5 3" />`);
      } else {
        edgeParts.push(`<path d="M ${fromX} ${fromY} C ${(fromX + startX) / 2} ${fromY}, ${(fromX + startX) / 2} ${by}, ${startX - 58} ${by}" fill="none" stroke="${brColor}" stroke-opacity="0.6" stroke-width="2" />`);
      }

      const brSelected = state.selectedBranchId === br.id && !state.selectedStepId;
      nodeParts.push(renderSVGNode({
        x: startX,
        y: by,
        w: 116,
        h: 48,
        title: br.depth > 0 ? `Fork ${bi + 1}` : `Branch ${bi + 1}`,
        sub: `T=${(br.temperature ?? 0).toFixed(2)} | ${shortStatus(br.status)}`,
        color: brColor,
        selected: brSelected,
        dataAttr: `data-branch-id="${escapeHTML(br.id)}"`,
      }));

      let prevX = startX + 58;
      const steps = br.steps || [];
      steps.forEach((st, si) => {
        const sx = startX + (si + 1) * colWidth;
        stepCoords.set(st.id, { x: sx, y: by });
        const stepColor = st.pruned_at_step
          ? '#f87171'
          : (st.step_score >= 0.75 ? '#34d399' : '#fbbf24');

        edgeParts.push(`<line x1="${prevX}" y1="${by}" x2="${sx - 56}" y2="${by}" stroke="${stepColor}" stroke-width="2" stroke-opacity="0.7" />`);
        nodeParts.push(renderSVGNode({
          x: sx,
          y: by,
          w: 112,
          h: 48,
          title: `Step ${st.index}`,
          sub: `r=${st.step_score.toFixed(2)} C=${st.cumulative_score.toFixed(2)}`,
          color: stepColor,
          selected: state.selectedStepId === st.id,
          dataAttr: `data-branch-id="${escapeHTML(br.id)}" data-step-id="${escapeHTML(st.id)}"`,
        }));
        prevX = sx + 56;
      });

      if (br.candidate_answer) {
        const ax = startX + (steps.length + 1) * colWidth;
        edgeParts.push(`<line x1="${prevX}" y1="${by}" x2="${ax - 56}" y2="${by}" stroke="${brColor}" stroke-width="2" stroke-dasharray="4 3" />`);
        nodeParts.push(renderSVGNode({
          x: ax,
          y: by,
          w: 116,
          h: 48,
          title: br.status === 'winner' ? 'Winner' : 'Candidate',
          sub: truncate(br.candidate_answer, 14),
          color: brColor,
          selected: false,
          dataAttr: `data-branch-id="${escapeHTML(br.id)}"`,
        }));
      }
    });

    nodeParts.push(renderSVGNode({
      x: rootX,
      y: rootY,
      w: 110,
      h: 54,
      title: 'Prompt',
      sub: `H=${(sess.hardness ?? 0).toFixed(2)}`,
      color: '#38bdf8',
      selected: false,
      dataAttr: '',
    }));

    svg.innerHTML = edgeParts.join('') + nodeParts.join('');
    svg.querySelectorAll('[data-branch-id]').forEach((el) => {
      el.addEventListener('click', () => {
        state.selectedBranchId = el.getAttribute('data-branch-id');
        state.selectedStepId = el.getAttribute('data-step-id') || null;
        renderSelectedTree();
        renderInspector(sess);
      });
    });

    renderInspector(sess);
  }

  // Branch Diff View
  $('btn-compare-branches').addEventListener('click', () => {
    const sess = state.sessions.find((s) => s.id === state.selectedSessionId);
    if (!sess || !(sess.branches && sess.branches.length >= 2)) return;
    const winner = sess.branches.find((b) => b.id === sess.winner_branch_id) || sess.branches[0];
    const rejected = sess.branches.find((b) => b.id !== winner.id && (b.status === 'pruned_prm' || b.status === 'failed')) ||
      sess.branches.find((b) => b.id !== winner.id);

    const renderCol = (label, br, cls) => {
      const stepsHTML = (br.steps || []).map((st) => `
        <div class="diff-step${st.pruned_at_step ? ' failed' : ''}">
          <div class="session-row-meta">
            <strong>Step ${st.index}</strong>
            <span class="tabular">r=${st.step_score.toFixed(2)} | C=${st.cumulative_score.toFixed(2)}</span>
          </div>
          <div style="margin-top:4px;">${escapeHTML(st.content)}</div>
          <div class="kpi-sub" style="margin-top:4px;">${escapeHTML(st.reason)}</div>
        </div>
      `).join('');
      return `
        <div class="diff-col">
          <div class="session-row-meta">
            <strong class="${cls}">${escapeHTML(label)} (${escapeHTML(br.id)})</strong>
            <span class="tabular">${escapeHTML(br.status)} | C=${(br.cumulative_score ?? 0).toFixed(2)}</span>
          </div>
          ${br.status_reason ? `<div class="kpi-sub accent-crimson">${escapeHTML(br.status_reason)}</div>` : ''}
          ${stepsHTML || '<p class="muted-note">No discrete steps recorded.</p>'}
          <div><span class="kpi-label">Answer:</span> <code>${escapeHTML(br.candidate_answer || br.answer_text || '(none)')}</code></div>
        </div>
      `;
    };

    $('branch-diff-body').innerHTML =
      renderCol('Winner Trajectory', winner, 'accent-cyan') +
      renderCol('Comparison Trajectory', rejected, 'accent-crimson');
    $('branch-diff-panel').hidden = false;
  });

  $('btn-close-diff').addEventListener('click', () => {
    $('branch-diff-panel').hidden = true;
  });

  function renderSVGNode({ x, y, w, h, title, sub, color, selected, dataAttr }) {
    const strokeW = selected ? 2.6 : 1.5;
    const fill = selected ? '#1a2838' : '#121821';
    return `
      <g class="tot-node" style="cursor:${dataAttr ? 'pointer' : 'default'}" ${dataAttr}>
        <rect x="${x - w / 2}" y="${y - h / 2}" width="${w}" height="${h}" rx="7" fill="${fill}" stroke="${color}" stroke-width="${strokeW}" />
        <text x="${x}" y="${y - 4}" text-anchor="middle" fill="#eef3f9" font-size="11.5" font-weight="600" font-family="Inter, sans-serif">${escapeHTML(title)}</text>
        <text x="${x}" y="${y + 13}" text-anchor="middle" fill="#9aa8bc" font-size="10.5" font-family="JetBrains Mono, monospace">${escapeHTML(sub)}</text>
      </g>
    `;
  }

  function renderInspector(sess) {
    const body = $('inspector-body');
    const pruneBtn = $('btn-prune-branch');
    if (!sess || !state.selectedBranchId) {
      pruneBtn.disabled = true;
      if (sess) {
        body.innerHTML = `
          <div class="kv-grid">
            <div class="kv-cell"><span>Strategy</span><strong>${escapeHTML(sess.strategy)}</strong></div>
            <div class="kv-cell"><span>Hardness H(Q)</span><strong class="tabular">${(sess.hardness ?? 0).toFixed(3)}</strong></div>
            <div class="kv-cell"><span>Allocated Budget</span><strong class="tabular">${sess.budget} tok</strong></div>
            <div class="kv-cell"><span>Saved Tokens</span><strong class="tabular accent-emerald">${sess.saved_tokens ?? 0}</strong></div>
          </div>
          <div>
            <span class="kpi-label">Winning Answer</span>
            <pre class="code-block">${escapeHTML(sess.winning_answer || '(pending)')}</pre>
          </div>
        `;
      }
      return;
    }

    const br = (sess.branches || []).find((b) => b.id === state.selectedBranchId);
    if (!br) {
      pruneBtn.disabled = true;
      return;
    }
    pruneBtn.disabled = br.status !== 'running';

    const step = state.selectedStepId ? (br.steps || []).find((s) => s.id === state.selectedStepId) : null;
    if (step) {
      body.innerHTML = `
        <div class="kv-grid">
          <div class="kv-cell"><span>Step PRM r_t</span><strong class="tabular">${step.step_score.toFixed(3)}</strong></div>
          <div class="kv-cell"><span>Cumulative C(T)</span><strong class="tabular">${step.cumulative_score.toFixed(3)}</strong></div>
          <div class="kv-cell"><span>Equations Checked</span><strong class="tabular">${step.math_checked ?? 0} (fail: ${step.math_failed ?? 0})</strong></div>
          <div class="kv-cell"><span>Step Tokens</span><strong class="tabular">${step.tokens}</strong></div>
        </div>
        <div>
          <span class="kpi-label">Verifier Verdict</span>
          <pre class="code-block">${escapeHTML(step.reason)}</pre>
        </div>
        <div>
          <span class="kpi-label">Step Reasoning Text</span>
          <pre class="code-block">${escapeHTML(step.content)}</pre>
        </div>
      `;
      return;
    }

    body.innerHTML = `
      <div class="kv-grid">
        <div class="kv-cell"><span>Branch Status</span><strong>${escapeHTML(br.status)}</strong></div>
        <div class="kv-cell"><span>Cumulative Score</span><strong class="tabular">${(br.cumulative_score ?? 0).toFixed(3)}</strong></div>
        <div class="kv-cell"><span>Reasoning Tokens</span><strong class="tabular">${br.reasoning_tokens ?? 0}</strong></div>
        <div class="kv-cell"><span>Temperature</span><strong class="tabular">${(br.temperature ?? 0).toFixed(2)}</strong></div>
      </div>
      ${br.status_reason ? `<div><span class="kpi-label">Termination Reason</span><pre class="code-block">${escapeHTML(br.status_reason)}</pre></div>` : ''}
      <div>
        <span class="kpi-label">Branch Thinking Trace</span>
        <pre class="code-block">${escapeHTML(br.thinking_text || '(empty)')}</pre>
      </div>
      <div>
        <span class="kpi-label">Branch Answer</span>
        <pre class="code-block">${escapeHTML(br.answer_text || '(none)')}</pre>
      </div>
    `;
  }

  $('btn-prune-branch').addEventListener('click', async () => {
    if (!state.selectedSessionId || !state.selectedBranchId) return;
    try {
      await api(`/api/sessions/${state.selectedSessionId}/branches/${state.selectedBranchId}/prune`, { method: 'POST' });
      await refreshSessions();
    } catch (err) {
      alert(`Prune failed: ${err.message}`);
    }
  });

  // Pareto rendering
  function renderPareto() {
    const svg = $('pareto-svg');
    const empty = $('pareto-empty');
    const tbody = $('pareto-table-body');
    const pts = state.pareto || [];
    tbody.innerHTML = '';

    if (pts.length === 0) {
      svg.style.display = 'none';
      empty.hidden = false;
      return;
    }
    svg.style.display = 'block';
    empty.hidden = true;
    $('pareto-source-note').textContent =
      state.paretoSource === 'benchmark'
        ? 'Measured across dataset evaluation sweep (Baseline vs. thinkscale regimes).'
        : 'Derived from live proxy sessions. Run Full Sweep for exact dataset ground-truth accuracy.';

    const w = 760, h = 380;
    const ml = 68, mr = 36, mt = 36, mb = 48;
    const pw = w - ml - mr, ph = h - mt - mb;

    const toX = (savePct) => ml + Math.max(0, Math.min(100, savePct)) / 100 * pw;
    const toY = (accPct) => mt + (1 - Math.max(0, Math.min(100, accPct)) / 100) * ph;

    let out = '';
    for (let v = 0; v <= 100; v += 25) {
      const y = toY(v);
      const x = toX(v);
      out += `<line x1="${ml}" y1="${y}" x2="${w - mr}" y2="${y}" stroke="#223042" stroke-width="1" />`;
      out += `<text x="${ml - 8}" y="${y + 4}" text-anchor="end" fill="#9aa8bc" font-size="11" font-family="JetBrains Mono, monospace">${v}%</text>`;
      out += `<line x1="${x}" y1="${mt}" x2="${x}" y2="${h - mb}" stroke="#223042" stroke-width="1" />`;
      out += `<text x="${x}" y="${h - mb + 18}" text-anchor="middle" fill="#9aa8bc" font-size="11" font-family="JetBrains Mono, monospace">${v}%</text>`;
    }
    out += `<text x="${w / 2}" y="${h - 10}" text-anchor="middle" fill="#9aa8bc" font-size="12" font-family="Inter, sans-serif">Reasoning Token Savings (%)</text>`;
    out += `<text x="16" y="${h / 2}" transform="rotate(-90 16 ${h / 2})" text-anchor="middle" fill="#9aa8bc" font-size="12" font-family="Inter, sans-serif">Accuracy (%)</text>`;

    const frontier = pts.filter((p) => p.is_pareto_optimal).sort((a, b) => a.token_savings_pct - b.token_savings_pct);
    if (frontier.length >= 2) {
      const d = frontier.map((p, idx) => `${idx === 0 ? 'M' : 'L'} ${toX(p.token_savings_pct)} ${toY(p.accuracy_pct)}`).join(' ');
      out += `<path d="${d}" fill="none" stroke="#38bdf8" stroke-width="2.2" stroke-dasharray="5 3" />`;
    }

    // Track placed label boxes to stagger nearby points cleanly without overlap.
    const placedLabels = [];
    pts.forEach((p) => {
      const cx = toX(p.token_savings_pct);
      const cy = toY(p.accuracy_pct);
      const fill = p.is_pareto_optimal ? '#34d399' : '#9aa8bc';
      out += `<circle cx="${cx}" cy="${cy}" r="${p.is_pareto_optimal ? 7 : 5}" fill="${fill}" stroke="#0b0f14" stroke-width="1.5" />`;

      let anchor = 'middle';
      let lx = cx;
      if (p.token_savings_pct < 15) {
        anchor = 'start';
        lx = cx + 10;
      } else if (p.token_savings_pct > 78) {
        anchor = 'end';
        lx = cx - 10;
      }

      const candidateOffsets = [-13, 20, -30, 38, -46, 54];
      let ly = cy - 13;
      const estW = Math.min(190, Math.max(80, p.label.length * 6.5));
      for (const dy of candidateOffsets) {
        const tryY = cy + dy;
        if (tryY < 14 || tryY > h - mb - 6) continue;
        const left = anchor === 'start' ? lx : (anchor === 'end' ? lx - estW : lx - estW / 2);
        const right = left + estW;
        const collides = placedLabels.some((b) =>
          Math.max(0, Math.min(right, b.right) - Math.max(left, b.left)) > 4 &&
          Math.abs(tryY - b.y) < 16
        );
        if (!collides) {
          ly = tryY;
          placedLabels.push({ left, right, y: tryY });
          break;
        }
      }

      out += `<text x="${lx}" y="${ly}" text-anchor="${anchor}" fill="#eef3f9" font-size="11" font-family="Inter, sans-serif">${escapeHTML(p.label)}</text>`;

      const tr = document.createElement('tr');
      tr.innerHTML = `
        <td>${escapeHTML(p.label)}</td>
        <td class="tabular">${(p.avg_reasoning_tokens ?? 0).toFixed(0)}</td>
        <td class="tabular">${(p.token_savings_pct ?? 0).toFixed(1)}%</td>
        <td class="tabular">${(p.accuracy_pct ?? 0).toFixed(1)}%</td>
        <td>${p.is_pareto_optimal ? '<span class="accent-emerald">Optimal</span>' : 'Dominated'}</td>
      `;
      tbody.appendChild(tr);
    });
    svg.innerHTML = out;
  }

  // Policy form
  function populatePolicyForm(p) {
    $('pol-strategy').value = p.strategy || 'auto';
    $('pol-rollouts').value = p.rollouts ?? 3;
    $('pol-max-depth').value = p.max_depth ?? 2;
    $('pol-fork-mode').value = p.fork_mode || 'auto';
    $('pol-fast-model').value = p.fast_model || '';
    $('pol-cache-ttl').value = p.cache_ttl_seconds ?? 300;
    $('pol-min-budget').value = p.min_budget ?? 256;
    $('pol-max-budget').value = p.max_budget ?? 16384;
    $('pol-gamma').value = p.gamma ?? 1.8;
    $('val-gamma').textContent = Number(p.gamma ?? 1.8).toFixed(1);
    $('pol-prune').value = p.prune_threshold ?? 0.25;
    $('val-prune').textContent = Number(p.prune_threshold ?? 0.25).toFixed(2);
    $('pol-consensus').value = p.consensus_quorum ?? 0.60;
    $('val-consensus').textContent = Number(p.consensus_quorum ?? 0.60).toFixed(2);
    $('pol-hard').value = p.hard_threshold ?? 0.70;
    $('pol-budget-cap').checked = Boolean(p.enable_budget_cap);
    $('pol-logprob-probe').checked = Boolean(p.enable_logprob_probe);
    $('pol-cache-enabled').checked = Boolean(p.cache_enabled);
    $('pol-keep-alive').checked = Boolean(p.stream_keep_alive);
  }

  $('pol-gamma').addEventListener('input', (e) => { $('val-gamma').textContent = Number(e.target.value).toFixed(1); });
  $('pol-prune').addEventListener('input', (e) => { $('val-prune').textContent = Number(e.target.value).toFixed(2); });
  $('pol-consensus').addEventListener('input', (e) => { $('val-consensus').textContent = Number(e.target.value).toFixed(2); });

  $('policy-form').addEventListener('submit', async (e) => {
    e.preventDefault();
    const status = $('policy-status');
    status.textContent = 'Saving policy...';
    try {
      const updated = await api('/api/policy', {
        method: 'PATCH',
        body: JSON.stringify({
          strategy: $('pol-strategy').value,
          rollouts: Number($('pol-rollouts').value),
          max_depth: Number($('pol-max-depth').value),
          fork_mode: $('pol-fork-mode').value,
          fast_model: $('pol-fast-model').value,
          cache_ttl_seconds: Number($('pol-cache-ttl').value),
          min_budget: Number($('pol-min-budget').value),
          max_budget: Number($('pol-max-budget').value),
          gamma: Number($('pol-gamma').value),
          prune_threshold: Number($('pol-prune').value),
          consensus_quorum: Number($('pol-consensus').value),
          hard_threshold: Number($('pol-hard').value),
          enable_budget_cap: $('pol-budget-cap').checked,
          enable_logprob_probe: $('pol-logprob-probe').checked,
          cache_enabled: $('pol-cache-enabled').checked,
          stream_keep_alive: $('pol-keep-alive').checked,
        }),
      });
      state.policy = updated;
      status.textContent = 'Policy updated.';
    } catch (err) {
      status.textContent = `Error: ${err.message}`;
    }
  });

  // Hardness Probe
  $('btn-run-probe').addEventListener('click', async () => {
    const out = $('probe-output');
    out.innerHTML = '<p class="muted-note">Running hardness estimator...</p>';
    try {
      const res = await api('/api/probe', {
        method: 'POST',
        body: JSON.stringify({ prompt: $('probe-input').value }),
      });
      const f = res.features || {};
      out.innerHTML = `
        <div class="kv-grid">
          <div class="kv-cell"><span>Hardness H(Q)</span><strong class="tabular accent-cyan">${res.hardness.toFixed(3)}</strong></div>
          <div class="kv-cell"><span>Allocated Budget</span><strong class="tabular">${res.budget} tok</strong></div>
          <div class="kv-cell"><span>Selected Tier</span><strong>${escapeHTML(res.strategy)} (${escapeHTML(res.reasoning_effort)})</strong></div>
          <div class="kv-cell"><span>Target Model</span><strong>${escapeHTML(res.target_model || 'default')}</strong></div>
          <div class="kv-cell"><span>Classifier Latency</span><strong class="tabular accent-emerald">${res.latency_ms.toFixed(3)} ms</strong></div>
          <div class="kv-cell"><span>Constraint / Sym Hits</span><strong class="tabular">${f.constraint_hits ?? 0} / ${(f.symbolic_hits ?? 0) + (f.code_hits ?? 0)}</strong></div>
        </div>
      `;
    } catch (err) {
      out.innerHTML = `<p class="accent-crimson">${escapeHTML(err.message)}</p>`;
    }
  });

  // Live Playground
  document.querySelectorAll('.preset-btn').forEach((btn) => {
    btn.addEventListener('click', () => {
      $('pg-prompt').value = btn.dataset.prompt || '';
    });
  });

  $('btn-run-playground').addEventListener('click', async () => {
    const btn = $('btn-run-playground');
    const status = $('pg-status');
    const out = $('pg-result');
    btn.disabled = true;
    status.textContent = 'Dispatching live query through thinkscale pipeline...';
    try {
      const sess = await api('/api/playground', {
        method: 'POST',
        body: JSON.stringify({ prompt: $('pg-prompt').value }),
      });
      state.lastPlaygroundSessionId = sess.id;
      $('btn-inspect-pg-tree').disabled = false;
      const hitText = sess.cache_hit ? ' (Cache HIT)' : '';
      status.textContent = `Completed session ${sess.id} in ${sess.total_ms} ms${hitText}.`;
      out.innerHTML = `
        <div class="kv-grid">
          <div class="kv-cell"><span>Strategy</span><strong>${escapeHTML(sess.strategy)}${hitText}</strong></div>
          <div class="kv-cell"><span>Hardness / Budget</span><strong class="tabular">${sess.hardness.toFixed(3)} / ${sess.budget} tok</strong></div>
          <div class="kv-cell"><span>Saved Tokens</span><strong class="tabular accent-emerald">${sess.saved_tokens} tok</strong></div>
          <div class="kv-cell"><span>Target Model</span><strong>${escapeHTML(sess.target_model || sess.model)}</strong></div>
        </div>
        <div>
          <span class="kpi-label">Winning Output</span>
          <pre class="code-block">${escapeHTML(sess.winning_answer || '(empty)')}</pre>
        </div>
      `;
      await Promise.all([refreshOverview(), refreshSessions(true), refreshPareto()]);
    } catch (err) {
      status.textContent = `Execution failed: ${err.message}`;
    } finally {
      btn.disabled = false;
    }
  });

  $('btn-inspect-pg-tree').addEventListener('click', () => {
    if (state.lastPlaygroundSessionId) {
      state.selectedSessionId = state.lastPlaygroundSessionId;
      state.selectedBranchId = null;
      state.selectedStepId = null;
      activateTab('tree');
      renderSessionList();
      renderSelectedTree();
    }
  });

  // Benchmark trigger
  async function runBenchmarkSuite() {
    const btns = [$('btn-run-benchmark'), $('btn-empty-benchmark'), $('btn-pareto-bench')].filter(Boolean);
    btns.forEach((b) => (b.disabled = true));
    $('bench-summary-pill').textContent = 'Running sweep...';
    try {
      const report = await api('/api/benchmark', {
        method: 'POST',
        body: JSON.stringify({ sweep: true }),
      });
      state.lastBenchmark = report;
      state.pareto = report.pareto_frontier || [];
      state.paretoSource = 'benchmark';
      $('bench-summary-pill').textContent = `Saved ${report.token_reduction_pct.toFixed(1)}% | Acc ${report.thinkscale_accuracy_pct.toFixed(1)}% (${report.accuracy_delta_pct >= 0 ? '+' : ''}${report.accuracy_delta_pct.toFixed(1)}%)`;

      const itemsWrap = $('bench-items-wrap');
      const itemsBody = $('bench-items-body');
      itemsBody.innerHTML = '';
      (report.items || []).forEach((it) => {
        const tr = document.createElement('tr');
        tr.innerHTML = `
          <td class="tabular">${escapeHTML(it.id)}</td>
          <td class="tabular">${it.hardness.toFixed(2)}</td>
          <td>${escapeHTML(it.strategy)}</td>
          <td class="tabular">${it.baseline_tokens}</td>
          <td class="tabular">${it.thinkscale_tokens}</td>
          <td>${it.thinkscale_correct ? '<span class="accent-emerald">PASS</span>' : '<span class="accent-crimson">FAIL</span>'}</td>
        `;
        itemsBody.appendChild(tr);
      });
      itemsWrap.hidden = false;

      activateTab('pareto');
      renderPareto();
      await Promise.all([refreshOverview(), refreshSessions(false)]);
    } catch (err) {
      $('bench-summary-pill').textContent = `Failed: ${err.message}`;
    } finally {
      btns.forEach((b) => (b.disabled = false));
    }
  }

  $('btn-run-benchmark').addEventListener('click', runBenchmarkSuite);
  $('btn-empty-benchmark').addEventListener('click', runBenchmarkSuite);
  $('btn-pareto-bench').addEventListener('click', runBenchmarkSuite);
  $('btn-refresh-sessions').addEventListener('click', () => refreshSessions(false));

  // SSE subscription for live updates
  function connectSSE() {
    const es = new EventSource('/api/events');
    const badge = $('connection-badge');
    es.onopen = () => {
      badge.className = 'status-badge status-live';
      badge.innerHTML = '<span class="dot"></span><span>SSE Live</span>';
    };
    es.onerror = () => {
      badge.className = 'status-badge status-offline';
      badge.innerHTML = '<span class="dot"></span><span>Reconnecting</span>';
    };
    ['session_started', 'branch_started', 'step_scored', 'branch_finished', 'consensus_reached', 'session_completed', 'pareto_updated'].forEach((evName) => {
      es.addEventListener(evName, () => {
        refreshOverview();
        refreshSessions(false);
        if (evName === 'pareto_updated') {
          refreshPareto();
        }
      });
    });
  }

  function statusColor(st) {
    switch (st) {
      case 'winner': return '#38bdf8';
      case 'completed': return '#34d399';
      case 'pruned_prm':
      case 'pruned_manual':
      case 'pruned_budget':
      case 'failed': return '#f87171';
      case 'consensus_halted': return '#fbbf24';
      default: return '#a78bfa';
    }
  }

  function shortStatus(st) {
    switch (st) {
      case 'pruned_prm': return 'pruned';
      case 'pruned_manual': return 'manual';
      case 'pruned_budget': return 'capped';
      case 'consensus_halted': return 'halted';
      default: return st || 'running';
    }
  }

  function truncate(s, max) {
    if (!s) return '';
    return s.length > max ? `${s.slice(0, max - 1)}…` : s;
  }

  function escapeHTML(s) {
    return String(s ?? '')
      .replace(/&/g, '&amp;')
      .replace(/</g, '&lt;')
      .replace(/>/g, '&gt;')
      .replace(/"/g, '&quot;');
  }

  refreshOverview();
  refreshSessions(true);
  refreshPareto();
  connectSSE();
})();

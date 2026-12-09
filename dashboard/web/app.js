'use strict';

(() => {
  const $ = (id) => document.getElementById(id);
  const state = { current: null, receivedAt: null, archive: null, online: false, checked: false, plantKey: '', drawer: null, busy: false, finishing: false, revision: 0, lastCompletion: '', historySignature: '', toastTimer: null, pollTimer: null };
  const feeds = [{ element: $('raw-feed'), path: '/stream/raw', failed: false, retryAt: 0 }, { element: $('analyzed-feed'), path: '/stream/analyzed', failed: false, retryAt: 0 }];
  const formatDate = (value) => {
    const date = new Date(value);
    return Number.isNaN(date.getTime()) ? 'Saved inspection' : date.toLocaleString(undefined, { day: 'numeric', month: 'short', year: 'numeric', hour: '2-digit', minute: '2-digit' });
  };
  const number = (value) => Number.isFinite(Number(value)) ? Math.max(0, Number(value)) : 0;
  const percent = (value) => Number.isFinite(Number(value)) && value !== null ? Math.min(100, Math.max(0, Number(value))) : null;
  const percentLabel = (value) => value === null ? '—' : `${Math.round(value)}%`;
  const validColor = (value) => /^#[0-9a-f]{6}$/i.test(value || '') ? value : '#dfe7d8';
  const activeSession = () => state.current && state.current.session;
  const shownSession = () => state.archive || activeSession();
  const showingDetection = () => !state.archive && !state.finishing && activeSession()?.status === 'scanning' && !!activeSession()?.active_plant_id;
  const canStart = () => state.online && !!state.current?.stream?.connected && !!state.current?.analyzer?.ready;
  const manualCompletion = () => state.current?.workflow?.completion_mode === 'manual';
  const canFinish = () => manualCompletion() && !state.archive && !state.busy && canStart() && activeSession()?.status === 'scanning' && !!state.current?.workflow?.can_finish && !!state.current?.workflow?.active_scan_token;
  const applyState = (latest) => { state.current = latest; state.receivedAt = performance.now(); };
  const el = (tag, className, text) => { const node = document.createElement(tag); if (className) node.className = className; if (text !== undefined) node.textContent = text; return node; };
  const icon = (name, className = 'icon') => {
    const svg = document.createElementNS('http://www.w3.org/2000/svg', 'svg');
    svg.setAttribute('class', className); svg.setAttribute('aria-hidden', 'true');
    const use = document.createElementNS('http://www.w3.org/2000/svg', 'use'); use.setAttribute('href', `#icon-${name}`); svg.append(use); return svg;
  };

  async function request(path, body) {
    const controller = new AbortController();
    const timer = setTimeout(() => controller.abort(), body ? 15000 : 4500);
    try {
      const options = { signal: controller.signal, cache: 'no-store', credentials: 'same-origin' };
      if (body !== undefined) { options.method = 'POST'; options.headers = { 'Content-Type': 'application/json', 'X-PlantAI': 'dashboard' }; options.body = JSON.stringify(body); }
      const response = await fetch(path, options);
      if (!response.ok) { const error = new Error('Request failed'); error.status = response.status; throw error; }
      return await response.json();
    } finally { clearTimeout(timer); }
  }

  function toast(message) {
    clearTimeout(state.toastTimer); $('toast').textContent = message; $('toast').hidden = false;
    state.toastTimer = setTimeout(() => { $('toast').hidden = true; }, 5000);
  }
  function announceCompletion(previous, current) {
    if (!previous || !current || current.id !== previous.id) return;
    const previouslyComplete = new Set((previous.plants || []).filter((plant) => plant.status === 'complete').map((plant) => plant.slot));
    const completed = (current.plants || []).find((plant) => plant.status === 'complete' && !previouslyComplete.has(plant.slot));
    if (!completed) return;
    const key = JSON.stringify([current.id, completed.slot, completed.id, completed.completed_at, completed.healthy_count, completed.unhealthy_count]);
    if (state.lastCompletion === key) return;
    state.lastCompletion = key;
    toast(`${completed.id || `Plant ${completed.slot}`} scanned · ${percentLabel(percent(completed.unhealthy_percent))} unhealthy leaves`);
  }
  function showDialog(id) { const dialog = $(id); if (!dialog.open) dialog.showModal(); }
  function closeDialog(id) { $(id).close(); }
  document.querySelectorAll('[data-close]').forEach((button) => button.addEventListener('click', () => closeDialog(button.dataset.close)));
  document.querySelectorAll('dialog').forEach((dialog) => {
    dialog.addEventListener('click', (event) => {
      if (event.target !== dialog) return;
      const bounds = dialog.getBoundingClientRect();
      if (event.clientX < bounds.left || event.clientX > bounds.right || event.clientY < bounds.top || event.clientY > bounds.bottom) dialog.close();
    });
  });

  for (const feed of feeds) {
    feed.element.addEventListener('error', () => { feed.failed = true; feed.retryAt = Date.now() + 1500; feed.element.hidden = true; });
    feed.element.addEventListener('load', () => { feed.failed = false; });
  }

  function renderAnalysisAge() {
    const analyzer = state.current?.analyzer || {};
    const visible = showingDetection() && state.online && state.current?.stream?.connected && analyzer.ready && analyzer.has_frame && !feeds[1].failed && !feeds[1].element.hidden;
    let label = 'Awaiting analysis';
    const age = analyzer.frame_age_seconds;
    if (visible) {
      if (typeof age === 'number' && Number.isFinite(age) && age >= 0 && state.receivedAt !== null) {
        const seconds = age + Math.max(0, (performance.now() - state.receivedAt) / 1000);
        label = seconds < 10 ? `≈${seconds.toFixed(1)} s old` : seconds < 60 ? `≈${Math.floor(seconds)} s old` : `≈${Math.floor(seconds / 60)} min ${Math.floor(seconds % 60)} s old`;
      } else label = 'Frame age unavailable';
    }
    if ($('analysis-age').textContent !== label) $('analysis-age').textContent = label;
    $('analysis-age').classList.toggle('has-frame', !!visible);
  }

  function renderConnection() {
    const connected = state.online && !!state.current?.stream?.connected;
    const analyzer = state.current?.analyzer || {};
    const detecting = showingDetection();
    $('analysis-card').hidden = !detecting;
    $('video-grid').classList.toggle('camera-only', !detecting);
    $('connection-alert').hidden = state.online || !state.checked;
    const status = !state.online ? (state.checked ? 'Reconnecting' : 'Connecting') : connected ? 'Stream connected' : 'Waiting for stream';
    $('stream-status-text').textContent = status;
    $('stream-status').className = `connection-pill${connected ? ' live' : !state.online ? ' loading' : ''}`;
    $('raw-live-indicator').textContent = connected ? 'Connected' : 'Not connected';
    $('raw-live-indicator').className = `subtle-status${connected ? ' is-live' : ''}`;
    $('raw-empty-title').textContent = state.online || !state.current ? 'Waiting for the glasses' : 'Reconnecting';
    $('raw-empty-copy').textContent = state.online || !state.current ? 'Your camera view will appear here.' : 'The live view will return when connected.';
    let analysisTitle = 'Waiting for video';
    let analysisCopy = 'Leaf observations will appear here.';
    if (connected && analyzer.state === 'error') { analysisTitle = 'Analysis is unavailable'; analysisCopy = 'New inspections are unavailable. Your saved plant results are safe.'; }
    else if (connected && !analyzer.ready) { analysisTitle = 'Preparing leaf analysis'; analysisCopy = 'Getting ready for your next inspection.'; }
    else if (connected && !analyzer.has_frame) { analysisTitle = activeSession()?.status === 'scanning' ? 'Looking at your plant' : 'Ready for your plant'; analysisCopy = activeSession()?.status === 'scanning' ? 'The first leaf observations will appear shortly.' : 'Scan the top QR to begin leaf analysis.'; }
    $('analysis-empty-title').textContent = analysisTitle; $('analysis-empty-copy').textContent = analysisCopy;
    for (const [index, feed] of feeds.entries()) {
      const allowed = connected && (index === 0 || (detecting && analyzer.ready && analyzer.has_frame));
      // Drop the analyzed stream between plants so its last image cannot linger
      // when a new QR starts the next scan. The raw feed stays available for QR.
      if (index === 1 && !allowed) {
        feed.element.removeAttribute('src');
        feed.failed = false;
        feed.retryAt = 0;
      }
      if (allowed && (!feed.element.hasAttribute('src') || (feed.failed && Date.now() >= feed.retryAt))) { feed.failed = false; feed.element.src = `${feed.path}?reconnect=${Date.now()}`; }
      feed.element.hidden = !allowed || feed.failed;
      (index === 0 ? $('raw-placeholder') : $('analysis-placeholder')).hidden = allowed && !feed.failed;
    }
    $('new-button').disabled = !canStart() || state.busy;
    const scanning = activeSession()?.status === 'scanning' && !state.archive;
    $('new-button').classList.toggle('button-primary', !scanning);
    $('new-button').classList.toggle('button-secondary', scanning);
    $('new-button').title = state.online && analyzer.state === 'error' ? 'Leaf analysis is unavailable. New inspections cannot start until it is restored.' : canStart() ? 'Start a new plant inspection' : 'Connect the glasses stream and wait for leaf analysis to be ready.';
    $('create-session-button').disabled = !canStart() || state.busy;
    $('history-button').disabled = !state.current?.sessions?.length;
    renderAnalysisAge();
  }

  function renderGuide(session) {
    let label = 'GETTING STARTED', title = 'Connect your glasses to begin.', copy = 'Once the live stream is ready, start a new inspection.', guideIcon = 'qr', step = 0;
    const connected = state.online && state.current?.stream?.connected;
    const manual = manualCompletion();
    const activeManualScan = manual && session?.status === 'scanning' && !state.archive;
    if (!session && connected) {
      title = canStart() ? 'Your glasses are connected.' : 'Preparing for your inspection.';
      copy = canStart() ? 'Start a new inspection and choose how many plants to scan.' : 'Leaf analysis is getting ready. You can start shortly.';
    }
    if (session) {
      label = session.status === 'complete' ? 'INSPECTION COMPLETE' : session.active_plant_id ? `Current plant · ${session.active_plant_id}` : 'SCAN YOUR NEXT PLANT';
      title = 'Scan the top QR to begin.';
      copy = manual ? 'Leaf detection starts when the QR registers. Inspect the plant, then select Finish scan.' : 'Leaf detection starts when the QR registers. Look down the plant, then scan its bottom QR.';
      step = 1;
      if (session.status === 'scanning') {
        title = 'Move slowly down the plant.';
        copy = manual ? (state.current?.workflow?.can_finish ? 'When you’ve inspected the whole plant, select Finish scan.' : 'Keep the plant in view to collect clear leaf observations.') : 'Finish by scanning the matching QR at the bottom.';
        guideIcon = 'down'; step = 2;
        if (manual && state.finishing) { title = 'Saving this plant.'; copy = 'Your leaf observations are being saved.'; guideIcon = 'check'; step = 3; }
      }
      if (session.status === 'interrupted') { label = 'SCAN PAUSED'; title = 'Resume with the top QR.'; copy = 'Start the current plant again. Completed plants are saved.'; step = 1; }
      if (session.status === 'complete') { title = 'Every plant is scanned.'; copy = 'Select a plant to explore its leaf images, or start a new inspection to scan again.'; guideIcon = 'check'; step = 4; }
      if (!connected && session.status !== 'complete') { if (!session.active_plant_id) label = 'WAITING FOR STREAM'; title = 'Reconnect your glasses to continue.'; copy = 'Completed plants are saved. Begin the current plant again with its top QR.'; guideIcon = 'camera'; step = 0; }
      // Keep the guide stable while detections update; transitions use the session state.
      if (session.status === 'awaiting_qr' && session.plants?.some((plant) => plant.status === 'retry') && connected) { title = 'Let’s scan that plant again.'; copy = 'Start at its top QR and move slowly so its leaves are clearly visible.'; }
    }
    if (!state.archive && state.online && state.current?.analyzer?.state === 'error') {
      label = 'INSPECTIONS UNAVAILABLE'; title = 'Leaf analysis is unavailable.';
      copy = 'New inspections cannot start until analysis is restored. Saved results are safe.';
      guideIcon = 'pause'; step = 0;
    }
    $('guide-label').textContent = label;
    $('guide-title').textContent = title;
    $('guide-description').textContent = copy;
    $('guide-icon').replaceChildren(icon(guideIcon));
    $('live-guidance').classList.toggle('is-active', session?.status === 'scanning');
    $('session-progress').textContent = session ? `${number(session.completed_count)} of ${number(session.expected_count)} plants scanned` : '';
    $('finish-step-label').textContent = manual ? 'Finish scan' : 'Scan bottom QR';
    $('finish-plant-button').hidden = !activeManualScan;
    $('finish-plant-button').disabled = !canFinish();
    $('finish-plant-button').setAttribute('aria-busy', String(state.finishing));
    $('finish-plant-label').textContent = state.finishing ? 'Saving…' : 'Finish scan';
    document.querySelectorAll('.scan-step').forEach((element) => {
      const index = Number(element.dataset.step);
      element.classList.toggle('active', index === step); element.classList.toggle('done', step > index);
      if (index === step) element.setAttribute('aria-current', 'step'); else element.removeAttribute('aria-current');
      const symbol = element.querySelector('.step-symbol');
      if (step > index) { symbol.replaceChildren(icon('check')); symbol.firstChild.style.width = '12px'; symbol.firstChild.style.height = '12px'; }
      else symbol.textContent = String(index);
    });
  }

  function renderPlants(session) {
    const signature = JSON.stringify([state.archive?.id || null, session?.id, session?.status, session?.expected_count, session?.plants, state.current?.workflow?.can_finish]);
    if (state.plantKey === signature) return;
    state.plantKey = signature;
    const focusedSlot = $('plant-grid').contains(document.activeElement) ? document.activeElement.dataset.slot : null;
    $('plant-grid').replaceChildren();
    $('plant-grid').hidden = !session;
    $('greenhouse-empty').hidden = !!session;
    $('plant-total').hidden = !session;
    $('plant-total').textContent = session ? String(number(session.expected_count)) : '';
    $('greenhouse-description').textContent = session ? `${number(session.completed_count)} of ${number(session.expected_count)} plants scanned` : 'Plants appear in the order you scan them.';
    if (!session) return;
    const bySlot = new Map((session.plants || []).map((plant) => [Number(plant.slot), plant]));
    for (let slot = 1; slot <= number(session.expected_count); slot++) {
      const plant = bySlot.get(slot) || { slot, status: 'waiting', id: null };
      const complete = plant.status === 'complete';
      const scanning = plant.status === 'scanning';
      const observations = number(plant.healthy_count) + number(plant.unhealthy_count);
      const collecting = scanning && session.id === activeSession()?.id && (manualCompletion() ? !state.current?.workflow?.can_finish : observations === 0);
      const interrupted = plant.status === 'interrupted' || (plant.status === 'retry' && session.status === 'interrupted');
      const incomplete = plant.status === 'retry' || interrupted;
      const hasHealth = (complete || scanning) && percent(plant.unhealthy_percent) !== null && observations > 0;
      const button = el('button', `plant-card is-${interrupted ? 'interrupted' : plant.status || 'waiting'}${hasHealth ? ' has-health' : ''}`);
      button.classList.toggle('is-collecting', collecting);
      button.type = 'button';
      button.dataset.slot = String(slot);
      button.style.setProperty('--plant-color', hasHealth ? validColor(plant.color) : '#e9edf0');
      const orb = el('span', 'plant-orb');
      orb.append(complete || scanning ? icon('leaf') : incomplete ? icon(interrupted ? 'pause' : 'retry') : el('span', 'plant-slot', String(slot).padStart(2, '0')));
      if (complete) { const badge = el('span', 'workflow-badge'); badge.append(icon('check')); orb.append(badge); }
      else if (collecting) { const badge = el('span', 'workflow-badge is-collecting', '…'); badge.setAttribute('aria-hidden', 'true'); orb.append(badge); }
      const name = plant.id || `Plant ${String(slot).padStart(2, '0')}`;
      button.append(orb, el('span', 'plant-name', name));
      button.title = name;
      const result = complete ? `${percentLabel(percent(plant.unhealthy_percent))} unhealthy` : scanning ? 'Scanning' : interrupted ? 'Interrupted' : incomplete ? 'Incomplete · retry' : 'Awaiting scan';
      button.append(el('span', 'plant-result', result));
      let detail = '';
      if (scanning) { detail = collecting ? 'Awaiting observations' : 'Observations recorded'; button.append(el('span', 'plant-detail', detail)); }
      button.setAttribute('aria-label', `${name}, ${result}${detail ? `, ${detail}` : ''}${complete ? '. Scan complete. View leaf images.' : ''}`);
      if (complete) { button.setAttribute('aria-haspopup', 'dialog'); button.setAttribute('aria-pressed', 'false'); button.addEventListener('click', () => openPlant(session.id, slot)); }
      else { button.setAttribute('aria-disabled', 'true'); button.tabIndex = -1; }
      $('plant-grid').append(button);
    }
    renderPlantSelection();
    if (focusedSlot) $('plant-grid').querySelector(`[data-slot="${Number(focusedSlot)}"]`)?.focus({ preventScroll: true });
  }

  function renderPlantSelection() {
    const session = shownSession();
    $('plant-grid').querySelectorAll('.plant-card').forEach((button) => {
      const selected = !!state.drawer && state.drawer.sessionId === session?.id && Number(button.dataset.slot) === Number(state.drawer.slot);
      button.classList.toggle('is-selected', selected);
      if (button.hasAttribute('aria-pressed')) button.setAttribute('aria-pressed', String(selected));
    });
  }

  function renderArchive(session) {
    const archived = !!state.archive;
    $('archive-banner').hidden = !archived; $('archive-workspace').hidden = !archived; $('live-workspace').hidden = archived; $('live-guidance').hidden = archived;
    $('page-title').textContent = archived ? 'Saved inspection' : 'Plant inspection';
    $('page-description').textContent = session ? `${archived ? 'Saved' : 'Current'} inspection · ${formatDate(session.created_at)}` : 'Connect your glasses to start an inspection.';
    if (!archived) return;
    $('archive-date').textContent = formatDate(session.created_at);
    $('archive-plant-count').textContent = String(number(session.completed_count));
    const completed = (session.plants || []).filter((plant) => plant.status === 'complete');
    $('archive-healthy-count').textContent = String(completed.reduce((total, plant) => total + number(plant.healthy_count), 0));
    $('archive-unhealthy-count').textContent = String(completed.reduce((total, plant) => total + number(plant.unhealthy_count), 0));
  }
  function render() {
    const session = shownSession();
    renderConnection(); renderGuide(activeSession()); renderPlants(session); renderArchive(session);
    if ($('history-dialog').open) renderHistory();
  }

  async function poll() {
    const previous = activeSession();
    const revision = state.revision;
    try {
      const latest = await request('/api/state');
      if (revision === state.revision && !state.finishing) {
        applyState(latest); state.online = true;
        announceCompletion(previous, activeSession());
      }
    }
    catch (_) { if (revision === state.revision && !state.finishing) state.online = false; }
    state.checked = true;
    render();
    state.pollTimer = setTimeout(poll, 500);
  }

  $('finish-plant-button').addEventListener('click', async () => {
    if (!canFinish()) return;
    const previous = activeSession();
    const selection = { session_id: previous.id, scan_token: state.current.workflow.active_scan_token };
    const activePlant = (previous.plants || []).find((plant) => plant.status === 'scanning');
    state.busy = true; state.finishing = true; state.revision += 1;
    renderConnection(); renderGuide(previous);
    try {
      const response = await request('/api/plants/finish', selection);
      const finished = response.session || response;
      if (finished?.id === selection.session_id && Array.isArray(finished.plants)) {
        state.current.session = finished;
        state.current.workflow = { ...state.current.workflow, can_finish: false, active_scan_token: null };
        announceCompletion(previous, finished);
      }
      try { applyState(await request('/api/state')); state.online = true; announceCompletion(previous, activeSession()); }
      catch (_) { state.online = false; toast('Plant saved. Reconnecting to load the next step.'); }
    } catch (error) {
      // A lost response can follow a successful save. Read the current session before
      // offering a retry, and keep the original scan token for this request only.
      try { applyState(await request('/api/state')); state.online = true; }
      catch (_) { state.online = false; }
      const saved = activeSession()?.id === selection.session_id && activeSession()?.plants?.some((plant) => plant.slot === activePlant?.slot && plant.id === activePlant?.id && plant.status === 'complete');
      if (saved) announceCompletion(previous, activeSession());
      else if (!state.online) toast('The result could not be confirmed. Reconnect before trying again.');
      else if (error.status === 409) toast('This scan has changed. Follow the current plant instructions.');
      else toast('Keep the plant in view to collect clear leaf observations, then try again.');
    } finally {
      state.busy = false; state.finishing = false; state.revision += 1;
      render();
    }
  });

  $('new-button').addEventListener('click', () => {
    if (!canStart()) return;
    $('plant-count').value = ''; $('plant-count').removeAttribute('aria-invalid'); $('session-error').textContent = '';
    showDialog('session-dialog'); $('plant-count').focus();
  });
  $('plant-count').addEventListener('input', () => { $('plant-count').removeAttribute('aria-invalid'); $('session-error').textContent = ''; });
  $('session-form').addEventListener('submit', async (event) => {
    event.preventDefault();
    if (state.busy) return;
    const count = Number($('plant-count').value);
    // This bound is an implementation detail, never part of the visitor-facing UI.
    if (!Number.isInteger(count) || count < 1 || count > 6) { $('session-error').textContent = 'Please enter a valid number of plants.'; $('plant-count').setAttribute('aria-invalid', 'true'); $('plant-count').focus(); return; }
    if (!canStart()) { $('session-error').textContent = 'Wait for the glasses stream and leaf analysis to be ready.'; return; }
    state.busy = true; renderConnection(); $('create-session-button').textContent = 'Starting inspection…';
    try {
      await request('/api/sessions', { plant_count: count });
      state.archive = null; state.plantKey = '';
      closeDialog('session-dialog');
      applyState(await request('/api/state')); state.online = true; render();
      toast('Inspection started. Scan your first plant’s top QR.');
    } catch (_) { $('session-error').textContent = 'The inspection could not start. Check the stream and try again.'; }
    finally { state.busy = false; $('create-session-button').replaceChildren(document.createTextNode('Start inspection '), icon('arrow')); renderConnection(); }
  });

  function renderHistory() {
    const sessions = state.current?.sessions || [];
    const signature = JSON.stringify([sessions, activeSession()?.id]);
    if (state.historySignature === signature) return;
    state.historySignature = signature;
    const list = $('history-list'); list.replaceChildren();
    if (!sessions.length) { list.append(el('p', 'history-empty', 'Your saved inspections will appear here.')); return; }
    sessions.forEach((session) => {
      const button = el('button', 'history-row'); button.type = 'button';
      button.append(icon('greenhouse'));
      const copy = el('span', 'history-row-copy');
      copy.append(el('strong', '', formatDate(session.created_at)), el('small', '', `${number(session.completed_count)} of ${number(session.expected_count)} plants scanned`));
      button.append(copy);
      if (session.id === activeSession()?.id) button.append(el('span', 'history-row-status', 'Current'));
      button.append(icon('arrow', 'icon history-row-arrow'));
      button.addEventListener('click', async () => {
        if (session.id === activeSession()?.id) { state.archive = null; state.plantKey = ''; closeDialog('history-dialog'); render(); return; }
        button.disabled = true;
        try { const saved = await request(`/api/sessions/${encodeURIComponent(session.id)}`); state.archive = saved.session || saved; state.plantKey = ''; closeDialog('history-dialog'); render(); }
        catch (_) { toast('This inspection could not be opened. Please try again.'); }
        finally { button.disabled = false; }
      });
      list.append(button);
    });
  }
  $('history-button').addEventListener('click', () => { renderHistory(); showDialog('history-dialog'); });
  $('return-button').addEventListener('click', () => { state.archive = null; state.plantKey = ''; render(); });

  async function openPlant(sessionId, slot) {
    const selection = { sessionId, slot, token: Symbol('drawer') }; state.drawer = selection;
    renderPlantSelection();
    $('drawer-loading').textContent = 'Loading plant observations…'; $('drawer-loading').hidden = false; $('drawer-content').hidden = true;
    $('drawer-title').textContent = 'Plant observations';
    showDialog('plant-drawer');
    try {
      const response = await request(`/api/plants?session=${encodeURIComponent(sessionId)}&slot=${encodeURIComponent(slot)}`);
      if (state.drawer?.token !== selection.token) return;
      const plant = response.plant || response;
      $('drawer-title').textContent = plant.id || `Plant ${slot}`;
      document.querySelector('.drawer-plant-icon').style.setProperty('--plant-color', validColor(plant.color));
      const value = percent(plant.unhealthy_percent);
      $('drawer-percent').replaceChildren(document.createTextNode(value === null ? '—' : String(Math.round(value))), el('span', '', value === null ? '' : '%'));
      $('drawer-healthy').textContent = String(number(plant.healthy_count)); $('drawer-unhealthy').textContent = String(number(plant.unhealthy_count));
      const total = number(plant.healthy_count) + number(plant.unhealthy_count);
      $('drawer-observed').textContent = `${total} leaf ${total === 1 ? 'observation' : 'observations'} saved for this plant.`;
      renderCrops(plant.crops || [], 'unhealthy'); renderCrops(plant.crops || [], 'healthy');
      $('drawer-reset-area').hidden = sessionId !== activeSession()?.id || plant.status !== 'complete' || !!state.archive;
      $('drawer-loading').hidden = true; $('drawer-content').hidden = false;
    } catch (_) { if (state.drawer?.token === selection.token) $('drawer-loading').textContent = 'These plant observations could not be opened. Please close this panel and try again.'; }
  }

  function renderCrops(crops, status) {
    const matches = crops.filter((crop) => crop.status === status);
    $(`${status}-crop-count`).textContent = String(matches.length);
    const container = $(`${status}-crops`); container.replaceChildren();
    if (!matches.length) { container.append(el('p', 'crop-empty', `No ${status} leaf images were saved for this plant.`)); return; }
    matches.forEach((crop, index) => {
      const card = el('div', 'crop-card'); const image = el('img');
      image.alt = `${status === 'healthy' ? 'Healthy' : 'Unhealthy'} leaf observation ${index + 1}`;
      image.loading = 'lazy'; image.decoding = 'async';
      // Only same-origin image URLs are accepted, including when reading persisted data.
      try { const url = new URL(crop.url, window.location.origin); if (url.origin !== window.location.origin || !['http:', 'https:'].includes(url.protocol)) throw new Error(); image.src = url.pathname + url.search; }
      catch (_) { card.append(el('span', 'crop-image-error', 'Leaf image is unavailable')); }
      image.addEventListener('error', () => { image.hidden = true; if (!card.querySelector('.crop-image-error')) card.append(el('span', 'crop-image-error', 'Leaf image is unavailable')); });
      card.append(image); container.append(card);
    });
  }
  $('plant-drawer').addEventListener('close', () => {
    const selection = state.drawer; state.drawer = null; renderPlantSelection();
    if (selection?.sessionId === shownSession()?.id) $('plant-grid').querySelector(`[data-slot="${Number(selection.slot)}"]`)?.focus({ preventScroll: true });
  });
  $('reset-plant-button').addEventListener('click', () => { if (state.drawer?.sessionId === activeSession()?.id && !state.archive) showDialog('reset-dialog'); });
  $('confirm-reset-button').addEventListener('click', async () => {
    if (state.busy || !state.drawer || state.drawer.sessionId !== activeSession()?.id || state.archive) return;
    const selection = state.drawer; state.busy = true; $('confirm-reset-button').disabled = true;
    try {
      await request('/api/plants/reset', { session_id: selection.sessionId, slot: selection.slot });
      closeDialog('reset-dialog'); closeDialog('plant-drawer'); state.plantKey = ''; state.lastCompletion = '';
      applyState(await request('/api/state')); state.online = true; render();
      toast('Plant reset. Start again with its top QR.');
    } catch (_) { toast('This plant could not be reset. Please try again.'); }
    finally { state.busy = false; $('confirm-reset-button').disabled = false; renderConnection(); }
  });

  document.addEventListener('visibilitychange', () => { if (!document.hidden) { for (const feed of feeds) { if (feed.failed) feed.retryAt = 0; } } });
  setInterval(renderAnalysisAge, 250);
  poll();
})();

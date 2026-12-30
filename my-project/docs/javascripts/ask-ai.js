import { Marked, Renderer } from '../assets/vendor/ask-ai/marked.esm.js';
import DOMPurify from '../assets/vendor/ask-ai/purify.esm.mjs';
import { courseImagePath, readEvents, requestHistory, sourcePageTitle, trustedDocURL, validatedNavigation, validatedSources } from './ask-ai-core.js?v=20261230-1';

const root = document.querySelector('[data-tm-ai-root]');
if (root && !root.dataset.initialized) initialize(root);

function initialize(root) {
  root.dataset.initialized = 'true';
  const english = document.documentElement.lang === 'en';
  const ui = (zh, en) => english ? en : zh;
  const $ = selector => root.querySelector(selector);
  const panel = $('.tm-ai__panel');
  const launcher = $('[data-ai-open]');
  const thread = $('[data-ai-thread]');
  const messages = $('[data-ai-messages]');
  const welcome = $('[data-ai-welcome]');
  const composer = $('[data-ai-form]');
  const input = $('[data-ai-input]');
  const send = $('[data-ai-send]');
  const notice = $('[data-ai-notice]');
  const modeLabel = $('[data-ai-mode]');
  const mobile = matchMedia('(max-width: 767px)');
  const siteBase = new URL('../', import.meta.url);
  const docsBase = root.dataset.docsBase;
  let courseImages = {};
  try {
    const inventory = JSON.parse(root.dataset.courseImages || '{}');
    if (inventory && typeof inventory === 'object' && !Array.isArray(inventory)) courseImages = inventory;
  } catch {}
  const storageKey = 'techmind.docs-agent.v1';
  const navigationStorageKey = 'techmind.docs-agent.navigation.v1';
  const clientStorageKey = 'techmind.docs-agent.client.v1';
  let clientSession;
  try {
    const saved = JSON.parse(sessionStorage.getItem(clientStorageKey) || 'null');
    if (saved?.expires > Date.now() && /^[0-9a-f]{8}-[0-9a-f]{4}-4[0-9a-f]{3}-[89ab][0-9a-f]{3}-[0-9a-f]{12}$/i.test(saved.id)) clientSession = saved;
  } catch {}
  function clientID() {
    if (!clientSession || clientSession.expires <= Date.now()) {
      clientSession = { id: crypto.randomUUID(), expires: Date.now() + 30 * 60 * 1000 };
      try { sessionStorage.setItem(clientStorageKey, JSON.stringify(clientSession)); } catch {}
    }
    return clientSession.id;
  }
  const markdownRenderer = new Renderer();
  markdownRenderer.html = () => '';
  const markdown = new Marked({ gfm: true, breaks: false, async: false, renderer: markdownRenderer });
  const escapeHTML = text => text.replace(/[&<>"']/g, value => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;' })[value]);
  // Protect TeX before Markdown treats \( and \[ as escaped punctuation. Code
  // fences/code spans keep their own lexer precedence and are never typeset.
  markdown.use({ extensions: [{
    name: 'techmindMath', level: 'inline',
    start(source) { const match = /\\[([]|\$/.exec(source); return match?.index; },
    tokenizer(source) {
      const match = /^(?:\\\(([\s\S]+?)\\\)|\\\[([\s\S]+?)\\\]|\$\$([\s\S]+?)\$\$|\$(?!\$)([^\n$]+?)\$(?!\$))/.exec(source);
      if (!match) return undefined;
      return { type: 'techmindMath', raw: match[0], text: match[1] ?? match[2] ?? match[3] ?? match[4], display: match[2] !== undefined || match[3] !== undefined };
    },
    renderer(token) { return `<code class="tm-ai__math-${token.display ? 'display' : 'inline'}">${escapeHTML(token.text)}</code>`; },
  }] });
  const arrowIcon = '<svg viewBox="0 0 24 24" fill="currentColor" aria-hidden="true"><path fill-rule="evenodd" d="M11.293 5.293a1 1 0 0 1 1.414 0l5 5a1 1 0 0 1-1.414 1.414L13 8.414V18a1 1 0 1 1-2 0V8.414l-3.293 3.293a1 1 0 0 1-1.414-1.414l5-5Z" clip-rule="evenodd"/></svg>';
  const copyIcon = '<svg viewBox="0 0 24 24" fill="none" aria-hidden="true"><rect x="8" y="3" width="12" height="14" rx="3" stroke="currentColor" stroke-width="1.6"/><path d="M16 17v1a3 3 0 0 1-3 3H7a3 3 0 0 1-3-3v-8a3 3 0 0 1 3-3h1" stroke="currentColor" stroke-width="1.6"/></svg>';
  let turns = [];
  let selectedMode = 'answer';
  let controller = null;
  let operation = 0;
  let returnFocus = launcher;
  let pinnedToBottom = true;
  const reducedMotion = matchMedia('(prefers-reduced-motion: reduce)');
  const segmenter = typeof Intl.Segmenter === 'function' ? new Intl.Segmenter() : null;
  let scrollFrame = null;
  let restoredScrollPending = false;
  let turnstilePromise = null;

  function announce(text) { $('[data-ai-announcement]').textContent = text; }
  function setNotice(text = '') { notice.textContent = text; notice.hidden = !text; }
  function setMode(mode) {
    selectedMode = ['answer', 'find', 'guide'].includes(mode) ? mode : 'answer';
    modeLabel.hidden = selectedMode === 'answer';
    modeLabel.querySelector('span').textContent = selectedMode === 'find' ? ui('查找笔记', 'Find notes') : ui('制定学习计划', 'Plan my studies');
    input.placeholder = selectedMode === 'find' ? ui('想查找哪个知识点？', 'Which topic are you looking for?') : selectedMode === 'guide' ? ui('你想学什么？', 'What would you like to learn?') : ui('输入问题，或追问这页笔记…', 'Ask about this page or follow up…');
    input.setAttribute('aria-label', input.placeholder);
  }

  function open() {
    returnFocus = document.activeElement;
    root.classList.add('is-open');
    document.body.classList.add('tm-ai-open');
    launcher.setAttribute('aria-expanded', 'true');
    panel.setAttribute('aria-hidden', 'false');
    panel.inert = false;
    // Wait for the hidden launcher to be replaced by the visible panel before
    // restoring focus. Phones land on the close button so the keyboard stays down.
    const focusTarget = mobile.matches ? $('[data-ai-close]') : input;
    const focusPanel = () => {
      if (!root.classList.contains('is-open') || panel.inert) return;
      if (getComputedStyle(panel).visibility === 'hidden') return requestAnimationFrame(focusPanel);
      focusTarget.focus({ preventScroll: true });
    };
    requestAnimationFrame(focusPanel);
    positionRestoredConversation();
    scheduleFollowScroll();
    if (root.dataset.siteKey) loadTurnstile().catch(() => {});
  }

  function close() {
    root.classList.remove('is-open');
    document.body.classList.remove('tm-ai-open');
    launcher.setAttribute('aria-expanded', 'false');
    panel.setAttribute('aria-hidden', 'true');
    panel.inert = true;
    const target = returnFocus?.isConnected && !panel.contains(returnFocus) ? returnFocus : launcher;
    target.focus({ preventScroll: true });
  }

  function updateInput() {
    input.style.height = '32px';
    input.style.height = `${Math.min(122, Math.max(32, input.scrollHeight))}px`;
    send.disabled = !controller && !input.value.trim();
  }

  function updateBusy(busy) {
    send.innerHTML = busy ? '<svg viewBox="0 0 24 24" fill="currentColor" aria-hidden="true"><rect x="6.5" y="6.5" width="11" height="11" rx="1.5"/></svg>' : arrowIcon;
    send.setAttribute('aria-label', busy ? 'Stop response' : 'Send message');
    send.type = busy ? 'button' : 'submit';
    send.disabled = !busy && !input.value.trim();
    panel.setAttribute('aria-busy', String(busy));
    for (const button of messages.querySelectorAll('[data-ai-regenerate], [data-ai-retry]')) button.disabled = busy;
  }

  function atBottom() { return thread.scrollHeight - thread.scrollTop - thread.clientHeight < 80; }
  function followScroll(force = false) {
    if (force || pinnedToBottom) thread.scrollTop = thread.scrollHeight;
    $('[data-ai-bottom]').hidden = atBottom();
  }
  function positionRestoredConversation() {
    if (!restoredScrollPending || !root.classList.contains('is-open')) return;
    restoredScrollPending = false;
    const latest = turns.at(-1)?.element;
    if (!latest) return;
    // Start with the question and the first paragraph, even on a short screen.
    thread.scrollTop += latest.getBoundingClientRect().top - thread.getBoundingClientRect().top - 16;
    pinnedToBottom = atBottom();
    $('[data-ai-bottom]').hidden = pinnedToBottom;
  }
  function scheduleFollowScroll() {
    if (scrollFrame !== null) return;
    scrollFrame = requestAnimationFrame(() => {
      scrollFrame = null;
      // Read the current state at paint time: a user who has meanwhile scrolled
      // up or closed the panel must not be pulled back by an old layout task.
      if (root.classList.contains('is-open')) followScroll();
    });
  }
  function currentPage() {
    const relative = location.pathname.startsWith(siteBase.pathname) ? location.pathname.slice(siteBase.pathname.length) : '';
    const url = trustedDocURL(`${relative}${location.hash}`, docsBase);
    return url || undefined;
  }

  function localDocumentURL(canonical) {
    const safe = trustedDocURL(canonical, docsBase);
    if (!safe) return null;
    const url = new URL(safe);
    const base = new URL(docsBase);
    return new URL(`${url.pathname.slice(base.pathname.length)}${url.hash}`, siteBase).href;
  }

  function prepareDocumentNavigation(canonical) {
    const target = localDocumentURL(canonical);
    if (!target) return null;
    save();
    if (mobile.matches) close();
    else {
      try { sessionStorage.setItem(navigationStorageKey, JSON.stringify({ target, expires: Date.now() + 30000 })); } catch {}
    }
    return target;
  }

  function save() {
    // Session-only, bounded, no server-side chat store. New chat clears it.
    try {
      const saved = turns.filter(turn => turn.complete).slice(-6).map(({ question, answer, mode, sources, vote }) => ({ question, answer, mode, sources, vote }));
      const value = JSON.stringify({ expires: Date.now() + 30 * 60 * 1000, turns: saved });
      if (value.length <= 60000) sessionStorage.setItem(storageKey, value);
    } catch {}
  }

  function renderMarkdown(turn, container) {
    try { renderRichMarkdown(turn, container); }
    catch { container.textContent = turn.answer; }
  }

  function renderRichMarkdown(turn, container) {
    const html = markdown.parse(turn.answer);
    const fragment = DOMPurify.sanitize(html, {
      RETURN_DOM_FRAGMENT: true,
      ALLOWED_TAGS: ['p','br','strong','em','del','s','a','ul','ol','li','blockquote','pre','code','h1','h2','h3','h4','hr','table','thead','tbody','tr','th','td'],
      ALLOWED_ATTR: ['href','title','start','colspan','rowspan','class'],
      ALLOW_DATA_ATTR: false,
      ALLOW_ARIA_ATTR: false,
    });
    for (const anchor of fragment.querySelectorAll('a')) {
      const url = trustedDocURL(anchor.getAttribute('href'), docsBase);
      const source = turn.sources.find(item => item.url === url);
      if (!source) anchor.replaceWith(...anchor.childNodes);
      else { anchor.href = localDocumentURL(source.url); anchor.dataset.aiDocument = source.url; }
    }
    for (const math of fragment.querySelectorAll('code.tm-ai__math-display, code.tm-ai__math-inline')) {
      const span = document.createElement('span');
      span.className = 'tm-ai__math';
      span.textContent = math.classList.contains('tm-ai__math-display') ? `\\[${math.textContent}\\]` : `\\(${math.textContent}\\)`;
      math.replaceWith(span);
    }
    const walker = document.createTreeWalker(fragment, NodeFilter.SHOW_TEXT);
    const nodes = [];
    while (walker.nextNode()) {
      const node = walker.currentNode;
      if (!node.parentElement?.closest('a,pre,code,.tm-ai__math') && /\[\d{1,2}(?:\s*,\s*\d{1,2})*\]/.test(node.textContent)) nodes.push(node);
    }
    for (const node of nodes) {
      const content = document.createDocumentFragment();
      const pattern = /\[(\d{1,2}(?:\s*,\s*\d{1,2})*)\]/g;
      let offset = 0;
      for (const match of node.textContent.matchAll(pattern)) {
        const prefix = node.textContent.slice(offset, match.index);
        const cited = match[1].split(',').map(Number).map(id => turn.sources.find(source => source.id === id)).filter(Boolean);
        // Keep a trailing footnote with the last Chinese character and punctuation.
        const tail = cited.length === 1 && prefix.match(/[\u3400-\u9fff][ \t]*$/u)?.[0];
        content.append(tail ? prefix.slice(0, -tail.length) : prefix);
        if (!cited.length) content.append(match[0]);
        for (const source of cited) {
          const anchor = document.createElement('a');
          anchor.className = 'tm-ai__citation';
          anchor.textContent = source.id;
          anchor.href = localDocumentURL(source.url);
          anchor.dataset.aiDocument = source.url;
          anchor.title = source.title;
          anchor.setAttribute('aria-label', `Source ${source.id}: ${source.title}`);
          content.append(anchor);
        }
        offset = match.index + match[0].length;
        const punctuation = node.textContent.slice(offset).match(/^[，。！？；：、,.!?;:]+/u)?.[0];
        if (cited.length && (tail || punctuation)) {
          const group = document.createElement('span');
          group.className = 'tm-ai__citation-end';
          group.append(tail || '', content.lastChild, punctuation || '');
          content.append(group);
          offset += punctuation?.length || 0;
        }
      }
      content.append(node.textContent.slice(offset));
      node.replaceWith(content);
    }
    for (const block of fragment.querySelectorAll('pre')) {
      const button = document.createElement('button');
      button.type = 'button';
      button.className = 'tm-ai__code-copy';
      button.textContent = ui('复制代码', 'Copy code');
      button.dataset.aiCopyCode = '';
      const language = block.querySelector('code')?.className.match(/language-([\w+#.-]+)/)?.[1];
      const label = document.createElement('span');
      label.className = 'tm-ai__language';
      label.textContent = language || 'Code';
      block.prepend(label, button);
    }
    for (const table of fragment.querySelectorAll('table')) {
      const wrapper = document.createElement('div');
      wrapper.className = 'tm-ai__table-wrap';
      table.replaceWith(wrapper); wrapper.append(table);
    }
    container.replaceChildren(fragment);
  }

  function sourceCard(source) {
    const card = document.createElement('a');
    card.className = 'tm-ai__source-card';
    card.href = localDocumentURL(source.url);
    card.dataset.aiDocument = source.url;
    card.title = source.title;
    const title = document.createElement('strong');
    title.textContent = sourcePageTitle(source.title);
    const imageFrame = document.createElement('div');
    imageFrame.className = 'tm-ai__source-image';
    const image = document.createElement('img');
    image.src = new URL(courseImagePath(source.url, docsBase, courseImages), siteBase).href;
    image.alt = ''; image.loading = 'lazy'; image.decoding = 'async';
    image.addEventListener('error', () => imageFrame.remove(), { once: true });
    imageFrame.append(image); card.append(imageFrame);
    const content = document.createElement('div'); content.className = 'tm-ai__source-content';
    const label = document.createElement('small');
    label.textContent = ui('相关笔记', 'Related notes');
    content.append(label, title);
    const arrow = document.createElement('span');
    arrow.textContent = '→';
    arrow.setAttribute('aria-hidden', 'true');
    card.append(content, arrow);
    return card;
  }

  function renderSources(turn) {
    const area = turn.element.querySelector('[data-ai-sources]');
    area.replaceChildren();
    if (!turn.sources.length) return;
    // The original answer ends with one visible Related page, not an invented
    // Sources accordion or a stack of duplicate chapter cards. All retrieved
    // sections remain reachable through the answer's numbered citations; find
    // mode also lists its page candidates in the answer itself.
    const citation = turn.element.querySelector('.tm-ai__citation');
    const first = turn.sources.find(item => item.url === citation?.dataset.aiDocument);
    area.append(sourceCard(first || turn.sources[0]));
  }

  function makeAction(label, icon, extra = {}) {
    const button = document.createElement('button');
    button.type = 'button'; button.className = 'tm-ai__icon-button';
    button.setAttribute('aria-label', label); button.title = label; button.innerHTML = icon;
    for (const [key, value] of Object.entries(extra)) button.dataset[key] = value;
    return button;
  }

  function renderActions(turn) {
    const actions = turn.element.querySelector('[data-ai-actions]');
    actions.replaceChildren();
    if (!turn.answer || !turn.complete) return;
    const copy = makeAction(ui('复制回答', 'Copy answer'), copyIcon, { aiCopy: '' });
    const like = makeAction(ui('有帮助（仅当前会话）', 'Helpful'), '<svg viewBox="0 0 24 24" fill="none" aria-hidden="true"><path d="M7 10v10H4a1 1 0 0 1-1-1v-8a1 1 0 0 1 1-1h3Zm0 0 5-7h1a2 2 0 0 1 2 2l-1 5h5a2 2 0 0 1 2 2l-2 7a2 2 0 0 1-2 1H7" stroke="currentColor" stroke-width="1.6" stroke-linecap="round" stroke-linejoin="round"/></svg>', { aiVote: 'up' });
    const dislike = makeAction(ui('没帮助（仅当前会话）', 'Not helpful'), '<svg viewBox="0 0 24 24" fill="none" aria-hidden="true"><g transform="rotate(180 12 12)"><path d="M7 10v10H4a1 1 0 0 1-1-1v-8a1 1 0 0 1 1-1h3Zm0 0 5-7h1a2 2 0 0 1 2 2l-1 5h5a2 2 0 0 1 2 2l-2 7a2 2 0 0 1-2 1H7" stroke="currentColor" stroke-width="1.6" stroke-linecap="round" stroke-linejoin="round"/></g></svg>', { aiVote: 'down' });
    like.setAttribute('aria-pressed', String(turn.vote === 'up'));
    dislike.setAttribute('aria-pressed', String(turn.vote === 'down'));
    const regenerate = makeAction(ui('重新生成', 'Regenerate'), '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><path d="M20 4v6h-6M4 20v-6h6M20 10a8 8 0 0 0-14-3M4 14a8 8 0 0 0 14 3"/></svg>', { aiRegenerate: '' });
    const note = document.createElement('span');
    note.className = 'tm-ai__action-note';
    actions.append(copy, like, dislike, regenerate, note);
  }

  function startProgress(turn) {
    const details = document.createElement('details');
    details.className = 'tm-ai__progress is-running';
    const summary = document.createElement('summary');
    const list = document.createElement('ol');
    details.append(summary, list);
    const status = turn.element.querySelector('[data-ai-status]');
    turn.element.querySelector('.tm-ai__progress')?.remove();
    status.before(details);
    const start = performance.now();
    let current;
    function completeStep() {
      if (!current) return;
      current.classList.add('is-done');
      current.textContent = current.dataset.result;
    }
    function step(label, result = label) {
      if (current?.textContent === label) return;
      completeStep();
      current = document.createElement('li');
      current.textContent = label;
      current.dataset.result = result;
      list.append(current);
      summary.textContent = label;
    }
    function finish(result) {
      const seconds = ((performance.now() - start) / 1000).toFixed(1);
      details.classList.remove('is-running');
      if (result === 'done') completeStep();
      summary.textContent = result === 'done' ? ui(`用时 ${seconds} 秒`, `Worked for ${seconds}s`) : `${result} · ${seconds}${ui(" 秒", "s")}`;
    }
    return { step, finish };
  }

  function createTurn(question, mode, previous = {}) {
    const turn = { question, mode, answer: '', sources: [], complete: false, ...previous };
    const article = document.createElement('article');
    article.className = 'tm-ai__turn';
    const user = document.createElement('p'); user.className = 'tm-ai__user'; user.textContent = question;
    const status = document.createElement('p'); status.className = 'tm-ai__status'; status.dataset.aiStatus = ''; status.setAttribute('role', 'status');
    status.hidden = true;
    const answer = document.createElement('div'); answer.className = 'tm-ai__answer'; answer.dataset.aiAnswer = '';
    const sources = document.createElement('div'); sources.className = 'tm-ai__sources'; sources.dataset.aiSources = '';
    const actions = document.createElement('div'); actions.className = 'tm-ai__actions'; actions.dataset.aiActions = '';
    article.append(user, status, answer, sources, actions);
    messages.append(article); turn.element = article;
    welcome.hidden = true;
    if (turn.complete) { status.hidden = true; renderMarkdown(turn, answer); renderSources(turn); renderActions(turn); renderMath(turn); }
    return turn;
  }

  function renderAnswer(turn) {
    renderMarkdown(turn, turn.element.querySelector('[data-ai-answer]'));
    renderMath(turn);
    followScroll();
  }

  // Smooth out bursts without delaying the network reader. Only reveal new
  // replies, and catch up quickly if a large chunk arrives in one event.
  function answerStream(turn, signal) {
    let pending = '';
    let ended = false;
    let timer;
    let resolveDrain;
    const drained = new Promise(resolve => { resolveDrain = resolve; });
    function tick() {
      timer = null;
      if (signal.aborted || !pending) return;
      let end = pending.length;
      if (!reducedMotion.matches && !document.hidden && root.classList.contains('is-open')) {
        const count = Math.max(1, Math.ceil(pending.length / 14));
        const boundary = segmenter?.segment(pending).containing(count - 1);
        end = boundary ? boundary.index + boundary.segment.length
          : Array.from(pending).slice(0, count).join('').length;
      }
      turn.answer += pending.slice(0, end);
      pending = pending.slice(end);
      renderAnswer(turn);
      if (pending) timer = setTimeout(tick, 25);
      else if (ended) resolveDrain();
    }
    function stop() {
      clearTimeout(timer);
      resolveDrain();
    }
    signal.addEventListener('abort', stop, { once: true });
    return {
      push(text) {
        if (turn.answer.length + pending.length + text.length > 64000) throw new Error(ui('回答过长，已停止生成。', 'Stopped because the answer was too long.'));
        pending += text;
        if (!timer) timer = setTimeout(tick, 16);
      },
      finish() {
        ended = true;
        if (!pending) resolveDrain();
        return drained;
      },
      stop,
    };
  }

  function renderMath(turn) {
    const target = turn.element.querySelector('[data-ai-answer]');
    // Existing local page math runtime is reused only after sanitized Markdown.
    if (typeof window.renderMathInElement === 'function') {
      window.renderMathInElement(target, { delimiters: [{ left: '$$', right: '$$', display: true }, { left: '\\[', right: '\\]', display: true }, { left: '\\(', right: '\\)', display: false }, { left: '$', right: '$', display: false }], throwOnError: false, trust: false, strict: 'ignore' });
    }
  }

  async function loadTurnstile() {
    if (window.turnstile) return window.turnstile;
    if (!turnstilePromise) turnstilePromise = new Promise((resolve, reject) => {
      const script = document.createElement('script');
      script.src = 'https://challenges.cloudflare.com/turnstile/v0/api.js?render=explicit';
      script.async = true;
      const timeout = setTimeout(() => reject(new Error('verification_unavailable')), 15000);
      script.onload = () => { clearTimeout(timeout); window.turnstile ? resolve(window.turnstile) : reject(new Error('verification_unavailable')); };
      script.onerror = () => { clearTimeout(timeout); reject(new Error('verification_unavailable')); };
      document.head.append(script);
    }).catch(error => { turnstilePromise = null; throw error; });
    return turnstilePromise;
  }

  async function verificationToken(signal) {
    if (!root.dataset.siteKey) return undefined;
    const api = await new Promise((resolve, reject) => {
      const abort = () => reject(new DOMException('Aborted', 'AbortError'));
      signal.addEventListener('abort', abort, { once: true });
      loadTurnstile().then(resolve, reject).finally(() => signal.removeEventListener('abort', abort));
      if (signal.aborted) abort();
    });
    if (signal.aborted) throw new DOMException('Aborted', 'AbortError');
    return new Promise((resolve, reject) => {
      let timer;
      let widgetID = null;
      let finished = false;
      const finish = (error, token) => {
        if (finished) return;
        finished = true;
        clearTimeout(timer); signal.removeEventListener('abort', abort);
        if (widgetID !== null) { try { api.remove(widgetID); } catch {} }
        $('[data-ai-verification]').hidden = true;
        error ? reject(error) : resolve(token);
      };
      const abort = () => finish(new DOMException('Aborted', 'AbortError'));
      signal.addEventListener('abort', abort, { once: true });
      timer = setTimeout(() => finish(new Error('verification_failed')), 120000);
      $('[data-ai-verification]').hidden = false;
      const options = { sitekey: root.dataset.siteKey, action: 'docs_ask', theme: 'auto', appearance: 'interaction-only', execution: 'execute', callback: token => finish(null, token), 'error-callback': () => finish(new Error('verification_failed')), 'expired-callback': () => finish(new Error('verification_failed')) };
      try {
        widgetID = api.render($('[data-ai-turnstile]'), options);
        if (finished) api.remove(widgetID);
        else api.execute(widgetID);
      } catch { finish(new Error('verification_failed')); }
    });
  }

  function endpointURL() {
    try {
      const endpoint = new URL(root.dataset.endpoint);
      if (endpoint.protocol !== 'https:' && !(endpoint.protocol === 'http:' && ['127.0.0.1', 'localhost'].includes(endpoint.hostname))) return null;
      if (endpoint.username || endpoint.password || endpoint.search || endpoint.hash) return null;
      return new URL('v1/chat', endpoint.href.endsWith('/') ? endpoint : `${endpoint.href}/`).href;
    } catch { return null; }
  }

  async function submit(question = input.value.trim(), mode = selectedMode, retryTurn = null, regenerate = false) {
    if (controller || !question.trim()) return;
    if (question.length > 2000) { setNotice(ui('问题请控制在 2000 字以内。', 'Keep your question under 2,000 characters.')); return; }
    if (/\bsk-[a-zA-Z0-9_-]{20,}\b/.test(question)) { setNotice(ui('请勿输入 API 密钥、密码等敏感信息。', 'Please remove sensitive information such as API keys or passwords.')); return; }
    const endpoint = endpointURL();
    if (!endpoint) { setNotice(ui('Ask AI 尚未连接。请稍后重试。', 'Ask AI is offline. Please try again later.')); return; }
    const id = ++operation;
    const abort = new AbortController(); controller = abort;
    const history = requestHistory(retryTurn ? turns.slice(0, turns.indexOf(retryTurn)) : turns);
    if (regenerate) retryTurn = null; // Keep the previous response, even if the new request fails.
    const turn = retryTurn || createTurn(question, mode);
    if (!retryTurn) turns.push(turn);
    else { turn.navigation = null; turn.answer = ''; turn.sources = []; turn.complete = false; turn.element.querySelector('[data-ai-answer]').replaceChildren(); turn.element.querySelector('[data-ai-actions]').replaceChildren(); turn.element.querySelector('[data-ai-sources]').replaceChildren(); }
    const status = turn.element.querySelector('[data-ai-status]');
    status.hidden = true;
    status.classList.remove('is-error');
    const progress = startProgress(turn);
    if (!retryTurn && !regenerate) { input.value = ''; setMode('answer'); }
    updateInput(); updateBusy(true); setNotice();
    pinnedToBottom = true; followScroll(true);
    const stream = answerStream(turn, abort.signal);
    let done = false;
    try {
      if (root.dataset.siteKey) progress.step(ui('正在验证请求', 'Verifying request'), ui('请求验证通过', 'Request verified'));
      const token = await verificationToken(abort.signal);
      progress.step(ui('思考中', 'Thinking'), ui('已收到服务响应', 'Response received'));
      const response = await fetch(endpoint, { method: 'POST', credentials: 'omit', headers: { 'Content-Type': 'application/json', Accept: 'text/event-stream' }, body: JSON.stringify({ question, mode, currentPage: currentPage(), history, clientId: clientID(), ...(token ? { turnstileToken: token } : {}) }), signal: abort.signal });
      if (!response.ok) {
        const retry = Number(response.headers.get('retry-after'));
        const limit = Number.isFinite(retry) && retry > 0
          ? ui(`请求过于频繁。请在 ${Math.ceil(retry)} 秒后重试。`, `Too many requests. Try again in ${Math.ceil(retry)}s.`)
          : ui('请求过于频繁。请稍后重试。', 'Too many requests. Try again later.');
        const errors = { 429: limit, 403: ui('验证失败，请重试。', 'Verification failed. Please try again.'), 503: ui('Ask AI 暂时不可用。请稍后重试。', 'Ask AI is temporarily unavailable. Try again later.') };
        throw new Error(errors[response.status] || ui('连接失败，请检查网络后重试。', 'Connection failed. Check your network and try again.'));
      }
      if (!response.headers.get('content-type')?.includes('text/event-stream')) throw new Error(ui('无法读取回答，请重试。', 'Could not read the response. Please try again.'));
      for await (const event of readEvents(response.body)) {
        if (id !== operation) return;
        if (event.event === 'sources') {
          turn.sources = validatedSources(event.data.sources, docsBase);
          // Navigation is decided by the server's document-intent/relevance
          // checks, never by parsing a model-generated command or arbitrary URL.
          turn.navigation = validatedNavigation(event.data.navigation, turn.sources, docsBase);
          // Safe, data-only diagnostics for browser QA; never store a query,
          // provider response, token or credential in diagnostic attributes.
          const retrieval = event.data.retrieval;
          if (['hybrid', 'lexical'].includes(retrieval?.method)) turn.element.dataset.retrievalMethod = retrieval.method;
          if (typeof retrieval?.semanticExecuted === 'boolean') turn.element.dataset.semanticExecuted = String(retrieval.semanticExecuted);
          if (retrieval?.unavailable) setNotice(ui('笔记检索暂时不可用，仍可继续对话。', 'Note search is unavailable. You can keep chatting.'));
          else if (event.data.indexStale) setNotice(ui('正在使用缓存索引，可能缺少最近更新的内容。', 'Cached search results may miss recent updates.'));
          if (turn.sources.length) progress.step(ui(`找到 ${turn.sources.length} 条笔记来源`, `Sources found: ${turn.sources.length}`));
        } else if (event.event === 'delta' && typeof event.data.text === 'string') {
          if (!turn.answer && event.data.text) progress.step(ui('正在生成回答', 'Writing an answer'), ui('回答生成完毕', 'Answer ready'));
          stream.push(event.data.text);
        } else if (event.event === 'done') {
          done = true; turn.truncated = Boolean(event.data.truncated);
        } else if (event.event === 'error') { throw new Error(ui('回答中断，请重试。', 'The response was interrupted. Please try again.')); }
      }
      if (!done) throw new Error(ui('连接中断，回答可能不完整。', 'Connection lost. The answer may be incomplete.'));
      await stream.finish();
      abort.signal.throwIfAborted();
      if (!turn.answer && !turn.sources.length) throw new Error(ui('没有收到回答，请重试。', 'No answer received. Please try again.'));
      turn.complete = true;
      progress.finish('done');
      status.hidden = true;
      renderSources(turn); renderActions(turn);
      if (turn.truncated) { status.textContent = ui('回答已达长度上限，可以追问「继续」。', 'Length limit reached. Ask me to continue.'); status.hidden = false; }
      save(); announce(turn.sources.length ? 'Response complete. Document sources are available.' : 'Response complete.');
      if (turn.navigation && turn.navigation !== currentPage()) {
        const target = prepareDocumentNavigation(turn.navigation);
        if (target) location.assign(target);
      }
    } catch (error) {
      if (id !== operation) return;
      progress.finish(abort.signal.aborted ? ui('已停止', 'Stopped') : ui('未完成', 'Incomplete'));
      stream.stop(); renderSources(turn);
      status.hidden = false;
      if (abort.signal.aborted) { status.textContent = ui('已停止生成', 'Generation stopped'); turn.complete = Boolean(turn.answer); renderActions(turn); announce(ui('已停止生成', 'Generation stopped')); }
      else {
        status.classList.add('is-error');
        status.textContent = error.message?.startsWith('verification') ? ui('验证服务暂时不可用，请检查网络后重试。', 'Verification unavailable. Check your network and try again.') : error.message?.includes('fetch') || error.name === 'TypeError' ? ui('连接失败，请检查网络后重试。', 'Connection failed. Check your network and try again.') : ['invalid_event','incomplete_event','stream_too_large','empty_stream'].includes(error.message) ? ui('无法读取回答，请重试。', 'Could not read the response. Please try again.') : error.message;
        const retry = document.createElement('button'); retry.type = 'button'; retry.className = 'tm-ai__source-toggle'; retry.textContent = ui('重试', 'Retry'); retry.dataset.aiRetry = '';
        turn.element.querySelector('[data-ai-actions]').append(retry);
        announce(status.textContent);
      }
    } finally {
      if (id === operation) { controller = null; updateBusy(false); followScroll(); }
    }
  }

  function reset() {
    operation++; controller?.abort(); controller = null;
    restoredScrollPending = false;
    pinnedToBottom = true;
    turns = []; messages.replaceChildren(); welcome.hidden = false;
    input.value = ''; setMode('answer'); setNotice(); updateInput(); updateBusy(false);
    try { sessionStorage.removeItem(storageKey); } catch {}
    input.focus({ preventScroll: true }); announce('New chat started');
  }

  function confirmAction(button, text) {
    announce(text);
    const note = button.closest('[data-ai-actions]')?.querySelector('.tm-ai__action-note');
    if (!note) return;
    clearTimeout(note.timer);
    note.textContent = text;
    note.timer = setTimeout(() => { note.textContent = ''; }, 1800);
  }

  async function copyText(text, button, label) {
    if (button.classList.contains('is-copied')) return;
    const original = button.innerHTML;
    try {
      await navigator.clipboard.writeText(text);
      if (label) button.textContent = ui('已复制', 'Copied');
      else button.innerHTML = '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><path d="m4 12 5 5L20 6"/></svg>';
      button.classList.add('is-copied');
      announce(ui('已复制', 'Copied'));
    } catch {
      if (!label) return confirmAction(button, ui('复制失败，请手动复制', 'Copy failed. Please copy manually.'));
      button.textContent = ui('复制失败', 'Copy failed');
    }
    setTimeout(() => {
      if (!button.isConnected) return;
      button.classList.remove('is-copied');
      button.innerHTML = original;
    }, 1800);
  }

  root.addEventListener('click', event => {
    if (event.target.closest('[data-ai-open]')) return open();
    if (event.target.closest('[data-ai-close]')) return close();
    if (event.target.closest('[data-ai-new]')) return reset();
    if (event.target.closest('[data-ai-clear-mode]')) { setMode('answer'); input.focus(); return; }
    const prompt = event.target.closest('[data-ai-prompt]');
    if (prompt) { setMode(prompt.dataset.aiPrompt); input.focus(); return; }
    if (event.target.closest('[data-ai-bottom]')) { pinnedToBottom = true; followScroll(true); return; }
    const turn = turns.find(item => item.element.contains(event.target));
    if (!turn) return;
    const code = event.target.closest('[data-ai-copy-code]');
    if (code) return copyText(code.parentElement.querySelector('code')?.textContent || '', code, ui('复制代码', 'Copy code'));
    const copy = event.target.closest('[data-ai-copy]'); if (copy) return copyText(turn.answer, copy);
    const vote = event.target.closest('[data-ai-vote]');
    if (vote) {
      turn.vote = turn.vote === vote.dataset.aiVote ? null : vote.dataset.aiVote;
      for (const item of turn.element.querySelectorAll('[data-ai-vote]')) {
        item.setAttribute('aria-pressed', String(turn.vote === item.dataset.aiVote));
      }
      save();
      return;
    }
    if (event.target.closest('[data-ai-regenerate]')) return submit(turn.question, turn.mode, turn, true);
    if (event.target.closest('[data-ai-retry]')) submit(turn.question, turn.mode, turn);
  });

  // Material's instant navigation sees a normal same-origin anchor and keeps this
  // root mounted. Modified clicks retain native new-tab behavior.
  root.addEventListener('click', event => {
    const link = event.target.closest('a[data-ai-document]');
    if (!link || event.button || event.ctrlKey || event.metaKey || event.shiftKey || event.altKey) return;
    announce(`Opening ${link.textContent.trim().slice(0, 120)}`);
    // MkDocs may fall back to a full navigation for newly inserted anchors.
    // Restore the dock only on that exact target, never on unrelated visits.
    prepareDocumentNavigation(link.dataset.aiDocument);
  });
  send.addEventListener('click', event => { if (controller) { event.preventDefault(); controller.abort(); input.focus({ preventScroll: true }); } });
  composer.addEventListener('submit', event => { event.preventDefault(); submit(); });
  input.addEventListener('input', updateInput);
  input.addEventListener('keydown', event => {
    if (event.key === 'Enter' && !event.shiftKey && !event.isComposing) { event.preventDefault(); if (!controller) submit(); }
  });
  panel.addEventListener('keydown', event => { if (event.key === 'Escape') { event.preventDefault(); event.stopPropagation(); close(); } });
  document.addEventListener('keydown', event => {
    if (event.key === 'Escape' && root.classList.contains('is-open') && !document.querySelector('#__search:checked') && !document.querySelector('.tm-mobile-nav[open]')) {
      event.preventDefault(); close();
    }
  });
  thread.addEventListener('scroll', () => { pinnedToBottom = atBottom(); $('[data-ai-bottom]').hidden = pinnedToBottom; }, { passive: true });
  window.visualViewport?.addEventListener('resize', () => { document.documentElement.style.setProperty('--tm-ai-visual-height', `${visualViewport.height}px`); scheduleFollowScroll(); }, { passive: true });
  // Late font/math layout and drawer/composer resizing can change the bottom
  // after history was rendered. Keep following only while the reader is pinned.
  const scrollLayoutObserver = new ResizeObserver(scheduleFollowScroll);
  scrollLayoutObserver.observe(messages);
  scrollLayoutObserver.observe(thread);
  window.addEventListener('pagehide', save);
  document.addEventListener('tm:ask-ai', event => { open(); if (typeof event.detail?.question === 'string') { input.value = event.detail.question.slice(0, 2000); updateInput(); } });
  const refreshContext = () => {
    root.dataset.currentPage = currentPage() || '';
    document.body.classList.toggle('tm-ai-open', root.classList.contains('is-open'));
    try {
      const navigation = JSON.parse(sessionStorage.getItem(navigationStorageKey) || 'null');
      if (navigation?.target === location.href) {
        sessionStorage.removeItem(navigationStorageKey);
        if (navigation.expires > Date.now() && !mobile.matches && !root.classList.contains('is-open')) open();
      } else if (navigation?.expires <= Date.now()) sessionStorage.removeItem(navigationStorageKey);
    } catch {}
  };
  if (typeof document$ !== 'undefined') document$.subscribe(refreshContext);
  else refreshContext();

  try {
    const saved = JSON.parse(sessionStorage.getItem(storageKey) || 'null');
    if (saved?.expires > Date.now() && Array.isArray(saved.turns) && saved.turns.length <= 6) {
      turns = saved.turns.flatMap(turn => {
        if (typeof turn.question !== 'string' || typeof turn.answer !== 'string' || turn.question.length > 2000 || turn.answer.length > 16000) return [];
        return [createTurn(turn.question, ['answer','find','guide'].includes(turn.mode) ? turn.mode : 'answer', { answer: turn.answer, sources: validatedSources(turn.sources, docsBase), complete: true, vote: ['up','down'].includes(turn.vote) ? turn.vote : null })];
      });
    } else sessionStorage.removeItem(storageKey);
  } catch { try { sessionStorage.removeItem(storageKey); } catch {} }
  setMode('answer');
  updateInput();
  restoredScrollPending = turns.length > 0;
  // Desktop document navigation may have opened the dock before rehydration.
  // Otherwise consume this one-time restoration on the first explicit open.
  positionRestoredConversation();
  scheduleFollowScroll();
}

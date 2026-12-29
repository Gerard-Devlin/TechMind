// Material keeps the header across instant navigation. Derive both links from
// the live URL, and do a full navigation when the document language changes.
(() => {
  const menu = document.querySelector('.tm-language');
  if (!menu) return;
  const root = new URL('../', document.currentScript.src);
  const language = document.documentElement.lang;
  const preference = 'techmind.language';
  const resume = 'techmind.reading-position';
  const path = () => location.pathname.slice(root.pathname.length).replace(/^en\//, '');

  function syncLinks() {
    for (const link of menu.querySelectorAll('a[hreflang]')) {
      const prefix = link.hreflang === 'en' ? 'en/' : '';
      const url = new URL(root);
      url.pathname += prefix + path();
      url.search = location.search;
      if (!path() || path() === 'start/') url.hash = location.hash;
      link.href = url.href;
    }
  }
  function sync() { menu.open = false; syncLinks(); }
  sync();
  if (typeof document$ !== 'undefined') document$.subscribe(sync);
  window.addEventListener('pageshow', event => { if (event.persisted) sync(); });
  menu.addEventListener('toggle', () => { if (menu.open) syncLinks(); });
  document.addEventListener('click', event => {
    if (!menu.contains(event.target)) menu.open = false;
    // The shared search index can link to a different language. In that case
    // let the browser load the whole page, including its header and scripts.
    const result = event.target.closest('.md-search-result a[href]');
    if (!result || !result.href.startsWith(root.href)) return;
    const targetEnglish = result.href.startsWith(root.href + 'en/');
    if (targetEnglish !== (language === 'en')) event.stopPropagation();
  }, true);
  menu.addEventListener('focusout', event => {
    if (event.relatedTarget && !menu.contains(event.relatedTarget)) menu.open = false;
  });
  document.addEventListener('keydown', event => {
    if (event.key !== 'Escape' || !menu.open) return;
    menu.open = false;
    menu.querySelector('summary').focus();
  });

  // Only negotiate on a fresh entry to the home page. Shared chapter URLs
  // and deliberate visits to the default language must always work.
  if (location.pathname === root.pathname && !location.hash && !location.search &&
      !document.referrer.startsWith(root.href) && performance.getEntriesByType('navigation')[0]?.type === 'navigate') {
    try {
      const preferred = localStorage.getItem(preference) || navigator.language.split('-')[0];
      if (preferred === 'en') location.replace(new URL('en/', root));
    } catch { /* Storage is optional. */ }
  }

  // Both translations have the same headings in order, but different slugs.
  const headings = () => [...document.querySelectorAll('article.md-typeset :is(h1,h2,h3,h4,h5,h6)[id]')];
  menu.addEventListener('click', event => {
    const link = event.target.closest('a[hreflang]');
    if (!link || event.ctrlKey || event.metaKey || event.shiftKey || event.altKey) return;
    event.preventDefault();
    event.stopPropagation();
    menu.open = false;
    try { localStorage.setItem(preference, link.hreflang); } catch { /* Optional. */ }
    if (link.hreflang === language) return;
    try {
      const list = headings();
      const index = list.findLastIndex(h => h.getBoundingClientRect().top <= 100);
      if (index >= 0 && scrollY > 60) {
        const top = list[index].offsetTop;
        const bottom = list[index + 1]?.offsetTop ?? document.body.scrollHeight;
        const fraction = Math.max(0, (100 - list[index].getBoundingClientRect().top) / (bottom - top));
        sessionStorage.setItem(resume, JSON.stringify({ path: link.pathname, index, fraction }));
      }
    } catch { /* Plain links work without storage. */ }
    location.assign(link.href);
  });

  try {
    const saved = JSON.parse(sessionStorage.getItem(resume));
    sessionStorage.removeItem(resume);
    if (saved?.path === location.pathname) {
      const restore = () => {
        const list = headings();
        const heading = list[saved.index];
        if (!heading) return;
        const end = list[saved.index + 1]?.offsetTop ?? document.body.scrollHeight;
        const delta = heading.getBoundingClientRect().top - 100 + saved.fraction * (end - heading.offsetTop);
        window.scrollBy({ top: delta, behavior: 'instant' });
      };
      requestAnimationFrame(restore);
      window.addEventListener('load', restore, { once: true });
    }
  } catch { /* The page can always start at the top. */ }
})();

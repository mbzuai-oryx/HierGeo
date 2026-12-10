document.documentElement.classList.add('motion-ready');

const body = document.body;
const nav = document.querySelector('[data-nav]');

const setActiveSideLink = (hash) => {
  nav?.querySelectorAll('a[href^="#"]').forEach((link) => {
    link.classList.toggle('is-active', link.getAttribute('href') === hash);
  });
};

nav?.querySelectorAll('a[href^="#"]').forEach((link) => {
  link.addEventListener('click', () => setActiveSideLink(link.getAttribute('href')));
});

const revealItems = document.querySelectorAll('.reveal');
if ('IntersectionObserver' in window && !window.matchMedia('(prefers-reduced-motion: reduce)').matches) {
  const revealObserver = new IntersectionObserver((entries, observer) => {
    entries.forEach((entry) => {
      if (!entry.isIntersecting) return;
      entry.target.classList.add('is-visible');
      observer.unobserve(entry.target);
    });
  }, { threshold: 0.11, rootMargin: '0px 0px -45px' });

  revealItems.forEach((item) => revealObserver.observe(item));
} else {
  revealItems.forEach((item) => item.classList.add('is-visible'));
}

const navSections = [...document.querySelectorAll('main section[id]')]
  .filter((section) => document.querySelector(`.side-nav a[href="#${section.id}"]`));

let navSyncQueued = false;

const syncSideNavigation = () => {
  navSyncQueued = false;
  if (!navSections.length) return;

  const atPageEnd = window.scrollY + window.innerHeight >= document.documentElement.scrollHeight - 4;
  if (atPageEnd) {
    setActiveSideLink(`#${navSections[navSections.length - 1].id}`);
    return;
  }

  // Use a point just above the viewport's middle so the active item follows
  // the section the reader is currently viewing in either scroll direction.
  const readingLine = window.scrollY + window.innerHeight * 0.38;
  let activeSection = navSections[0];

  navSections.forEach((section) => {
    if (section.offsetTop <= readingLine) activeSection = section;
  });

  setActiveSideLink(`#${activeSection.id}`);
};

const requestSideNavigationSync = () => {
  if (navSyncQueued) return;
  navSyncQueued = true;
  window.requestAnimationFrame(syncSideNavigation);
};

window.addEventListener('scroll', requestSideNavigationSync, { passive: true });
window.addEventListener('resize', requestSideNavigationSync, { passive: true });
window.addEventListener('load', syncSideNavigation);
syncSideNavigation();


const lightbox = document.querySelector('[data-lightbox-dialog]');
const lightboxImage = lightbox?.querySelector('img');
const lightboxCaption = lightbox?.querySelector('p');
const lightboxClose = document.querySelector('[data-lightbox-close]');

document.querySelectorAll('[data-lightbox]').forEach((trigger) => {
  trigger.addEventListener('click', () => {
    if (!lightbox || !lightboxImage || !lightboxCaption) return;
    lightboxImage.src = trigger.dataset.lightbox;
    lightboxImage.alt = trigger.querySelector('img')?.alt || 'Expanded research figure';
    lightboxCaption.textContent = trigger.dataset.caption || '';
    body.classList.add('is-lightbox-open');
    lightbox.showModal();
  });
});

const closeLightbox = () => {
  if (!lightbox?.open) return;
  lightbox.close();
  body.classList.remove('is-lightbox-open');
};

lightboxClose?.addEventListener('click', closeLightbox);
lightbox?.addEventListener('click', (event) => {
  if (event.target === lightbox) closeLightbox();
});
lightbox?.addEventListener('close', () => body.classList.remove('is-lightbox-open'));

const copyButton = document.querySelector('[data-copy-bib]');
const bibtex = document.querySelector('[data-bibtex]');

copyButton?.addEventListener('click', async () => {
  if (!bibtex) return;
  const label = copyButton.querySelector('span');
  try {
    await navigator.clipboard.writeText(bibtex.textContent.trim());
    if (label) label.textContent = 'Copied';
  } catch {
    const selection = window.getSelection();
    const range = document.createRange();
    range.selectNodeContents(bibtex);
    selection.removeAllRanges();
    selection.addRange(range);
    if (label) label.textContent = 'Selected';
  }

  window.setTimeout(() => {
    if (label) label.textContent = 'Copy';
  }, 1800);
});

// ---------------------------------------------------------------- place-parser demo
const demo = document.querySelector('[data-parser-demo]');
if (demo && window.HierGeoParser) {
  const form = demo.querySelector('[data-parser-form]');
  const input = demo.querySelector('[data-parser-input]');
  const result = demo.querySelector('[data-parser-result]');
  const fmt = new Intl.NumberFormat('en-US');
  let parser = null;
  let total = 0;

  const escapeHtml = (s) => s.replace(/[&<>"']/g, (c) => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;' }[c]));

  const render = () => {
    if (!parser) return;
    const query = input.value.trim();
    if (!query) { result.textContent = 'Type a query that names a place.'; return; }
    const route = parser.parse(query);
    const size = parser.shardSize(route, total);
    const pct = (100 * size / total);
    let label, detail;
    if (route.scope === 'city') {
      label = 'City shard';
      detail = `${escapeHtml(route.city)}, ${escapeHtml(route.country)}`;
    } else if (route.scope === 'country') {
      label = 'Country shard';
      detail = escapeHtml(route.country);
    } else {
      label = 'Global search';
      detail = route.mentioned
        ? `${escapeHtml(route.mentioned)} is named but has no patches in HierGeo-Train`
        : 'no supported country is named, so the parser abstains';
    }
    result.innerHTML = `
      <div class="route-badge route-${route.scope}">${label}</div>
      <div class="route-detail">${detail}</div>
      <div class="route-count"><strong>${fmt.format(size)}</strong> of ${fmt.format(total)} patches searched
        <span class="route-bar"><span style="width:${Math.max(pct, 0.4).toFixed(2)}%"></span></span></div>`;
  };

  fetch('assets/data/places.json')
    .then((r) => r.json())
    .then((data) => {
      parser = new window.HierGeoParser.PlaceParser(data);
      total = data.num_images;
      render();
    })
    .catch(() => { result.textContent = 'Could not load the gazetteer.'; });

  // ---- image search over the routed shard (retrieval.js)
  const status = demo.querySelector('[data-search-status]');
  const grid = demo.querySelector('[data-search-results]');
  const engine = window.HierGeoSearch ? new window.HierGeoSearch.HierGeoSearch() : null;
  let objectUrls = [];
  let run = 0;

  const clearResults = () => {
    objectUrls.forEach((u) => URL.revokeObjectURL(u));
    objectUrls = [];
    grid.innerHTML = '';
  };

  const search = async () => {
    render();
    if (!parser || !engine) return;
    const query = input.value.trim();
    if (!query) return;
    const route = parser.parse(query);
    const mine = ++run;
    clearResults();
    // With no supported country the parser abstains and the whole corpus is searched. The full
    // query is embedded unless a country was named (then the place phrase is dropped as usual).
    const text = (route.scope === 'global' && !route.mentioned) ? query : window.HierGeoSearch.splitQuery(query);
    const say = (message) => { if (mine === run) status.textContent = message; };
    demo.classList.add('is-searching');
    try {
      const started = performance.now();
      const out = await engine.search(route, text, { topK: 12, onStatus: say });
      if (mine !== run) return;
      const seconds = ((performance.now() - started) / 1000).toFixed(1);
      const where = route.scope === 'city' ? `${route.city}, ${route.country}` : route.scope === 'country' ? route.country : 'the whole corpus';
      status.innerHTML = `Top ${out.results.length} of ${fmt.format(out.candidates)} patches in ${escapeHtml(where)} for &ldquo;${escapeHtml(text)}&rdquo;, ranked by fine-tuned CLIP in your browser (${seconds} s).`;
      grid.innerHTML = out.results.map((r, i) => {
        const url = URL.createObjectURL(new Blob([r.image], { type: 'image/jpeg' }));
        objectUrls.push(url);
        return `<figure class="search-card">
          <img src="${url}" width="256" height="256" alt="${escapeHtml(r.caption)}">
          <figcaption><span class="search-rank">${i + 1}</span><span class="search-place">${escapeHtml(r.city)}, ${escapeHtml(r.country)}</span>
          <em>${escapeHtml(r.caption)}</em></figcaption></figure>`;
      }).join('');
    } catch (error) {
      if (mine === run) status.textContent = `Search failed: ${error.message}`;
    } finally {
      if (mine === run) demo.classList.remove('is-searching');
    }
  };

  form.addEventListener('submit', (event) => { event.preventDefault(); search(); });
  input.addEventListener('input', render);
  demo.querySelectorAll('[data-example]').forEach((button) => {
    button.addEventListener('click', () => { input.value = button.textContent; search(); });
  });
}

/* Home-only choreography. Material's instant navigation reuses this script. */
(() => {
  let dispose = () => {};

  function mount() {
    dispose();
    const home = document.querySelector('.tm-landing');
    if (!home) return;

    const controller = new AbortController();
    const { signal } = controller;
    const reduced = matchMedia('(prefers-reduced-motion: reduce)');
    const desktop = matchMedia('(min-width: 1024px)');
    const cleanups = [];
    const behavior = () => reduced.matches ? 'instant' : 'smooth';
    const clamp = (n, min = 0, max = 1) => Math.min(max, Math.max(min, n));

    const zh = document.documentElement.lang === 'zh';
    const headline = home.querySelector('[data-tm-headline]');
    if (headline) {
      const variants = zh ? [
        { lead: '别再死记硬背。', start: '多想', end: '一步。', highlight: 'start' },
        { lead: '读懂机器。', start: '写下', end: '未来。', highlight: 'end' },
        { lead: '从代码出发。', start: '往深处', end: '走。', highlight: 'start' },
        { lead: '打好基础。', start: '动手', end: '创造。', highlight: 'end' },
        { lead: '用得熟练。', start: '也要懂', end: '原理。', highlight: 'start' },
        { lead: '深入底层。', start: '看懂', end: '系统。', highlight: 'start' }
      ] : [
        { lead: 'Stop memorizing.', start: 'Think ', end: 'deeper.', highlight: 'start' },
        { lead: 'Learn the machine.', start: 'Shape the ', end: 'future.', highlight: 'end' },
        { lead: 'Code is only the start.', start: 'Go ', end: 'beyond.', highlight: 'start' },
        { lead: 'Master the foundations.', start: 'Build ', end: 'anything.', highlight: 'end' },
        { lead: "Don\'t just use it.", start: 'Understand ', end: 'it.', highlight: 'start' },
        { lead: 'Know what runs beneath.', start: 'Own the ', end: 'system.', highlight: 'start' }
      ];
      const storageKey = 'techmind.hero-headline';
      let previous = -1;

      try {
        previous = Number.parseInt(sessionStorage.getItem(storageKey) ?? '-1', 10);
      } catch (_) {
        // Storage can be unavailable in hardened browser contexts; randomness still works.
      }

      let index;
      if (previous >= 0 && previous < variants.length && variants.length > 1) {
        index = Math.floor(Math.random() * (variants.length - 1));
        if (index >= previous) index += 1;
      } else {
        index = Math.floor(Math.random() * variants.length);
      }

      const selected = variants[index];
      headline.querySelector('[data-tm-headline-lead]').textContent = selected.lead;
      headline.querySelector('[data-tm-headline-accent-start]').textContent = selected.start;
      headline.querySelector('[data-tm-headline-accent-end]').textContent = selected.end;
      headline.dataset.tmHeadlineVariant = String(index);
      headline.classList.toggle('is-accent-first', selected.highlight === 'start');
      headline.classList.add('is-randomized');

      try {
        sessionStorage.setItem(storageKey, String(index));
      } catch (_) {
        // The headline does not depend on storage being writable.
      }
    }

    const reveal = home.querySelector('[data-tm-reveal]');
    if (reveal) {
      const section = reveal.closest('.tm-intro');
      const pin = section.querySelector('.tm-intro__pin');
      const stickers = [...section.querySelectorAll('[data-tm-sticker]')];
      const text = reveal.textContent;
      const tokens = zh ? text.match(/[a-zA-Z]+|./gu) : text.trim().split(/\s+/);
      const words = tokens.map(word => {
        const span = document.createElement('span');
        span.textContent = word;
        return span;
      });
      reveal.replaceChildren(...words.flatMap((word, i) => !zh && i ? [' ', word] : [word]));
      let frame = 0;
      function paintWords() {
        frame = 0;
        const distance = section.offsetHeight - pin.offsetHeight;
        if (distance <= 0) return;
        // Leave the last part of the pin fully lit before the next section.
        const progress = clamp(-section.getBoundingClientRect().top / distance / .92);
        const cursor = progress * words.length;
        words.forEach((word, i) => {
          const opacity = (.24 + .76 * clamp(cursor - i)).toFixed(3);
          if (word.style.getPropertyValue('--lit') !== opacity) word.style.setProperty('--lit', opacity);
        });
        stickers.forEach((sticker, i) => {
          const threshold = Number(sticker.dataset.tmSticker) || 0;
          sticker.classList.toggle('is-popped', reduced.matches || progress >= threshold);
          const drift = reduced.matches ? 0 : (progress - 0.5) * 16 * (i % 2 ? 1 : -1);
          sticker.style.setProperty('--drift', `${drift.toFixed(1)}px`);
        });
      }
      function scheduleWords() {
        if (!frame) frame = requestAnimationFrame(paintWords);
      }
      section.dataset.revealReady = '';
      const observer = new IntersectionObserver(([entry]) => {
        if (entry.isIntersecting) window.addEventListener('scroll', scheduleWords, { passive: true, signal });
        else window.removeEventListener('scroll', scheduleWords);
        scheduleWords();
      });
      observer.observe(section);
      window.addEventListener('resize', scheduleWords, { signal });
      reduced.addEventListener('change', scheduleWords, { signal });
      stickers.forEach(sticker => {
        const resetTug = () => {
          sticker.classList.remove('is-tugging');
          sticker.style.removeProperty('--pull-x');
          sticker.style.removeProperty('--pull-y');
          sticker.style.removeProperty('--pull-rot');
          sticker.style.removeProperty('--pull-scale');
        };
        sticker.addEventListener('pointermove', event => {
          if (reduced.matches || event.pointerType === 'touch') return;
          const rect = sticker.getBoundingClientRect();
          const nx = clamp(((event.clientX - rect.left) / Math.max(1, rect.width)) * 2 - 1, -1, 1);
          const ny = clamp(((event.clientY - rect.top) / Math.max(1, rect.height)) * 2 - 1, -1, 1);
          sticker.classList.add('is-tugging');
          sticker.style.setProperty('--pull-x', `${(nx * 12).toFixed(1)}px`);
          sticker.style.setProperty('--pull-y', `${(ny * 10).toFixed(1)}px`);
          sticker.style.setProperty('--pull-rot', `${(nx * 6).toFixed(2)}deg`);
          sticker.style.setProperty('--pull-scale', '1.06');
        }, { signal });
        sticker.addEventListener('pointerleave', resetTug, { signal });
        sticker.addEventListener('pointercancel', resetTug, { signal });
      });
      paintWords();
      cleanups.push(() => {
        observer.disconnect();
        cancelAnimationFrame(frame);
        delete section.dataset.revealReady;
        stickers.forEach(sticker => {
          sticker.classList.remove('is-popped', 'is-tugging');
          sticker.style.removeProperty('--drift');
          sticker.style.removeProperty('--pull-x');
          sticker.style.removeProperty('--pull-y');
          sticker.style.removeProperty('--pull-rot');
          sticker.style.removeProperty('--pull-scale');
        });
        reveal.textContent = text;
      });
    }

    const introVideo = home.querySelector('[data-tm-intro-video]');
    if (introVideo) {
      const introFrame = introVideo.closest('.tm-showcase__frame--intro');
      let started = false;
      let finished = false;
      let observer;

      introFrame.classList.remove('is-video-ready', 'is-video-complete');

      const reveal = () => {
        if (!finished) introFrame.classList.add('is-video-ready');
      };

      const finish = () => {
        if (finished) return;
        finished = true;
        introVideo.pause();
        introFrame.classList.add('is-video-complete');
        observer?.disconnect();
      };

      const start = () => {
        if (started || finished) return;
        if (reduced.matches) {
          finish();
          return;
        }
        started = true;
        introVideo.currentTime = 0;
        const playback = introVideo.play();
        playback?.catch(finish);
      };

      introVideo.addEventListener('loadeddata', reveal, { signal });
      introVideo.addEventListener('playing', reveal, { signal });
      introVideo.addEventListener('ended', finish, { once: true, signal });
      introVideo.addEventListener('error', finish, { once: true, signal });
      reduced.addEventListener('change', () => {
        if (reduced.matches) finish();
      }, { signal });

      if (introVideo.readyState >= 2) reveal();

      if (reduced.matches) finish();
      else {
        observer = new IntersectionObserver(entries => {
          if (entries.some(entry => entry.isIntersecting && entry.intersectionRatio >= .25)) start();
        }, { threshold: .25 });
        observer.observe(introFrame);
        cleanups.push(() => observer.disconnect());
      }
    }

    home.querySelectorAll('[data-tm-carousel]').forEach(carousel => {
      const track = carousel.querySelector('.tm-carousel__track');
      const prev = carousel.querySelector('[data-tm-prev]');
      const next = carousel.querySelector('[data-tm-next]');
      const update = () => {
        prev.disabled = track.scrollLeft <= 2;
        next.disabled = track.scrollLeft >= track.scrollWidth - track.clientWidth - 2;
      };
      const move = direction => {
        const gap = parseFloat(getComputedStyle(track).columnGap) || 0;
        const distance = track.firstElementChild.getBoundingClientRect().width + gap;
        track.scrollBy({ left: direction * distance, behavior: behavior() });
      };
      prev.addEventListener('click', () => move(-1), { signal });
      next.addEventListener('click', () => move(1), { signal });
      track.addEventListener('scroll', update, { passive: true, signal });
      track.addEventListener('keydown', event => {
        if (event.key !== 'ArrowLeft' && event.key !== 'ArrowRight') return;
        event.preventDefault();
        move(event.key === 'ArrowLeft' ? -1 : 1);
      }, { signal });
      const observer = new ResizeObserver(update);
      observer.observe(track);
      cleanups.push(() => observer.disconnect());
      update();
    });

    const showcase = home.querySelector('[data-tm-showcase]');
    if (showcase) {
      const sticky = showcase.querySelector('.tm-showcase__sticky');
      const artwork = showcase.querySelector('.tm-showcase__art');
      const steps = [...showcase.querySelectorAll('[data-tm-step]')];
      const frames = [...showcase.querySelectorAll('[data-tm-frame]')];
      const stepList = showcase.querySelector('.tm-showcase__steps');
      const hero = home.querySelector('.tm-hero');
      let active = -1;
      let raf = 0;
      let start = 0;
      let distance = 1;
      let stickyTop = 80;
      let heroStart = 0;
      let heroHeight = 1;
      showcase.dataset.enhanced = 'true';

      function activate(index) {
        if (active === index) return;
        active = index;
        showcase.dataset.active = String(index);
        steps.forEach((step, i) => {
          step.classList.toggle('is-active', i === index);
          step.querySelector('button').setAttribute('aria-expanded', String(i === index));
          step.querySelector('.tm-showcase__detail').inert = i !== index;
          frames[i].classList.toggle('is-active', i === index);
          frames[i].classList.toggle('is-past', i < index);
        });
      }

      function render() {
        raf = 0;
        const drift = reduced.matches ? 0 : clamp((scrollY - heroStart) / heroHeight) * 24;
        hero.style.setProperty('--tm-hero-drift', `${drift.toFixed(2)}px`);
        if (!desktop.matches) return;
        if (reduced.matches) {
          showcase.style.setProperty('--tm-shift', '1');
          showcase.style.setProperty('--tm-step-opacity', '1');
          stepList.inert = false;
          if (active < 0) activate(0);
          return;
        }
        const progress = clamp((scrollY - start) / distance);
        const entrance = clamp(progress / .2);
        const shift = entrance * entrance * (3 - 2 * entrance);
        const sequence = clamp((progress - .2) / .8) * 3;
        const index = Math.min(2, Math.floor(sequence));
        showcase.style.setProperty('--tm-shift', shift.toFixed(4));
        showcase.style.setProperty('--tm-step-opacity', clamp((shift - .4) / .6).toFixed(4));
        // Invisible copy must not intercept clicks or keyboard focus during the introduction.
        stepList.inert = shift < .75;
        activate(index);
        steps.forEach((step, i) => step.style.setProperty('--tm-step-progress', String(clamp(sequence - i))));
      }

      function schedule() {
        if (!raf) raf = requestAnimationFrame(render);
      }

      function measure() {
        showcase.dataset.scrollMotion = String(desktop.matches && !reduced.matches);
        heroStart = hero.getBoundingClientRect().top + scrollY;
        heroHeight = Math.max(1, hero.offsetHeight);
        stickyTop = parseFloat(getComputedStyle(showcase).getPropertyValue('--tm-sticky-top')) || 80;
        start = showcase.getBoundingClientRect().top + scrollY - stickyTop;
        distance = Math.max(1, showcase.offsetHeight - sticky.offsetHeight);
        stepList.inert = false;
        if (desktop.matches) schedule();
        else {
          const width = frames[0].getBoundingClientRect().width + 24;
          activate(clamp(Math.round(artwork.scrollLeft / width), 0, 2));
          schedule();
        }
      }

      steps.forEach((step, index) => {
        step.querySelector('button').addEventListener('click', () => {
          if (desktop.matches && !reduced.matches) {
            window.scrollTo({ top: start + distance * (.2 + (index + .15) * .8 / 3), behavior: behavior() });
          } else if (desktop.matches) {
            activate(index);
          } else {
            const width = frames[0].getBoundingClientRect().width + 24;
            artwork.scrollTo({ left: index * width, behavior: behavior() });
            activate(index);
          }
        }, { signal });
      });
      artwork.addEventListener('scroll', () => {
        if (desktop.matches) return;
        const width = frames[0].getBoundingClientRect().width + 24;
        activate(clamp(Math.round(artwork.scrollLeft / width), 0, 2));
      }, { signal, passive: true });
      window.addEventListener('scroll', schedule, { signal, passive: true });
      window.addEventListener('resize', measure, { signal, passive: true });
      desktop.addEventListener('change', measure, { signal });
      reduced.addEventListener('change', measure, { signal });
      const observer = new ResizeObserver(measure);
      observer.observe(hero);
      cleanups.push(() => { observer.disconnect(); cancelAnimationFrame(raf); });
      measure();
    }

    dispose = () => {
      controller.abort();
      cleanups.forEach(cleanup => cleanup());
    };
  }

  if (typeof document$ !== 'undefined') document$.subscribe(mount);
  else if (document.readyState === 'loading') document.addEventListener('DOMContentLoaded', mount, { once: true });
  else mount();
})();

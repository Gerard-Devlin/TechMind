"""Resolve one cover per course for both All subjects and Ask AI."""

from pathlib import Path
import re


# Preserve the catalog's order for courses without a dedicated image.
FALLBACK_MEDIA = (
    "assets/start/fallback/cyber-capabilities.webp",
    "assets/start/fallback/math-breakthroughs.webp",
    "assets/start/fallback/performance-frontier.webp",
    "assets/start/fallback/safety-alignment.webp",
    "assets/start/fallback/safety-gradient.webp",
    "assets/start/fallback/reasoning.webp",
    "assets/start/fallback/residency-math-grid.webp",
    "assets/start/fallback/residency-neurons.webp",
    "assets/start/fallback/residency-pink-field.webp",
    "assets/start/fallback/residency-pastel.webp",
    "assets/start/fallback/research-dawn.webp",
    "assets/start/fallback/research-transcribe.webp",
    "assets/start/fallback/signals-gradient.webp",
    "assets/start/devday/codex-use-cases.webp",
    "assets/start/devday/showcase.webp",
)

def on_config(config):
    docs_dir = Path(config.docs_dir)
    artwork_dir = docs_dir / "assets" / "start" / "courses"
    artwork = {}
    for path in sorted(artwork_dir.glob("*")):
        if path.is_file() and path.suffix.lower() in {".webp", ".png", ".jpg", ".jpeg", ".avif"}:
            slug = re.sub(r"[^a-z0-9]", "", path.stem.lower())
            if slug:
                artwork[slug] = path.relative_to(docs_dir).as_posix()
    artwork["dld"] = "assets/start/devday/realtime.jpg"
    catalog = {}
    for index, (title, short_name) in enumerate(config.extra.get("start_course_short_names", {}).items()):
        slug = re.sub(r"[^a-z0-9]", "", short_name.lower())
        cover = artwork.get(slug) or FALLBACK_MEDIA[index % len(FALLBACK_MEDIA)]
        catalog[title] = cover
        if slug:
            artwork[slug] = cover
    config.extra["start_course_images"] = catalog
    config.extra["ask_ai_course_images"] = artwork
    return config

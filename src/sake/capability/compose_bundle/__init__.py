"""Bundled compose skills (C4-C5).

This package ships the compose-mode skill markdowns as package data.
``compose_extract.extract_compose_bundle()`` materialises them to a
per-user data dir on first run; ``discover_skills`` scans that dir as
the lowest-priority layer so user / project skills override on name.

Skills live in subdirectories (``<name>/SKILL.md``); the frontmatter
carries ``hidden: true`` so they're menu-excluded for non-compose
agents (see ``visible_skills`` in ``sake.app.extensions``).
"""

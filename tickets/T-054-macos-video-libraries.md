# T-054 — Resolve duplicate macOS video library classes

**Status:** open
**Milestone:** M0
**Priority:** normal
**Safe to build:** yes
**Derived from:** docs/harvest.md
**Done when:** In a clean locked macOS arm64 environment the CLI loads its video dependencies without duplicate AVFFrameReceiver or AVFAudioReceiver warnings and preserves decoding and encoding behavior.
**Verify:** Capture stderr from octopus --help, doctor and harvest ingest on generated H.264 footage. Check imports in both orders, run make check and confirm Linux CPU checks still pass. Do not mask stderr.
**Depends on:** none
**Reviewed:** 2026-12-14 — new ticket after T-046 reproduced the warning on main.

## Context

[Smoke-test evidence](../docs/harvest.md#macos-startup-warning) identifies the two bundled libraries.

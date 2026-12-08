# Ticket workflow

Read **Ready to build** in [BOARD.md](BOARD.md). Ticket files are the records. The committed board is generated when landing and remote `ticket/T-NNN` branches are the live claims.

## Install the CLI

Use Git 2.41 or later for fresh clones of the SHA-256 GitHub repository.

From the repository root, install the bundled wheel in a dedicated environment so `uv sync` for Octopath keeps the ticket CLI available. Add the environment to your shell's `PATH` before switching worktrees.

```sh
uv venv .venv-tickets
uv pip install --python .venv-tickets/bin/python --no-index --require-hashes \
  -r requirements-tickets.txt
export PATH="$PWD/.venv-tickets/bin:$PATH"
tickets --version
```

GitHub Actions installs the same wheel and verifies its SHA-256 using [requirements-tickets.txt](../requirements-tickets.txt). The bundled Git Ticket Queue 0.1.0 wheel was built from source commit `35fe9bb11b395d8a2af6d96a5edf8a74c3099d39` (`v0.1.0`).

## Claim and land tickets

1. Copy [TEMPLATE.md](TEMPLATE.md) to `T-NNN-short-slug.md`, fill in the fields, and use `tickets record-premises` for newly recorded file-based premises.
2. Run `tickets start T-NNN` to claim a ready ticket. Work in the printed Git worktree. If another agent claimed it first, coordinate with the claim owner.
3. Run the ticket's `Verify` checks, then commit and push your work. Record `Completed` and `Evidence` when marking the ticket `done`. Use `tickets review T-NNN` to see live dependents and tickets sharing the milestone or source. Record dated `Reviewed` verdicts. Validate with `tickets check --topic` and push the closure.
4. Run `tickets prepare T-NNN` to combine the published topic with the current base and regenerate the board. Follow the printed landing instructions and the repository's CI checks. Prepare again if the base advances.

Use a merge commit after both the CPU and ticket checks pass on the landing PR. The workflow checks ticket branches in topic mode and validates board freshness on landing branches, landing PR merge checkouts, and the default branch.

Leave the board at its base version on a ticket branch. If you are setting up the queue for the first time, run `tickets write` after adding initial tickets, and `tickets check` before committing the initial board.

| Status | Additional fields |
| --- | --- |
| `open` | Ready when marked safe, all dependencies are done, and its premise is current |
| `doing` | `Claimed` date |
| `owner` | `Question` and `Owner action` |
| `blocked` | `Blocked on` |
| `done` | `Completed` date and `Evidence` |
| `obsolete` | `Reason` |
| `superseded` | `Superseded by` ticket ID |

The checker enforces the lifecycle fields, valid dependencies, current file-based premises, and dated closure reviews for live dependents. After reviewing a changed source, use `tickets reaffirm T-NNN` if its ticket still applies. Use `tickets print` to preview the worktree board and see claims older than 21 days.

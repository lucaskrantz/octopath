## Ticket workflow

Start at [tickets/BOARD.md](<tickets/BOARD.md>). Claim one ready ticket with `tickets start T-NNN` and work in the printed worktree. Run its Verify checks and record completion evidence. Use `tickets review T-NNN` to review affected tickets. Push the topic and run `tickets prepare T-NNN`. Open a PR from the landing branch. Follow the [operating guide](<tickets/README.md>).

Before preparing the landing branch, compare the implementation and verification results with the [roadmap](<docs/status.md>) and open tickets. Update affected tickets and draft follow-ups for newly evidenced gaps that require separate work. Give each follow-up a `Done when` condition, `Verify` checks, dependencies, and a link to the evidence. Record the follow-up IDs in the closing ticket or briefly explain why no follow-up is needed.

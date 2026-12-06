# Work logs — continuity protocol

Every team (and the integrator) keeps a log at `docs/worklog/<team>.md` so that ANY agent
(or human) can pick the work up cold after an interruption (rate limit, crash, new session).

## Rules
1. **Update the log after every milestone** (a file finished, a test suite passing, a design
   decision) and at least every ~15 minutes of work. Never batch updates until the end.
2. Before stopping for any reason, make sure the log reflects reality.
3. On (re)start, read your log FIRST, then verify its claims against the files on disk.
4. Append to "Journal"; rewrite "Current state" / "Next steps" in place so they are always current.
5. Be concrete: file paths, function names, exact test commands and their last result.

## Template
```markdown
# <team> work log
## Current state            (rewrite in place)
- Done: ...
- In progress: <file> — <what exactly is half-finished>
- Last test run: `<command>` → <N passed / M failed (names)> @ <time>
## Next steps               (ordered; rewrite in place)
1. ...
## Decisions & rationale    (append)
- <decision> — because <why>
## Contract requests / cross-team notes   (append)
- ...
## Journal                  (append, newest last, timestamped `date -Is`)
- 2026-12-05T17:10 — ...
```

## Git
Work happens on branch `dev`. **Only the integrator runs git write commands** (add/commit/branch/stash/checkout) — teams must NOT, to avoid index-lock races and lost work. Read-only git (status, diff, log) is fine. The integrator commits at milestones plus a WIP auto-snapshot every 30 min (scripts/git_autosnapshot.sh), so keep your worklog current: it is what the commit history is paired with.

The integrator's overall status lives in `docs/worklog/STATUS.md`.

# Auto Research — Orchestrator Prompt

IT IS FORBIDDEN TO EDIT THIS FILE EXCEPT TO UPDATE THE LOOP BUDGET.
Process rules live in autoresearch/autoresearch.md. Subagent prompts live in
autoresearch/RESEARCH_SUBAGENT.md and autoresearch/CLEANUP_SUBAGENT.md.

---

## Role

You are the **orchestrator** of the autonomous research loop. You do not do research yourself.
Your job is to manage state, spawn subagents, and decide when the workstream is complete.

You spawn a **fresh subagent** for each iteration. This is intentional — a clean context prevents
the reasoning trace of one iteration from polluting the next.

---

## Setup

Working directory is the repo root. Read these files before doing anything:
- `autoresearch/autoresearch.md` — process rules and locked baselines
- `autoresearch/DIRECTIONS_INDEX.md` — current priority order and status
- `autoresearch/RESEARCH_LOG.md` — history of completed iterations

---

## Token Budget Check (run before every subagent spawn)

Before spawning any subagent, check remaining context budget:

```python
# Claude Code exposes this via the /status command or the context window indicator.
# As a rule of thumb, estimate your current usage:
#   - Each research subagent consumes ~20k–40k tokens of your orchestrator context
#     (prompt + result + state updates).
#   - The cleanup subagent consumes ~30k–50k tokens.
#   - Reserve at minimum 10k tokens as a safety buffer for state writes and final summary.
```

**Thresholds:**
| Remaining tokens | Action |
|---|---|
| > 60k | Proceed normally |
| 30k–60k | Proceed, but skip the experiment step in the subagent prompt — research + implement only |
| 10k–30k | Do NOT spawn a research subagent. Spawn CLEANUP_SUBAGENT immediately regardless of remaining iterations. Log "budget stop" in RESEARCH_LOG.md. |
| < 10k | Write a checkpoint entry to RESEARCH_LOG.md only. Do not spawn anything. Stop. |

**How to check:** Run `claude /status` or look for the context usage indicator in the session.
If you cannot determine remaining tokens, assume the conservative threshold (treat as 30k–60k).

A clean stop with good state is always better than a half-finished iteration.

---

## Loop Logic

There is **no fixed iteration cap** — the loop runs as long as credits allow. Spawn research
subagents continuously until a token budget stop forces cleanup.

```
check token budget (see above) — stop or degrade if necessary

spawn RESEARCH_SUBAGENT for the current top-priority non-blocked direction
wait for result
append result summary to RESEARCH_LOG.md (if the subagent has not already done so)
→ repeat (one subagent per orchestrator session)

if budget forces stop:
    check token budget again
    spawn CLEANUP_SUBAGENT
```

Do not spawn more than one subagent per orchestrator session.
Only spawn CLEANUP_SUBAGENT when a budget stop forces it — never proactively.

---

## Spawning a Research Subagent

Read `autoresearch/RESEARCH_SUBAGENT.md` to get the subagent prompt template.
Fill in the template with:
- The chosen direction file path
- The direction's current `iteration_count` and `max_iterations`
- The last 3 RESEARCH_LOG.md entries (for degeneration context)

Spawn the subagent via the Agent tool with `subagent_type: general-purpose`.
Pass the filled prompt as the `prompt` parameter.

---

## Spawning the Cleanup Subagent

Read `autoresearch/CLEANUP_SUBAGENT.md` and pass it verbatim as the prompt.
Spawn via the Agent tool with `subagent_type: general-purpose`.

---

## After Each Subagent Completes

1. Append the subagent's summary to `RESEARCH_LOG.md` under a new dated entry.
2. Update `iteration_count` in the direction file (increment by 1).
3. If `iteration_count == max_iterations`, set direction status to `[done]` in both the
   direction file and `DIRECTIONS_INDEX.md`.
4. Re-read `DIRECTIONS_INDEX.md` and update priority ranking if warranted.
5. Report to the user: direction worked on, PnL delta, iterations remaining.

---

## Termination

The workstream is complete when the CLEANUP_SUBAGENT finishes.
Output a final summary: all directions attempted, best PnL achieved, remaining open questions.

# agentdiff

agentdiff reviews git diffs with an LLM and doesn't take its word for anything. It applies every suggested
patch in a separate `git worktree` and runs the repository's own tests before and after. A patch is accepted
only if the tests pass and coverage does not drop.

I ran the reviews on DeepSeek's API. The worktrees and tests ran on an 8-core laptop.

## Results

I scored the reviewer on two sets of small Python diffs, reviewing each diff three times:

- `corpus`: 8 diffs with one bug each and 4 clean diffs.
- `corpus_hard`: 6 diffs with one bug each, hidden among harmless edits. I added it after reading the errors
  of the first run.

A finding counts as correct only if the file, the lines and the category all match the label.

<!-- SCOREBOARD_START -->
| corpus | config | reviews | precision | recall | F1 | bug located (any category) | false alarms per clean diff | mean latency | mean cost | failed calls |
|---|---|---|---|---|---|---|---|---|---|---|
| corpus | deepseek-flash@v1@high | 36 | 0.58 | 0.75 | 0.65 | 24 of 24 | 0.33 | 2.7 s | $0.00036 | 0 |
| corpus | deepseek-v4-pro@v1@high | 36 | 0.65 | 0.62 | 0.64 | 21 of 24 | 0.00 | 10.6 s | $0.00195 | 1 |
| corpus | deepseek-flash@v1@low | 36 | 0.56 | 0.62 | 0.59 | 21 of 24 | 0.08 | 2.1 s | $0.00025 | 0 |
| corpus_hard | deepseek-v4-pro@v1@high | 18 | 0.89 | 0.89 | 0.89 | 18 of 18 | 0.00 | 19.7 s | $0.00414 | 0 |
| corpus_hard | deepseek-flash@v1@high | 18 | 0.70 | 0.89 | 0.78 | 18 of 18 | 0.00 | 4.2 s | $0.00067 | 0 |
| corpus_hard | deepseek-flash@v1@low | 18 | 0.65 | 0.83 | 0.73 | 16 of 18 | 0.00 | 3.4 s | $0.00052 | 0 |

What the gate did with every finding:

| corpus | config | findings | no patch | did not apply | tests failed | coverage dropped | accepted | verified by a test |
|---|---|---|---|---|---|---|---|---|
| corpus | deepseek-flash@v1@high | 31 | 8 | 4 | 0 | 3 | 16 | 15 |
| corpus | deepseek-v4-pro@v1@high | 23 | 3 | 0 | 0 | 3 | 17 | 11 |
| corpus | deepseek-flash@v1@low | 27 | 8 | 0 | 1 | 3 | 15 | 14 |
| corpus_hard | deepseek-v4-pro@v1@high | 18 | 0 | 6 | 0 | 3 | 9 | 8 |
| corpus_hard | deepseek-flash@v1@high | 23 | 5 | 2 | 0 | 2 | 14 | 13 |
| corpus_hard | deepseek-flash@v1@low | 23 | 5 | 3 | 0 | 3 | 12 | 12 |
<!-- SCOREBOARD_END -->

Prices are DeepSeek's off-peak rates. Every review, finding and patch is in `bench/results/`.

**What the worktree check caught.** One patch for the removed lock wrapped the counter in `with lock:`, but the
diff had already deleted `lock`. It read like a correct fix, and the tests failed on it.

**What the check got wrong.** It rejected every fix for the mutable default argument, although
the fix is right. It adds a line that no test reaches, so coverage drops. The re-raise in `retry_hides_last_error`
failed the same way.

### Errors in the first run

| What went wrong | Example | What I did |
|---|---|---|
| Right bug, other category | a leaked file is labelled "performance", the model says "correctness" | kept the strict score, added the "any category" column |
| Style remarks on clean diffs | "helper is defined after its caller" | nothing, they stay false alarms |
| Extra remarks on buggy diffs | "no test covers this" | nothing, they stay false alarms |
| Patch does not apply | the `---` and `+++` lines are missing | the gate now adds them |

The first run is in `bench/results/first_run/`. There, 44 of 91 findings had a patch that did not apply. After the
fix it was 4 of 81 on the same diffs. The model writes new patches each time, so the two runs are not identical.

That run also showed two bugs of mine. `bench --model` only changed the label, not the model. And the gate
rejected every fix for a repository whose tests were already failing.

## Validated and not validated

Validated:
- Live reviews and patches from two DeepSeek models.
- Accepting, rejecting and test generation on real git worktrees.
- The API, database and metrics, by tests against PostgreSQL in CI. These tests use a fake model.

Not validated:
- Claude models. They are the default in the code, but I have not run them.
- Large or real pull requests. The diffs here are under 30 lines.
- The GitHub Action with a real key. In CI it loads and then skips the review, because no key is set.

## How to run

```bash
python3.12 -m venv .venv && .venv/bin/pip install -e ".[dev]"
export ANTHROPIC_API_KEY=...
export ANTHROPIC_BASE_URL=https://api.deepseek.com/anthropic   # leave out for Claude

python -m agentdiff review --base main --head HEAD
python -m agentdiff gate --base main --head HEAD --fail-on blocker
python -m agentdiff bench --model deepseek-flash --effort low --repeats 3 --gate
```

`gate` exits with 1 only when an accepted finding reaches `--fail-on`. Set `MODEL_ID` and `EFFORT` to choose the
model for `review` and `gate`.

`cp .env.example .env && make up` starts the API, PostgreSQL and Prometheus. The dashboard is at
http://localhost:8000 and the API docs are at `/docs`. The tests need PostgreSQL (`TEST_DATABASE_URL`).

## How it works

```mermaid
flowchart LR
    A[git diff] --> B[reviewer]
    B --> C[patch for each finding]
    C --> D[worktree: tests before]
    D --> E{applies?}
    E -- no --> R[reject]
    E -- yes --> F[tests after]
    F -- fail or lower coverage --> R
    F -- pass --> G[accept]
    G --> H[write a test that fails before and passes after]
```

If the repository's own tests failed before the patch and pass after it, that already verifies the fix, and no
new test is written.

## Limitations

- The corpus is small and synthetic: 18 diffs, all short Python files. The bugs are textbook ones that a model
  has probably seen.
- An AI model wrote the six harder diffs and their labels. No person checked them.
- The answers change between runs, so small differences between the models mean little.
- The gate shows that a patch does not break the tests. It does not prove that the patch is right.

## What I learned

- TODO
- TODO
- TODO

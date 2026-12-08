# M15: close-out, v1.0

## 1. What we built

M15 closes the project without new experiments.
- `mlops/fetch.py` gives a clean clone the served champion (slice-policy v18, TQC since M16, 3.5 MB). It downloads the file from
  the v1.0.0 GitHub release, checks its SHA-256 against the value written in the code, and installs it where the
  runner and the demo already look, so the demo runs the RL champion instead of the formula. It never replaces a
  policy the machine already serves.
- `eval/plot_final.py` draws every comparison whose rule was written before its runs: 27 rows read from 12
  committed result files (28 from 13 since M17 added C33, 29 from 14 since M18 added C36), each with its interval, threshold and verdict. The same command prints them as a table.
- The documents are brought up to v1.0:
  - the README and RESULTS cover M10d to M16;
  - PLAN gets a new §15 with the proposal's objectives at the end, what runs at v1.0, what became of the review's
    roadmap, and §8's open questions sorted;
  - CLAIMS gets C20's upstream status and a wording fix to C29;
  - THREAT_MODEL gets T24;
  - CLAUDE.md is aligned.
- The v1.0 evidence archive and the v1.0.0 tag and release close it (§4).

## 2. Where it sits in the architecture

The fetch command is on the **RL xApp box**'s deployment path.
- M02c's registry chooses the champion. The runner loads it once at startup and caches it in `var/policy_cache/`.
- M15 adds a second way into that cache, for a machine that never trained.
- Nothing on the real-time path changes: the runner still reads the cache once, before the loop starts.

The figure belongs to no box: it is the evaluation of the whole chain (§7 of the proposal), on one page.

## 3. How it works

The fetch command:

1. **Constants** ([mlops/fetch.py:25](../../mlops/fetch.py#L25)): the file name, the release URL, the SHA-256 of the
   served champion ([:29](../../mlops/fetch.py#L29)), and the label that the runner and the demo will print.
2. **A policy already served wins** ([`fetch`, :33](../../mlops/fetch.py#L33)). If `served.json` exists
   ([:40](../../mlops/fetch.py#L40)), fetch prints what is served and stops without downloading. Training or the
   registry put that policy there, and it may be newer than the release.
3. **Download under a temporary name** ([:45](../../mlops/fetch.py#L45)), then hash the file with
   [`file_sha256`](../../mlops/archive.py#L37). That is the function the evidence manifest uses
   ([:50](../../mlops/fetch.py#L50)).
4. **On a mismatch**, fetch stops and prints both hashes. The `finally` ([:54](../../mlops/fetch.py#L54)) deletes the
   partial file in every case, so a refused or broken download leaves nothing the runner could pick up.
5. **On a match**, the file gets its final name ([:53](../../mlops/fetch.py#L53)). Then `served.json` is written
   ([:56](../../mlops/fetch.py#L56)) in the format `load_policy` writes itself
   ([rl/runner.py:95](../../rl/runner.py#L95)) and reads back when MLflow has no champion
   ([rl/runner.py:96](../../rl/runner.py#L96)). The demo reads the same file in
   [`executor_args`](../../demo/__main__.py#L46).

```mermaid
flowchart LR
    C["clean clone<br/>uv sync --frozen"] --> F["python -m mlops.fetch"]
    F -->|"served.json exists"| K["keep the served policy<br/>nothing downloaded"]
    F --> D["download to .part"]
    D --> H{"SHA-256 equals<br/>mlops.fetch.SHA256?"}
    H -->|no| X["delete .part, stop<br/>nothing installed"]
    H -->|yes| I["zip + served.json<br/>in var/policy_cache/"]
    I --> R["rl.runner.load_policy<br/>MLflow first, else the cache"]
    I --> E["demo.executor_args<br/>--policy-file"]
```

The figure:

1. **One `Row` per registered comparison** ([eval/plot_final.py:51](../../eval/plot_final.py#L51)): claim number,
   study and rule, what is compared, kind of evidence, value, 95 % interval, thresholds and reading.
2. **One loader per question** in CLAIMS:
   - [`chain_rows`](../../eval/plot_final.py#L78): M09d P1, P2, P3a and P5.
   - [`executor_rows`](../../eval/plot_final.py#L86): M09d P4, M10c′ H1, M14 R2 and R1.
     [`champion_rows`](../../eval/plot_final.py#L105) adds M16: the dev benchmark (C30) and the testbed check (C31).
   - [`monitor_rows`](../../eval/plot_final.py#L120) and [`around_rows`](../../eval/plot_final.py#L143): M11b′,
     M11d, M13, M13b and M10d.
   - [`wording_rows`](../../eval/plot_final.py#L172), added by M17: Part B's paired difference (C33); M18 adds
     its dev benchmark, the guards and reflect by rule against M16's runs (C36).

   Each loader reads a committed file from [`SOURCES`](../../eval/plot_final.py#L34). It imports each threshold
   from the scorer's own module (`eval.m09d.MARGIN`, `eval.m10c.EQUIVALENCE`, `eval.m11b.PROMISE_MARGIN`, ...);
   no threshold is typed.
3. **Four values are differences of two means the scorer wrote:**
   - M11b′'s rules A and B per family; the row shows the worst family.
   - M11d's D pooled per cell.

   Those rules are stated on exactly these differences. The verdict printed is the scorer's own boolean.
4. **Four panels** ([`PANELS`, :189](../../eval/plot_final.py#L189)), one per question, each with its own x
   range (the fourth, M17's, since 2026-12-05; M18's row joined it on 2026-12-08).
   - The ranges are a display choice.
   - A value outside its panel is drawn at the edge and marked "off scale"; only M13's testbed harm, −0.742, is.
   - Its number stays in the text column.
5. **Rounding** ([`signed`, :195](../../eval/plot_final.py#L195)): three decimals, rounded half away from zero as
   the notes do. M09d's CSV keeps four decimals: −0.0135 becomes −0.014, as C13 quotes it.
6. **Drawing and the table view**: [`draw_panel`](../../eval/plot_final.py#L208),
   [`plot`](../../eval/plot_final.py#L240), [`table`](../../eval/plot_final.py#L267).

## 4. How to run it and check it

```bash
uv run python -m mlops.fetch
uv run python -m eval.plot_final
uv run pytest -q tests/test_fetch.py tests/test_plot_final.py tests/test_threat_model.py tests/test_docs.py
```

On a machine that already serves a policy, fetch downloads nothing:

```text
already served on this machine: slice-policy v18 (tqc_v9_noswitch_seed101_best) (var/policy_cache/served.json); nothing fetched
```

On a clean clone of the tag:
```bash
git clone --branch v1.0.0 https://github.com/SouhailBourhim/Agentic_AI_For_RIC_in_O_RAN.git
cd Agentic_AI_For_RIC_in_O_RAN
uv sync --frozen
uv run python -m mlops.fetch
uv run python -m demo
```

Fetch then prints `installed var/policy_cache/tqc_v9_noswitch_seed101_best.zip: slice-policy v18
(tqc_v9_noswitch_seed101_best) [release v1.0.0], SHA-256 checked; the runner and the demo now serve it`. The demo's
executor line names that label instead of the formula.

The tests:
- [tests/test_fetch.py](../../tests/test_fetch.py) uses no network. A local file stands in for the release over
  `file://`.
  - The right hash installs the zip and `served.json`, and `executor_args` then picks the RL champion.
  - A wrong hash installs nothing.
  - A served policy is left alone.
  - On this machine, the written hash is the served champion's. That test is skipped in CI, which has no weights.
- [tests/test_plot_final.py](../../tests/test_plot_final.py):
  - every plotted value equals the scorer's number;
  - each interval reading is what the registered reading function says of that interval;
  - each of the 17 "holds" or "fails" agrees with its threshold;
  - M16's rows are the benchmark's and the testbed scorer's numbers;
  - M17's row is the paired difference and interval `eval.m17` wrote, with its reading;
  - M18's row is the benchmark's paired difference, interval, threshold (`eval.m18.MARGIN`) and reading.

`uv run python -m eval.plot_final` prints this table and writes the figure:

```text
claim study         kind     value [95 % interval]            threshold        reading
-- Is the chain worth it? LLM + RL against simpler controllers (M09d)
C11   M09d P1       test     +0.537  [+0.490, +0.585]         0.000            holds
C12   M09d P2       test     +0.279  [+0.189, +0.368]         0.000            holds
C13   M09d P3a      test     −0.089  [−0.164, −0.014]         0.000            fails
C15   M09d P5       test     −0.013  [−0.028, −0.003]         −0.050           holds
-- Is RL the right executor? RL against a formula, and other learners
C14   M09d P4       test     −0.307  [−0.340, −0.277]         −0.050           fails
C19   M10c′ H1      test     −0.046  [−0.072, −0.022]         −0.050 / +0.050  formula better
C29   M14 R2        dev      −0.026  [−0.043, −0.009]         −0.050 / +0.050  formula better
C29   M14 R1        dev      +0.022  [+0.006, +0.038]         −0.050 / +0.050  better
C29   M14 R1        dev      +0.016  [−0.001, +0.033]         −0.050 / +0.050  equivalent
C29   M14 R1        dev      +0.007  [−0.009, +0.024]         −0.050 / +0.050  equivalent
C29   M14 R1        dev      −0.079  [−0.110, −0.050]         −0.050 / +0.050  worse
C30   M16 bench     dev      +0.097                           0.000            holds
C31   M16 testbed   testbed  +0.003                           −0.050 / 0.000   better
C31   M16 testbed   testbed  0.000                            −0.050 / 0.000   no measurable difference
C31   M16 testbed   testbed  +0.010                           −0.050 / 0.000   better
-- Around the executor: monitor, shield, offers, measured demand
C25   M11b′ A       test     −0.022                           −0.050           holds
C25   M11b′ A       test     −0.027                           −0.050           holds
C25   M11b′ B       test     +0.009                           −0.020           holds
C25   M11b testbed  testbed  +0.174                           0.000            helps
C26   M11d D        dev      +0.007                           +0.010           fails
C26   M11d D        dev      +0.007                           +0.010           fails
C27   M13 G         test     +0.106                           +0.050           holds
C27   M13 H         test     0.000                            −0.020           holds
C27   M13 testbed   testbed  −0.742                           −0.050           fails
C28   M13b G        dev      +0.026                           +0.050           fails
C28   M13b H        dev      −0.037                           −0.020           fails
C24   M10d H-d      testbed  +0.003                           −0.050           holds
-- Does it hold on new wording, and what does the fix cost? (M17, M18)
C33   M17 B         dev      −0.010  [−0.029, 0.000]          0.000            not separable
C36   M18 bench     dev      +0.001  [−0.001, +0.002]         −0.020           non-inferior
```

![Every registered comparison of the project in one figure](img/M15-evidence.png)

How to read it:
- Each row is one registered rule, and its label starts with the claim number from [CLAIMS.md](../CLAIMS.md).
- The dot is the paired difference, first arm minus second. The line is its 95 % interval, where the scorer
  computed one.
- The grey ticks are the thresholds written before the runs. A pair of ticks is an equivalence band.
- Colour and marker shape give the kind of evidence: blue circle for a held-out test, orange square for dev only,
  green diamond for a testbed check.
- The right-hand columns repeat the value and give the verdict in the scorer's words.

What the panels say:
- **First panel:** LLM + RL beats a static split under load (C11) and RL without goals on a new goal (C12) by
  wide margins. It loses to the LLM setting the split itself on fast dynamics (C13 fails). It stays within the
  margin of static on easy intents (C15).
- **Second panel:** every RL-against-formula row sits left of zero:
  - on M09d's F3, −0.307 (C14);
  - on the harder cell, −0.046, "formula better" (C19);
  - for the best of four other learners, −0.026 (C29).

  Among the learners, only PPO falls outside the ±0.05 band against TD3. The last four rows are M16: the
  dev benchmark that let TQC (v18) replace v7 through the gate (C30), and the paired testbed check, where v18
  does as well as v7 in S1, S2 and S3 (C31).
- **Third panel:** what was added around the executor.
  - The monitor's rules hold on the test split and it helps on the testbed (C25).
  - The shield's gain over the monitor is under its threshold (C26).
  - The offer holds on the simulator and harms the guarantee on the testbed, off scale (C27).
  - The load-aware offer fails both rules on dev (C28).
  - The demand measured by the gNB holds (C24).
- **Fourth panel (M17, M18):** paraphrase − template on the dev loop, −0.010 [−0.029, 0.000], "not separable"
  (C33). Then M18's dev benchmark, LLM + RL with the guards and reflect by rule minus M16's runs, +0.0007
  [−0.0005, +0.0024], "non-inferior" against −0.02 (C36; the figure rounds to three decimals). M17's Part A (C32)
  and M18's Part A′ (C34) are registered but not drawn: their readings are counts of silent wrongs, not paired
  differences.

The counts quoted in the README were measured with:
```bash
git ls-files '*.py' '*.c' '*.h' | xargs cat | wc -l      # lines of Python and C
git ls-files 'tests/*.py' | xargs cat | wc -l            # of which tests
uv run pytest --collect-only -q | tail -1                # tests
ls docs/learn/M*.md | wc -l                              # learning notes
grep -c '^- 20' docs/DECISIONS.md                        # dated decisions
```

The v1.0 evidence archive and the tag:
```bash
uv run python -m mlops.archive --archive /mnt/d/backup/agentic-ric-evidence-2026-12-05-v1.0.0.tar
uv run python -m mlops.archive --verify
gh release view v1.0.0
```

## 5. Choices and simplifications

- **Weights in a GitHub release, not in git.**
  - CLAUDE.md keeps weights out of git. A release asset sits outside the history, is tied to the tag, and
    downloads without credentials.
  - Rejected: Git LFS, which means a second tool and a quota for one 3.5 MB file. Also rejected: a model hub,
    which means a second account and a second place to keep in sync.
- **The expected hash lives in the code.**
  - It is in git, so a file swapped on the release side is refused (THREAT_MODEL T24).
  - It is only as trustworthy as the repository. A real system signs the artifact and verifies the signature,
    and serves models from a registry server with access control.
- **Never overwrite.**
  - A `served.json` already in place wins.
  - Rejected: a `--force` flag. It would be one more path to explain, and deleting `var/policy_cache/` does the
    same thing on purpose.
- **Only the champion is released.**
  - v18 (TQC, since M16) is the one policy that the demo, the runner and the rl-xapp image serve.
  - v7, M10c′'s TD3, M14's learners, M16's other seeds and the earlier policies stay in the evidence archive. They reproduce studies,
    not the served system.
- **The figure reads, it never rescores.**
  - Every value comes from a scorer's committed output, and every threshold is imported from the scorer.
  - The four derived differences are the ones their rules are stated on.
  - The tests check that each verdict agrees with its threshold.
- **Four panels with their own scales.**
  - The effects run from −0.742 to +0.537, while the thresholds sit within ±0.05 of zero, so one axis would
    flatten every threshold.
  - The price is that panels can't be compared by eye. The shared unit (a share, 0 to 1) and the text column
    mitigate it.
- **Colour shows the kind of evidence, not the verdict.**
  - The claims are phrased with different polarities. C19 "fails" and C29 "holds" sit on the same side of zero.
    Green and red would mislead, so the verdict is written in words.
  - The colours are the first three slots of the dataviz reference palette, documented to pass the
    colour-vision checks for every pair. The palette validator needs Node, which isn't installed here (as in
    M11d), so we rely on the documented result. Each kind also has its own marker.
- **Dropped, not done** (DECISIONS 2026-12-02):
  - the marimo benchmark notebook promised in PLAN §9;
  - a type checker in CI (review §3.7).
- **What a real system would do differently:**
  - CI builds and signs the release asset; a laptop doesn't upload it.
  - Models come from a registry server.
  - The evidence archive sits on replicated storage, not on one external disk.

## 6. Questions to check understanding

1. **A clean clone has no MLflow registry. How does the runner end up serving the fetched file?**
   `load_policy` asks MLflow first. With no champion it falls back to `var/policy_cache/served.json`, which fetch
   wrote, and serves the file named there; its label gets " [cached]". The demo reads `served.json` itself and
   passes `--policy-file`.
2. **What happens if someone replaces the release asset with another file?** Its SHA-256 differs from the
   constant in `mlops/fetch.py`. Fetch stops with both hashes, and the `finally` deletes the partial download, so
   nothing is installed (T24, `test_a_wrong_hash_installs_nothing`).
3. **Why does the expected hash live in the code and not next to the file in the release?** A hash published
   beside the file can be swapped together with it. The one in git changes only with a commit. It is still only
   as trustworthy as the repository, which is why a real system signs its artifacts.
4. **The M13 testbed row is drawn at the edge of its panel. Is that honest?** Its −0.742 lies far outside the
   third panel's range (−0.1 to 0.2). That range keeps the thresholds near zero visible. The marker sits at the
   edge with "off scale", and the exact value and the verdict "fails" are printed beside it and in the table view.
5. **C19 and the M14 R2 row are both left of zero. Why does CLAIMS call one "fails" and the other "holds"?** C19
   claims that RL beats the formula, which fails. C29 claims that no other learner closes the gap, which holds.
   The two results point the same way, and only the phrasing is opposite. That is why the figure writes the
   scorer's reading ("formula better") instead of colouring by verdict.

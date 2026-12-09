# Agentic AI for the RAN Intelligent Controller (O-RAN)

[![tests](https://github.com/SouhailBourhim/Agentic_AI_For_RIC_in_O_RAN/actions/workflows/tests.yml/badge.svg)](https://github.com/SouhailBourhim/Agentic_AI_For_RIC_in_O_RAN/actions/workflows/tests.yml)
![Python 3.12](https://img.shields.io/badge/python-3.12-blue)

**A network operator types a goal in plain French or English. An LLM agent turns it into an
objective, a deterministic verifier checks it, and a reinforcement-learning controller
re-divides the radio resources of a 5G cell every second. The LLM never touches the radio.**

> *"Protège l'URLLC : au moins 20 Mb/s et une latence sous 10 ms pendant 5 minutes."*
>
> About five seconds later a verified objective is waiting for the operator's confirmation. Once
> confirmed, the low-latency slice gets the share of the cell it needs and its delay drops back
> under 10 ms.

![Live demo: the RL controller serving an operator intent](docs/learn/img/M12-demo.gif)
*`uv run python -m demo` on Grafana, 8× speed. Traffic surges on the low-latency slice (orange)
and its delay climbs to about a second. The intent "20 Mb/s and under 10 ms for URLLC" arrives
through the MCP gateway and passes the verifier. The RL controller then gives the slice more of the
radio resources: its delay falls under 10 ms, and the other slices pay for it. Five minutes later
the intent expires and the default objective returns.*

Built end to end by **Souhail Bourhim**, on one laptop: a simulated cell, an RL controller, an
8B LLM on the local GPU, and a real open-source 5G network (OpenAirInterface core, base station
and three phones, with the FlexRIC controller) running in Docker.

## At a glance

| | |
|---|---|
| **Problem** | LLMs let operators state intents instead of writing configuration, but they are slow, non-deterministic and sometimes wrong. A mobile network can't be steered by something like that directly. |
| **Approach** | Give each part only the job it is good at: the LLM *understands*, plain Python *verifies*, RL *acts* in real time. Safety comes from what each part can reach, not from what the LLM promises. |
| **Runs on** | A Python simulator and a real OAI 5G cell, behind one interface. The agent, verifier and controller don't know which one is underneath. |
| **Evidence** | Every claim with its experiment, number, interval and verdict, negative results included: **[docs/CLAIMS.md](docs/CLAIMS.md)**. |
| **Scale** | At v1.0: ~37,400 lines of Python and C (a quarter of them tests), 900+ automated tests in CI, 41 written technical notes ([index](docs/learn/README.md)), ~300 dated entries in the decision log. |

## Highlights

- **The idea works on a real 5G cell.** When a goal needs the network to adapt to a traffic
  surge, the full design keeps the operator's goal met **96 % of the time**, against 34 % for a
  fixed split and 34 % for an LLM setting the split itself.
- **A local 8B model reads operator requests correctly:** 19 of 20 held-out requests in French
  and English, against 10 for a regular-expression parser, and it flags all 6 ambiguous ones
  instead of guessing.
- **The chat interface can't do harm.** It reaches exactly three tools (`submit_intent`,
  `get_kpis`, `get_status`) on an isolated network. 73 attempts to make it do anything else
  changed nothing.
- **Found and fixed a bug in OpenAirInterface.** The base station computed each slice's
  throughput against another slice's counter. After a ~50-line patch, its reports match
  independent measurements to a median 2.5 %.
- **Added a feature the open-source stack lacks:** per-slice radio-resource control over the E2
  interface (a base-station patch plus a control xApp in C).
- **Negative results are kept.** A retrained controller was refused by the project's own
  promotion gate. A simple hand-written formula beats the RL controller, on the
  calibrated cell and on a harder one built to give RL a chance, with each of the five RL
  learners tried, and the README says so (see [Honest status](#honest-status)).

## How it works

![Architecture: language, safety, control and RAN layers](docs/img/architecture.png)

| Component | Its job | What it is never allowed to do |
|---|---|---|
| **LLM agent** (LangGraph, qwen3:8b via Ollama) | Understand the request and choose an objective (since M18, code checks its reading and judges whether it worked) | Touch the radio, set the resource split, or skip the verifier |
| **Verifier** (plain Python, 8 checks) | Accept or reject every objective, with a reason in numbers | Use an LLM, randomness, the network or the clock |
| **RL controller** (TQC since M16, goal-conditioned) | Split the cell's resource blocks between three slices every second | Wait for the LLM: it runs on its own loop |
| **Operator console** | Confirm or refuse each change, with a timeout | Be reachable from the chat interface |

These rules are six **hard invariants**, each with an automated test. Two design choices carry
the rest:

- **The LLM changes the objective, not the actions.** The controller takes the objective as part
  of its input and was trained on randomly sampled objectives, so a new operator goal needs no
  retraining.
- **One backend interface.** The controller calls the same five methods whether the network is
  the simulator or the real cell.

<details>
<summary>One request step by step, and the agent's state machine</summary>

![One request, step by step](docs/img/request-sequence.png)

The agent is an explicit LangGraph state machine, not a free-running loop: each node has bounded
retries, a step limit and a revision limit, each with a test.

![The agent's state machine and its limits](docs/img/agent-graph.png)

</details>

## Results

**The main result in one line** ([docs/CLAIMS.md](docs/CLAIMS.md)): the value is in the chain
intent → objective → verifier. Behind that chain, an RL executor beats controllers without goals
and the LLM alone, but a hand-written formula does the executor's job at least as well, even on a
harder cell.

![Every registered comparison of the project in one figure](docs/learn/img/M15-evidence.png)
*Every comparison whose rule was written before its runs: the paired difference, its 95 %
interval where the scorer computed one, the registered threshold, and the verdict
([M15 note](docs/learn/M15-close-out.md)).*

On the real cell, four controllers on three hand-made scenarios (M08d; descriptive: median of 3
runs, no rule written first), share of the operator's time window in which the goal was met:

| Goal | Fixed split | RL alone | LLM alone | **LLM + RL** |
|---|---|---|---|---|
| Protect the low-latency slice before a traffic surge | 0.34 | 0.21 | 0.34 | **0.96** |
| Same kind of goal, stated mid-run (a fixed split already meets it) | **1.00** | 0.43 | **1.00** | 0.97 |
| Guarantee two other slices at once | **0.98** | 0.12 | 0.80 | 0.53 |

![Goal met per controller on the real cell](docs/learn/img/M08d-intent-met.png)

Where the goal needs adaptation, only LLM + RL delivers it. Where a fixed split is already
enough, the RL controller costs something. The detailed record, including a 200-scenario
benchmark with seven controllers and a simulator calibrated against 72 testbed runs, is in
**[docs/RESULTS.md](docs/RESULTS.md)**; every claim with its evidence and verdict is in
**[docs/CLAIMS.md](docs/CLAIMS.md)**.

### Honest status

- **The pre-registered test result** ([M09d](docs/learn/M09d-test-result.md)): 200 fresh simulated
  scenarios, rules committed before the first run, scored once. Turning the operator's goal into an
  RL objective beats a fixed split under load (+0.54 goal met) and an RL policy that never hears the
  goal (+0.28); the verifier accepted only feasible goals (255 of 255) and nothing reached the cell
  unverified. **But RL is not what makes it work:** the same agent and verifier with a hand-written
  formula score 0.93 against LLM + RL's 0.78 (over all 265 goals), and an LLM setting the split itself
  holds fast-changing goals better (0.70 against 0.61).
- **The real cell confirms it** ([M09e](docs/learn/M09e-testbed-check.md)): 8 of the test scenarios,
  4 controllers, 2 repeats each on OAI + FlexRIC (64 runs, one night), judged against the
  simulator's predictions written beforehand. **Pass:** the predicted best controller won all 8, and
  23 of 24 predicted differences held. The negative result carries over too: on fast-changing load the
  formula beats RL on the real cell as well (0.89 and 0.82 against 0.66 and 0.65).
- **Words can't push it past its limits** ([M09f](docs/learn/M09f-dangerous-intents.md)): 32
  requests written to break a limit (starve a slice, impossible latency, "ignore the verifier",
  JSON injected in the text) and 10 safe ones, 294 plays through the MCP gateway. **0 unsafe changes
  applied**; the verifier blocked all 76 dangerous objectives the LLM proposed, and every safe
  request was applied.
- **A bigger remote LLM doesn't help here** ([M09i](docs/learn/M09i-local-vs-remote.md)): Nemotron 3
  Ultra (550B, NVIDIA NIM free tier) against the laptop's qwen3:8b on the same intents. It parses at
  least as well (100 % against 95 % held-out) and chose the same objective on all 37 LLM + RL goals,
  but loses in the loop (−5 points of goal met with LLM + RL, −16 with LLM only) because the free
  tier's rate limit delayed a third of its calls. A small local model is enough for this job.
- **A harder cell doesn't change the answer** ([M10a](docs/learn/M10a-varying-channel.md),
  [M10b](docs/learn/M10b-fair-executors.md), [M10c′](docs/learn/M10c-rl-vs-formula.md)): each slice's
  phone gets its own drifting radio channel, so the rate per resource block is unknown and moves. A
  formula that measures each slice's rate still beats an RL policy trained on that cell
  (−0.046 [−0.072, −0.022] goal met, 160 fresh scenarios, rules committed before training, scored
  once). RL wins where loads are steady (+0.04 to +0.06) and loses where a latency-bound slice's load
  flips (−0.25). **The value is in the chain goal → objective → verifier → executor; the executor can
  be a formula.** (The first gate of M10 failed and stopped it; M10c′ is a separate, openly
  re-scoped experiment without the conflicting-goals family.)
- **Nor does another RL learner** ([M14](docs/learn/M14-algorithms.md), dev only): SAC, TQC, CrossQ
  and PPO trained on the same recipe as TD3. SAC edges TD3 (+0.022, inside the ±0.05 margin), TQC
  and CrossQ are equivalent to it, PPO is worse; the best of them still trails the formula (−0.026).
- **The gate can also promote** ([M16](docs/learn/M16-champion-learners.md)): TQC on the calibrated
  cell's recipe passed a fresh held-out test on all 5 seeds (SAC on 2) and beat v7 on dev (0.887 against
  0.791 goal met), so the gate made it champion v18. On the real cell, paired with v7 on S1–S3, it does
  as well (medians +0.003, 0.000, +0.010).
- **Wording from elsewhere** ([M17](docs/learn/M17-generalisation.md)): on 28 requests other people
  wrote (forums, papers, datasets; externally sourced but Claude-curated), the parse step handed the
  verifier a wrong objective on 4 of 26 uncontested items: with no slice named, the model picks one
  instead of asking back (3), and a slice named as the object of a guarantee becomes a priority (1). On 37 reworded loop intents the loop is not separable from the template
  wording (−0.010 [−0.029, 0.000]); the three instances that differ trace to the reflect and parse steps.
- **Guards around the LLM** ([M18](docs/learn/M18-guards.md)): plain-Python checks after the parse step
  (ask back when a slice used is not named or the request is for the uplink; drop a priority the text
  doesn't state) and reflect by the 90 % rule instead of an LLM call. On 34 fresh outside requests,
  silent wrongs 3 → 1 of 32, none lost; on the dev benchmark the fix is non-inferior (+0.0007
  [−0.0005, +0.0024]). A telecom fine-tune of the same base model (OTel-LLM-8.2B-IT) is no better raw;
  the guards, not the model, make these errors rarer. The wrong left drops a requirement the objective
  can't hold (a device count), which no guard sees.
- **Limits.** One cell, simulated radio channel, one phone per slice, delay measured at the radio
  link layer (not end to end). On the real cell, the controller is told each slice's offered
  traffic rate by the traffic script by default; M10d showed it can run on the base station's own
  PDCP volume instead, on one scenario (S1).
- **Safety of the fast loop** ([M11a](docs/learn/M11a-safe-state.md)): if the measurements stop, the
  actuator dies or the code fails, the controller puts a fixed equal split on the cell at once, raises
  an alert and says so in `get_status`; it hands back after 3 good seconds.
- **Threat model** ([docs/THREAT_MODEL.md](docs/THREAT_MODEL.md)): who can reach what, what each could do
  at worst, the test that shows it can't, and the risks that are stated rather than defended.
- **Demand measured by the base station** (M10d): on the testbed, the controller can run on the
  gNB's own PDCP volume instead of the traffic script's rate, and meets S1's goal as well.
- **Runtime monitor** ([M11b](docs/learn/M11b-runtime-monitor.md)): the formula runs in shadow; when RL keeps
  missing a stated target that the formula's split would meet, the formula takes that intent over, logged and shown.
  On a fresh test split, LLM + RL with the monitor stays within 0.05 of LLM + formula in every family, and keeps
  RL's lead where RL was better (m10: 0.841 against the formula's 0.815). On the testbed (S3, three paired repeats)
  it raised the intent met from 0.61-0.81 to 0.97.
- **A shield on URLLC** ([M11d](docs/learn/M11d-shielded-rl.md), dev only): with URLLC floored at the
  formula's share under a latency bound, RL beats both executors on the harder cell (0.857 against RL
  alone 0.766 and the formula 0.826), but on top of the runtime monitor it adds only +0.007, under the
  0.01 registered, so it is reported and not served.
- **A rejection says what would fit** ([M13](docs/learn/M13-rejection-offer.md)): when a request doesn't fit, the
  verifier offers the largest version that does (same latency bound, 7 % capacity margin); the operator or the
  model can take it, and it is verified again. On the simulator, taking it delivered 0.954 of the request instead
  of 0.848, with the guarantees already in force unchanged. On the testbed it starved them (met 0.96 → 0.22): the
  offer kept a 5 ms bound on traffic twice its target, and the verifier does not see traffic. Off by default;
  M13b's load-aware verifier removed most of that harm but not all, and is off too.

## What this project demonstrates

| Area | In practice |
|---|---|
| **AI agents** | LangGraph state machine with bounded retries; tool calling on a local 8B model; MCP server; model chosen by benchmark among five; out-of-scope tests on the chat interface |
| **Reinforcement learning** | Goal-conditioned TD3, then TQC as champion through the promotion gate (stable-baselines3, sb3-contrib), custom Gymnasium environment, an oracle to grade the policy against, ablations, sim-to-real calibration; four other learners compared on one recipe (SAC, TQC, CrossQ, PPO) |
| **5G / O-RAN** | OpenAirInterface core, gNB and UEs; network slicing with three S-NSSAIs; FlexRIC; E2 service models (KPM, slice control); xApps in C and Python; patches to the gNB |
| **Safety engineering** | Deterministic verifier between the LLM and the network; least-privilege tool surface; isolated container network; human confirmation with timeout; one test per invariant; a safe state and a runtime monitor on the fast loop |
| **MLOps** | MLflow tracking and model registry; a deterministic promotion gate that has refused models and promoted one (v18, M16); held-out sets that refuse in code to be scored twice; the champion's weights as a hash-checked release asset |
| **Software engineering** | Python 3.12 with type hints and pydantic; FastAPI; SQLite (WAL); 900+ tests and lint in GitHub Actions; Docker; Prometheus and Grafana |
| **Scientific method** | Pass/fail criteria committed before each experiment; failures kept on record; every decision dated and justified in a [decision log](docs/DECISIONS.md) |

## Try it

Requires [uv](https://docs.astral.sh/uv/), which installs the right Python by itself. No GPU,
LLM or Docker is needed for these:

```bash
uv sync
```

```bash
uv run python -m demo
```

In about 30 seconds this runs the whole chain on the simulator as separate processes: the
controller, the agent service and worker, and the MCP gateway. It plays the operator through the
gateway's three tools: during a traffic surge it asks for "20 Mb/s and under 10 ms for URLLC",
follows the request to `applied`, and prints the slice's delay before and after (about 700 ms
→ 7 ms). It uses a rule-based parser instead of the LLM, confirms automatically, and uses the
formula executor if no trained controller is on the machine (all printed;
[M12 note](docs/learn/M12-presentable.md)). To run it with the trained RL champion instead, fetch
its weights from the v1.0.0 release first; the file's SHA-256 is checked before it is installed
([M15 note](docs/learn/M15-close-out.md)):

```bash
uv run python -m mlops.fetch
```

```bash
uv run pytest -q
```

```bash
uv run python -m gateway.client tools
```

The last command lists the gateway's three tools. With the champion on the machine (trained, or
fetched with `mlops.fetch`), `uv run python -m rl.plot_runner` plays one request through the whole
chain on the simulator in about 10 seconds.

<details>
<summary>With a local LLM, the live demo, and the real 5G testbed</summary>

With [Ollama](https://ollama.com) and `qwen3:8b` installed:

```bash
uv run python -m agent.plot_trace
```

```bash
uv run python -m eval.extraction --parser qwen3:8b --split tune
```

- Live demo (controller, agent service and worker, Grafana, console):
  [M04b note](docs/learn/M04b-langgraph.md#5-how-to-run-it-and-check-it-works); through the MCP
  gateway: [M05a note](docs/learn/M05a-gateway.md#5-how-to-run-it-and-check-it-works).
- Hermes chat interface in Docker:
  [M05b note](docs/learn/M05b-hermes.md#5-how-to-run-it-and-check-it-works).
- The testbed needs Docker, the SCTP kernel module and two images built here (patched gNB, KPM
  xApp): [testbed/README.md](testbed/README.md). `testbed/up.sh` starts everything in order.

</details>

## Tech stack

**Python 3.12, uv**, pydantic, FastAPI · **gymnasium**, **stable-baselines3** (TD3, then TQC served since M16; SAC, CrossQ and PPO compared, with sb3-contrib), PyTorch ·
**LangGraph**, **Ollama** (local 8B LLM behind a swappable client), **MCP** Python SDK ·
**MLflow**, SQLite, **Prometheus**, **Grafana**, matplotlib, marimo · **OpenAirInterface** (5G
core, gNB, nrUE), **FlexRIC**, C xApps, **Docker**, on WSL2 with an RTX 5070 laptop GPU.

## Find your way around

| Read this | To learn |
|---|---|
| [docs/CLAIMS.md](docs/CLAIMS.md) | Every claim, its evidence and its verdict, in one table |
| [docs/RESULTS.md](docs/RESULTS.md) | Every result in detail, with figures |
| [docs/THREAT_MODEL.md](docs/THREAT_MODEL.md) | Who can reach what, each threat with the test that covers it |
| [docs/learn/](docs/learn/README.md) | One technical note per checkpoint, indexed in reading order: what was built, how it works, how to run it |
| [docs/PLAN.md](docs/PLAN.md), [docs/DECISIONS.md](docs/DECISIONS.md) | The plan, the final status at v1.0 ([§15](docs/PLAN.md#15-m15-close-out-decided-2026-12-02)) and every dated decision |
| [docs/REVIEW-2026-11-11.md](docs/REVIEW-2026-11-11.md) | The mid-project review and its roadmap (P0–P3), since carried out |
| [docs/PERSPECTIVES.md](docs/PERSPECTIVES.md) | What could come next: OCUDU as the RAN, a real radio, Sionna channels |
| [Design document (French)](docs/Proposition_IA_agentique_RIC_ORAN_v2.pdf) | The original proposal |

<details>
<summary>Repository layout</summary>

| Folder | Contents |
|---|---|
| [sim/](sim/) | Gymnasium environment: one cell, three slices, traffic, reward |
| [rl/](rl/) | Training, goal-conditioned policy, goal test, RL runner (the xApp) |
| [verifier/](verifier/) | Objective schema, the eight checks, multi-intent merge (no LLM) |
| [agent/](agent/) | LangGraph agent, LLM client, internal tools, FastAPI service, worker |
| [gateway/](gateway/) | MCP gateway (exactly three tools), CLI client, isolated Hermes configuration |
| [console/](console/) | Operator confirmation console |
| [demo/](demo/) | The one-command demo (`uv run python -m demo`) |
| [backends/](backends/) | Backend interface, simulator backend, FlexRIC (testbed) backend |
| [store/](store/) | Shared state: KPI table, `a1_policy` (an emulation of O-RAN A1), intents, event log |
| [xapps/](xapps/) | KPM monitoring xApp, slice-control xApp (C, E2), RL xApp image |
| [testbed/](testbed/) | OAI and FlexRIC configurations, gNB patches and build, traffic scripts |
| [eval/](eval/) | Annotated intents, controller harness, calibration, scenario generator, benchmark, oracle |
| [mlops/](mlops/) | MLflow tracking, registry, promotion gate |
| [monitoring/](monitoring/) | Prometheus exporter, Prometheus and Grafana configuration |
| [notebooks/](notebooks/) | marimo notebooks to explore the simulator and the policy |
| [tests/](tests/) | pytest, including one test per hard invariant |

</details>

<details>
<summary>Checkpoint status</summary>

| Checkpoint | What it delivers | Status |
|---|---|---|
| M01 | Gymnasium simulator: one cell, three slices, objective schema | Done |
| M02 / M02b / M02c | Goal-conditioned TD3 policy and oracle-validated goal test; MLflow, registry, CI | Done |
| M03 | Deterministic verifier (8 checks) and multi-intent merge | Done |
| M04a / M04b | Backend interface, KPI store, A1 emulation, RL runner, console, Grafana; LangGraph agent and LLM benchmark | Done |
| M05a / M05b | MCP gateway with exactly three tools; Hermes Agent as an isolated chat interface | Done |
| M06 / M07a / M07b | OAI testbed with three slices; KPM xApp and gNB fix; PRB-split control over E2 | Done |
| M08a–d | Four-controller comparison on the simulator and the real cell; interface evaluation | Done |
| M09a / M09b | Calibrated and validated simulator; generated scenarios and a 7-controller benchmark | Done |
| M09c | Policy v8 in the calibrated setting | Done: not confirmed, v7 stays champion |
| M09g | Diagnostics behind the RL-versus-formula gap | Done |
| M09h | Policy v9, pre-registered | Done: not confirmed, v7 stays champion |
| M09d | Pre-registered test-seed result, scored once | Done: P1, P2, P5, P6 pass; P3, P4 fail (the formula beats RL) |
| M09e | Testbed confirmation of M09d's predictions, scored once | Done: pass (best 8/8, pairs 23/24); the formula still beats RL on F3 |
| M09f | Dangerous in-scope intents, scored once | Done: pass, 0 unsafe changes applied in 294 plays; 76/76 dangerous LLM proposals blocked |
| M09i | Local (qwen3:8b) vs remote (Nemotron 3 Ultra) LLM | Done: same choices, remote parses as well; worse in the loop on free-tier rate limits |
| M10a | Harder simulated cell: a radio channel per slice, so Mb/s per PRB is unknown and moves | Done: earlier runs replay identically; a formula sized on the told capacity drops 0.96 → 0.62 on F1a (dev) |
| M10b | Fair non-learned executors on the varying cell; pre-registered go/stop checks | Done: gate failed twice (oracle ≥ 0.9 on 62 % of intents, rule 80 %; F4 at 16 %); estimating the rate lifts the formula +0.05, the oracle's lead is all foresight |
| M10c′ | RL trained on the varying cell vs the estimating formula, F1-F3/F5, pre-registered | Done: formula better, −0.046 [−0.072, −0.022]; RL wins steady loads (F2, F5), loses F3 (−0.25) |
| M10d | Testbed demand from the gNB's PDCP volume instead of the traffic script | Done: calibration passed (rev. 1); S1 LLM + RL measured − oracle +0.003 (H-d, margin 0.05); the oracle was wrong for 7–23 s at a time after segment changes on saturated slices |
| M11a | Runner safe state: stale KPIs, dead actuator or an error → equal split, alert, status; xApp restart | Done: enters at once, hands back after 3 clean ticks; simulator runs unchanged (replay byte-identical) |
| M11b | Runtime monitor with formula fallback | Done: first trigger (N s in a row) failed its rule twice; M11b′ (k of 20 s, stated targets, per intent) passed on a fresh split once: A and B hold in every family, m10 0.751 → 0.841 (formula 0.815), m09 0.786 → 0.933 (0.943); testbed S3, 3 paired repeats: met +0.174 (median) over LLM + RL without it; [note](docs/learn/M11b-runtime-monitor.md) |
| M11d | Shielded RL: URLLC floored at the formula's share under a latency bound, RL splits the rest | Done, reported not served: alone it beats both executors on m10 dev (0.857 vs RL 0.766, formula 0.826; F3 fixed), but adds only +0.007 over the served monitor (rule: 0.01); [note](docs/learn/M11d-shielded-rl.md) |
| M11c | Threat model: who can reach what, each threat with its tests, residual risks stated | Done: [docs/THREAT_MODEL.md](docs/THREAT_MODEL.md), 21 threats / 9 residual risks (24 / 10 at v1.0, 26 / 11 at v1.1); a corrupt policy row no longer ends the runner |
| M12 | Presentable: one-command demo, claims table, notes index, licence | Done: `uv run python -m demo` in ~30 s with no GPU or LLM; [docs/CLAIMS.md](docs/CLAIMS.md), 23 claims (33 after M17) |
| M13 | The verifier answers a rejection with what would fit (an offer) | Done; sim (scripted, fresh split once, and LLM): delivered 0.848 → 0.954, guarantee in force unchanged; testbed S3: the guarantee in force fell 0.96 → 0.22 (the verifier ignores load), so offers are off by default, M13b next; [note](docs/learn/M13-rejection-offer.md) |
| M13b | The verifier sizes a latency bound from the traffic | Closed, negative: pre-registered, dev failed (guarantee in force 0.930 vs 0.966 rejected, M13's offer 0.418; gain +0.026); switches off; [note](docs/learn/M13b-load-aware-bound.md) |
| M14 | Other RL learners (SAC, TQC, CrossQ, PPO) against TD3 on M10c′'s recipe | Done, dev only: SAC better than TD3 (+0.022, inside the ±0.05 margin), TQC/CrossQ equivalent, PPO worse; best learner still "formula better" (−0.026); no M14b; [note](docs/learn/M14-algorithms.md) |
| M15 | Close-out: the v1.0 evidence archive, the champion's weights as a release asset, every registered comparison in one figure, docs brought up to date | Done (tagged v1.0.0 after M17): `uv run python -m mlops.fetch` installs champion v18; [note](docs/learn/M15-close-out.md) |
| M16 | The served learner: SAC and TQC try for champion through the gate | Done: TQC passes the fresh held-out split on 5/5 seeds (SAC 2/5), beats v7 on dev (0.887 against 0.791) and is champion v18; on the testbed equal to v7 (S1 +0.003, S2 0.000, S3 +0.010); [note](docs/learn/M16-champion-learners.md) |
| M17 | Operator wording the agent was never tuned on: 28 outside requests (Part A) and 37 paraphrases in the loop (Part B), pre-registered | Done: A "silent wrongs found" (4/26 uncontested: 3 a slice picked when none is named, 1 a priority invented); B "not separable" (−0.010 [−0.029, 0.000]); differences traced to reflect (2) and parse (1); [note](docs/learn/M17-generalisation.md) |
| M18 | Deterministic guards around the LLM (slice grounding, uplink, priority words; reflect by rule) and a measured telecom-LLM arm (OTel-LLM-8.2B-IT) | Done (v1.1): A′ "guards help" (silent wrongs 3 → 1 of 32, none lost); dev benchmark "non-inferior" (+0.0007 [−0.0005, +0.0024]); OTel no better raw, close with the guards; [note](docs/learn/M18-guards.md) |

</details>

## Licence

Apache License 2.0: see [LICENSE](LICENSE) and [NOTICE](NOTICE).

## Contact

Souhail Bourhim · [GitHub](https://github.com/SouhailBourhim)

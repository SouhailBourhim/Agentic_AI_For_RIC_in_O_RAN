# KPIs and buffers: what we measure, where, and how

A cross-cutting explainer, not a checkpoint. It collects in one place what M01, M06, M07a, M09a, M10a and M10d each say about our KPIs, and adds one result found while writing it: the size of the gNB's queue.

## 1. What this note covers

Every controller in this project reads one `KpiRecord` per slice per second (`store/kpi.py:20`). The record has six measured fields: `dl_thr_mbps`, `prb_share_alloc`, `prb_used`, `latency_ms`, the load (`offered_load_mbps` or `measured_load_mbps`) and, in the simulator only, `buffer_bytes`. This note follows each field from the layer of the 5G stack where it is created to the store. It covers both backends: the OAI gNB in rfsim, through KPM over E2, and the Python simulator. It also answers the questions that come up when you look closely. Is "throughput" a physical-layer rate? Do modulation and coding count when the radio is simulated? Where does the queue live, and how big is it?

The new result: the gNB's downlink queue is an RLC buffer of **400 Mb per UE bearer** (OAI's RLC AM limit), eight times the simulator's 50 Mb per slice. The 15.5 s delays measured in M07a are that buffer full and drained at 25.8 Mb/s (§5, figure).

## 2. Where it sits in the architecture

In figure 2 of the proposal this is the bottom of the diagram: the **RAN** box (OAI gNB + nrUE + CN5G), the **KPM monitoring xApp**, and the **KPI store**. The store's readers:

| Reader | Fields it uses | Where |
|---|---|---|
| RL xApp (runner) | load, throughput, latency, PRB share, PRB used, per slice | `rl/runner.py:128-150` (`observation_from_records`) |
| LangGraph agent | throughput, offered load, latency (situation summary, reflect) | `agent/tools.py:120`, `agent/tools.py:181` |
| Gateway `get_kpis` | throughput, PRB share, latency: mean, p95, last | `gateway/server.py:115-120` |
| Prometheus exporter | throughput, latency, offered load, PRB share, PRB used, buffer (not `measured_load_mbps`) | `monitoring/exporter.py:39-46` |

On the testbed the load the runner sees is, by default, the iperf3 target rate (`backends/flexric.py:186`). With `--demand measured` it is the gNB's PDCP volume (M10d, `seen_loads`, `rl/runner.py:110-125`).

## 3. How it works, layer by layer

### 3.1 The stack, and which KPI belongs to which layer

OSI does not map cleanly onto 5G. In the user plane, PHY, MAC, RLC, PDCP and SDAP are all layers 1–2. The gNB does not route IP: IP packets reach it inside a GTP-U tunnel from the UPF, and IP is terminated in the UE and the data network. In a split deployment, PDCP and SDAP run in the CU, while RLC, MAC and the high PHY run in the DU. Our gNB is monolithic (`nr-softmodem` runs all of them in one process).

| Layer | What it does in downlink | KPI | In our records? |
|---|---|---|---|
| App / L4 (UE, ext-dn) | UDP payload, ICMP | iperf3 goodput, ping RTT | No: ground truth for evaluation only (§3.8) |
| SDAP / PDCP (L2) | QoS flow → DRB mapping, ciphering; **IP packets enter the RAN here** | `DRB.PdcpSduVolumeDL` | Yes → `measured_load_mbps` |
| RLC (L2) | **the per-bearer queue**, segmentation, ARQ | `DRB.UEThpDl`, `DRB.RlcSduDelayDl` | Yes → `dl_thr_mbps`, `latency_ms` |
| MAC (L2) | scheduler, slice PRB ranges, HARQ, MCS choice | `RRU.PrbTotDl`; the quota we set | Yes → `prb_used`, `prb_share_alloc` |
| PHY (L1) | LDPC, QAM, OFDM, channel estimation | SINR, CQI, MCS, BLER | No (gNB log lines only) |

So **every KPI we control on sits at L2**, and slicing itself also happens at L2. The PHY affects our KPIs only through how many bits one PRB carries.

### 3.2 PHY: how a PRB becomes bits, and what rfsim really simulates

1. **Transport block size.** In one slot, the scheduler gives a UE `n_PRB` PRBs and an MCS. TS 38.214 §5.1.3.2 turns that into bits:
   `N'_RE = 12 × N_symb − N_DMRS − N_oh` per PRB, `N_RE = min(156, N'_RE) × n_PRB`, `N_info = N_RE × R × Qm × layers`, then quantised to a TBS.
2. **Worked example for our cell.** Settings from `testbed/rfsim-flexric/conf/gnb.conf`: 106 PRBs (`dl_carrierBandwidth`, line 48), 30 kHz (`dl_subcarrierSpacing = 1`, line 47), TDD period of 5 ms with 7 DL slots, a mixed slot and 2 UL slots (lines 141-145). M06 observed **MCS 28 of table 1** (`docs/learn/M06-spike.md:171`). TS 38.214 Table 5.1.3.1-1 gives that MCS 64-QAM (Qm 6) and R = 948/1024. One layer, because the gNB has one antenna (`nb_tx = 1`, gnb.conf line 192). The rest are **assumptions**, because the config does not give them: 13 PDSCH symbols after a 1-symbol PDCCH, 1 or 2 DMRS symbols of 12 REs each, and N_oh = 0 (`xOverhead` not set).
   - 1 DMRS symbol: `N'_RE = 12 × 13 − 12 = 144`, `N_RE = 144 × 106 = 15,264`, `N_info = 15,264 × 0.926 × 6 ≈ 84.8 kbit` per slot.
   - 2 DMRS symbols: `N'_RE = 132`, `N_info ≈ 77.7 kbit`.
   - 200 TDD periods per second × 7 full DL slots = 1,400 DL slots/s (the mixed slot left out), so **≈ 109–119 Mb/s** with every PRB of every DL slot used.
   - That is an upper bound: SSB, CSI-RS, SIB1, larger PDCCH and TBS rounding all take a share. M06 extrapolated ~100 Mb/s at 100 % PRBs, and measured **~75 Mb/s** because one UE never got more than ~73–79 % of the PRBs (`docs/learn/M06-spike.md:184-185`).
3. **Link adaptation.** The UE reports CQI. The gNB picks the MCS from it and corrects it with HARQ ACK/NACK so that BLER stays near its target. After an idle period OAI restarts from a low MCS: the first seconds deliver 6 → 10 → 19 Mb/s, a queue builds, then drains. That is the ~15 s transient every testbed run discards (`testbed/traffic.py:44-46`).
4. **What rfsim simulates and what it runs.** rfsim replaces the **RF front-end and the propagation only**. The gNB and the nrUE run their complete L1 in software: LDPC encoding/decoding, QAM mapping, OFDM (I)FFT, DMRS, channel estimation. The time-domain IQ samples that would go to a USRP go over a TCP socket instead (`radio/rfsimulator/README.md:76`, OAI v3.0.0), optionally with noise or a channel model added. So **modulation and coding are real on the testbed**. What rfsim does not give us is a channel that *changes*: the SNR sits at ~22 dB, so the MCS stays at 28 under load with BLER ≈ 0 (M06).
5. **In the simulator there is no PHY.** Up to M09, every PRB carries `C / 106 = 75 / 106 ≈ 0.71 Mb/s` (`sim/cell.py`, `CellConfig.mbps_per_prb`). M10a adds a channel factor per slice. Each UE's SINR (mean plus AR(1) shadowing, TR 38.901) is mapped to spectral efficiency by the truncated Shannon bound of TR 36.942 A.2: `0.6 · log2(1 + SINR)`, 0 below −10 dB, at most 4.4 b/s/Hz (`sim/channel.py:38-50`). The factor 0.6 stands in for the losses of a real MCS table, coding and HARQ, and the 4.4 cap for the top MCS. There are no discrete MCS levels, no BLER and no HARQ.
6. **Neither backend gives the policy MCS or CQI.** OAI's KPM function does offer `CARR.PDSCHMCSDist` (`openair2/E2AP/RAN_FUNCTION/O-RAN/ran_func_kpm_subs.c:474`, OAI v3.0.0), but we never subscribed to it. M10a's tracker infers the rate per PRB from throughput and PRB use, which works on both backends.

### 3.3 MAC: the scheduler and the PRB counters

1. **Every DL slot** (2,000 slots/s at 30 kHz, of which 7/10 are DL), the scheduler asks each UE's RLC entity how many bytes it holds (`nr_rlc_oai_api.c:269`, OAI v3.0.0). A UE with an empty queue gets nothing.
2. **Our slice scheduler** (`testbed/gnb/slice-control.patch:106-115`) gives each slice a fixed PRB range, the one the RL xApp sets over E2. Inside a range, the slice's UEs are scheduled by OAI's own proportional-fair scheduler. PRBs a slice does not use stay idle: a **hard cap, not work-conserving**, like the simulator.
3. **Counters.** For each UE, `total_rbs += rbSize` (`gNB_scheduler_dlsch.c:1152`). For the cell, `total_prb_aggregate += 106` on every DL slot (`gNB_scheduler_dlsch.c:1406`). `RRU.PrbTotDl` is the ratio of their increments (§3.6). `prb_used` divides it by the slice's quota: "did the slice use what it was given?". That tells a starved slice apart from an idle one.

### 3.4 RLC: the buffer

1. **Where it is.** In RAM, in the `nr-softmodem` process: on our testbed, in the gNB container on the laptop under WSL2; in a split deployment, in the DU. It is not in the radio unit, the core or (for downlink) the UE. There is one queue **per UE per DRB**. A "slice queue" exists only as the sum of its UEs' queues.
2. **The structure.** Each RLC entity holds `tx_list` (a linked list of SDUs), `tx_size` (bytes queued) and `tx_maxsize` (`nr_rlc_entity_am.h:62-65`).
3. **Entering.** PDCP's PDU (an RLC SDU) is appended. If `tx_size + size > tx_maxsize`, the SDU is **dropped** and OAI logs "SDU rejected, SDU buffer full" at most every 1.28 s. Otherwise the SDU is stamped with `time_of_arrival` (`nr_rlc_entity_am.c:1831-1853`).
4. **Leaving.** Once MAC has fixed the TBS, it calls `generate_pdu(rb, buffer, tb_size)` (`nr_rlc_oai_api.c:240`). RLC cuts that many bytes from the head of the list, counts them in `txpdu_bytes`, and adds the SDU's wait (`now − time_of_arrival`) to a sliding average (`nr_rlc_entity_am.c:1743-1751`). The window is 100 ms, set when the entity is created (`nr_rlc_entity.c:126`).
5. **AM keeps what it sent.** Default DRBs are RLC **AM**: `um_on_default_drb` defaults to 0 (`gnb_paramdef.h:148`) and our gnb.conf doesn't set it. In AM, an SDU stays counted in `tx_size` until the UE acknowledges it, in case it must be retransmitted (`nr_rlc_entity_am.c:550`).
6. **The size.** `RLC_TX_MAXSIZE = 10,000,000` bytes (`common/platform_constants.h:70`), and the AM constructor multiplies it by 5: `ret->tx_maxsize = tx_maxsize * 5` (`nr_rlc_entity.c:83`). So the limit is **50 MB = 400 Mb per DRB**. This is an OAI implementation constant, not a 3GPP value.
7. **Not a second buffer.** PDCP hands SDUs to RLC through a small queue emptied by its own thread (`nr_pdcp_oai_api.c:82-200`). It exists to avoid a lock-order deadlock between PDCP and RLC. It holds at most 10,000 items, and a full queue blocks PDCP and logs "rlc_data_req queue is full" (`:111`, `:180`). *Inferred, not checked in a log:* it should stay nearly empty, because RLC accepts or drops each SDU as soon as it gets it, so it cannot hold seconds of traffic the way the RLC queue does.
8. **Checked against measurements** (§5): with the queue full, the KPM estimate of the queue is 404 Mb on all three slices.

### 3.5 PDCP: the demand

PDCP counts `rxsdu_bytes`: IP packets received from the core for that UE, before any RAN bottleneck. KPM reports it as `DRB.PdcpSduVolumeDL` in whole Mb per period. Our patch carries the remainder below 1 Mb into the next period instead of dropping it (`take_whole_mb`, `testbed/gnb/kpm-per-ue.patch:42`, used at `:67`). Divided by the period, it becomes `measured_load_mbps`: the demand as the gNB sees it (M10d).

### 3.6 KPM over E2: from counters to reports

1. **Subscription.** The C xApp sends **one KPM report-style-4 subscription per slice**. The condition is the slice's full S-NSSAI (`snssai_condition`, `xapps/kpm/xapp_kpm_slices.c:118`). The period is 1000 ms (`:31`), with four measurement names (`:51`).
2. **Indications.** Every period, the gNB's KPM function computes each measurement for each matching UE and sends a RIC indication. FlexRIC passes it to the xApp, which prints one JSON line per UE (`print_ue`, `:69`).
3. **The formulas** (our patched gNB; the stock ones differ only in how the previous value is kept):

   | Measurement | Computation in the gNB | Unit | Patch lines |
   |---|---|---|---|
   | `DRB.UEThpDl` | (`txpdu_bytes` now − at previous report) × 8 / 1000 ms | kb/s | `kpm-per-ue.patch:146` |
   | `RRU.PrbTotDl` | (UE's `total_rbs` increment) × 100 / (cell's `total_prb_aggregate` increment over the same interval) | integer % | `:184-193` |
   | `DRB.RlcSduDelayDl` | the RLC 100 ms wait average; reading RLC statistics resets it | µs | stock (`ran_func_kpm_subs.c:281-299`) |
   | `DRB.PdcpSduVolumeDL` | new `rxsdu_bytes` in whole Mb, remainder carried | Mb per period | `:67` |

4. **Three traps we hit, which show these really are counters.**
   - *Wrapped values.* Stock OAI stored the "previous value" by the UE's position in the subscription's match list. With one subscription per slice, every UE was at position 0 and the three shared one slot. Unsigned subtraction then gave ~34,000 Mb/s. The patch keys it by RNTI (`prev_of`, `:111-125`); the upstream fix is OAI MR #1124.
   - *The delay always 0.* Every RLC read resets the delay average, so the xApp must ask for `DRB.RlcSduDelayDl` **first** (`xapp_kpm_slices.c:47-51`).
   - *The first report.* It covers "since the counters started", not one period, so `kpm_monitor.py` drops it (`:167-191`).
5. **One-report lag.** A report describes the period that just ended.
6. **OAI's throughput is not exactly 3GPP's.** OAI's own comment says the 3GPP measurement (TS 28.552 §5.1.1.3.1; the comment writes "28.522", a typo) is an average over all UEs, and that OAI computes a per-UE value (`ran_func_kpm_subs.c:301-303`). OAI's value is bytes over the whole period, idle time included, which is why a slice that isn't saturated reads exactly its offered load. *Not verified:* the spec's exact formula. We didn't read the spec text, and a web search did not return it.

### 3.7 The Python side

`xapps/kpm_monitor.py` reads the xApp's lines (`parse_line`, `:76`). It drops reports that cannot be measurements: PRB > 100 %, or throughput above twice the capacity (`implausible`, `:104-117`). It builds one record per slice (`to_record`, `:119-136`):

- `dl_thr_mbps` = sum of the UEs' `DRB.UEThpDl`;
- `prb_used` = sum of the UEs' `RRU.PrbTotDl` / slice quota;
- `latency_ms` = the **worst** UE's `DRB.RlcSduDelayDl`;
- `measured_load_mbps` = sum of `DRB.PdcpSduVolumeDL` / period.

The three subscriptions fire at slightly different moments. `SliceAggregator.tick` (`:193-208`) holds each slice's newest report and writes all three at one timestamp per second.

| Field | Simulator (`backends/sim.py:86-98`) | Testbed (`backends/flexric.py`) |
|---|---|---|
| `dl_thr_mbps` | served Mb / 1 s | Σ `DRB.UEThpDl` (RLC PDU bytes, headers included) |
| `prb_share_alloc` | the split applied | the split applied (we set it) |
| `prb_used` | served / servable | Σ `RRU.PrbTotDl` / quota |
| `latency_ms` | queueing term + drain term | worst UE's RLC SDU wait |
| `offered_load_mbps` | the traffic model's arrivals | the iperf3 target rate |
| `measured_load_mbps` | — | Σ `DRB.PdcpSduVolumeDL` / period |
| `buffer_bytes` | backlog | — (KPM has no queue size) |

### 3.8 Ground truth outside the RAN

`testbed/traffic.py` measures from outside the RAN:

- **iperf3 UDP at constant bit rate**, sent by `ext-dn` toward the UE (`-u -b <rate> -R`, `:85-86`). The receiving client runs in the UE's network namespace and records the bytes that arrive each second.
- **ping** every 0.2 s from the UE to `ext-dn` (`:42`, `:107-114`). That is an end-to-end RTT, uplink and core included.

M07a's comparison (`docs/learn/M07a-kpm.md`, table in §5):

| Run | KPM | iperf3 |
|---|---|---|
| 30/10/5 Mb/s | 30.7/10.2/5.1 Mb/s | 31.3/10.1/5.0 Mb/s |
| 3 × 40 Mb/s overload, RLC delay vs ping | up to 15.5 s | 15.7 s |
| one slice alone, cell full (eMBB/URLLC/BE) | 73.5/74.6/70.9 Mb/s | 70.0/70.6/68.1 Mb/s |

When the cell is full, KPM reads a few % higher than iperf3 because it counts bytes that never reach iperf3's payload count:
- the IP and UDP headers, 28 B per datagram (a PDCP SDU is the whole IP packet);
- a few bytes of PDCP and RLC header;
- any RLC retransmissions (rare here, with BLER ≈ 0).

On iperf3's 1448-byte datagrams (`blksize` in its JSON), the headers come to about 2.2–2.5 %. The rest of the 4–6 % gap is not explained here.

### 3.9 The simulator's counterpart

1. **One fluid queue per slice** (`step_slice`, `sim/cell.py:126-163`). No packets.

   ```
   capacity = share × C × channel factor
   served   = min(backlog + load·dt, capacity·dt)
   backlog' = min(leftover, max_backlog_mb = 50)   # the rest is dropped
   ```

   The buffer is a float, `backlog_mb`, capped at line 29.
2. **Latency** = a queueing term + `backlog / rate`, the drain term (`slice_latency_ms`, `:166-192`). The queueing term is M/M/1's `base / (1 − ρ)`, or, with `delay_model = "flat"` (M09a, `:33-35`), the base value until saturation.
   - M/M/1 assumes Poisson arrivals.
   - iperf3 sends at a constant rate, so on the testbed the RLC delay stays flat until the slice saturates (M08c), which is why M09a added the flat mode.
3. **Traffic** (`sim/traffic.py`) is per slice, not per UE: a shape (steady, spike, ramp, steps) × `(1 + 0.05 · N(0, 1))` per second (`load_at`, `:70-73`). During training, levels, shapes and timings are drawn at random (`sample_traffic`, `:87`).
4. **The policy does not see the backlog.** Its observation per slice is load, throughput, latency, PRB share and PRB used (`sim/env.py:35`). The backlog shows up only through the latency's drain term. Leaving it out keeps the observation identical on the testbed, where KPM has no queue size.
5. `SimBackend` writes the same `KpiRecord` with `source="sim"` (`backends/sim.py:86-98`). The layers above cannot tell the two backends apart.

### 3.10 UEs, flows, bearers, slices

5G separates what our testbed keeps one-to-one:

```
UE ─┬─ PDU session (one S-NSSAI = one slice) ─┬─ QoS flow ─► SDAP ─► DRB ─► RLC queue
    └─ another PDU session, maybe another slice └─ …
```

- **A slice is attached to a PDU session, not to a UE.** One UE can have sessions in several slices.
- **The gNB schedules and measures per UE and per DRB.** It never sees application streams, because several streams can share one QoS flow and one DRB.
- On our testbed, 1 slice = 1 UE = 1 PDU session = 1 DRB = 1 iperf3 stream. That is why "UE" and "slice" have been used interchangeably.
- **For the controller the right unit is the slice aggregate**: demand, throughput, worst latency, PRBs. The simulator's queue is already a slice aggregate, and `kpm_monitor.py` already sums UEs per slice.
- **UEs matter for three things:**
  - the radio, since each UE has its own channel, so a slice's rate per PRB is a mix of its UEs' rates;
  - how the PRBs are shared inside a slice;
  - per-UE latency, which is why we keep the worst UE's delay and not the mean.
- **Number of flows.** Independent flows add up to a smoother aggregate (relative fluctuation ~1/√N). A single constant-rate stream is the smoothest case there is.

## 4. Diagrams

The downlink path through the gNB, with the point where each KPI is counted:

```mermaid
flowchart LR
  UPF["UPF"] -- "GTP-U" --> PDCP["PDCP<br/>rxsdu_bytes → PdcpSduVolumeDL"]
  PDCP --> RLCQ[("RLC queue per UE per DRB<br/>AM limit 400 Mb, drop when full")]
  RLCQ -- "TBS bytes per slot<br/>txpdu_bytes → UEThpDl<br/>wait → RlcSduDelayDl" --> MAC["MAC scheduler<br/>slice PRB range, PF inside<br/>total_rbs → PrbTotDl"]
  MAC --> PHY["PHY: LDPC, QAM, OFDM<br/>MCS from CQI and HARQ"]
  PHY -- "IQ samples over TCP (rfsim)" --> UE["nrUE: full L1 receive"]
```

From counters to the store:

```mermaid
flowchart LR
  C["gNB counters<br/>(RLC, MAC, PDCP)"] --> K["KPM RAN function<br/>deltas every 1000 ms"]
  K -- "E2: RIC indication<br/>one per slice subscription" --> R["near-RT RIC"]
  R -- "E42" --> X["xapp-kpm-slices (C)<br/>one JSON line per UE"]
  X -- "docker logs" --> M["kpm_monitor.py<br/>guards, per-slice sum, 1 tick/s"]
  M --> DB[("KPI store")]
  DB --> RL["RL xApp"]
  DB --> A["LangGraph / get_kpis"]
```

## 5. How to run it and check it

```bash
uv run python testbed/plot_buffer.py
uv run pytest -q tests/test_plot_buffer.py
```

`plot_buffer.py` writes the figure and prints, per slice:

```
embb: offered 40.0 Mb/s, served 25.8 Mb/s, full buffer = 15.5 s of wait, KPM estimate 44.7-54.5 s: median 404.2 Mb
urllc: offered 40.0 Mb/s, served 25.9 Mb/s, full buffer = 15.5 s of wait, KPM estimate 44.7-54.5 s: median 404.6 Mb
be: offered 40.0 Mb/s, served 25.9 Mb/s, full buffer = 15.5 s of wait, KPM estimate 44.8-54.5 s: median 404.0 Mb
```

**Figure: the RLC queue during M07a's 3 × 40 Mb/s overload** ([KPIs-rlc-queue.png](img/KPIs-rlc-queue.png)).

![RLC queue estimated from KPM, against the simulator's queue equation](img/KPIs-rlc-queue.png)

How to read it:

- **Coloured points: the queue estimated from KPM.** KPM reports no queue size, but Little's law gives one. In a FIFO, what was queued = departure rate × time waited. Per report: `DRB.UEThpDl × DRB.RlcSduDelayDl` (`queue_estimate_mb`).
- **Dashed grey: the simulator's own queue equation** (`sim.cell.step_slice`), fed with the testbed's numbers: 40 Mb/s in, the measured 25.8 Mb/s out, OAI's 400 Mb buffer. It fills at 14.2 Mb/s, is full after 400 / 14.2 ≈ 28 s, and drains in 400 / 25.8 ≈ 15.5 s once the sender stops at 40 s.
- **Solid grey: the same queue as the departing SDUs saw it.** This is the curve to compare with the points. Little's law applied to an SDU *leaving* gives the queue it found *when it arrived*, W seconds earlier.
  - While the queue grows linearly, the estimate grows at `(in − out) × out / in = 14.2 × 25.8 / 40 ≈ 9.2 Mb/s`, not 14.2.
  - It reaches 400 Mb only when the first SDU that met a full buffer leaves (≈ 28 + 15.5 s).
  - It stays at 400 Mb while the queue drains, because every SDU leaving then had arrived to a full buffer.
- **The points sit on the solid line.** The plateau medians are 404 Mb, about 1 % above 400. Only part of that 1 % has a known cause. The buffer limit counts RLC SDU bytes, which already include the IP/UDP and PDCP headers. So the only extra bytes in `DRB.UEThpDl` are the RLC header, 2–4 B per ~1.48 kB SDU, which is ≈ 0.1–0.3 %. *Not verified:* the rest, which may come from the different averaging windows (1 s for throughput, 100 ms for the wait).
- **The lower dotted line is the simulator's buffer, 50 Mb.** On the testbed the same overload queues eight times more data, which explains M08c's "queues far larger than the simulator's 50 Mb cap" (14–15 s).
  - M08c's 38 s on best effort would correspond, with the same 400 Mb buffer, to BE being served at about 10.5 Mb/s. I have not checked that against M08c's data.

Checking for drops on a live testbed overload (you run the testbed):

```bash
docker logs <gnb container> 2>&1 | grep "SDU buffer full"
```

When the buffer is full, this prints "N SDU rejected, SDU buffer full" at most every 1.28 s.

## 6. Choices, simplifications, and what a real system does differently

- **The simulator's buffer is 50 Mb per slice; the testbed's is 400 Mb per DRB.** We leave the simulator as it is (`docs/DECISIONS.md`, 2026-12-09). Every RL result was trained and scored with 50 Mb, and changing it would mean retraining and re-scoring. The cost: in long overloads the simulator drops earlier and its queueing delay is capped near 2 s (50 Mb at 25 Mb/s), where the testbed reaches 15 s. A production RAN would typically size queues per bearer type and keep them short for low-latency traffic, with some form of active queue management. A 400 Mb buffer in front of a URLLC bearer is classic bufferbloat.
- **Throughput is measured at RLC, not at the PHY or the application.** RLC is where OAI exposes a per-UE counter over E2. The PHY rate (TBS per slot) would count HARQ retransmissions as throughput; the application rate is not visible to the RAN at all.
- **Latency is RLC queueing only.** `DRB.RlcSduDelayDl` leaves out HARQ, air time, uplink and core. It is the part slicing controls; ping is the end-to-end check.
- **One UE per slice and constant-rate traffic.** These make the testbed reproducible. Real slices have many UEs with different channels and bursty traffic. Bursts make queues and delays harder to control, so on that point our testbed is the easy case.
- **No CQI/MCS in the observation.** It keeps the observation the same on both backends. The rate per PRB is inferred instead (M10a). `CARR.PDSCHMCSDist` exists in OAI's KPM and is the obvious next measurement.
- **The 400 Mb is OAI's choice** (a 10 MB constant × 5 for AM), not a 3GPP value. Another gNB would give another queue.

## 7. Questions to check understanding

1. **Why did M07a measure 15.5 s of RLC delay at 3 × 40 Mb/s?** Each UE's RLC AM queue filled to OAI's limit, 10 MB × 5 = 400 Mb, and was served at 25.8 Mb/s. 400 / 25.8 ≈ 15.5 s of wait for each SDU entering a full buffer.
2. **Where exactly is the downlink buffer?** In the gNB's RAM (the `nr-softmodem` process, in the DU in a split deployment), as one RLC entity's SDU list per UE per DRB. There is no per-slice buffer in the gNB.
3. **What does `DRB.UEThpDl` count that iperf3 does not?** It counts RLC PDU bytes: IP/UDP headers (28 B per datagram), PDCP and RLC headers, and any RLC retransmissions. iperf3 counts UDP payload only. That is part of why KPM reads a few % above iperf3 when the cell is full.
4. **Is modulation and coding real on the rfsim testbed?** Yes. The full L1 (LDPC, QAM, OFDM, channel estimation) runs in software, and only the RF front-end and the channel are replaced by IQ samples over a socket. The channel is static, though, so the MCS stays at 28.
5. **Why does the policy have no backlog input, and what does it use instead?** KPM gives no queue size, so the observation is kept identical on both backends. The backlog shows up through latency: the simulator's drain term `backlog / rate`, and the RLC SDU wait on the testbed.

*OAI references* (`openair2/...`, `common/...`) are to OAI v3.0.0. A local copy is at `var/build/oai`, git-ignored, cloned by `testbed/gnb/build.sh` with our two patches applied. The RLC, PDCP, `gNB_scheduler_dlsch.c`, `platform_constants.h` and `gnb_paramdef.h` lines are stock v3.0.0, since the patches don't touch those files. The `ran_func_kpm_subs.c` lines are from the patched file.

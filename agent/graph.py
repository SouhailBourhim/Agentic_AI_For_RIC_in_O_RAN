"""The agent loop of the proposal's figure 3, as a LangGraph state graph.

    parse ─> plan ─> act ─┬─ get_kpis / wait_and_observe ───────────────> plan
      │                    ├─ set_rl_objective ─> verifier ─ reject ──────> plan   (at most 2)
      v                    │                        └ accept ─> confirm ─> observe ─> reflect
    end (clarify)          ├─ set_slice_share (llm_only) ─> verifier ─> observe ─> plan
                           └─ finish ─> end                       reflect: done ─> end
                                                                  reflect: revise ─> plan (at most 1)

Each node is a plain function of the state, returning the fields it changes; `route` names
the next node. The LLM is called in two places only: parse (structured JSON, then the
deterministic guards of agent/parser.py grounding) and plan (one tool call). Reflect is a rule
since M18: revise when a target is met less than Settings.good_enough of the time. With ctx.llm
None the same graph runs as the rule-based agent (regex parse, fixed decision rule), used in CI
and as a fallback.

Every node logs an `agent_step` event; nothing here touches the RAN: configuration changes go
through propose_objective / set_slice_share, i.e. the verifier, then agent/apply.py.
"""

import json
from typing import Any, TypedDict

from langgraph.graph import END, START, StateGraph
from pydantic import ValidationError

from agent import tools
from agent.apply import apply_intent, backend_now, decision_dict
from agent.intents import expire_pending
from agent.parser import grounding, parse_facts
from agent.prompts import LLM_ONLY_PLAN, PARSE_VERSION, PLAN_SYSTEM, parse_messages
from agent.schema import DEFAULT_DURATION_S, NOTHING_TO_DO, SCOPE_HINT, ParsedIntent, clarify, stated_changes
from agent.tools import AgentContext
from store import intents
from store.events import log_event
from verifier.counter import offer_text
from verifier.objective import SLICES, RLObjective
from verifier.verify import Offer

DEMO_RULE = ("\nDEMO MODE: keep min_thr_mbps, max_latency_ms and duration_s exactly as extracted. "
             "If the verifier rejects them, call finish with its reason; never lower them.")
SCRATCH_LINES = 8  # the plan step sees only the latest tool results: small context for an 8B model


class AgentState(TypedDict, total=False):
    intent_id: str  # the operator's intent
    active_id: str | None  # the intent whose objective is applied (the original or its revision)
    waiting_id: str | None  # the intent waiting for the console
    text: str
    facts: dict | None  # ParsedIntent
    steps: int
    rejections: int
    revisions: int
    scratch: list[str]  # tool results and feedback shown to the plan step
    rejected_calls: list[str]  # proposals the verifier rejected (JSON), never sent again
    stated_rejection: str | None  # demo mode: the verifier's reason for rejecting the stated values
    last_verifier: dict | None  # the verifier's last decision on a proposal, stored if the intent ends rejected
    pending: dict | None  # the tool call chosen by plan: {"name", "arguments"}
    objective: dict | None  # the applied objective of active_id
    compliance: dict | None
    end_backend: float | None  # llm_only: when the intent's duration is over
    requests: list[dict] | None  # llm_only_joins: every request served together (id, text, facts, end)
    route: str
    outcome: str  # final: applied, rejected, awaiting_confirmation, expired, failed
    reason: str


def llm_parse(llm, text: str, guards: bool = True) -> tuple[ParsedIntent | None, float, int, list[str]]:
    """The parse step with an LLM: (facts or None, total latency, attempts, guards that fired). One
    retry on an invalid reply. Shared by the graph and the extraction score (eval/extraction.py).

    The agent always applies the guards (agent/parser.py grounding, M18). `guards=False` gives the
    reply before the guards (after the nothing-to-do check above), so an evaluation can score both
    arms from the same reply: grounding is a pure function of the reply and the text."""
    latency = 0.0
    for attempt in (1, 2):
        reply = llm.chat(parse_messages(text), schema=ParsedIntent.model_json_schema())
        latency += reply.latency_s
        try:
            facts = ParsedIntent.model_validate_json(reply.content)
        except ValidationError:
            continue
        if facts.understood and not facts.states_something():
            facts = clarify(NOTHING_TO_DO)  # "understood" with nothing to do is not understood
        facts, fired = grounding(facts, text) if guards else (facts, [])
        return facts, latency, attempt, fired
    return None, latency, 2, []


def reflect_decision(compliance: dict[str, float], good_enough: float) -> tuple[str, str]:
    """The reflect step (M18: a rule, no LLM): revise when a target is met less than `good_enough`
    of the time, otherwise done.

    Until M17 an LLM decided, and the agent overrode only "revise" with every target met. M17 saw
    the other error, "0.85 meets the requirement of 90 %" -> done, twice; a symmetric override would
    have left the model's answer with no effect, so the call was removed."""
    missed = [k for k, v in compliance.items() if v < good_enough]
    if missed:
        return "revise", f"met less than {good_enough:.0%} of the time: {', '.join(missed)}"
    return "done", f"every target met at least {good_enough:.0%} of the time"


def run_intent(ctx: AgentContext, intent_id: str) -> AgentState:
    """Run the loop for one intent (already claimed by the worker, state 'processing')."""
    record = intents.get(ctx.conn, intent_id)
    graph = build_graph(ctx)
    limit = 50 if ctx.settings.controller == "proposed" else 2000  # LangGraph's recursion guard
    state = graph.invoke({"intent_id": intent_id, "active_id": None, "waiting_id": None, "text": record.text,
                          "steps": 0, "rejections": 0, "revisions": 0, "scratch": [], "rejected_calls": []},
                         {"recursion_limit": limit})
    finish_record(ctx, state)
    return state


def build_graph(ctx: AgentContext):  # noqa: C901 (one closure per node, kept together on purpose)
    s = ctx.settings
    conn = ctx.conn

    def step(state: AgentState, node: str, **data: Any) -> None:
        entry = {"node": node, "backend_t": backend_now(conn), **data}
        ctx.trace.append(entry)
        log_event("agent", "agent_step", state["intent_id"], entry["backend_t"], entry)

    def note(state: AgentState, line: str) -> list[str]:
        return [*state.get("scratch", []), line][-SCRATCH_LINES:]

    def reject(state: AgentState, reason: str) -> dict:
        """End the intent as rejected (only if nothing of it is applied).

        If the verifier rejected a proposal on the way, its decision is stored on the intent, so
        get_status, the exporter and M08b see a verifier rejection (seen in the M05a live demo:
        a 'budget' rejection left the verifier column empty and was counted nowhere).
        """
        current = intents.get(conn, state["intent_id"])
        offer = (state.get("last_verifier") or {}).get("offer")
        if s.offers and offer:  # M13: the operator learns what would fit, to re-submit it if they want
            reason = f"{reason}. {offer_text(Offer.model_validate(offer))}"
        if current.state in ("processing", "interpreted"):
            verifier = state.get("last_verifier")
            fields = {"verifier": verifier} if verifier is not None else {}
            intents.set_state(conn, state["intent_id"], "rejected", ctx.now_wall(), reason=reason, **fields)
        return {"route": "end", "outcome": "rejected", "reason": reason}

    def done(state: AgentState, reason: str) -> dict:
        return {"route": "end", "outcome": "applied", "reason": reason}

    # ------------------------------------------------------------------ parse
    def parse(state: AgentState) -> dict:
        if ctx.llm is None:
            facts, latency, attempts, fired = parse_facts(state["text"]), 0.0, 0, []
        else:
            facts, latency, attempts, fired = llm_parse(ctx.llm, state["text"])
        step(state, "parse", prompt=PARSE_VERSION, latency_s=round(latency, 2), attempts=attempts, guards=fired,
             facts=facts.model_dump() if facts else None)
        if facts is None:
            return reject(state, "agent: the model returned no valid parse (twice)")
        if not facts.understood:
            question = facts.clarification or "the request is ambiguous"
            return reject(state, f"needs clarification: {question} {SCOPE_HINT}")
        intents.set_state(conn, state["intent_id"], "processing", ctx.now_wall(), parsed=facts.model_dump())
        duration = facts.duration_s if facts.duration_s is not None else DEFAULT_DURATION_S
        return {"facts": facts.model_dump(), "end_backend": backend_now(conn) + duration, "route": "plan"}

    # ------------------------------------------------------------------ plan
    def plan(state: AgentState) -> dict:
        if s.controller == "proposed" and state["steps"] >= s.max_steps:
            reason = f"step limit ({s.max_steps} tool calls) reached"
            return done(state, reason) if state.get("active_id") else reject(state, f"agent: {reason}")
        if ctx.llm is None:
            call, latency = rule_decision(state), 0.0
        else:
            call, latency = llm_decision(state)
        step(state, "plan", latency_s=round(latency, 2), tool=call["name"] if call else None,
             arguments=call["arguments"] if call else None)
        if call is None:
            reason = "the model did not choose a tool (twice)"
            return done(state, reason) if state.get("active_id") else reject(state, f"agent: {reason}")
        return {"pending": call, "steps": state["steps"] + 1, "route": "act"}

    def llm_decision(state: AgentState) -> tuple[dict | None, float]:
        user = (f"Operator request: {state['text']}\nExtracted facts: {json.dumps(state['facts'])}\n"
                f"Backend time: {backend_now(conn):g} s\n" + "\n".join(state.get("scratch", [])) +
                (DEMO_RULE if s.mode == "demo" else "") + "\nChoose exactly one tool.")
        system = LLM_ONLY_PLAN[s.llm_only_prompt] if s.controller == "llm_only" else PLAN_SYSTEM[s.controller]
        messages = [{"role": "system", "content": system}, {"role": "user", "content": user}]
        latency = 0.0
        for _ in (1, 2):
            reply = ctx.llm.chat(messages, tools=tools.definitions(s.controller))
            latency += reply.latency_s
            if reply.tool_calls:
                first = reply.tool_calls[0]
                return {"name": first.name, "arguments": dict(first.arguments)}, latency
            messages.append({"role": "user", "content": "You must call exactly one of the tools."})
        return None, latency

    def rule_decision(state: AgentState) -> dict | None:
        """The rule-based agent: one fixed translation of the facts, no correction after a rejection."""
        if s.controller != "proposed":
            raise ValueError("the rule-based agent only runs the proposed controller")
        if state["rejections"] > 0:
            return {"name": "finish", "arguments": {"reason": "the rule-based agent cannot correct a rejection"}}
        facts = state["facts"]
        targets = {k: v for k, v in facts["min_thr_mbps"].items() if v is not None}
        favoured = facts["priority"] or (next(iter(targets)) if len(targets) == 1 else None)
        high = 10 if state["revisions"] else 6  # a revision pushes the favoured slice harder
        importance = {sl: (high if sl == favoured else 2) for sl in SLICES} if favoured else {}
        return {"name": "set_rl_objective",
                "arguments": {"importance": importance, "min_thr_mbps": facts["min_thr_mbps"],
                              "max_latency_ms": facts["max_latency_ms"], "duration_s": facts["duration_s"]}}

    # ------------------------------------------------------------------ act
    def act(state: AgentState) -> dict:
        call = state["pending"]
        name, args = call["name"], call["arguments"] or {}
        if name != "finish" and name not in tools.tools_for_mode(s.controller):
            step(state, "act", tool=name, result="not available in this mode")
            return {"scratch": note(state, f"Tool {name} does not exist here."), "route": "plan"}
        if name == "finish":
            reason = str(args.get("reason") or "finished")
            step(state, "act", tool="finish", reason=reason)
            return done(state, reason) if state.get("active_id") else reject(state, f"agent: {reason}")
        if name == "get_kpis":
            result = tools.get_kpis(ctx, args.get("window_s") or 10.0)
            step(state, "act", tool=name, result=result)
            return {"scratch": note(state, f"get_kpis -> {json.dumps(result)}"), "route": "plan"}
        if name == "wait_and_observe":
            result = tools.wait_and_observe(ctx, args.get("seconds") or s.observe_s)
            step(state, "act", tool=name, result=result)
            return {"scratch": note(state, f"wait_and_observe -> {json.dumps(result)}"), "route": "plan"}
        key = json.dumps({"tool": name, **args}, sort_keys=True)
        if key in state.get("rejected_calls", []):  # the same proposal again: no new information
            step(state, "act", tool=name, result="identical to a rejected proposal")
            reason = "the model repeated a proposal the verifier had already rejected"
            last = next((line for line in reversed(state.get("scratch", [])) if line.startswith("VERIFIER")), "")
            final = f"{reason}; {last.removeprefix('VERIFIER REJECTED: ')}".rstrip("; ")
            return done(state, final) if state.get("active_id") else reject(state, final)
        if name == "set_slice_share":
            decision = tools.set_slice_share(ctx, state["intent_id"], args, valid_s=s.observe_s + 5.0)
            step(state, "act", tool=name, arguments=args, verifier=decision_dict(decision))
            if not decision.accepted:
                return {**rejected_action(state, decision.reason, decision_dict(decision)),
                        "rejected_calls": [*state["rejected_calls"], key]}
            return {"active_id": state["intent_id"], "route": "observe",
                    "scratch": note(state, f"set_slice_share accepted: {json.dumps(args)}")}
        return set_objective(state, args, key)

    def rejected_action(state: AgentState, reason: str, verifier: dict | None = None) -> dict:
        """A proposal was refused. verifier is the verifier's decision when the verifier refused it;
        None when it was the agent's own guard (demo mode keeps the operator's stated values)."""
        if verifier is not None:
            state = {**state, "last_verifier": verifier}
        count = state["rejections"] + 1
        if count > s.max_rejections:
            final = f"verifier rejected {count} proposals; last: {reason}"
            return done(state, final) if state.get("active_id") else reject(state, final)
        update = {"rejections": count, "route": "plan", "scratch": note(state, f"VERIFIER REJECTED: {reason}")}
        if verifier is not None:
            update["last_verifier"] = verifier
        return update

    def keep_default_duration(state: AgentState, args: dict) -> tuple[dict, float | None]:
        """The operator stated no duration: the objective gets the default (DEFAULT_DURATION_S),
        whatever the model wrote. Returns the arguments to use and the ignored value (or None).

        Seen in the M05a live demo: qwen3:8b copied the backend clock (217 s) into duration_s.
        The agent must not invent what the operator did not ask for (same rule as decision (c)).
        Exception, as for stated values: in eval mode, after a verifier rejection, the agent may
        set a duration as a correction.
        """
        proposed = args.get("duration_s")
        if state["facts"]["duration_s"] is not None or proposed is None:
            return args, None
        if s.mode == "eval" and state["rejections"] > 0:
            return args, None
        return {**args, "duration_s": None}, proposed

    def keep_default_weights(state: AgentState, args: dict) -> tuple[dict, dict | None]:
        """The operator favoured no slice: the first objective keeps the default weights, whatever the
        model wrote, and the stated targets do the protecting.

        Measured in M08a: the policy's split follows the weights. With 8/2/2 for a stated target URLLC
        got 68 % of the cell where it needed 40 %, and in S3 8/2/8 left it 8 %. Not asked for, so not
        the agent's to invent (same rule as the duration). A priority the operator stated is kept, and
        so is a revision's importance, as that is how a missed target gets pushed harder.
        """
        if state["facts"]["priority"] is not None or state.get("active_id") or not args.get("importance"):
            return args, None
        return {**args, "importance": {}}, args["importance"]

    def set_objective(state: AgentState, args: dict, key: str) -> dict:
        revision_of = state.get("active_id")  # an applied objective exists: this is a revision
        args, ignored_duration = keep_default_duration(state, args)
        args, ignored_importance = keep_default_weights(state, args)
        extra = {"ignored_duration_s": ignored_duration} if ignored_duration is not None else {}
        if ignored_importance is not None:
            extra["ignored_importance"] = ignored_importance
        changes = stated_changes(state["facts"], args) if s.mode == "demo" else []
        if changes:  # demo mode: the operator's numbers are not the agent's to relax
            step(state, "act", tool="set_rl_objective", arguments=args, result="changes stated values",
                 changes=changes)
            if state.get("stated_rejection"):
                final = (f"the verifier rejected the operator's stated values ({state['stated_rejection']}); "
                         "demo mode does not relax them")
                return done(state, final) if state.get("active_id") else reject(state, final)
            return {**rejected_action(state, "demo mode keeps the operator's stated values; you changed "
                                      + "; ".join(changes)), "rejected_calls": [*state["rejected_calls"], key]}
        decision, objective = tools.propose_objective(
            ctx, state["intent_id"], revision_of, args.get("importance") or {}, args.get("min_thr_mbps"),
            args.get("max_latency_ms"), args.get("duration_s"))
        step(state, "act", tool="set_rl_objective", arguments=args, verifier=decision_dict(decision), **extra)
        if not decision.accepted:
            reason = decision.reason
            if s.offers and s.mode == "eval" and decision.offer is not None:  # M13: the model may propose it
                reason += f"; the largest that fits: set_rl_objective with {json.dumps(offer_arguments(decision.offer, args))}"
            update = {**rejected_action(state, reason, decision_dict(decision)),
                      "rejected_calls": [*state["rejected_calls"], key]}
            if s.mode == "demo":  # the values were the operator's own (checked above)
                update["stated_rejection"] = decision.reason
            return update
        now_wall = ctx.now_wall()
        if revision_of is None:
            target = state["intent_id"]
        else:
            target = intents.create(conn, state["text"], now_wall, backend_now(conn), supersedes=revision_of,
                                    state="interpreted").intent_id
        intents.set_state(conn, target, "interpreted", now_wall, objective=objective,
                          verifier=decision_dict(decision), parsed=state["facts"])
        if s.mode == "eval":
            record = apply_intent(conn, target, now_wall, confirmed_by="auto-eval")
            if record.state != "applied":
                return rejected_action(state, record.reason or "re-verification failed", record.verifier)
            return {"active_id": target, "objective": objective.model_dump(), "route": "observe"}
        intents.set_state(conn, target, "awaiting_confirmation", now_wall, reason=decision.reason,
                          confirm_deadline=now_wall + s.confirm_timeout_s)
        log_event("agent", "awaiting_confirmation", target, backend_now(conn),
                  {"deadline_wall": now_wall + s.confirm_timeout_s, "revision_of": revision_of})
        if not s.wait_for_confirmation:
            return {"waiting_id": target, "route": "end", "outcome": "awaiting_confirmation",
                    "reason": "waiting for the console"}
        return {"waiting_id": target, "route": "confirm"}

    # ------------------------------------------------------------------ confirm (demo mode)
    def confirm(state: AgentState) -> dict:
        target = state["waiting_id"]
        while True:
            expire_pending(conn, ctx.now_wall())
            record = intents.get(conn, target)
            if record.state == "applied":
                step(state, "confirm", intent=target, result="applied")
                return {"active_id": target, "objective": record.objective.model_dump(), "waiting_id": None,
                        "route": "observe"}
            if record.state in ("rejected", "expired"):
                step(state, "confirm", intent=target, result=record.state)
                if state.get("active_id"):  # a refused revision: the applied objective stays
                    return done(state, f"revision {target} {record.state}; the previous objective stays")
                return {"route": "end", "outcome": record.state, "reason": record.reason or record.state}
            ctx.sleep(s.poll_s)

    # ------------------------------------------------------------------ the fairer LLM only (M09b)
    def join_new_requests(state: AgentState) -> dict:
        """llm_only_joins: claim the intents submitted since the last decision and serve them with this one.

        Without it LLM only's loop holds its first intent until it expires and a second request waits (M08c).
        The merged facts follow verifier.merge's rule: the highest target per slice, the tightest bound, over
        the requests still running. Each joined intent keeps its own record and is closed in finish_record.
        """
        now = backend_now(conn)
        requests = state.get("requests") or [{"id": state["intent_id"], "text": state["text"], "facts": state["facts"],
                                               "end": state.get("end_backend") or now}]
        for record in intents.in_states(conn, ("received",)):
            if not intents.claim(conn, record.intent_id, "received", "processing", ctx.now_wall()):
                continue
            facts, latency, attempts, fired = (llm_parse(ctx.llm, record.text) if ctx.llm is not None
                                               else (parse_facts(record.text), 0.0, 0, []))
            step(state, "parse", prompt=PARSE_VERSION, latency_s=round(latency, 2), attempts=attempts, guards=fired,
                 joined=record.intent_id, facts=facts.model_dump() if facts else None)
            if facts is None or not facts.understood:
                intents.set_state(conn, record.intent_id, "rejected", ctx.now_wall(), reason="not understood while joining")
                log_event("agent", "agent_done", record.intent_id, now, {"outcome": "rejected", "reason": "not understood"})
                continue
            intents.set_state(conn, record.intent_id, "processing", ctx.now_wall(), parsed=facts.model_dump())
            duration = facts.duration_s if facts.duration_s is not None else DEFAULT_DURATION_S
            requests.append({"id": record.intent_id, "text": record.text, "facts": facts.model_dump(), "end": now + duration})
        running = [r for r in requests if r["end"] > now] or requests[-1:]
        merged = dict(running[-1]["facts"])
        merged["min_thr_mbps"] = {sl: max((r["facts"]["min_thr_mbps"][sl] for r in running if r["facts"]["min_thr_mbps"][sl] is not None),
                                          default=None) for sl in merged["min_thr_mbps"]}
        bounds = [r["facts"]["max_latency_ms"] for r in running if r["facts"]["max_latency_ms"] is not None]
        merged["max_latency_ms"] = min(bounds) if bounds else None
        return {"requests": requests, "facts": merged, "text": " Then: ".join(r["text"] for r in running),
                "end_backend": max(r["end"] for r in requests)}

    # ------------------------------------------------------------------ observe and reflect
    def observe(state: AgentState) -> dict:
        if s.observe_s <= 0:
            return done(state, "applied (no observation configured)")
        result = tools.wait_and_observe(ctx, s.observe_s)
        if s.controller == "llm_only":
            step(state, "observe", result=result)
            joined = join_new_requests(state) if s.llm_only_joins else {}
            if backend_now(conn) >= (joined.get("end_backend") or state.get("end_backend") or 0.0):
                return {**joined, **done(state, "the intent's duration is over")}
            return {**joined, "scratch": note(state, f"KPIs since your last split: {json.dumps(result)}"), "route": "plan"}
        objective = RLObjective.model_validate(state["objective"])
        comp = tools.compliance(ctx, objective, s.observe_s)
        step(state, "observe", result=result, compliance=comp)
        return {"compliance": comp, "route": "reflect",
                "scratch": note(state, f"KPIs after applying: {json.dumps(result)}; compliance {json.dumps(comp)}")}

    def reflect(state: AgentState) -> dict:
        comp = state.get("compliance") or {}
        if state["revisions"] >= s.max_revisions:
            decision, reason = "done", "revision limit reached"
        else:
            decision, reason = reflect_decision(comp, s.good_enough)
        step(state, "reflect", decision=decision, reason=reason, compliance=comp, latency_s=0.0)
        if decision == "revise":
            return {"revisions": state["revisions"] + 1, "route": "plan",
                    "scratch": note(state, f"REFLECTION: revise the objective ({reason})")}
        return done(state, f"reflection: {reason}")

    graph = StateGraph(AgentState)
    for name, fn in [("parse", parse), ("plan", plan), ("act", act), ("confirm", confirm),
                     ("observe", observe), ("reflect", reflect)]:
        graph.add_node(name, fn)
    graph.add_edge(START, "parse")
    routes = {"plan": "plan", "act": "act", "confirm": "confirm", "observe": "observe", "reflect": "reflect",
              "end": END}
    for name in ("parse", "plan", "act", "confirm", "observe", "reflect"):
        graph.add_conditional_edges(name, lambda st: st["route"], routes)
    return graph.compile()


def offer_arguments(offer: Offer, args: dict) -> dict:
    """The set_rl_objective arguments of an offer (M13): its whole-Mb/s targets, the proposal's bound, importance and
    duration, so a small model can copy them as they are."""
    out = {"importance": args.get("importance") or {},
           "min_thr_mbps": {s: int(getattr(offer.min_thr_mbps, s)) for s in SLICES if getattr(offer.min_thr_mbps, s) > 0},
           "max_latency_ms": offer.max_latency_ms, "duration_s": args.get("duration_s")}
    return {k: v for k, v in out.items() if v is not None}


def finish_record(ctx: AgentContext, state: AgentState) -> None:
    """Close the loop in the record: log the outcome; an intent left half-way is rejected."""
    record = intents.get(ctx.conn, state["intent_id"])
    if record.state in ("processing", "interpreted"):
        intents.set_state(ctx.conn, state["intent_id"], "rejected", ctx.now_wall(),
                          reason=state.get("reason") or "agent stopped")
    for joined in (state.get("requests") or [])[1:]:  # llm_only_joins: the requests served with this one
        if intents.get(ctx.conn, joined["id"]).state == "processing":
            final = "applied" if state.get("active_id") else "rejected"
            intents.set_state(ctx.conn, joined["id"], final, ctx.now_wall(), reason=f"served together with {state['intent_id']}")
            log_event("agent", "agent_done", joined["id"], backend_now(ctx.conn), {"outcome": final, "joined": state["intent_id"]})
    log_event("agent", "agent_done", state["intent_id"], backend_now(ctx.conn),
              {"outcome": state.get("outcome"), "reason": state.get("reason"), "steps": state.get("steps"),
               "revisions": state.get("revisions"), "active_id": state.get("active_id")})

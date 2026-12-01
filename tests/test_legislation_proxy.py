"""Source patches actually run in new processes and survive session restart."""
import difflib
import json
import threading

import pytest

from brain.cabinet.runtime import CabinetRuntime
from brain.legislation.checkpoint import restore_checkpoint
from brain.legislation.proxy import LegislativeRuntime
from brain.cabinet.service import CabinetService, SessionError
from protocol.models import ChatCompletionResponse
from test_legislation_planning import reading
from helpers import accept, frame, wait_idle


def request(seq, orders=("木材低于200开始优先采集，到320停止",), **kwargs):
    req = frame(seq, **kwargs)
    req.metadata = req.metadata.model_copy(update={"protocol_version": 3, "match_id": "legislation",
        "session_epoch": "epoch-1", "observation_seq": seq, "backend": "rules_compat"})
    req.observation.player_instructions = list(orders)
    return req


def source_patch(proxy, injection):
    name = "brain/cabinet/departments/economy.py"
    old = (proxy.store.path(proxy.release) / name).read_text(encoding="utf-8")
    new = old.replace("    def act(self, f) -> None:\n", "    def act(self, f) -> None:\n" + injection)
    return {"proposal_id": "order-1", "base_release": proxy.release,
        "unified_diff": "".join(difflib.unified_diff(old.splitlines(True), new.splitlines(True),
                                                 fromfile="a/"+name, tofile="b/"+name)),
        "state_fields": [{"department": "economy", "name": "wood_priority", "type": "bool", "default": False}],
        "explanation": "wood priority hysteresis"}


@pytest.fixture
def service(tmp_path):
    factory = lambda profile: LegislativeRuntime(profile, root=tmp_path / "data", mode="local-development", timeout=15)
    svc = CabinetService(runtime_factory=factory)
    yield svc, factory
    svc.shutdown()


def prepare(svc, injection):
    first = svc.tick(request(1))
    proxy = next(iter(svc._sessions.values())).runtime
    proxy.planning_brief("premier_orders")
    assert proxy.apply_plan("premier_orders", reading())
    brief = proxy.planning_brief("legislative_council")
    assert brief["schema"]["properties"]["base_release"]["const"] == proxy.release
    assert proxy.apply_plan("legislative_council", source_patch(proxy, injection))
    proxy._job.result(timeout=30)
    assert proxy._candidate is not None, proxy._journal
    return proxy, first


HYSTERESIS = """        if f.obs.economy.wood < 200:
            self.wood_priority = True
        elif f.obs.economy.wood >= 320:
            self.wood_priority = False
        if getattr(self, 'wood_priority', False):
            self.boosts['wood'] = BOOST_RUSH
"""

ECONOMY = "brain/cabinet/departments/economy.py"
ACT = "    def act(self, f) -> None:\n"


def begin_coding(svc):
    first = svc.tick(request(1))
    proxy = next(iter(svc._sessions.values())).runtime
    proxy.planning_brief("premier_orders")
    assert proxy.apply_plan("premier_orders", reading())
    assert proxy.planning_brief("legislative_council")["tool_name"] == "legislative_step"
    return proxy, first


def coding_step(proxy, action, **kwargs):
    context = proxy.planning_brief("legislative_council")["context"]
    result = {"proposal_id": context["legislation"]["proposal_id"], "base_release": context["base_release"],
              "step": context["step"], "action": action, **kwargs}
    return proxy.apply_plan("legislative_council", result)


def edit_act(proxy, injection):
    source = proxy._coding._source(ECONOMY)
    line = source[:source.index(ACT)].count("\n") + 1
    assert coding_step(proxy, "read", path=ECONOMY, start_line=line, max_lines=12)
    view = proxy._coding.data["feedback"]
    assert coding_step(proxy, "edit", path=ECONOMY, sha256=view["sha256"],
                       old_text=ACT, new_text=ACT + injection, note="edited wood hysteresis; next validate")


def finish_coding(proxy, fields=None):
    assert coding_step(proxy, "finish", state_fields=fields or [], explanation="department behavior update")
    proxy._job.result(timeout=30)


def test_patch_handoff_hysteresis_retries_restart_and_revocation(service):
    svc, factory = service
    proxy, first = prepare(svc, HYSTERESIS)
    original_pid = proxy.worker.process.pid
    previous = first
    for seq, wood, expected in [(2, 199, True), (3, 250, True), (4, 320, False), (5, 250, False)]:
        req = request(seq, events=accept(previous, seq=seq*100))
        req.observation.economy.wood = wood
        previous = svc.tick(req)
        assert proxy.release != proxy.base
        state = restore_checkpoint(proxy.state, CabinetRuntime(proxy.profile))
        assert state.economy.wood_priority is expected
        assert svc.tick(req) == previous
    assert proxy.worker.process.pid != original_pid
    svc.shutdown()
    restarted = CabinetService(runtime_factory=factory)
    try:
        assert restarted.tick(req) == previous
        restored = next(iter(restarted._sessions.values())).runtime
        assert restored.release == proxy.release
        result = restarted.tick(request(6, orders=(), events=accept(previous, seq=600)))
        assert restored.release == restored.base
        assert result["acknowledged_observation_seq"] == 6
        conflict = req.model_copy(deep=True)
        conflict.observation.economy.wood += 1
        with pytest.raises(SessionError, match="observation_seq_conflict"):
            restarted.tick(conflict)
    finally:
        restarted.shutdown()


def test_first_candidate_tick_failure_uses_original_process(service):
    svc, _ = service
    proxy, first = prepare(svc, "        raise RuntimeError('candidate fails')\n")
    pid = proxy.worker.process.pid
    result = svc.tick(request(2, events=accept(first, seq=200)))
    assert proxy.worker.process.pid == pid
    assert proxy.release == proxy.base
    assert result["acknowledged_observation_seq"] == 2


def test_failure_after_install_restores_latest_state(service):
    svc, _ = service
    proxy, first = prepare(svc, "        if f.req.metadata.tick >= 3:\n            raise RuntimeError('late failure')\n" + HYSTERESIS)
    second = svc.tick(request(2, events=accept(first, seq=200)))
    assert proxy.release != proxy.base
    third = svc.tick(request(3, events=accept(second, seq=300)))
    assert proxy.release == proxy.base
    state = restore_checkpoint(proxy.state, CabinetRuntime(proxy.profile))
    assert state.field.last_tick == 3
    assert state.field.kernel._last_event_seq >= 300
    assert svc.tick(request(3, events=accept(second, seq=300))) == third


def test_changed_instruction_discards_ready_candidate(service):
    svc, _ = service
    proxy, first = prepare(svc, HYSTERESIS)
    candidate = proxy._candidate[1]
    svc.tick(request(2, orders=(), events=accept(first, seq=200)))
    assert proxy.release == proxy.base
    assert candidate.process.poll() is not None


def test_two_sessions_keep_independent_active_versions(service):
    svc, _ = service
    proxy, first = prepare(svc, HYSTERESIS)
    other = request(1)
    other.metadata = other.metadata.model_copy(update={"match_id": "other-match"})
    svc.tick(other)
    second_proxy = svc._sessions[("other-match", other.metadata.team)].runtime
    svc.tick(request(2, events=accept(first, seq=200)))
    assert proxy.release != proxy.base
    assert second_proxy.release == second_proxy.base
    assert second_proxy.identity != proxy.identity


def test_two_department_patch_import_failure_installs_neither(service):
    svc, _ = service
    first = svc.tick(request(1))
    proxy = next(iter(svc._sessions.values())).runtime
    proxy.planning_brief("premier_orders")
    assert proxy.apply_plan("premier_orders", reading())
    proxy.planning_brief("legislative_council")
    proposal = source_patch(proxy, HYSTERESIS)
    name = "brain/cabinet/departments/general.py"
    old = (proxy.store.path(proxy.release) / name).read_text(encoding="utf-8")
    new = old + "\nraise RuntimeError('invalid general import')\n"
    proposal["unified_diff"] += "".join(difflib.unified_diff(old.splitlines(True), new.splitlines(True),
                                                             fromfile="a/"+name, tofile="b/"+name))
    assert proxy.apply_plan("legislative_council", proposal)
    proxy._job.result(timeout=30)
    assert proxy._candidate is None
    assert proxy._failed
    svc.tick(request(2, events=accept(first, seq=200)))
    assert proxy.release == proxy.base
    state = restore_checkpoint(proxy.state, CabinetRuntime(proxy.profile))
    assert not hasattr(state.economy, "wood_priority")
    assert state.ledger.orders[0].legislation["status"] == "failed"


@pytest.mark.parametrize("parallel_reads", [False, True])
def test_scheduler_routes_mock_model_source_proposal(tmp_path, monkeypatch, parallel_reads):
    monkeypatch.setenv("AOE2_AI_BACKEND", "openai")
    calls = []
    steps = []
    holder = {}
    def forward(req):
        role = req.metadata.agent
        calls.append(role)
        if role == "premier_orders":
            result = reading()
        elif role == "legislative_council":
            assert req.tool_choice == "auto"
            assert {tool.function.name for tool in req.tools} == {
                "legislative_" + name for name in ("list", "search", "read", "edit", "finish", "blocked")}
            context = json.loads(req.messages[1].content)
            result = {"proposal_id": context["legislation"]["proposal_id"],
                      "base_release": context["base_release"], "step": context["step"]}
            step = context["step"]
            if step == 0:
                result.update(action="list", path="brain/cabinet/departments/")
            elif step == 1:
                assert ECONOMY in context["last_result"]["files"]
                result.update(action="search", path=ECONOMY, query="def act(")
            elif step == 2:
                found = context["last_result"]["matches"][0]
                if parallel_reads:
                    assert context["last_result"]["tool_selection"]["selected_call"] == 2
                result.update(action="read", path=found["path"], start_line=found["line"], max_lines=12)
            elif step == 3:
                view = context["last_result"]
                assert ACT in view["text"]
                if parallel_reads:
                    assert view["tool_selection"]["selected_call"] == 2
                    assert view["tool_selection"]["unexecuted_calls"] == [1]
                result.update(action="edit", path=ECONOMY, sha256=view["sha256"],
                              old_text=ACT, new_text=ACT + HYSTERESIS)
            else:
                assert step == 4
                result.update(action="finish", state_fields=source_patch(holder["proxy"], "")["state_fields"],
                              explanation="wood hysteresis implemented and ready for validation")
            steps.append(result["action"])
            result["note"] = "Inspect call contract, make the minimal change, then submit for validation."
        else:
            result = {}  # Ranking rejection leaves the ordinary rule fallback intact.
        tool_name = "legislative_" + result["action"] if role == "legislative_council" else req.tools[0].function.name
        arguments = {k: v for k, v in result.items() if k not in {"proposal_id", "base_release", "step", "action"}} if role == "legislative_council" else result
        raw = {"id": "mock", "choices": [{"finish_reason": "tool_calls", "message": {
            "role": "assistant", "tool_calls": [{"type": "function", "function": {
                "name": tool_name, "arguments": json.dumps(arguments)}}]}}]}
        if parallel_reads and role == "legislative_council" and step in (1, 2):
            raw["choices"][0]["message"]["tool_calls"].insert(0, {"type": "function", "function": {
                "name": "legislative_list", "arguments": json.dumps({"note": "List source files"})}})
        return ChatCompletionResponse.model_validate(raw), {}, raw
    def factory(profile):
        holder["proxy"] = LegislativeRuntime(profile, root=tmp_path / "store", mode="local-development", timeout=15)
        return holder["proxy"]
    svc = CabinetService(runtime_factory=factory, forward=forward, calls_per_minute=60)
    try:
        previous = None
        for seq in range(1, 12):
            req = request(seq, events=accept(previous, seq=seq*100) if previous else [])
            req.metadata = req.metadata.model_copy(update={"backend": "openai"})
            previous = svc.tick(req)
            wait_idle(svc)
            proxy = holder["proxy"]
            if proxy._job:
                proxy._job.result(timeout=30)
                break
        else:
            pytest.fail(f"coding agent never submitted a candidate: {calls}, {proxy._journal}")
        assert steps == ["list", "search", "read", "edit", "finish"]
        assert proxy.release == proxy.base
        svc.tick(request(seq + 1, events=accept(previous, seq=(seq + 1)*100)))
        assert proxy.release != proxy.base, proxy._journal
        assert proxy._coding.status == "installed"
        state = restore_checkpoint(proxy.state, CabinetRuntime(proxy.profile))
        assert state.ledger.orders[0].legislation["status"] == "installed"
    finally:
        svc.shutdown()


@pytest.mark.parametrize("ready", [False, True])
def test_coding_draft_survives_service_restart_and_installs(service, ready):
    svc, factory = service
    proxy, first = begin_coding(svc)
    edit_act(proxy, HYSTERESIS)
    if ready:
        finish_coding(proxy, source_patch(proxy, "")["state_fields"])
        assert proxy._candidate is not None
    snapshot = proxy._coding.snapshot()
    assert proxy.release == proxy.base
    svc.shutdown()
    restarted = CabinetService(runtime_factory=factory)
    try:
        assert restarted.tick(request(1)) == first
        restored = next(iter(restarted._sessions.values())).runtime
        if ready:
            assert restored._coding.status == "coding"
            assert restored._coding.data["drafts"] == snapshot["data"]["drafts"]
        else:
            assert restored._coding.snapshot() == snapshot
        brief = restored.planning_brief("legislative_council")
        assert brief["context"]["step"] == (3 if ready else 2)
        assert brief["context"]["note"] == "edited wood hysteresis; next validate"
        finish_coding(restored, source_patch(restored, "")["state_fields"])
        assert restored._candidate is not None
        restarted.tick(request(2, events=accept(first, seq=200)))
        assert restored.release != restored.base
    finally:
        restarted.shutdown()


def test_candidate_import_error_returns_to_agent_for_repair(service):
    svc, _ = service
    proxy, first = begin_coding(svc)
    anchor = "from __future__ import annotations\n"
    invalid = "raise RuntimeError('candidate import failed')\n"
    assert coding_step(proxy, "read", path=ECONOMY, start_line=1, max_lines=30)
    assert coding_step(proxy, "edit", path=ECONOMY, sha256=proxy._coding.data["feedback"]["sha256"],
                       old_text=anchor, new_text=anchor + invalid)
    finish_coding(proxy)
    assert proxy._candidate is None and not proxy._failed
    assert proxy._coding.status == "coding"
    brief = proxy.planning_brief("legislative_council")
    assert "candidate_validation_failed" in brief["context"]["last_error"]["error"]
    state = restore_checkpoint(proxy.state, CabinetRuntime(proxy.profile))
    assert state.ledger.orders[0].legislation["status"] == "waiting"
    assert state.ledger.orders[0].legislation["phase"] == "retrying"
    assert coding_step(proxy, "read", path=ECONOMY, start_line=1, max_lines=30)
    assert coding_step(proxy, "edit", path=ECONOMY, sha256=proxy._coding.data["feedback"]["sha256"],
                       old_text=invalid, new_text="# validated candidate import\n")
    finish_coding(proxy)
    assert proxy._candidate is not None
    svc.tick(request(2, events=accept(first, seq=200)))
    assert proxy.release != proxy.base


def test_candidate_tick_error_preserves_live_state_and_can_be_repaired(service):
    svc, _ = service
    proxy, first = begin_coding(svc)
    invalid = "        raise RuntimeError('candidate tick failed')\n"
    edit_act(proxy, invalid)
    finish_coding(proxy)
    original_pid = proxy.worker.process.pid
    req = request(2, events=accept(first, seq=200))
    second = svc.tick(req)
    assert proxy.release == proxy.base
    assert proxy.worker.process.pid == original_pid
    assert proxy._coding.status == "coding"
    assert "candidate_tick_failed" in proxy._coding.data["feedback"]["error"]
    assert svc.tick(req) == second
    current = restore_checkpoint(proxy.state, CabinetRuntime(proxy.profile))
    assert current.field.last_tick == 2
    assert current.ledger.orders[0].legislation["status"] == "waiting"
    source = proxy._coding._source(ECONOMY)
    line = source[:source.index(ACT)].count("\n") + 1
    assert coding_step(proxy, "read", path=ECONOMY, start_line=line, max_lines=12)
    assert coding_step(proxy, "edit", path=ECONOMY, sha256=proxy._coding.data["feedback"]["sha256"],
                       old_text=invalid, new_text=HYSTERESIS)
    finish_coding(proxy, source_patch(proxy, "")["state_fields"])
    svc.tick(request(3, events=accept(second, seq=300)))
    assert proxy.release != proxy.base
    assert restore_checkpoint(proxy.state, CabinetRuntime(proxy.profile)).field.last_tick == 3


def test_agent_blocked_capability_is_visible_and_not_resubmitted(service):
    svc, _ = service
    proxy, first = begin_coding(svc)
    assert coding_step(proxy, "blocked", explanation="Game does not expose adjacent legal farm candidates.")
    assert proxy.planning_brief("legislative_council") is None
    assert proxy._job is None and proxy._coding.status == "blocked"
    result = svc.tick(request(2, events=accept(first, seq=200)))
    assert result["planning"]["legislation"]["phase"] == "blocked"
    state = restore_checkpoint(proxy.state, CabinetRuntime(proxy.profile))
    order = state.ledger.orders[0]
    assert order.legislation["status"] == "failed"
    assert "adjacent legal farm candidates" in order.waiting


def test_changed_instruction_cancels_inflight_build_even_if_text_returns(service, monkeypatch):
    svc, _ = service
    proxy, first = begin_coding(svc)
    edit_act(proxy, HYSTERESIS)
    entered, release = threading.Event(), threading.Event()
    build = proxy.store.build

    def delayed_build(*args):
        entered.set()
        assert release.wait(20)
        return build(*args)

    monkeypatch.setattr(proxy.store, "build", delayed_build)
    assert coding_step(proxy, "finish", state_fields=source_patch(proxy, "")["state_fields"], explanation="hysteresis")
    assert entered.wait(5)
    try:
        second = svc.tick(request(2, orders=(), events=accept(first, seq=200)))
        svc.tick(request(3, events=accept(second, seq=300)))
        assert proxy._coding is None
    finally:
        release.set()
        proxy._job.result(timeout=30)
    assert proxy._candidate is None and not proxy._failed
    assert proxy.release == proxy.base


def test_patched_choose_sites_selects_adjacent_farm_option_without_mutating_observation(service):
    svc, _ = service
    first = svc.tick(request(1, orders=("农田要紧贴在一起建造",)))
    proxy = next(iter(svc._sessions.values())).runtime
    proxy.planning_brief("premier_orders")
    plan = reading()
    plan["legislation"]["departments"] = ["economy"]
    assert proxy.apply_plan("premier_orders", plan)
    patch = (
        "    def choose_sites(self, f, name: str, options: list[dict]) -> list[dict]:\n"
        "        if name == 'farm':\n"
        "            for item in options:\n"
        "                item['rank_key'] = item.get('adjacent_farms', 0)\n"
        "            return sorted(options, key=lambda o: (-o['rank_key'], -o.get('score', 0)))\n"
        "        return options\n"
    )
    old = (proxy.store.path(proxy.release) / ECONOMY).read_text(encoding="utf-8")
    start = old.index("    def choose_sites(")
    end = old.index("    def act(", start)
    new = old[:start] + patch + "\n" + old[end:]
    proposal = {"proposal_id": "order-1", "base_release": proxy.release,
                "unified_diff": "".join(difflib.unified_diff(old.splitlines(True), new.splitlines(True),
                                                             fromfile="a/" + ECONOMY, tofile="b/" + ECONOMY)),
                "state_fields": [], "explanation": "prefer adjacent farm sites"}
    proxy.planning_brief("legislative_council")
    assert proxy.apply_plan("legislative_council", proposal)
    proxy._job.result(timeout=30)

    req2 = request(2, orders=("农田要紧贴在一起建造",), events=accept(first, seq=200))
    req2.observation.economy.wood = 200
    req2.observation.economy.food = 80
    req2.observation.entities = [e for e in req2.observation.entities
                                 if not (e.get("kind") == "resource" and e.get("resource_type") == "FOOD")]
    req2.observation.entities.append({"id": 50, "kind": "building", "def_id": "mill", "team": 0,
                                      "pos": [16.0, 16.0], "hp": 600.0, "max_hp": 600.0, "is_complete": True})
    req2.observation.entities.append({"id": 51, "kind": "building", "def_id": "farm", "team": 0,
                                      "pos": [16.0, 26.0], "hp": 480.0, "max_hp": 480.0, "is_complete": True,
                                      "resource_type": "FOOD", "amount": 175.0})
    builder_id = next(e["id"] for e in req2.observation.entities if e.get("def_id") == "villager" and e.get("team") == 0)
    req2.observation.decision_context["construction_options"] = [
        {"building_def_id": "farm", "builder_id": builder_id, "pos": [26.0, 16.0], "score": 91.0, "adjacent_farms": 0},
        {"building_def_id": "farm", "builder_id": builder_id, "pos": [24.0, 26.0], "score": 88.6, "adjacent_farms": 1},
    ]
    result = svc.tick(req2)
    assert proxy.release != proxy.base
    placed = [c for c in result["commands"] if c["op"] == "place_building" and c["building_def_id"] == "farm"]
    assert len(placed) == 1 and placed[0]["pos"] == [24.0, 26.0]


def test_tower_order_places_watch_tower_through_host_validator(service):
    from test_cabinet_runtime import stocked, town
    svc, _ = service
    req1 = stocked(request(1, orders=("建造3个箭塔",), entities=town(8), construction_options=[],
                           defense_plan={"bounds": [-28, -28, 56, 56]}),
                   stone=500, wood=500, food=500)
    req1.observation.progression.age = 1
    first = svc.tick(req1)
    proxy = next(iter(svc._sessions.values())).runtime
    assert proxy.planning_brief("premier_orders")["context"]["order"] == "建造3个箭塔"
    assert proxy.apply_plan("premier_orders", {
        "thinking": "在防线内侧补建三座瞭望箭塔。",
        "decision": "先建第一座瞭望箭塔。",
        "grasp": "exact",
        "resolution": "mandates",
        "legislation": None,
        "mandates": [{"kind": "towers", "subject": "", "amount": 3, "urgency": "normal"}],
    })
    req2 = stocked(request(2, orders=("建造3个箭塔",), entities=town(8), construction_options=[],
                           defense_plan={"bounds": [-28, -28, 56, 56]}, events=accept(first, seq=200)),
                   stone=500, wood=500, food=500)
    req2.observation.progression.age = 1
    second = svc.tick(req2)
    placed = [c for c in second["commands"] if c["op"] == "place_building" and c["building_def_id"] == "watch_tower"]
    assert len(placed) == 1
    assert second["planning"]["orders"] == [{"id": 1, "text": "建造3个箭塔", "status": "执行中 0/3"}]


def test_new_unrelated_instructions_do_not_interrupt_coding_candidate_or_installed_bill(service):
    svc, _ = service
    proxy, first = begin_coding(svc)
    assert coding_step(proxy, "read", path=ECONOMY, start_line=1, max_lines=120)
    assert proxy._coding.data["steps"] == 1

    second = svc.tick(request(2, orders=("木材低于200开始优先采集，到320停止", "建造3个箭塔"),
                              events=accept(first, seq=200)))
    assert proxy._coding is not None and proxy._coding.data["steps"] == 1
    assert proxy.planning_brief("premier_orders")["context"]["order"] == "建造3个箭塔"
    assert proxy.apply_plan("premier_orders", {
        "thinking": "补建三座箭塔防守。",
        "decision": "派国防部建箭塔。",
        "grasp": "exact",
        "resolution": "mandates",
        "legislation": None,
        "mandates": [{"kind": "towers", "subject": "", "amount": 3, "urgency": "normal"}],
    })
    edit_act(proxy, HYSTERESIS)
    finish_coding(proxy, source_patch(proxy, "")["state_fields"])
    assert proxy._candidate is not None

    third = svc.tick(request(3, orders=("木材低于200开始优先采集，到320停止", "建造3个箭塔", "多采食物"),
                             events=accept(second, seq=300)))
    assert proxy.release != proxy.base

    fourth = svc.tick(request(4, orders=("建造3个箭塔", "多采食物", "加强侦察", "补充村民"),
                              events=accept(third, seq=400)))
    assert proxy.release != proxy.base

    svc.tick(request(5, orders=(), events=accept(fourth, seq=500)))
    assert proxy.release == proxy.base


def test_inflight_legislative_step_survives_new_unrelated_instruction(tmp_path, monkeypatch):
    monkeypatch.setenv("AOE2_AI_BACKEND", "openai")
    holder = {}
    state = {"injected": False, "previous": None, "next_seq": 3}

    def forward(req):
        role = req.metadata.agent
        if role == "premier_orders":
            context = json.loads(req.messages[1].content)
            if context["order"] == "木材低于200开始优先采集，到320停止":
                result = reading()
            else:
                result = {"thinking": "建箭塔防守。", "decision": "派国防部建箭塔。", "grasp": "exact",
                          "resolution": "mandates", "legislation": None,
                          "mandates": [{"kind": "towers", "subject": "", "amount": 2, "urgency": "normal"}]}
            tool_name = req.tools[0].function.name
            arguments = result
        elif role == "legislative_council":
            if not state["injected"]:
                state["injected"] = True
                req_new = request(state["next_seq"],
                                  orders=("木材低于200开始优先采集，到320停止", "建造2座箭塔防守"),
                                  events=accept(state["previous"], seq=state["next_seq"] * 100))
                req_new.metadata = req_new.metadata.model_copy(update={"backend": "openai"})
                state["previous"] = svc.tick(req_new)
            tool_name = "legislative_read"
            arguments = {"path": ECONOMY, "start_line": 1, "note": "Read economy module."}
        else:
            tool_name = req.tools[0].function.name
            arguments = {}
        raw = {"id": "mock", "choices": [{"finish_reason": "tool_calls", "message": {
            "role": "assistant", "tool_calls": [{"type": "function", "function": {
                "name": tool_name, "arguments": json.dumps(arguments)}}]}}]}
        return ChatCompletionResponse.model_validate(raw), {}, raw

    def factory(profile):
        holder["proxy"] = LegislativeRuntime(profile, root=tmp_path / "store", mode="local-development", timeout=15)
        return holder["proxy"]

    svc = CabinetService(runtime_factory=factory, forward=forward, calls_per_minute=60)
    try:
        req1 = request(1)
        req1.metadata = req1.metadata.model_copy(update={"backend": "openai"})
        state["previous"] = svc.tick(req1)
        wait_idle(svc)

        req2 = request(2, events=accept(state["previous"], seq=200))
        req2.metadata = req2.metadata.model_copy(update={"backend": "openai"})
        state["previous"] = svc.tick(req2)
        wait_idle(svc)

        assert state["injected"]
        session = svc._sessions[("legislation", 0)]
        assert session.plan_status["legislative_council"]["state"] == "applied"
        assert holder["proxy"]._coding.data["steps"] == 1
    finally:
        svc.shutdown()


def test_candidate_choose_sites_error_is_caught_by_smoke_test_without_funded_buildings(service):
    svc, _ = service
    proxy, first = begin_coding(svc)
    source = proxy._coding._source(ECONOMY)
    start_line = source[:source.index("    def choose_sites(")].count("\n") + 1
    assert coding_step(proxy, "read", path=ECONOMY, start_line=start_line, max_lines=30)
    view = proxy._coding.data["feedback"]
    bad_line = "        town_center = f.buildings.get('town_center', {}).get('pos', [0, 0])\n        return options\n"
    assert coding_step(proxy, "edit", path=ECONOMY, sha256=view["sha256"],
                       old_text="        return options\n", new_text=bad_line, note="test bad choose_sites")
    finish_coding(proxy)
    assert proxy._candidate is not None

    req2 = request(2, events=accept(first, seq=200))
    req2.observation.economy.wood = 0
    req2.observation.economy.food = 0
    second = svc.tick(req2)
    assert proxy.release == proxy.base
    assert proxy._coding.status == "coding"
    assert "candidate_tick_failed" in proxy._coding.data["feedback"]["error"]
    assert "AttributeError" in proxy._coding.data["feedback"]["error"]

    # Repair choose_sites after reading current draft, then verify clean install.
    source2 = proxy._coding._source(ECONOMY)
    line2 = source2[:source2.index("    def choose_sites(")].count("\n") + 1
    assert coding_step(proxy, "read", path=ECONOMY, start_line=line2, max_lines=30)
    view2 = proxy._coding.data["feedback"]
    good_line = ("        if name == 'farm':\n"
                 "            tcs = [b for b in f.buildings if b.get('def_id') == 'town_center']\n"
                 "            return sorted(options, key=lambda o: -o.get('score', 0)) if tcs else options\n"
                 "        return options\n")
    assert coding_step(proxy, "edit", path=ECONOMY, sha256=view2["sha256"],
                       old_text=bad_line, new_text=good_line, note="fix f.buildings list handling")
    finish_coding(proxy)
    assert proxy._candidate is not None
    req3 = request(3, events=accept(second, seq=300))
    req3.observation.economy.wood = 0
    svc.tick(req3)
    assert proxy.release != proxy.base


def test_post_install_crash_reopens_coding_draft_and_never_emits_duplicate_failure(tmp_path):
    logs1 = []
    svc = CabinetService(
        runtime_factory=lambda p: LegislativeRuntime(p, root=tmp_path / "data1", mode="local-development", timeout=15),
        log=lambda ev, data: logs1.append((ev, data)),
    )
    late_crash = "        if f.req.metadata.tick >= 3:\n            raise RuntimeError('late crash')\n"
    try:
        proxy, first = begin_coding(svc)
        edit_act(proxy, late_crash)
        finish_coding(proxy, source_patch(proxy, "")["state_fields"])

        second = svc.tick(request(2, events=accept(first, seq=200)))
        assert proxy.release != proxy.base
        assert proxy._coding.status == "installed"

        logs1.clear()
        svc.tick(request(3, events=accept(second, seq=300)))
        assert proxy.release == proxy.base
        assert proxy._coding.status == "coding"
        assert "runtime_rollback" in proxy._coding.data["feedback"]["error"]
        assert not [d for ev, d in logs1 if ev == "order" and d.get("change") == "legislation_failed"]
        assert [d for ev, d in logs1 if ev == "legislation_rollback"]
        state3 = restore_checkpoint(proxy.state, CabinetRuntime(proxy.profile))
        assert state3.ledger.orders[0].legislation["status"] == "waiting"
        assert state3.ledger.orders[0].legislation["phase"] == "retrying"
    finally:
        svc.shutdown()

    # Exhaust retries on a raw prepare() rollback and confirm legislation_failed is emitted at most once.
    logs2 = []
    svc2 = CabinetService(
        runtime_factory=lambda p: LegislativeRuntime(p, root=tmp_path / "data2", mode="local-development", timeout=15),
        log=lambda ev, data: logs2.append((ev, data)),
    )
    try:
        proxy2, first2 = prepare(svc2, late_crash)
        second2 = svc2.tick(request(2, events=accept(first2, seq=200)))
        assert proxy2.release != proxy2.base
        logs2.clear()
        third2 = svc2.tick(request(3, events=accept(second2, seq=300)))
        assert proxy2.release == proxy2.base
        svc2.tick(request(4, events=accept(third2, seq=400)))
        failed_orders = [d for ev, d in logs2 if ev == "order" and d.get("change") == "legislation_failed"]
        assert len(failed_orders) == 1
    finally:
        svc2.shutdown()

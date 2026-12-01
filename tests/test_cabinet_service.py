"""CabinetService scheduling, caching, pool isolation, HTTP contract, and snapshot tests."""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import gzip
import json
import threading
import time

from fastapi.testclient import TestClient
import httpcore
import httpx
import pytest

from brain.cabinet.service import CabinetService, SessionError, construction_summary
from helpers import ControlledPool, FakeCabinetRuntime, completion, tick_request, wait_idle
from protocol.models import Progression
from test_llm_commander import building, unit


def test_idempotent_retry_conflict_old_sequence_and_epoch(monkeypatch):
    monkeypatch.setenv("AOE2_AI_BACKEND", "rules_compat")
    service = CabinetService(runtime_factory=FakeCabinetRuntime)
    try:
        req = tick_request()
        first = service.tick(req)
        assert first["session_epoch"] == "epoch-a"
        assert first["acknowledged_observation_seq"] == 1
        assert service.tick(req) == first
        assert service._sessions[("multi-test", 0)].runtime.calls == 1
        changed = req.model_copy(deep=True)
        changed.observation.economy.food += 1
        with pytest.raises(SessionError, match="observation_seq_conflict"):
            service.tick(changed)
        with pytest.raises(SessionError, match="session_changed"):
            service.tick(tick_request(2, epoch="epoch-b"))
        service.tick(tick_request(20))
        with pytest.raises(SessionError, match="stale_observation"):
            service.tick(tick_request(2))
        service.close_match("multi-test")
        with pytest.raises(SessionError, match="match_ended"):
            service.tick(tick_request(21))
        service.open_match("multi-test")
        assert service.tick(tick_request(0, epoch="epoch-b"))["session_epoch"] == "epoch-b"
    finally:
        service.shutdown()


def test_slow_model_does_not_block_ticks_and_late_result_cannot_revive(monkeypatch):
    monkeypatch.setenv("AOE2_AI_BACKEND", "openai")
    entered, release = threading.Event(), threading.Event()
    logs = []

    def forward(req):
        assert len(req.messages) == 2
        assert req.observation is None
        assert req.max_tokens == 321
        assert req.temperature == 0.4
        assert req.messages[1].content.count("goal_version") == 1
        assert sum(len(msg.content) for msg in req.messages) < 2000
        entered.set()
        assert release.wait(3)
        return completion()

    monkeypatch.setenv("AOE2_LLM_MAX_TOKENS", "321")
    monkeypatch.setenv("AOE2_LLM_TEMPERATURE", "0.4")
    service = CabinetService(
        forward=forward,
        runtime_factory=FakeCabinetRuntime,
        max_workers=1,
        log=lambda event, data: logs.append((event, data)),
    )
    try:
        with ThreadPoolExecutor(max_workers=1) as executor:
            first = executor.submit(service.tick, tick_request(backend="openai")).result(timeout=1)
            assert first["commands"]
            assert entered.wait(2)
            assert executor.submit(service.tick, tick_request(2, backend="openai")).result(timeout=1)["commands"]
            service.close_match("multi-test")
        release.set()
        wait_idle(service)
        assert not any(event == "model_result" and data["state"] == "applied" for event, data in logs)
    finally:
        release.set()
        service.shutdown()


@pytest.mark.parametrize(
    "arguments,finish",
    [
        ("{", "tool_calls"),
        ('{"value":1}', "length"),
        ('{"value":9}', "tool_calls"),
        ('{"value":1,"extra":1}', "tool_calls"),
    ],
)
def test_invalid_or_truncated_model_plan_never_applies(monkeypatch, arguments, finish):
    monkeypatch.setenv("AOE2_AI_BACKEND", "openai")
    service = CabinetService(
        forward=lambda req: completion(arguments, finish),
        runtime_factory=FakeCabinetRuntime,
        max_workers=1,
    )
    try:
        service.tick(tick_request(backend="openai"))
        wait_idle(service)
        session = service._sessions[("multi-test", 0)]
        assert session.runtime.plans == []
        assert session.plan_status["premier"]["state"] == "invalid_plan"
    finally:
        service.shutdown()


def test_expired_invalid_output_reports_both_failures(monkeypatch):
    monkeypatch.setenv("AOE2_AI_BACKEND", "openai")
    logs = []
    service = CabinetService(
        forward=lambda req: completion("{"),
        runtime_factory=FakeCabinetRuntime,
        max_workers=1,
        log=lambda event, data: logs.append((event, data)),
    )
    service._pool.shutdown()
    service._pool = ControlledPool()
    try:
        service.tick(tick_request(backend="openai"))
        service._sessions[("multi-test", 0)].last_sim_time += 181
        service._pool.finish()
        result = next(data for event, data in logs if event == "model_result")
        assert result["state"] == "plan_expired"
        assert result["parse_state"] == "invalid_json"
        assert result["plan_age_sim_sec"] == 181
    finally:
        service.shutdown()


def test_finished_match_ticks_do_not_start_more_model_requests(monkeypatch):
    monkeypatch.setenv("AOE2_AI_BACKEND", "rules_compat")
    calls = []
    service = CabinetService(
        forward=lambda req: calls.append(req),
        runtime_factory=FakeCabinetRuntime,
        max_workers=1,
    )
    try:
        service.tick(tick_request())
        service._sessions[("multi-test", 0)].runtime.goals = {"match_over": True}
        monkeypatch.setenv("AOE2_AI_BACKEND", "openai")
        assert service.tick(tick_request(2, backend="openai"))["commands"]
        assert not calls and service._inflight_count == 0
    finally:
        service.shutdown()


def test_native_failure_log_keeps_actual_context_and_thinking_options(monkeypatch):
    monkeypatch.setenv("AOE2_AI_BACKEND", "openai")
    monkeypatch.setenv("AOE2_LLM_BASE_URL", "http://127.0.0.1:11434/v1")
    logs = []

    def unavailable(req):
        raise TimeoutError("local inference timeout")

    service = CabinetService(
        forward=unavailable,
        runtime_factory=FakeCabinetRuntime,
        max_workers=1,
        log=lambda event, data: logs.append((event, data)),
    )
    try:
        service.tick(tick_request(backend="openai"))
        wait_idle(service)
        entry = next(data for event, data in logs if event == "llm_io")
        assert entry["input"]["think"] is False
        assert entry["input"]["options"]["num_predict"] == 512
        assert "format" in entry["input"] and "tool_choice" not in entry["input"]
        assert entry["output"] == {"error": "TimeoutError"}
    finally:
        service.shutdown()


def test_expired_model_plan_rejected(monkeypatch):
    monkeypatch.setenv("AOE2_AI_BACKEND", "openai")
    release = threading.Event()

    def forward(req):
        assert release.wait(3)
        return completion()

    service = CabinetService(forward=forward, runtime_factory=FakeCabinetRuntime, max_workers=1)
    try:
        service.tick(tick_request(backend="openai"))
        session = service._sessions[("multi-test", 0)]
        with session.lock:
            session.last_sim_time += 181
        release.set()
        wait_idle(service)
        assert session.runtime.plans == []
        assert session.plan_status["premier"]["state"] == "plan_expired"
    finally:
        release.set()
        service.shutdown()


def test_two_teams_and_matches_share_bounded_pool_without_state_leaks(monkeypatch):
    monkeypatch.setenv("AOE2_AI_BACKEND", "openai")
    release = threading.Event()

    def forward(req):
        assert release.wait(3)
        return completion()

    service = CabinetService(forward=forward, runtime_factory=FakeCabinetRuntime, max_workers=2)
    try:
        for match, team in (("one", 0), ("one", 1), ("two", 0)):
            out = service.tick(tick_request(match=match, team=team, backend="openai"))
            assert out["team"] == team and out["match_id"] == match
        assert service._inflight_count == 2
        assert len(service._sessions) == 3
        assert len({id(entry.runtime) for entry in service._sessions.values()}) == 3
    finally:
        release.set()
        wait_idle(service)
        service.shutdown()


def test_saturated_pool_is_fair_when_one_team_always_ticks_first(monkeypatch):
    monkeypatch.setenv("AOE2_AI_BACKEND", "openai")
    clock, calls = [0.0], []

    def forward(req):
        calls.append(req.metadata.team)
        return completion()

    service = CabinetService(
        forward=forward,
        runtime_factory=FakeCabinetRuntime,
        max_workers=2,
        clock=lambda: clock[0],
    )
    service._pool.shutdown()
    service._pool = ControlledPool()
    try:
        for second in range(181):
            clock[0] = float(second)
            if second and second % 30 == 0:
                service._pool.finish()
            for team in (0, 1):
                service.tick(tick_request(second, match="fair", team=team, backend="openai"))
            assert service._inflight_count <= 2
        assert calls.count(0) >= 4 and calls.count(1) >= 4
        assert abs(calls.count(0) - calls.count(1)) <= 2
    finally:
        service.shutdown()


class TwoRoleCabinet(FakeCabinetRuntime):
    planning_roles = ("premier", "premier_orders")


def test_single_team_uses_both_slots_and_inactive_waiter_does_not_reserve_them(monkeypatch):
    monkeypatch.setenv("AOE2_AI_BACKEND", "openai")
    clock = [0.0]
    service = CabinetService(
        forward=lambda req: completion(),
        runtime_factory=TwoRoleCabinet,
        max_workers=2,
        clock=lambda: clock[0],
    )
    service._pool.shutdown()
    service._pool = ControlledPool()
    try:
        service.tick(tick_request(0, match="one", team=0, backend="openai"))
        assert len(service._sessions[("one", 0)].inflight) == 2
        service.tick(tick_request(0, match="one", team=1, backend="openai"))
        assert ("one", 1) in service._waiting
        service._pool.finish()
        clock[0] = 6.0
        service.tick(tick_request(1, match="one", team=0, backend="openai"))
        assert len(service._sessions[("one", 0)].inflight) == 2
        assert ("one", 1) not in service._waiting
        service.close_match("one")
        assert all(key[0] != "one" for key in service._waiting)
        service._pool.finish()
        service.tick(tick_request(0, match="two", team=0, backend="openai"))
        assert len(service._sessions[("two", 0)].inflight) == 2
    finally:
        service.shutdown()


class PlannerRuntime(FakeCabinetRuntime):
    planning_roles = ("chief",)
    SCHEMA = {
        "type": "object",
        "additionalProperties": False,
        "properties": {"choice": {"enum": ["a", "b"]}},
        "required": ["choice"],
    }

    def __init__(self, profile):
        super().__init__(profile)
        self.pause, self.ready, self.briefs = 20.0, True, 0

    def planning_interval(self, role):
        return self.pause

    def planning_brief(self, role):
        if not self.ready:
            return None
        self.briefs += 1
        return {
            "system": "You are the chief.",
            "context": {"asked": role, "open": 2},
            "schema": self.SCHEMA,
            "description": "Choose.",
            "output_tokens": 400,
        }


def test_a_runtime_names_its_own_model_call_and_how_often_it_is_made(monkeypatch):
    monkeypatch.setenv("AOE2_AI_BACKEND", "openai")
    now, sent = [0.0], []

    def forward(req):
        sent.append(req)
        return completion('{"choice":"a"}')

    def tick(seq):
        return service.tick(tick_request(seq, backend="openai"))

    service = CabinetService(forward=forward, runtime_factory=PlannerRuntime, max_workers=1, clock=lambda: now[0])
    service._pool.shutdown()
    service._pool = ControlledPool()
    try:
        tick(1)
        session = service._sessions[("multi-test", 0)]
        runtime = session.runtime
        assert len(service._pool.jobs) == 1 and runtime.briefs == 1
        service._pool.finish()
        req = sent[0]
        assert [m.role for m in req.messages] == ["system", "user"]
        assert req.messages[0].content.startswith("You are the chief.")
        assert json.loads(req.messages[1].content) == {"asked": "chief", "open": 2}
        assert (req.tools[0].function.description, req.tools[0].function.parameters) == ("Choose.", PlannerRuntime.SCHEMA)
        assert (req.metadata.agent, req.metadata.plan_output_tokens) == ("chief", 400)
        assert runtime.plans == [("chief", {"choice": "a"})] and set(session.plan_status) == {"chief"}
        assert session.plan_status["chief"]["state"] == "applied"

        now[0] = 19
        tick(2)
        assert service._pool.jobs == [] and runtime.briefs == 1
        now[0] = 20
        tick(3)
        assert len(service._pool.jobs) == 1
        service._pool.finish()

        now[0], runtime.ready = 40, False
        tick(4)
        assert service._pool.jobs == [] and service._inflight_count == 0 and not session.inflight
        runtime.ready = True
        tick(5)
        assert len(service._pool.jobs) == 1
        service._pool.finish()
        now[0], runtime.pause = 500, float("inf")
        tick(6)
        assert service._pool.jobs == []
    finally:
        service.shutdown()


def test_the_output_budget_of_a_model_call_is_never_the_clients_to_set(monkeypatch):
    monkeypatch.setenv("AOE2_AI_BACKEND", "openai")
    sent = []

    def forward(req):
        sent.append(req)
        return completion()

    service = CabinetService(forward=forward, runtime_factory=FakeCabinetRuntime, max_workers=1)
    service._pool.shutdown()
    service._pool = ControlledPool()
    try:
        req = tick_request(backend="openai")
        req.metadata = req.metadata.model_copy(update={"plan_output_tokens": 1000})
        service.tick(req)
        service._pool.finish()
    finally:
        service.shutdown()
    assert sent and all(plan_req.metadata.plan_output_tokens == 512 for plan_req in sent)


def test_v3_http_contract_auth_and_session_end(monkeypatch):
    import main

    service = CabinetService(runtime_factory=FakeCabinetRuntime)
    monkeypatch.setattr(main, "_cabinet_service", service)
    monkeypatch.setenv("AOE2_AI_BACKEND", "rules_compat")
    monkeypatch.setenv("AOE2_AI_TOKEN", "test-ai-secret")
    client = TestClient(main.app)
    headers = {"Authorization": "Bearer test-ai-secret"}
    try:
        payload = tick_request().model_dump()
        assert client.post("/v3/ai/tick", json=payload).status_code == 401
        response = client.post("/v3/ai/tick", json=payload, headers=headers)
        assert response.status_code == 200
        assert response.json()["protocol_version"] == 3
        payload["metadata"]["session_epoch"] = ""
        assert client.post("/v3/ai/tick", json=payload, headers=headers).status_code == 422
        assert client.post("/v1/ai/match/end", json={"match_id": "multi-test"}, headers=headers).status_code == 200
        payload = tick_request(2).model_dump()
        assert client.post("/v3/ai/tick", json=payload, headers=headers).status_code == 409
    finally:
        service.shutdown()


def test_log_failure_does_not_interrupt_tasks_or_session_cleanup(monkeypatch):
    monkeypatch.setenv("AOE2_AI_BACKEND", "rules_compat")

    def broken_log(event, data):
        raise OSError("volume unavailable")

    service = CabinetService(runtime_factory=FakeCabinetRuntime, log=broken_log)
    try:
        assert service.tick(tick_request())["commands"]
        service.close_match("multi-test")
        assert not service._sessions
    finally:
        service.shutdown()


def test_tick_log_records_what_the_builders_had_to_work_with():
    logs = []
    service = CabinetService(runtime_factory=FakeCabinetRuntime, log=lambda event, data: logs.append((event, data)))
    try:
        req = tick_request()
        req.observation.entities += [
            building(300, "palisade_wall", [30, 0], complete=False, build_progress=0.25),
            building(310, "house", [10, 0], complete=False),
            unit(40, pos=[26, 3], order="BUILD", target_id=300, build_queue_ids=[301, 302], stuck_frames=40),
            unit(41, order="GATHER", carry_amount=6.0),
            unit(42, order="GATHER", gather_state="to_drop_off"),
            unit(43, "villager", [50, 50], team=1, order="BUILD", target_id=900),
        ]
        context = req.observation.decision_context
        context["construction_options"] = [
            {"building_def_id": "house", "builder_id": 10, "pos": [0, 24]},
            {"building_def_id": "house", "builder_id": 11, "pos": [0, 28]},
            {"building_def_id": "barracks", "builder_id": 10, "pos": [24, 0]},
        ]
        context["defense_options"] = [{"building_def_id": "palisade_wall"}]
        context["defense_plan"] = {"phase": "building", "closed": False, "missing_segments": 12, "blocked_segments": 1, "id": "p"}
        expected = construction_summary(req)
        service.tick(req)
    finally:
        service.shutdown()

    logged = next(data for event, data in logs if event == "tick")["observation_summary"]["construction"]
    assert logged == expected
    assert logged["sites"] == {"house": 2, "barracks": 1} and logged["wall_options"] == 1
    assert logged["wall_plan"] == {"phase": "building", "closed": False, "missing_segments": 12, "blocked_segments": 1}
    assert logged["unfinished"] == {"palisade_wall": 1, "house": 1}
    assert logged["builders"] == [
        {"id": 40, "order": "BUILD", "target_id": 300, "target": "palisade_wall", "queue": 2, "stuck_frames": 40, "progress": 0.25, "distance": 5.0}
    ]
    orders = logged["villager_orders"]
    assert orders["BUILD"] == 1 and orders["GATHER"] == 2
    assert logged["free_builders"] == sum(orders.values()) - 3


def test_whole_observations_are_kept_only_on_request_and_at_the_asked_pace(monkeypatch, tmp_path):
    def play(times, ages=()):
        service = CabinetService(runtime_factory=FakeCabinetRuntime)
        try:
            for seq, now in enumerate(times, 1):
                req = tick_request(seq)
                req.metadata = req.metadata.model_copy(update={"time_sec": now})
                if ages:
                    req.observation.progression = Progression(age=ages[seq - 1])
                service.tick(req)
        finally:
            service.shutdown()

    def kept(directory):
        path = directory / "observations.jsonl.gz"
        if not path.exists():
            return []
        with gzip.open(path, "rt", encoding="utf-8") as source:
            return [json.loads(line) for line in source]

    monkeypatch.setenv("AOE2_AI_LOG_DIR", str(tmp_path / "off"))
    play([0, 60, 120])
    assert kept(tmp_path / "off") == []

    monkeypatch.setenv("AOE2_AI_LOG_DIR", str(tmp_path / "on"))
    monkeypatch.setenv("AOE2_AI_SNAPSHOT_SECONDS", "60")
    play([0, 20, 59, 60, 90, 125])
    rows = kept(tmp_path / "on")
    assert [(row["sim_time"], row["observation_seq"]) for row in rows] == [(0.0, 1), (60.0, 4), (125.0, 6)]
    assert rows[0]["match_id"] == "multi-test" and rows[0]["team"] == 0 and rows[0]["session_epoch"] == "epoch-a"
    assert rows[0]["observation"]["decision_context"]["construction_options"] and rows[0]["observation"]["entities"]

    monkeypatch.setenv("AOE2_AI_LOG_DIR", str(tmp_path / "ages"))
    play([0, 10, 20, 30], ages=[0, 0, 1, 1])
    assert [row["sim_time"] for row in kept(tmp_path / "ages")] == [0.0, 20.0]

    blocked = tmp_path / "blocked"
    blocked.write_text("a file where the directory should be", encoding="utf-8")
    monkeypatch.setenv("AOE2_AI_LOG_DIR", str(blocked))
    play([0, 60])


def test_model_failure_logs_sanitized_cause_errno_and_status_without_secrets(monkeypatch):
    monkeypatch.setenv("AOE2_AI_BACKEND", "openai")

    def fail_transport(_req):
        root = ConnectionResetError(10054, "forcibly closed secret-token", None, 10054)
        core = httpcore.ReadError("secret-core-msg")
        core.__cause__ = root
        err = httpx.ReadError("url=https://generativelanguage.googleapis.com?key=TOPSECRET")
        err.__cause__ = core
        raise err

    logs: list[tuple[str, dict]] = []
    service = CabinetService(
        forward=fail_transport,
        runtime_factory=FakeCabinetRuntime,
        max_workers=1,
        log=lambda event, data: logs.append((event, data)),
    )
    try:
        service.tick(tick_request(backend="openai"))
        wait_idle(service)
        failed = next(data for event, data in logs if event == "model_failed")
        io_entry = next(data for event, data in logs if event == "llm_io")
        status = service._sessions[("multi-test", 0)].plan_status["premier"]

        assert failed["reason"] == "ReadError"
        assert failed["cause_type"] == "ConnectionResetError"
        assert failed["cause_chain"] == ["httpcore.ReadError", "ConnectionResetError"]
        assert failed["errno"] == 10054
        if getattr(ConnectionResetError(10054, "", None, 10054), "winerror", None) is not None:
            assert failed["winerror"] == 10054

        for target in (status, io_entry["output"]):
            assert target["cause_type"] == "ConnectionResetError"
            assert target["cause_chain"] == ["httpcore.ReadError", "ConnectionResetError"]
            assert target["errno"] == 10054

        serialized = json.dumps({"failed": failed, "output": io_entry["output"], "status": status})
        assert "TOPSECRET" not in serialized
        assert "secret-token" not in serialized
        assert "secret-core-msg" not in serialized
        assert "generativelanguage.googleapis.com" not in serialized
    finally:
        service.shutdown()

    def fail_http_status(_req):
        request = httpx.Request("POST", "https://generativelanguage.googleapis.com/v1beta/models/m:generateContent?key=TOPSECRET")
        response = httpx.Response(429, text="body-secret", request=request)
        raise httpx.HTTPStatusError("rate limited ?key=TOPSECRET", request=request, response=response)

    logs2: list[tuple[str, dict]] = []
    service2 = CabinetService(
        forward=fail_http_status,
        runtime_factory=FakeCabinetRuntime,
        max_workers=1,
        log=lambda event, data: logs2.append((event, data)),
    )
    try:
        service2.tick(tick_request(backend="openai"))
        wait_idle(service2)
        failed2 = next(data for event, data in logs2 if event == "model_failed")
        io_entry2 = next(data for event, data in logs2 if event == "llm_io")
        assert failed2["reason"] == "HTTPStatusError"
        assert failed2["http_status"] == 429
        assert io_entry2["output"] == {"error": "HTTPStatusError", "http_status": 429}
        serialized2 = json.dumps({"failed": failed2, "output": io_entry2["output"]})
        assert "TOPSECRET" not in serialized2
        assert "body-secret" not in serialized2
        assert "generativelanguage.googleapis.com" not in serialized2
    finally:
        service2.shutdown()

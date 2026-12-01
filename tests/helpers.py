"""Shared fixtures and fake runtimes for AI service & cabinet unit tests."""
from __future__ import annotations

import copy
import json

from brain.cabinet.runtime import CabinetRuntime
from brain.land_progression import CATALOG
from protocol.models import ChatCompletionResponse, GameEvent
from test_llm_commander import building, request, unit


def frame(tick=1, entities=None, time=None, events=(), **context):
    req = request(tick, entities=entities, **context)
    req.metadata = req.metadata.model_copy(
        update={
            "protocol_version": 3,
            "session_epoch": "test-epoch",
            "observation_seq": tick,
            "time_sec": float(time if time is not None else tick),
        }
    )
    req.events = [GameEvent.model_validate(e) for e in events]
    return req


def tune_field(runtime, role: str, **changes) -> None:
    field = runtime.field if hasattr(runtime, "field") else runtime
    state = field.roles[role]
    state.plan.update(changes)
    state.version += 1
    if role in ("commander", "combat") and "army_target" in changes:
        if field.goals["sortie_started"] is None:
            field.goals["sortie_target"] = changes["army_target"]
        field.next_sortie_target = changes["army_target"]


def army(count=6, pos=None):
    return [unit(30 + i, "militia", pos or [0, 0]) for i in range(count)]


def enemy_tc(pos=None, **kwargs):
    return building(200, "town_center", pos or [40, 40], team=1, hp=2400, max_hp=2400, **kwargs)


def issued(result, op):
    return [c for c in result["commands"] if c["op"] == op]


def accept(result, seq=1):
    return [
        {"seq": seq + i, "type": "command_result", "command_id": c["command_id"], "ok": True}
        for i, c in enumerate(result["commands"])
    ]


def long_delivery_frame(tick=1, wood=60, time=None, events=(), farm=True):
    workers = [
        unit(10 + i, order="GATHER", target_id=100, last_resource_id=100, gather_resource_type="WOOD", pos=[50, 0])
        for i in range(6)
    ]
    entities = [building(1, "town_center"), building(2, "barracks"), building(3, "mill")] + workers
    if farm:
        entities += [building(300, "farm", [12, 12], amount=300, resource_type="FOOD")]
    entities += [{"id": 100, "kind": "resource", "resource_type": "WOOD", "amount": 1000, "pos": [60, 0]}]
    req = frame(
        tick,
        entities=entities,
        time=time,
        events=events,
        construction_options=[
            {"building_def_id": "lumber_camp", "builder_id": 10, "pos": [50, 12]},
            {"building_def_id": "farm", "builder_id": 11, "pos": [24, 24]},
        ],
    )
    req.observation.economy.wood, req.observation.economy.food = wood, 20
    req.observation.decision_context["catalog"]["buildings"].append(
        {"id": "lumber_camp", **copy.deepcopy(CATALOG["buildings"]["lumber_camp"]), "available": True}
    )
    return req


def age_frame(tick, villagers, food, time, events=()):
    entities = [
        building(1, "town_center", age_upgrade_reason="resources"),
        building(3, "mill"),
        building(4, "lumber_camp"),
    ]
    req = frame(
        tick,
        entities=entities + [unit(10 + i) for i in range(villagers)],
        time=time,
        events=events,
        construction_options=[],
    )
    req.observation.economy.food = food
    req.observation.economy.pop_cap = 50
    req.observation.decision_context["catalog"]["age_upgrade"] = {
        "cost": {"food": 500},
        "buildings": ["mill", "lumber_camp"],
        "required_distinct_buildings": 2,
    }
    return req


def tick_request(seq=1, match="multi-test", team=0, epoch="epoch-a", backend="rules_compat"):
    req = request(seq)
    req.metadata = req.metadata.model_copy(
        update={
            "protocol_version": 3,
            "match_id": match,
            "team": team,
            "session_epoch": epoch,
            "observation_seq": seq,
            "backend": backend,
        }
    )
    return req


def completion(arguments='{"value":1}', finish="tool_calls"):
    raw = {
        "id": "mock",
        "choices": [
            {
                "finish_reason": finish,
                "message": {
                    "role": "assistant",
                    "tool_calls": [
                        {"type": "function", "function": {"name": "propose_plan", "arguments": arguments}}
                    ],
                },
            }
        ],
        "usage": {"prompt_tokens": 40, "completion_tokens": 10, "total_tokens": 50},
    }
    return ChatCompletionResponse.model_validate(raw), {}, raw


def wait_idle(service):
    import time

    deadline = time.monotonic() + 3
    while service._inflight_count and time.monotonic() < deadline:
        time.sleep(0.005)
    assert service._inflight_count == 0


class ControlledPool:
    def __init__(self):
        self.jobs = []

    def submit(self, fn, *args, **kwargs):
        self.jobs.append((fn, args, kwargs))

    def finish(self):
        jobs, self.jobs = self.jobs, []
        for fn, args, kwargs in jobs:
            fn(*args, **kwargs)

    def shutdown(self, wait=True, cancel_futures=False):
        pass


class FakeCabinetRuntime:
    planning_roles = ("premier",)
    test_schema = {
        "type": "object",
        "additionalProperties": False,
        "properties": {"value": {"type": "integer", "minimum": 0, "maximum": 2}},
        "required": ["value"],
    }

    def __init__(self, profile="default"):
        self.profile = profile
        self.calls = 0
        self.plans = []
        self.version = 1
        self.interval = 0.0
        self.output_tokens = 512

    def planning_interval(self, role):
        return self.interval

    def planning_brief(self, role):
        return {
            "system": f"Role prompt for {role}.",
            "context": self.planning_context(role),
            "schema": self.test_schema,
            "description": f"Plan for {role}.",
            "output_tokens": self.output_tokens,
        }

    def tick(self, req):
        self.calls += 1
        return {
            "commands": [{"command_id": f"command-{req.metadata.tick}", "op": "noop"}],
            "agent_status": {},
            "goals": {"version": self.version},
        }

    def planning_context(self, role):
        return {"goal_version": self.version, "role": role, "own_count": 4, "plan": {"value": 0}}

    def apply_plan(self, role, plan):
        self.plans.append((role, copy.deepcopy(plan)))
        return True

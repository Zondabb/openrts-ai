"""Tactical field execution engine for the cabinet AI runtime.

No network calls occur here. Drives tactical reconnaissance, combat,
economy, construction helpers and wall geometry under cabinet funding
and kernel leases."""
from __future__ import annotations

from collections import Counter, deque
from dataclasses import dataclass, field
import copy
import json
import math
import os
from typing import Any

from brain.build_placement import footprint_visible
from .kernel import FORTIFICATION_TYPES, WALL_TYPES, Kernel
from brain.land_progression import AGE_COSTS, PREREQUISITES, CATALOG
from brain.profile_loader import profile_for_id
from brain.llm_commander import LlmCommander, _DecisionFrame, _distance, _vec, RESOURCES, MILITARY_BUILDINGS, SCOUT_TYPES
from protocol.models import ChatCompletionRequest

from .combat_model import profile as combat_profile, simulate, unit_class
from .doctrine import (COMPOSITION_CLASSES, COMPOSITIONS, DOCTRINE_GUIDE, DOCTRINES, TARGET_PRIORITIES,
                       counter_scores, effects as doctrine_effects, recommend_doctrine)
from .intel import OpponentModel
from .memory_bank import derive_lessons
from .tactics import TargetPlanner, kite_goal






DEFAULT_WORKER_TARGET = 16
DEMOLITION_UNITS = {"battering_ram", "capped_ram", "siege_ram", "mangonel", "onager", "siege_onager", "bombard_cannon", "trebuchet"}
# Raid detection (world units). Hostile raiders are enemy units attacking our
# units or buildings, or already within STRIKE_RANGE of a worker (ranged:
# weapon range + 2); a passing scout is not one. Ground within RAID_REACH of a
# hostile raider (ranged: range + 6) is a raid zone: idle workers are not sent
# there and no foundation is started there. Villagers keep working through a
# raid instead of fleeing or fighting back: with chasing fixed in Godot, both
# reflexes lost far more villagers in duels than the TC and the guard save.
RAID_REACH = 12.0
STRIKE_RANGE = 5.0
HARMLESS_TO_WORKERS = {"battering_ram", "capped_ram", "siege_ram", "trebuchet"}
# A scout at least this far from every home threat keeps its mission: recalled
# from across the map it arrives after the fight, leaves the enemy unwatched,
# and an equally fast enemy scout cannot be caught anyway.
SCOUT_RECALL_RANGE = 60.0
# Saving for the next age waits while the TC is still growing the economy:
# a villager was ordered within this many seconds and the target is not met.
VILLAGER_STALL_SECONDS = 60.0
# Drop-off camp refresh thresholds and per-team limits.
CAMP_SERVED_DISTANCE = 20.0
LUMBER_REFRESH_DISTANCE = 26.0
MINING_REFRESH_DISTANCE = 24.0
MAX_LUMBER_CAMPS = 8
MAX_MINING_CAMPS = 6


def _line_distance(point, start, end) -> float:
    dx, dy = end[0] - start[0], end[1] - start[1]
    length_squared = dx * dx + dy * dy
    fraction = max(0, min(1, ((point[0] - start[0]) * dx + (point[1] - start[1]) * dy) / max(.001, length_squared)))
    return _distance(point, [start[0] + fraction * dx, start[1] + fraction * dy])


@dataclass
class RoleState:
    plan: dict
    version: int = 0
    status: str = "ready"
    reason: str = "default_policy"
    plan_source: str = "default_policy"
    model_updates: int = 0
    last_model_plan_at: float | None = None
    memory: dict = field(default_factory=dict)
    events: deque = field(default_factory=lambda: deque(maxlen=12))


def _kernel_state(name: str) -> property:
    """Arbiter state under the name the role code already uses."""
    return property(lambda self: getattr(self.kernel, name), lambda self, value: setattr(self.kernel, name, value))


class FieldEngine:
    """A session/team scoped cooperative executor. Caller serializes mutation."""

    tasks = _kernel_state("tasks")
    pending = _kernel_state("pending")
    leases = _kernel_state("leases")
    failures = _kernel_state("failures")
    frame_events = _kernel_state("reports")
    now = _kernel_state("now")

    def __init__(self, profile_id: str = "default") -> None:
        self.validator = LlmCommander(profile_id)
        # Orders, unit leases and task follow-up are arbitrated by the kernel;
        # this runtime supplies the roles and listens for what concerns them.
        self.kernel = Kernel(self.validator, self)
        target = max(2, min(24, self.validator.profile.military_attack_count))
        self.roles = {
            "commander": RoleState({"stance": "balanced", "army_target": target, "muster_timeout": 75, "strategy": "adaptive"}),
            "construction": RoleState({"military_zone": "military_front", "farm_reserve_radius": 14.0, "max_builders": 2}),
            # Keep the town center producing villagers through the Dark Age.
            # The profile's 8 stays the hard floor; the first-army food reserve,
            # the age-up TC window and the model/doctrine still bound growth.
            "economy": RoleState({"worker_target": max(DEFAULT_WORKER_TARGET, self.validator.profile.villager_target), "food_workers_ratio": .4, "reserve_wood": 100}),
            "technology": RoleState({"target_age": 3, "budget_fraction": .5, "priority": "military"}),
            "scout": RoleState({"focus": "enemy_base", "scout_count": 1, "revisit_seconds": 90}),
            "combat": RoleState({"army_target": target, "producer": "barracks", "producer_count": 1, "retreat_hp_fraction": .2,
                                 "composition": "counter", "target_priority": "army"}),
            "defense": RoleState({"policy": "balanced", "material": "auto", "max_segments": 384, "reserve_wood": 100, "gate_mode": "auto"}),
        }
        self.enemy_knowledge: dict[int, dict] = {}
        self.scout_missions: dict[int, dict] = {}
        self.visited: deque = deque(maxlen=96)
        self.last_req: ChatCompletionRequest | None = None
        self.last_tick = -1
        self.frame: _DecisionFrame | None = None
        self.build_requests: list[tuple[int, str, str]] = []
        self.demands = {r: 0.0 for r in RESOURCES}
        # Set by a runtime whose head of state has ordered the army to stay home.
        self.hold_army = False
        self.goals = {"objective": "destroy_enemy_town_center", "phase": "opening", "goal_version": 1,
                      "sortie_target": target, "sortie_started": None, "sortie_departed": None,
                      "target_id": None, "needs_siege": False, "victory_confirmed": False}
        self.debug: list[dict] = []
        self.next_sortie_target = target
        # Strategic intelligence layer: opponent model, counters, forecasts,
        # doctrine accounting and cross-match memory (planning data only).
        self.intel = OpponentModel()
        self.strategic_memory: dict = {}
        self.doctrine_ticks: Counter = Counter()
        self.counter_ranking: list[dict] = []
        self.counter_map: dict[str, float] = {}
        self.battle_forecast: dict | None = None
        self.recommended_doctrine: dict = {"strategy": "adaptive", "why": "opening"}
        self.milestones: dict = {}
        self.match_summary: dict | None = None
        self._targets = TargetPlanner()
        # Kill switch / A-B baseline: off restores the previous tactics exactly.
        self.intelligence_enabled = os.environ.get("AOE2_AI_INTELLIGENCE", "on").strip().lower() not in ("0", "off", "false")
        # Resources never move. Remember sites this team has seen so economic
        # decisions do not flicker when workers walk out of sight (see
        # _remember_resources); forgotten only when observed gone or depleted.
        self.resource_memory: dict[int, dict] = {}

    def load_strategic_memory(self, snapshot: dict) -> None:
        """Cross-match records supplied by the service; advisory data only."""
        self.strategic_memory = copy.deepcopy(snapshot) if isinstance(snapshot, dict) else {}

    @property
    def doctrine(self) -> dict:
        if not getattr(self, "intelligence_enabled", True):
            return {}
        return doctrine_effects(self.roles["commander"].plan.get("strategy", "adaptive"))

    def _intelligence(self, f: _DecisionFrame) -> None:
        """Update the opponent model, counter ranking and army forecast."""
        self._targets = TargetPlanner(f.unit_defs)  # per-frame profiles and focus-fire ledger
        for note in self.intel.update(f, self.enemy_knowledge, self.frame_events, self.now)[:4]:
            self.debug.append({"category": "MULTI_AGENT", "message": f"intel: {note}"})
        self.doctrine_ticks[self.roles["commander"].plan.get("strategy", "adaptive")] += 1
        if self.goals.get("sortie_departed") is not None:
            self.milestones.setdefault("first_sortie", round(self.now, 1))
        if f.age > self.milestones.get("age", 0):
            self.milestones["age"] = f.age
            self.milestones[f"age_{f.age}"] = round(self.now, 1)
        if not self.intelligence_enabled:
            self.counter_ranking, self.counter_map, self.battle_forecast = [], {}, None
            return
        enemy_army = self.intel.estimated_army()
        gold_known = any(e.get("kind") == "resource" and self._resource_kind(e) == "gold" and float(e.get("amount", 0)) > 0
                         for e in f.obs.entities)
        gold_weight = 1.0 if gold_known or f.budget["gold"] >= 150 else 1.8
        civ = getattr(self.validator.profile, "civ_id", None) or self.validator.profile_id
        known_civs = {c for d in f.unit_defs.values() if isinstance(d, dict) for c in d.get("civilizations", []) or []}
        candidates = [name for name, definition in f.unit_defs.items()
                      if isinstance(definition, dict) and int(definition.get("required_age", 0) or 0) <= f.age + 1
                      # Legacy map-only units (e.g. "swordsman") have no producer and can never be trained.
                      and definition.get("train_at")
                      # Never recommend another civilization's unique units.
                      and (not definition.get("civilizations") or civ not in known_civs or civ in definition["civilizations"])]
        ranking = counter_scores(candidates, enemy_army, f.unit_defs, gold_weight)
        for item in ranking:
            definition = f.unit_defs.get(item["unit"], {})
            item["available_now"] = (int(definition.get("required_age", 0) or 0) <= f.age and definition.get("unlocked", True) is not False)
            item["have_producer"] = any(b.get("def_id") == item["producer"] and b.get("is_complete") for b in f.buildings)
        self.counter_map = {item["unit"]: item["score"] for item in ranking if item["available_now"]}
        # Actionable answers first; next-age options remain visible after them.
        self.counter_ranking = sorted(ranking, key=lambda item: (not item["available_now"], -item["score"]))[:5]
        military = [u for u in f.units if unit_class(str(u.get("def_id", ""))) not in ("villager", "other")]
        own = [combat_profile(str(u.get("def_id", "")), u, f.unit_defs) for u in military]
        enemy = [combat_profile(name, catalog_units=f.unit_defs) for name, count in enemy_army.items() for _ in range(count)]
        own, enemy = [p for p in own if p], [p for p in enemy if p]
        self.battle_forecast = simulate(own, enemy).as_dict() if own and enemy else None
        self.recommended_doctrine = recommend_doctrine(self.intel.styles, self.now, len(military),
                                                       sum(enemy_army.values()), self.strategic_memory)

    def _local_forecast(self, f: _DecisionFrame, own_units: list[dict], enemy_units: list[dict],
                        own_support: list[dict] = (), enemy_support: list[dict] = ()):
        planner = self._targets
        profiles = lambda items: [p for p in (planner.profile_of(e) for e in items) if p is not None]
        # Current distance between the forces decides who must close in, and
        # whether melee is already inside a minimum-range weapon's blind spot.
        gap = min((_distance(a["pos"], b["pos"]) for a in own_units for b in enemy_units), default=None)
        return simulate(profiles(own_units), profiles(enemy_units), profiles(own_support), profiles(enemy_support), gap=gap)

    def match_report(self, f: _DecisionFrame) -> dict:
        report = self.intel.report()
        doctrine = (self.doctrine_ticks.most_common(1)[0][0] if self.doctrine_ticks
                    else self.roles["commander"].plan.get("strategy", "adaptive"))
        result = "victory" if self.goals.get("victory_confirmed") else "defeat" if self.goals.get("phase") == "defeat" else "unknown"
        summary = {"match_id": f.req.metadata.match_id, "team": f.team, "profile_id": self.validator.profile_id,
                   "result": result, "duration_sec": round(self.now, 1), "doctrine": doctrine,
                   "doctrines_used": dict(self.doctrine_ticks), "enemy_style": [s for s in report["enemy_style"] if s != "unknown"],
                   "enemy_civilization_guess": report["enemy_civilization_guess"],
                   "kill_value": report["trade_ledger"]["kill_value"], "loss_value": report["trade_ledger"]["loss_value"],
                   "first_sortie_sec": self.milestones.get("first_sortie"), "final_age": f.age,
                   "enemy_age_at_least": report["enemy_age_at_least"],
                   "failed_sorties": self.roles["combat"].memory.get("failed_sorties", 0)}
        summary["lessons"] = derive_lessons(summary)
        return summary

    @property
    def goal_version(self) -> int:
        return self.goals["goal_version"]

    def _worker_targets(self, age: int) -> tuple[int, int]:
        # Model attribution must never change the meaning of an identical plan.
        # Protect a small post-opening economy; the model still chooses growth
        # above this floor, staffing ratios and resource reserves.
        minimum = min(60, max(8, self.validator.profile.villager_target)
                      + 4 * age + (4 if self.roles["combat"].memory.get("initial_force") else 0))
        return minimum, min(60, max(minimum, self.roles["economy"].plan["worker_target"] + self.doctrine.get("worker_bonus", 0)))

    def _open_frame(self, req: ChatCompletionRequest) -> _DecisionFrame:
        """Take in one observation: tasks, enemy knowledge, resource memory, intelligence."""
        self.last_req, self.last_tick, self.now = req.model_copy(deep=True), req.metadata.tick, float(req.metadata.time_sec)
        if self.validator.profile_id == "default" and req.metadata.profile_id:
            # Standalone runtime callers may omit the constructor profile.
            # The authoritative session metadata still names the civilization.
            self.validator.profile_id = req.metadata.profile_id
            self.validator.profile = profile_for_id(req.metadata.profile_id)
        self.debug, self.build_requests = [], []
        self.demands = {r: 0.0 for r in RESOURCES}
        self.frame = f = self.kernel.begin(req)
        self._knowledge(f)
        self._remember_resources(f)
        self._intelligence(f)
        return f

    def _end_match(self) -> None:
        for role in self.roles:
            self._status(role, "complete", self.goals["phase"])
        self.kernel.end_match()

    def _close_frame(self, f: _DecisionFrame) -> dict:
        """This tick's response; then forget finished tasks and units that are gone."""
        result = {"commands": [c.model_dump(exclude_none=True) for c in f.commands],
                       "debug": self.debug + [d.model_dump() for d in f.debug][:8],
                       "goals": copy.deepcopy(self.goals)}
        self.kernel.prune(f)
        for role in self.roles.values():
            for key in ("movement", "reported_stalls", "worker_progress", "command_times", "last_attack", "recall_missions", "gather_commits"):
                if key in role.memory:
                    role.memory[key] = {uid: value for uid, value in role.memory[key].items() if uid in f.entities}
        return result

    def _status(self, role: str, status: str, reason: str) -> None:
        state = self.roles[role]
        if (state.status, state.reason) != (status, reason):
            self.debug.append({"category": "MULTI_AGENT", "message": f"{role}: {status} ({reason})"})
        state.status, state.reason = status, reason

    # KernelListener: what the arbiter observes that concerns the roles.

    def kernel_note(self, message: str) -> None:
        self.debug.append({"category": "MULTI_AGENT", "message": message})

    def report_seen(self, report: dict) -> None:
        for role in self.roles.values():
            role.events.append({k: report[k] for k in ("type", "entity_id", "command_id", "reason", "ok", "success", "progress") if k in report})

    def unit_released(self, uid: int) -> None:
        self.scout_missions.pop(uid, None)

    def unit_stalled(self, uid: int) -> None:
        self.roles["combat"].memory.setdefault("reported_stalls", {})[uid] = self.now
        self.roles["economy"].memory.setdefault("reported_stalls", {})[uid] = self.now

    def task_failed(self, task: dict, reason: str) -> None:
        uid = task["command"].get("unit_id", task["command"].get("builder_id"))
        mission = self.scout_missions.pop(uid, None)
        if mission:
            self.visited.append((tuple(mission["goal"]), self.now + 120))
        self._status(task["role"], "blocked", reason)

    def command_issued(self, role: str, op: str, args: dict) -> None:
        uids = args.get("unit_ids")
        if not isinstance(uids, list):
            uid = args.get("unit_id", args.get("builder_id"))
            uids = [uid] if uid is not None else []
        if role == "combat":
            for uid in uids:
                self.roles[role].memory.setdefault("command_times", {})[uid] = self.now
                if op in ("attack", "attack_group"):
                    self.roles[role].memory.setdefault("last_attack", {})[uid] = (args["target_id"], self.now)

    @staticmethod
    def select_box(f: _DecisionFrame, box: Any, military_only: bool = True, combat_only: bool = False) -> list[dict]:
        return f.select_box(box, military_only=military_only, combat_only=combat_only)

    @staticmethod
    def select_same_type(f: _DecisionFrame, unit_def_id: str, ref_pos: list[float] | None = None, radius: float = 36.0, combat_only: bool = False) -> list[dict]:
        return f.select_same_type(unit_def_id, ref_pos=ref_pos, radius=radius, combat_only=combat_only)

    def _knowledge(self, f: _DecisionFrame) -> None:
        previously_over = self.goals.get("match_over", False)
        victory = getattr(f.obs, "victory_conditions", {}) or f.context.get("victory_conditions", {})
        if victory.get("match_over"):
            self.goals["match_over"] = True
            self.goals["victory_confirmed"] = victory.get("winner") == f.team
            self.goals["phase"] = "victory" if self.goals["victory_confirmed"] else "defeat"
        for entity in f.obs.entities:
            if f.enemy(entity):
                self.enemy_knowledge[entity["id"]] = {"id": entity["id"], "kind": entity["kind"], "def_id": entity.get("def_id"), "pos": list(entity["pos"]), "last_seen": self.now, "visible": True,
                                                       "footprint": entity.get("footprint", CATALOG["buildings"].get(entity.get("def_id"), {}).get("footprint", [1, 1]))}
        for eid, known in list(self.enemy_knowledge.items()):
            known["visible"] = f.enemy(f.entities.get(eid, {}))
            if known["kind"] == "unit" and self.now - known["last_seen"] > 30:
                del self.enemy_knowledge[eid]
            elif known["kind"] == "building" and not known["visible"] and f.obs.placement_visibility is not None:
                if footprint_visible(tuple(known["pos"]), known["footprint"], f.obs.placement_visibility):
                    # A full current view of the original footprint confirms
                    # absence, but does not itself assert who won the match.
                    del self.enemy_knowledge[eid]
                    if self.goals["target_id"] == eid:
                        self.goals["target_id"] = None
                        self.goals["goal_version"] += 1
                    self.roles["scout"].events.append({"type": "remembered_site_confirmed_empty", "entity_id": eid})
        for report in self.frame_events:
            if report.get("type") in ("entity_died", "entity_destroyed", "building_destroyed"):
                eid = report.get("entity_id")
                self.enemy_knowledge.pop(eid, None)
                self.kernel.target_destroyed(eid)
                if self.goals["target_id"] == eid:
                    self.goals["target_id"] = None
                    self.goals["goal_version"] += 1
                    if victory.get("type") == "destroy_any_enemy_town_center":
                        self.goals.update(match_over=True, victory_confirmed=True, phase="victory")
            if report.get("type") in ("match_ended", "game_over", "victory"):
                winner = report.get("winner_team", report.get("winning_team"))
                if winner == f.team:
                    self.goals["victory_confirmed"] = True
                    self.goals["phase"] = "victory"
                    self.goals["match_over"] = True
                elif winner is not None:
                    self.goals.update(match_over=True, phase="defeat")
        # Preserve fixed-site coordinates until destruction is observed. Never
        # store hidden HP or use an old entity ID as an attackable target.
        if len(self.enemy_knowledge) > 128:
            ordered = sorted(self.enemy_knowledge, key=lambda eid: (self.enemy_knowledge[eid]["def_id"] == "town_center", self.enemy_knowledge[eid]["last_seen"]))
            for eid in ordered[:-128]:
                self.enemy_knowledge.pop(eid, None)
        if self.goals.get("match_over", False) and not previously_over:
            self.goals["goal_version"] += 1
            self.match_summary = self.match_report(f)

    def _claim(self, uid: int, role: str, emergency: bool = False) -> bool:
        return self.kernel.claim(uid, role, emergency)

    def _emit(self, f: _DecisionFrame, role: str, op: str, args: dict, emergency: bool = False) -> bool:
        return self.kernel.emit(f, role, op, args, emergency)

    def _move(self, f: _DecisionFrame, role: str, unit: dict, goal: list, force: bool = False, arrival_radius: float = 3) -> bool:
        if _distance(unit["pos"], goal) <= arrival_radius:
            return False
        current = _vec(unit.get("move_goal"))
        if not force and unit.get("order") == "MOVE" and current and _distance(current, goal) < 3:
            self._claim(unit["id"], role)
            return False
        return self._emit(f, role, "move", {"unit_id": unit["id"], "pos": goal})

    def _request_building(self, f: _DecisionFrame, name: str, priority: int, reason: str, count: int = 1) -> None:
        existing = sum(b.get("def_id") == name and (name != "farm" or not b.get("is_complete") or float(b.get("amount", 0)) > 0) for b in f.buildings)
        pending = sum(t["command"]["op"] == "place_building" and t["command"].get("building_def_id") == name for t in self.pending.values())
        if existing + pending < count and name in f.building_defs:
            previous = next((item for item in self.build_requests if item[1] == name), None)
            if previous is None:
                self.build_requests.append((priority, name, reason))
                for resource, amount in f.building_defs[name].get("cost", {}).items():
                    self.demands[resource] += amount
            elif priority > previous[0]:
                # A shared prerequisite can subsequently become an economic
                # emergency. Merge demand, but retain the stronger priority.
                self.build_requests[self.build_requests.index(previous)] = (priority, name, reason)

    def _commander(self, f: _DecisionFrame) -> None:
        enemies = [e for e in f.obs.entities if f.enemy(e)]
        threat_ids = f.context.get("army", {}).get("enemy_near_base_ids", [])
        threats = [e for e in enemies if e["id"] in threat_ids or e.get("kind") == "unit" and _distance(e["pos"], f.base) < 24]
        self.roles["commander"].memory["threat_ids"] = [e["id"] for e in threats]
        self.roles["commander"].memory["kept_scout_ids"] = [
            u["id"] for u in f.units if self.intelligence_enabled and threats
            and (u.get("def_id") in SCOUT_TYPES or u["id"] in f.scout_ids and u.get("def_id") != "villager")
            and min(_distance(u["pos"], e["pos"]) for e in threats) >= SCOUT_RECALL_RANGE]
        # Raids on outlying workers and camps are tracked separately: they call
        # nearby soldiers home but do not pause scouting or a distant sortie.
        known = {e["id"] for e in threats}
        sites = [b for b in f.buildings if b.get("def_id") not in FORTIFICATION_TYPES]
        # Only the home economy: workers near our own buildings and camps. A
        # worker far afield is left to its own raid reflex.
        workers = [u for u in f.units if u.get("def_id") == "villager"
                   and any(_distance(u["pos"], b["pos"]) <= 30 for b in sites)]
        raids = [r for r in self._raiders(f) if r["id"] not in known
                 and (any(_distance(r["pos"], w["pos"]) <= self._raid_reach(r) for w in workers)
                      or any(_distance(r["pos"], b["pos"]) <= RAID_REACH for b in sites))]
        self.roles["commander"].memory["raid_ids"] = [r["id"] for r in raids]
        if threats:
            self._status("commander", "running", "visible_base_threat")
        elif raids:
            self._status("commander", "running", "visible_economy_raid")
        else:
            self._status("commander", "running", "advance_victory_objective")
        targets = [e for e in self.enemy_knowledge.values() if e["def_id"] == "town_center"]
        if self.goals["target_id"] not in self.enemy_knowledge and targets:
            self.goals["target_id"] = min(targets, key=lambda e: _distance(f.base, e["pos"]))["id"]
            self.goals["goal_version"] += 1

    def _scout(self, f: _DecisionFrame) -> None:
        role = self.roles["scout"]
        threatened = bool(self.roles["commander"].memory.get("threat_ids"))
        kept = set(self.roles["commander"].memory.get("kept_scout_ids", []))
        if threatened and not kept:
            self._status("scout", "paused", "base_defense_preemption")
            return
        # Godot offers an idle villager as a fallback scout once the scout
        # cavalry dies. Exploring with workers starves the opening and feeds
        # them to the enemy; marching soldiers search frontiers instead.
        candidates = [u for u in f.units if u.get("def_id") in SCOUT_TYPES
                      or u["id"] in f.scout_ids and u.get("def_id") != "villager"]
        if not candidates and self.goals["sortie_departed"] is None and self.goals["target_id"] is None:
            candidates = [u for u in f.units if u.get("def_id") != "villager" and u.get("order", "NONE") in ("NONE", "MOVE")]
            # Never steal the only two soldiers needed for a timed first sortie.
            if len(candidates) <= max(2, self.goals["sortie_target"]):
                candidates = []
        if threatened:
            # Only scouts far from the threat keep scouting; nearby ones defend.
            candidates = [u for u in candidates if u["id"] in kept]
        active_ids = {u["id"] for u in candidates}
        self.scout_missions = {uid: m for uid, m in self.scout_missions.items() if uid in active_ids}
        scouting = f.context.get("scouting", {})
        frontiers = [x for x in scouting.get("frontiers", []) if isinstance(x, dict) and _vec(x.get("pos"))]
        probes = [x for x in scouting.get("probes", []) if isinstance(x, dict) and _vec(x.get("pos"))]
        for unit in candidates[:role.plan["scout_count"]]:
            uid = unit["id"]
            if not self._claim(uid, "scout"):
                continue
            mission = self.scout_missions.get(uid)
            if mission:
                dist = _distance(unit["pos"], mission["goal"])
                if dist < mission["best_distance"] - 1:
                    mission["best_distance"], mission["last_progress"] = dist, self.now
                if dist > 3 and self.now - mission["last_progress"] < 12:
                    self._move(f, "scout", unit, mission["goal"])
                    continue
                self.visited.append((tuple(mission["goal"]), self.now + (90 if dist <= 3 else 120)))
                self.scout_missions.pop(uid, None)
                route = role.memory.get("route_requested")
                if dist <= 3 and route and _distance(route, mission["goal"]) < 3:
                    role.memory.pop("route_requested", None)
            remembered = [e["pos"] for e in self.enemy_knowledge.values() if e["kind"] == "building" and not e["visible"] and self.now - e["last_seen"] >= role.plan["revisit_seconds"]]
            route = _vec(role.memory.get("route_requested"))
            choices = ([route] if route else []) + remembered + [x["pos"] for x in (frontiers if role.plan["focus"] == "resources" else probes + frontiers)]
            occupied = [m["goal"] for sid, m in self.scout_missions.items() if sid != uid]
            choices = [p for p in choices if _distance(p, unit["pos"]) > 3 and all(_distance(p, old) >= 4 or deadline <= self.now for old, deadline in self.visited)
                       and all(_distance(p, other) >= 6 for other in occupied)]
            if not choices:
                self._status("scout", "blocked", "no_unvisited_reachable_frontier")
                continue
            if route and route in choices:
                choices = [route]
            anchor = self.enemy_knowledge.get(self.goals["target_id"], {}).get("pos") if role.plan["focus"] == "attack_route" else None
            if role.plan["focus"] != "resources":
                # Probe waypoints are strategic search missions. Comparing
                # their distance with nearby frontier cells causes endless
                # local circling and never reaches the opposite map sector.
                strategic = [p for p in choices if p == route or p in remembered or any(_distance(p, x["pos"]) < .1 for x in probes)]
                if strategic:
                    choices = strategic
                anchor = anchor or self.validator._search_anchor(f, unit["pos"])
            goal = min(choices, key=lambda p: _distance(p, anchor or unit["pos"]) + .1 * _distance(p, unit["pos"]))
            if self._move(f, "scout", unit, goal):
                self.scout_missions[uid] = {"goal": list(goal), "best_distance": _distance(unit["pos"], goal), "last_progress": self.now}
                self._status("scout", "running", "exploring_observed_frontier")

    @staticmethod
    def _demolition(unit: dict) -> bool:
        return unit.get("def_id") in DEMOLITION_UNITS or unit.get("combat", {}).get("role") == "siege"

    @staticmethod
    def _attack_range(f: _DecisionFrame, unit: dict) -> float:
        definition = f.unit_defs.get(unit.get("def_id"), CATALOG["units"].get(unit.get("def_id"), {}))
        return max(1, float(unit.get("combat", {}).get("range", definition.get("attack_range", 1))))

    def _unit_strength(self, f: _DecisionFrame, unit: dict) -> float:
        definition = f.unit_defs.get(unit.get("def_id"), CATALOG["units"].get(unit.get("def_id"), {}))
        # Building damage is not escort strength: a trebuchet cannot substitute
        # for a hundred soldiers when deciding whether to approach defenders.
        attack = min(8, float(definition.get("attack", 4))) if self._demolition(unit) else float(definition.get("attack", 4))
        return float(unit.get("hp", 0)) / max(1, float(unit.get("max_hp", 1))) * max(1, attack)

    def _force_counts(self, f: _DecisionFrame) -> Counter:
        counts = Counter(u.get("def_id") for u in f.units)
        for building in f.buildings:
            queue = Counter(item if isinstance(item, str) else item.get("unit_def_id", item.get("def_id"))
                            for item in building.get("train_queue", []) if isinstance(item, (str, dict)))
            pending = Counter(t["command"]["unit_def_id"] for t in self.pending.values()
                              if t["command"]["op"] == "train" and t["command"]["building_id"] == building["id"])
            # A receipt and the authoritative queue may describe the same job.
            counts.update(queue | pending)
        return counts

    def _siege_target(self, f: _DecisionFrame) -> int:
        if not self.goals["needs_siege"]:
            return 0
        escorts = sum(u.get("def_id") != "villager" and u.get("def_id") not in SCOUT_TYPES and not self._demolition(u)
                      and float(f.unit_defs.get(u.get("def_id"), CATALOG["units"].get(u.get("def_id"), {})).get("attack", 0)) > 0 for u in f.units)
        return min(4, max(2, math.ceil(escorts / 6))) if escorts >= 2 else 1

    @staticmethod
    def _target_edge(origin: list, target: dict) -> list:
        footprint = target.get("footprint", [0, 0]) if target.get("kind") == "building" else [0, 0]
        return [target["pos"][i] + max(-footprint[i] * .5, min(footprint[i] * .5, origin[i] - target["pos"][i])) for i in (0, 1)]

    def _friendly_blast_risk(self, f: _DecisionFrame, unit: dict, target: dict) -> bool:
        definition = f.unit_defs.get(unit.get("def_id"), {})
        combat = unit.get("combat", {})
        radius = float(combat.get("projectile_splash_radius", definition.get("projectile_splash_radius", 0)))
        if radius <= 0 or not combat.get("projectile_friendly_fire", definition.get("projectile_friendly_fire", False)):
            return False
        impact = self._target_edge(unit["pos"], target)
        # Include friendly buildings and loaded villagers, not just escorts.
        return any(e["id"] != unit["id"] and _distance(self._target_edge(impact, e), impact) <= radius + .5
                   for e in f.units + f.buildings)

    def _blocking_wall(self, f: _DecisionFrame, unit: dict, objective: dict | None) -> dict | None:
        if not objective or not objective.get("pos"):
            return None
        origin, goal = unit["pos"], self._target_edge(unit["pos"], objective)
        dx, dy = goal[0] - origin[0], goal[1] - origin[1]
        distance2 = dx * dx + dy * dy
        if distance2 <= 1:
            return None
        # Ranged siege can fire over a wall already inside its weapon range.
        if self._attack_range(f, unit) > 1.5 and math.sqrt(distance2) <= self._attack_range(f, unit):
            return None
        walls = []
        for enemy in f.obs.entities:
            if (not f.enemy(enemy) or enemy.get("def_id") not in FORTIFICATION_TYPES
                    or enemy.get("blocks_movement") is False or enemy.get("gate_open") is True):
                continue
            footprint = enemy.get("footprint", [1, 1])
            start, end = 0.0, 1.0
            for axis, delta in enumerate((dx, dy)):
                half = float(footprint[axis]) * .5 + .4
                lower, upper = enemy["pos"][axis] - half, enemy["pos"][axis] + half
                if abs(delta) < .0001:
                    if not lower <= origin[axis] <= upper:
                        end = -1
                        break
                else:
                    entry, exit = sorted(((lower - origin[axis]) / delta, (upper - origin[axis]) / delta))
                    start, end = max(start, entry), min(end, exit)
            if start <= end and 0 < end and start < 1:
                walls.append((start, enemy))
        return min(walls, key=lambda item: item[0])[1] if walls else None

    def _refresh_breach(self, f: _DecisionFrame, army: list[dict], objective: dict) -> None:
        role = self.roles["combat"]
        breach = role.memory.get("breach")
        if not objective or breach and breach["objective_id"] != objective["id"]:
            role.memory.pop("breach", None)
            breach = None
        if not objective:
            return
        if breach:
            current = f.entities.get(breach["id"])
            if current and f.enemy(current):
                # Gates can become passable without being destroyed. Release
                # a shared gate target on opening, and restore it if it closes.
                breach["opened"] = current.get("gate_open") is True or current.get("blocks_movement") is False
            if breach["id"] not in self.enemy_knowledge:
                # Clear the neighboring one-tile sections too. A single tile
                # gap may be narrower than siege/path-grid clearance.
                adjacent = [e for e in f.obs.entities if f.enemy(e) and e.get("def_id") in FORTIFICATION_TYPES
                            and e.get("blocks_movement") is not False and not e.get("gate_open")
                            and _distance(e["pos"], breach["pos"]) <= 2.6]
                if adjacent:
                    breach["id"] = min(adjacent, key=lambda e: _distance(e["pos"], breach["pos"]))["id"]
                    breach["opened"] = False
                else:
                    breach["opened"] = True
            return
        leading = sorted(army, key=lambda u: (not self._demolition(u), _distance(u["pos"], objective["pos"])))
        for unit in leading:
            wall = self._blocking_wall(f, unit, objective)
            if wall:
                role.memory["breach"] = {"id": wall["id"], "pos": list(wall["pos"]), "objective_id": objective["id"], "opened": False}
                return

    def _breach_waypoint(self, unit: dict, objective: dict) -> list | None:
        breach = self.roles["combat"].memory.get("breach", {})
        if not breach.get("opened") or not objective:
            return None
        gap = breach["pos"]
        delta = [objective["pos"][i] - gap[i] for i in (0, 1)]
        length = max(.001, math.hypot(*delta))
        direction = [v / length for v in delta]
        along = sum((unit["pos"][i] - gap[i]) * direction[i] for i in (0, 1))
        if along >= 3:
            return None
        lateral = abs((unit["pos"][0] - gap[0]) * direction[1] - (unit["pos"][1] - gap[1]) * direction[0])
        # Align on the outside before crossing. Arrival and switching thresholds
        # must overlap, otherwise the generic 3-unit MOVE tolerance can strand
        # reinforcements just short of the entry waypoint forever.
        offset = -4 if along < -6 or along < -2 and lateral > 1 else 6
        return [gap[i] + direction[i] * offset for i in (0, 1)]

    def _offensive_target(self, f: _DecisionFrame, unit: dict, visible_tc: dict | None, known: dict, army: list[dict]) -> dict | None:
        enemies = [e for e in f.obs.entities if f.enemy(e)]
        siege = self._demolition(unit)
        wall = self._blocking_wall(f, unit, visible_tc or known)
        breach = self.roles["combat"].memory.get("breach", {})
        shared_wall = f.entities.get(breach.get("id"))
        if shared_wall and (shared_wall.get("gate_open") is True or shared_wall.get("blocks_movement") is False):
            shared_wall = None
        if shared_wall and f.enemy(shared_wall) and known:
            before_gap = sum((unit["pos"][i] - breach["pos"][i]) * (known["pos"][i] - breach["pos"][i]) for i in (0, 1)) < 0
            can_shoot_objective = self._attack_range(f, unit) > 1.5 and _distance(unit["pos"], self._target_edge(unit["pos"], known)) <= self._attack_range(f, unit)
            if wall or before_gap and not can_shoot_objective:
                wall = shared_wall
        if siege:
            if wall:
                return wall
            if visible_tc:
                return visible_tc
            buildings = [e for e in enemies if e.get("kind") == "building" and _distance(unit["pos"], e["pos"]) < 32]
            return min(buildings, key=lambda e: (e.get("def_id") not in MILITARY_BUILDINGS, _distance(unit["pos"], e["pos"])), default=None)
        escorts = [u for u in army if self._demolition(u) and _distance(unit["pos"], u["pos"]) < 24]
        soldiers = [e for e in enemies if e.get("kind") == "unit" and e.get("def_id") != "villager"
                    and (_distance(unit["pos"], e["pos"]) < 14 or any(_distance(e["pos"], ally["pos"]) < 10 for ally in escorts))]
        villagers = [e for e in enemies if e.get("kind") == "unit" and e.get("def_id") == "villager"
                     and _distance(unit["pos"], e["pos"]) < 26
                     and (not known or _distance(e["pos"], known["pos"]) < 36)]
        priority = self.roles["combat"].plan.get("target_priority", "army")
        raid = priority == "economy" or bool(self.doctrine.get("raid_economy"))
        pressing = [e for e in soldiers if _distance(unit["pos"], e["pos"]) < 6]
        if raid and villagers:
            candidates = pressing or villagers
        elif priority == "buildings":
            candidates = pressing
        else:
            candidates = soldiers or villagers
        if candidates and not self.intelligence_enabled:
            current = next((e for e in candidates if e["id"] == unit.get("target_id") and unit.get("order") == "ATTACK"), None)
            nearest = min(candidates, key=lambda e: _distance(unit["pos"], e["pos"]))
            chosen = current if current and _distance(unit["pos"], current["pos"]) <= _distance(unit["pos"], nearest["pos"]) + 6 else nearest
        elif candidates:
            # Focus fire: dangerous/valuable targets that die quickly, spread
            # across attackers to avoid overkill; the current target is sticky.
            chosen = self._targets.choose(unit, candidates, raid, current=getattr(self, "_recent_targets", {}).get(unit["id"])) \
                or min(candidates, key=lambda e: _distance(unit["pos"], e["pos"]))
        if candidates:
            # Do not repeatedly walk melee soldiers into a closed wall to raid
            # a visible farmer behind it. Breach the actual approach first.
            obstruction = self._blocking_wall(f, unit, chosen)
            return (shared_wall if shared_wall and f.enemy(shared_wall) else obstruction) if obstruction else chosen
        if wall:
            return wall
        if visible_tc:
            return visible_tc
        return min((e for e in enemies if e.get("kind") == "building" and _distance(unit["pos"], e["pos"]) < 16),
                   key=lambda e: _distance(unit["pos"], e["pos"]), default=None)

    def _combat(self, f: _DecisionFrame) -> None:
        role = self.roles["combat"]
        self._status("combat", "running", self.goals["phase"])
        threats = [f.entities[eid] for eid in self.roles["commander"].memory.get("threat_ids", []) if eid in f.entities]
        kept = set(self.roles["commander"].memory.get("kept_scout_ids", []))
        army = [u for u in f.units if u.get("def_id") != "villager" and float(CATALOG["units"].get(u.get("def_id"), {}).get("attack", 1)) > 0
                and (u["id"] not in self.scout_missions or threats and u["id"] not in kept)]
        ready = [u for u in army if float(u.get("hp", 0)) >= .4 * float(u.get("max_hp", 1))]
        if ready and self.goals["sortie_started"] is None:
            self.goals["sortie_started"] = self.now
            self.goals["phase"] = "muster"
        elapsed = self.now - (self.goals["sortie_started"] if self.goals["sortie_started"] is not None else self.now)
        timeout = self.roles["commander"].plan["muster_timeout"]
        stance = self.roles["commander"].plan["stance"]
        doctrine = self.doctrine
        if doctrine.get("defend_stance") and stance == "balanced":
            stance = "defend"
        if stance == "pressure":
            timeout = min(timeout, 40)
        elif stance == "defend":
            timeout = min(120, timeout + 30)
        if "muster_cap" in doctrine:
            timeout = min(timeout, doctrine["muster_cap"])
        if "muster_floor" in doctrine:
            timeout = max(timeout, doctrine["muster_floor"])
        sortie_target = max(doctrine.get("sortie_floor", 0), min(doctrine.get("sortie_cap", 150), self.goals["sortie_target"]))
        objective = self.enemy_knowledge.get(self.goals["target_id"], {})
        enemies_at_objective = [e for e in f.obs.entities if f.enemy(e) and e.get("kind") == "unit" and objective and _distance(e["pos"], objective["pos"]) < 24]
        unsafe = sum(self._unit_strength(f, e) for e in enemies_at_objective) > sum(self._unit_strength(f, u) for u in ready) * 1.5
        if self.intelligence_enabled and not unsafe and ready and len(enemies_at_objective) >= 2:
            # Raw attack x health misjudges armour, range and class bonuses.
            # Do not march into a fight the real damage rules say is hopeless.
            unsafe = self._local_forecast(f, ready, enemies_at_objective).decisive_loss
        minimum_timed_force = 4 if objective else 2
        defense_window = stance == "defend" and elapsed < min(30, timeout)
        if self.goals["sortie_departed"] is None and not unsafe and not defense_window and not self.hold_army and (len(ready) >= sortie_target or elapsed >= timeout and len(ready) >= minimum_timed_force):
            self.goals["sortie_departed"] = self.now
            self.goals["phase"] = "march"
            role.memory["initial_force"] = [u["id"] for u in ready]
            role.memory["sortie_ids"] = [u["id"] for u in ready]
        elif unsafe and self.goals["sortie_departed"] is None:
            self._status("combat", "blocked", "observed_defenders_require_reinforcements")
        departed_ids = set(role.memory.get("sortie_ids", []))
        survivors = departed_ids & {u["id"] for u in army}
        heavy_losses = len(departed_ids) >= 4 and len(survivors) <= len(departed_ids) // 3 and len(ready) < minimum_timed_force
        if self.goals["sortie_departed"] is not None and (not army or heavy_losses and not threats):
            if objective:
                self.goals["needs_siege"] = True
                role.memory["failed_sorties"] = role.memory.get("failed_sorties", 0) + 1
            self.goals.update(sortie_departed=None, sortie_started=None, phase="rebuild", sortie_target=self.next_sortie_target)
            role.memory.pop("sortie_ids", None)
            role.memory.pop("damage", None)
            role.memory.pop("damage_window", None)
        if elapsed >= timeout and self.goals["sortie_departed"] is None and len(ready) < minimum_timed_force and not unsafe:
            self.goals["phase"] = "rebuild"
            self._status("combat", "blocked", "insufficient_ready_force_rebuild_support")
        rally = _vec(f.context.get("army", {}).get("rally_point")) or f.base
        target = f.entities.get(self.goals["target_id"], {})
        visible_tc = target if f.enemy(target) else None
        known = self.enemy_knowledge.get(self.goals["target_id"], {})
        self._refresh_breach(f, army, known)
        enemy_buildings = [e for e in self.enemy_knowledge.values() if e.get("kind") == "building"]
        if enemy_buildings and (f.age >= 2 or not f.progression_enabled) or any(self._blocking_wall(f, u, known) for u in ready):
            self.goals["needs_siege"] = True
        goal = known.get("pos")
        if not goal:
            options = [e.get("pos") for e in f.context.get("scouting", {}).get("frontiers", []) if _vec(e.get("pos"))]
            anchor = self.validator._search_anchor(f, army[0]["pos"] if army else f.base)
            goal = min(options, key=lambda p: _distance(p, anchor), default=anchor)
        at_objective = visible_tc and any(_distance(u["pos"], visible_tc["pos"]) <= 20 for u in army)
        if at_objective and self.goals["sortie_departed"] is not None:
            hp = float(visible_tc.get("hp", 0))
            damage = role.memory.get("damage")
            if not damage or damage["id"] != visible_tc["id"] or hp < damage["hp"] - .1:
                role.memory["damage"] = {"id": visible_tc["id"], "hp": hp, "last_progress": self.now}
            elif self.now - damage["last_progress"] >= 35:
                self.goals["needs_siege"] = True
                self._status("combat", "blocked", "town_center_damage_stalled_request_siege")
            sample = role.memory.get("damage_window")
            if not sample or sample["id"] != visible_tc["id"]:
                role.memory["damage_window"] = {"id": visible_tc["id"], "hp": hp, "time": self.now}
            elif self.now - sample["time"] >= 45:
                if sample["hp"] - hp < max(50, float(visible_tc.get("max_hp", hp)) * .04):
                    self.goals["needs_siege"] = True
                    self._status("combat", "blocked", "town_center_damage_too_slow_request_siege")
                role.memory["damage_window"] = {"id": visible_tc["id"], "hp": hp, "time": self.now}
        elif "damage" in role.memory:
            # Travel and lost sight do not count as a failed damage interval.
            role.memory.pop("damage", None)
            role.memory.pop("damage_window", None)
        if army and self.goals["sortie_departed"] is not None and not threats:
            health = sum(float(u.get("hp", 0)) for u in army) / max(1, sum(float(u.get("max_hp", 1)) for u in army))
            if health < role.plan["retreat_hp_fraction"]:
                self.goals["phase"] = "retreat"
                role.memory["retreat_until"] = self.now + 20
        if (self.intelligence_enabled and army and self.goals["sortie_departed"] is not None and not threats
                and role.memory.get("retreat_until", 0) <= self.now and self._should_disengage(f, army, visible_tc)):
            # Fall back to the rally point under our TC instead of feeding the
            # whole force into a fight the damage model says is already lost.
            self.goals["phase"] = "retreat"
            role.memory["retreat_until"] = self.now + 20
            role.memory["disengaged_at"] = self.now
            role.memory["disengagements"] = role.memory.get("disengagements", 0) + 1
            self.debug.append({"category": "MULTI_AGENT", "message": f"combat: disengage_losing_fight {role.memory.get('last_forecast')}"})
        retreat = role.memory.get("retreat_until", 0) > self.now
        if not retreat and self.goals["phase"] == "retreat":
            self.goals.update(sortie_departed=None, sortie_started=None, phase="rebuild", sortie_target=self.next_sortie_target)
        # Return only enough nearby escorts for the observed raid. A single
        # enemy scout must not recall rams already demolishing the enemy TC.
        # Raiders on outlying workers count as home threats for the guard, but a
        # sortie more than 60 away keeps its objective; the TC covers workers.
        raids = [f.entities[eid] for eid in self.roles["commander"].memory.get("raid_ids", []) if eid in f.entities]
        home = threats + raids
        defenders = set()
        if home:
            near = lambda u: min(_distance(u["pos"], e["pos"]) for e in home)
            away = lambda u: self.goals["sortie_departed"] is not None and u["id"] in departed_ids and near(u) >= 60
            pool = sorted((u for u in army if not self._demolition(u) and (threats or not away(u))), key=near)
            needed = sum(self._unit_strength(f, e) for e in home) * 1.5
            guarded = 0.0
            for unit in pool:
                defenders.add(unit["id"])
                guarded += self._unit_strength(f, unit)
                if guarded >= needed and len(defenders) >= min(2, len(pool)):
                    break
            chosen_defenders = [u for u in army if u["id"] in defenders]
            covering_tcs = [b for b in f.buildings if b.get("def_id") == "town_center" and b.get("is_complete")
                            and any(_distance(b["pos"], e["pos"]) <= 26 for e in home)]
            if threats:
                if self.intelligence_enabled and chosen_defenders and self._local_forecast(f, chosen_defenders, threats, own_support=covering_tcs).winner == "enemy":
                    # The minimum guard would lose even with TC fire: commit every
                    # nearby soldier rather than defending piecemeal.
                    defenders.update(u["id"] for u in army if not self._demolition(u) and _distance(u["pos"], f.base) < 45)
            elif chosen_defenders and self._local_forecast(f, chosen_defenders, raids, own_support=covering_tcs).winner == "enemy":
                committed = [u for u in pool if _distance(u["pos"], f.base) < 45 or near(u) < 45]
                if self._local_forecast(f, committed, raids, own_support=covering_tcs).decisive_loss:
                    # Even everyone nearby loses in the open: hold at the rally
                    # point under the TC.
                    defenders.clear()
                else:
                    defenders.update(u["id"] for u in committed)
        role.memory["defender_ids"] = sorted(defenders)
        role.memory["siege_target"] = self._siege_target(f)
        command_times = role.memory.get("command_times", {})
        enemy_units = [e for e in f.obs.entities if f.enemy(e) and e.get("kind") == "unit"]
        kites = 0
        caps = getattr(f.obs, "capabilities", None) or {}
        auto_aggro = bool(caps.get("unit_auto_aggro"))
        batch_capable = bool(caps.get("batch_unit_commands"))
        rally_radius = max(3.0, min(10.0, 2.5 + math.sqrt(max(1, len(army))) * 1.4)) if (auto_aggro or batch_capable) and len(army) > 1 else 3.0
        batched_attacks: dict[int, tuple[list[int], bool]] = {}
        batched_moves: dict[tuple[float, float], tuple[list[float], list[int], bool]] = {}
        # Credit every ongoing attack first so allocation is stable across frames;
        # a unit that just kited (order MOVE) keeps its last target for 8 s.
        self._recent_targets = {uid: target for uid, (target, at) in role.memory.get("last_attack", {}).items()
                                if self.now - at <= 8}
        self._targets.seed(army, f.entities, self._recent_targets)
        # Respond to raids first, then rotate the oldest dispatched actors.
        # A bounded tactical share must not repeatedly serve the same first
        # soldiers while reinforcements never receive an order.
        for unit in sorted(army, key=lambda u: (u["id"] not in defenders, command_times.get(u["id"], -math.inf))):
            uid = unit["id"]
            defending = uid in defenders
            if not self._claim(uid, "combat", emergency=defending):
                continue
            if defending:
                protected = {b["id"] for b in f.buildings if b.get("def_id") == "town_center"}
                protected.update(u["id"] for u in f.units if u.get("def_id") == "villager")
                chosen = min(home, key=lambda e: (e.get("target_id") not in protected, _distance(unit["pos"], e["pos"])))
            elif retreat or self.goals["sortie_departed"] is None:
                if auto_aggro and not retreat:
                    engaged = unit.get("order") == "ATTACK" and f.enemy(f.entities.get(unit.get("target_id"), {}))
                    nearby_hostile = any(_distance(unit["pos"], e["pos"]) <= 18 for e in enemy_units)
                    if engaged or nearby_hostile:
                        continue
                if batch_capable:
                    if _distance(unit["pos"], rally) > rally_radius:
                        current_goal = _vec(unit.get("move_goal"))
                        if unit.get("order") != "MOVE" or not current_goal or _distance(current_goal, rally) >= 3:
                            key_pos = (round(float(rally[0]), 2), round(float(rally[1]), 2))
                            entry = batched_moves.setdefault(key_pos, (list(rally), [], False))
                            entry[1].append(uid)
                else:
                    self._move(f, "combat", unit, rally, arrival_radius=rally_radius)
                continue
            else:
                chosen = self._offensive_target(f, unit, visible_tc, known, army)
                waypoint = self._breach_waypoint(unit, known)
                if waypoint and (chosen is None or chosen.get("kind") == "building"):
                    self._move(f, "combat", unit, waypoint, arrival_radius=1)
                    continue
                if chosen is None:
                    # An unsupported ram does not chase infantry; if its base
                    # is under attack and no assault is active, shelter it.
                    if threats and self._demolition(unit) and _distance(unit["pos"], f.base) < 30:
                        if batch_capable:
                            if _distance(unit["pos"], rally) > rally_radius:
                                current_goal = _vec(unit.get("move_goal"))
                                if unit.get("order") != "MOVE" or not current_goal or _distance(current_goal, rally) >= 3:
                                    key_pos = (round(float(rally[0]), 2), round(float(rally[1]), 2))
                                    batched_moves.setdefault(key_pos, (list(rally), [], False))[1].append(uid)
                        else:
                            self._move(f, "combat", unit, rally, arrival_radius=rally_radius)
                        continue
            if chosen:
                if self._friendly_blast_risk(f, unit, chosen):
                    # Stop an ongoing volley as well as rejecting new shots.
                    # Already launched projectiles still obey game mechanics.
                    if unit.get("order") == "ATTACK":
                        self._emit(f, "combat", "stop", {"unit_id": uid})
                    continue
                self.goals["phase"] = "defend" if defending else "siege" if chosen.get("kind") == "building" else "engage"
                if self.intelligence_enabled and kites < 6:
                    # Ranged units step out of melee they cannot shoot (minimum
                    # range) or can outpace; the attack resumes next frame.
                    nearby = [(e, self._targets.profile_of(e)) for e in enemy_units if _distance(e["pos"], unit["pos"]) < 6]
                    step = kite_goal(unit, self._targets.profile_of(unit), nearby, f.obs.map_bounds)
                    if step and self._emit(f, "combat", "move", {"unit_id": uid, "pos": step}, emergency=defending):
                        kites += 1
                        continue
                attack_range = self._attack_range(f, unit)
                if not defending and _distance(unit["pos"], chosen["pos"]) > attack_range + 3 and self._recover_approach(f, unit, chosen["pos"]):
                    continue
                if unit.get("order") != "ATTACK" or unit.get("target_id") != chosen["id"]:
                    if batch_capable:
                        entry = batched_attacks.get(chosen["id"])
                        if entry is None:
                            batched_attacks[chosen["id"]] = ([uid], defending)
                        else:
                            entry[0].append(uid)
                            if defending and not entry[1]:
                                batched_attacks[chosen["id"]] = (entry[0], True)
                    else:
                        self._emit(f, "combat", "attack", {"unit_id": uid, "target_id": chosen["id"]}, emergency=defending)
            else:
                self.goals["phase"] = "march"
                if not self._recover_approach(f, unit, goal):
                    if batch_capable:
                        if _distance(unit["pos"], goal) > 3:
                            current_goal = _vec(unit.get("move_goal"))
                            if unit.get("order") != "MOVE" or not current_goal or _distance(current_goal, goal) >= 3:
                                key_pos = (round(float(goal[0]), 2), round(float(goal[1]), 2))
                                batched_moves.setdefault(key_pos, (list(goal), [], False))[1].append(uid)
                    else:
                        self._move(f, "combat", unit, goal)
        if batch_capable:
            for tid, (uids, is_defending) in batched_attacks.items():
                for start in range(0, len(uids), 64):
                    chunk = uids[start:start + 64]
                    if len(chunk) > 1:
                        self._emit(f, "combat", "attack_group", {"unit_ids": chunk, "target_id": tid}, emergency=is_defending)
                    else:
                        self._emit(f, "combat", "attack", {"unit_id": chunk[0], "target_id": tid}, emergency=is_defending)
            for goal_pos, uids, is_defending in batched_moves.values():
                for start in range(0, len(uids), 64):
                    chunk = uids[start:start + 64]
                    if len(chunk) > 1:
                        self._emit(f, "combat", "move_group", {"unit_ids": chunk, "pos": goal_pos, "formation": "line"}, emergency=is_defending)
                    else:
                        self._emit(f, "combat", "move", {"unit_id": chunk[0], "pos": goal_pos}, emergency=is_defending)
        self._request_building(f, "barracks", 110 if f.pop_cap - f.pop_used > 0 else 95, "opening_military_capacity")
        self._request_building(f, role.plan["producer"], 60, "military_plan_capacity", role.plan["producer_count"])
        composition_producer = self._composition_producer(f)
        if composition_producer and composition_producer != role.plan["producer"]:
            self._request_building(f, composition_producer, 61, "counter_unit_capacity")
        if self.doctrine.get("siege_with_sortie") and f.age >= 2:
            self.goals["needs_siege"] = True
        if self.goals["needs_siege"] or f.age >= 2 and known:
            # Workshop sites are absent while its blacksmith dependency is
            # missing. Expand catalog dependencies before asking for the site.
            visited = set()
            def infrastructure(name):
                if name in visited or name not in f.building_defs:
                    return
                visited.add(name)
                definition = f.building_defs[name]
                for dependency in definition.get("required_buildings", definition.get("prerequisites", [])):
                    if isinstance(dependency, str):
                        infrastructure(dependency)
                self._request_building(f, name, 107, "siege_infrastructure")
            infrastructure("siege_workshop")
        if role.reason not in ("town_center_damage_stalled_request_siege", "town_center_damage_too_slow_request_siege", "route_stalled_reposition_and_scout", "observed_defenders_require_reinforcements", "insufficient_ready_force_rebuild_support"):
            self._status("combat", "running", self.goals["phase"])

    def _should_disengage(self, f: _DecisionFrame, army: list[dict], visible_tc: dict | None) -> bool:
        role = self.roles["combat"]
        if self.now - role.memory.get("disengaged_at", -math.inf) < 45:
            return False
        field = [u for u in army if _distance(u["pos"], f.base) > 30]
        if len(field) < 2:
            return False
        center = [sum(u["pos"][i] for u in field) / len(field) for i in (0, 1)]
        enemies = [e for e in f.obs.entities if f.enemy(e) and e.get("kind") == "unit"
                   and unit_class(str(e.get("def_id", ""))) != "villager" and _distance(e["pos"], center) < 18]
        if len(enemies) < 2:
            return False
        if visible_tc and float(visible_tc.get("hp", 1)) < .3 * float(visible_tc.get("max_hp", 1)) and any(
                self._demolition(u) and _distance(u["pos"], visible_tc["pos"]) < 14 for u in field):
            return False  # Finish a nearly destroyed objective.
        towers = [e for e in f.obs.entities if f.enemy(e) and e.get("kind") == "building" and _distance(e["pos"], center) < 26
                  and getattr(self._targets.profile_of(e), "attack", 0) > 0]
        own = [u for u in field if _distance(u["pos"], center) < 22]
        forecast = self._local_forecast(f, own, enemies, enemy_support=towers)
        role.memory["last_forecast"] = forecast.as_dict()
        return forecast.decisive_loss

    def _composition_producer(self, f: _DecisionFrame) -> str | None:
        """Production building that trains the planned or best counter unit."""
        if not any(b.get("def_id") in MILITARY_BUILDINGS and b.get("is_complete") for b in f.buildings):
            return None  # The opening barracks request always comes first.
        composition = self.roles["combat"].plan.get("composition", "counter")
        if composition == "counter":
            best = next((item for item in self.counter_ranking if item.get("available_now")), None)
            name = best["producer"] if best and best["score"] >= .1 else None
        else:
            name = {"infantry": "barracks", "archers": "archery_range", "cavalry": "stable", "knights": "stable"}.get(composition)
        return name if name in ("barracks", "archery_range", "stable") and name in f.building_defs else None

    def _recover_approach(self, f: _DecisionFrame, unit: dict, goal: list) -> bool:
        """Retain a detour until arrival/timeout; never overwrite it next tick."""
        role = self.roles["combat"]
        tracking = role.memory.setdefault("movement", {})
        uid, distance = unit["id"], _distance(unit["pos"], goal)
        old = tracking.get(uid)
        if not old or _distance(old["goal"], goal) > 4:
            tracking[uid] = old = {"goal": list(goal), "best_distance": distance, "last_progress": self.now, "attempt": 0}
        if old.get("detour"):
            if _distance(unit["pos"], old["detour"]) > 3 and self.now < old["detour_until"]:
                self._move(f, "combat", unit, old["detour"])
                return True
            old.pop("detour", None)
            old["last_progress"] = self.now
        if distance < old["best_distance"] - 1:
            old["best_distance"], old["last_progress"], old["attempt"] = distance, self.now, 0
        reported = role.memory.get("reported_stalls", {}).get(uid, -100)
        if self.now - old["last_progress"] < 12 and self.now - reported > 2:
            return False
        old["attempt"] += 1
        old["last_progress"] = self.now
        delta = [goal[0] - unit["pos"][0], goal[1] - unit["pos"][1]]
        length = max(1, math.hypot(*delta))
        side = -1 if old["attempt"] % 2 else 1
        waypoint = [unit["pos"][0] + delta[0] / length * 6 - delta[1] / length * 8 * side,
                    unit["pos"][1] + delta[1] / length * 6 + delta[0] / length * 8 * side]
        if f.obs.map_bounds:
            waypoint = [max(f.obs.map_bounds["min"][i], min(f.obs.map_bounds["max"][i], waypoint[i])) for i in (0, 1)]
        old["detour"], old["detour_until"] = waypoint, self.now + 12
        self._move(f, "combat", unit, waypoint, force=True)
        if old["attempt"] >= 3:
            self.roles["scout"].memory["route_requested"] = list(goal)
            self._status("combat", "blocked", "route_stalled_reposition_and_scout")
        return True

    def _technology_targets(self) -> tuple[int, float]:
        """Technology plan adjusted by the commander's doctrine."""
        plan, doctrine = self.roles["technology"].plan, self.doctrine
        target = max(plan["target_age"], doctrine.get("min_target_age", 0))
        if "age_cap_before_sortie" in doctrine and not self.roles["combat"].memory.get("initial_force"):
            target = min(target, doctrine["age_cap_before_sortie"])
        return target, max(plan["budget_fraction"], doctrine.get("tech_budget_floor", 0.0))

    def _age_plan(self, f: _DecisionFrame) -> dict:
        """Whether the next age is due and what it takes; asks for missing prerequisite buildings."""
        target_age, _ = self._technology_targets()
        need_age = f.age < target_age
        if self.goals["needs_siege"] and f.age < 2:
            need_age = True
        counts = self._force_counts(f)
        if f.age == 2 and self.goals["needs_siege"] and not any(counts[name] for name in DEMOLITION_UNITS):
            # Finish the first castle-age breaching weapon before banking an
            # imperial-age gold reserve that would starve its workshop.
            need_age = False
        age_record = f.context.get("catalog", {}).get("age_upgrade", {})
        eligible_buildings = age_record.get("buildings", list(PREREQUISITES[min(f.age, 2)]))
        required_count = int(age_record.get("required_distinct_buildings", 2))
        completed_types = {b.get("def_id") for b in f.buildings if b.get("is_complete")}
        planned_types = {b.get("def_id") for b in f.buildings}
        castle_alternative = bool(age_record.get("castle_alternative")) and "castle" in completed_types
        if need_age and not castle_alternative:
            already = len(set(eligible_buildings) & planned_types)
            # Choose actual alternative prerequisites, preserving useful
            # existing buildings instead of insisting on one hard-coded pair.
            for name in sorted(eligible_buildings, key=lambda n: (n not in ("barracks", "mill", "lumber_camp", self.roles["combat"].plan["producer"]), sum(f.building_defs.get(n, {}).get("cost", {}).values()))):
                if already >= required_count:
                    break
                if name not in planned_types:
                    funded_progression = len([u for u in f.units if u.get("def_id") == "villager"]) >= 8 and self._food_bridge(f) and any(b.get("def_id") == "barracks" for b in f.buildings)
                    self._request_building(f, name, 107 if funded_progression else 65, "age_prerequisite")
                    already += 1
        # Bank for the next age once this age's villager target is met, or once
        # villager production has stopped anyway. Reserving every delivery
        # from the eighth villager on left the TC idle for minutes at 8-9
        # villagers while the age price slowly accumulated.
        villagers = sum(u.get("def_id") == "villager" for u in f.units)
        producing = self.now - self.roles["economy"].memory.get("villager_ordered_at", -math.inf) < VILLAGER_STALL_SECONDS
        enough_workers = villagers >= 8 and (villagers >= self._worker_targets(f.age)[1] or not producing)
        eligible = need_age and enough_workers and not self.roles["commander"].memory.get("threat_ids")
        tcs = [b for b in f.buildings if b.get("def_id") == "town_center" and b.get("is_complete")]
        return {"eligible": eligible, "tcs": tcs, "cost": age_record.get("cost", AGE_COSTS[min(f.age, 2)]),
                "prereqs_ready": castle_alternative or len(set(eligible_buildings) & completed_types) >= required_count}

    def _tech_options(self, f: _DecisionFrame) -> list[tuple[dict, dict]]:
        """Researchable upgrades with their buildings, the technology plan's favourites first."""
        role = self.roles["technology"]
        counts = self._force_counts(f)
        options = [(b, t) for b in f.buildings for t in b.get("technologies", [])
                   if t.get("reason") == "" and t.get("id") in f.tech_defs]
        escort_count = sum(u.get("def_id") != "villager" and u.get("def_id") not in SCOUT_TYPES and not self._demolition(u)
                           for u in f.units)
        first_force_needed = escort_count < self.goals["sortie_target"] and not self.roles["combat"].memory.get("initial_force")
        first_siege_needed = self.goals["needs_siege"] and not any(counts[name] for name in DEMOLITION_UNITS)
        options = [(b, t) for b, t in options if not (b.get("def_id") in MILITARY_BUILDINGS
                   and (first_force_needed or first_siege_needed and b.get("def_id") in ("siege_workshop", "castle")))]
        priority = role.plan["priority"]
        def score(item):
            name = item[1]["id"]
            economic = any(key in name for key in ("axe", "saw", "mining", "collar", "plow", "wheelbarrow", "hand_cart"))
            siege = any(key in name for key in ("ram", "siege", "onager"))
            return (not (economic if priority == "economy" else siege if priority == "siege" else not economic), name)
        return sorted(options, key=score)

    def _economy_requirements(self, f: _DecisionFrame) -> None:
        workers = [u for u in f.units if u.get("def_id") == "villager"]
        producers = [b for b in f.buildings if b.get("def_id") in MILITARY_BUILDINGS]
        if f.pop_cap - f.pop_used <= max(2, len(producers)):
            self._request_building(f, "house", 120 if f.pop_cap - f.pop_used <= 0 else 100, "population_headroom", sum(b.get("def_id") == "house" for b in f.buildings) + 1)
        dropoffs = [b["pos"] for b in f.buildings if b.get("def_id") in ("town_center", "mill") and b.get("is_complete")]
        natural_food = sum(float(e.get("amount", 0)) for e in self._known_resources(f) if str(e.get("resource_type", "")).upper() == "FOOD"
                           and min((_distance(e["pos"], p) for p in dropoffs), default=_distance(e["pos"], f.base)) <= 48)
        if natural_food < max(200, len(workers) * 40):
            usable_farms = sum(b.get("def_id") == "farm" and b.get("is_complete") and float(b.get("amount", 0)) > 0 for b in f.buildings)
            farmer_target = max(1, min(len(workers), math.ceil(len(workers) * self.roles["economy"].plan["food_workers_ratio"])))
            if f.budget["food"] > 800:
                farmer_target = min(farmer_target, 2)
            # Transition before the final berries run out. Save the first food
            # bridge even when 60/100 wood would otherwise be spent elsewhere.
            mill_priority = 105 if f.budget["food"] < 150 else 55
            under_farmed = usable_farms < max(1, farmer_target // 2) and f.budget["food"] < 600
            farm_priority = 105 if f.budget["food"] < 150 else (102 if under_farmed else 45)
            if not usable_farms:
                mill_priority = farm_priority = 112 if f.budget["food"] < 100 and not self._food_bridge(f) else 108
            self._request_building(f, "mill", mill_priority, "farm_prerequisite")
            self._request_building(f, "farm", farm_priority, "staffed_food_supply", farmer_target)
        known_list = self._known_resources(f)
        known = {self._resource_kind(e) for e in known_list}
        if "wood" in known:
            lumber_camps = [b for b in f.buildings if b.get("def_id") == "lumber_camp" and b.get("hp", 1) > 0]
            has_camp = bool(lumber_camps)
            distant_lumberjacks = len(self._distant_gatherers(f, {"wood"}, LUMBER_REFRESH_DISTANCE if has_camp else 32.0))
            nearest_wood = min((self._delivery_distance(f, e) for e in known_list if self._resource_kind(e) == "wood"), default=0.0)
            has_barracks = any(b.get("def_id") == "barracks" for b in f.buildings)
            bottleneck = distant_lumberjacks >= 2 and self._food_bridge(f)
            # Opening: with the closest forest far away, walking every 10-wood
            # load home starves both the camp and the 175-wood barracks. A
            # 100-wood camp at the forest roughly doubles wood income, so the
            # barracks completes sooner when the camp is funded first.
            opening = not has_barracks and not has_camp and nearest_wood > 36 and distant_lumberjacks >= 1
            if not has_camp:
                priority = 111 if opening else 108 if bottleneck else 62
                self._request_building(f, "lumber_camp", priority, "long_wood_delivery" if opening or bottleneck else "wood_delivery")
            elif (len(lumber_camps) < MAX_LUMBER_CAMPS and all(b.get("is_complete") for b in lumber_camps)
                  and (distant_lumberjacks >= 2 or (distant_lumberjacks >= 1 and nearest_wood > 32.0))
                  and self._food_bridge(f)):
                raw_lumber = [o for o in f.context.get("construction_options", [])
                              if isinstance(o, dict) and o.get("building_def_id") == "lumber_camp" and _vec(o.get("pos"))]
                if self._sane_drop_off_sites(f, "lumber_camp", raw_lumber):
                    priority = 108 if (distant_lumberjacks >= 3 or nearest_wood > 36.0) else 103
                    self._request_building(f, "lumber_camp", priority, "long_wood_delivery", len(lumber_camps) + 1)
        distant_stone = len(self._distant_gatherers(f, {"stone"}, MINING_REFRESH_DISTANCE)) if "stone" in known else 0
        mine_kinds = ({"gold"} if "gold" in known else set()) | ({"stone"} if "stone" in known and (self.demands["stone"] > 0 or distant_stone > 0) else set())
        if mine_kinds and len(workers) >= 8:
            mining_camps = [b for b in f.buildings if b.get("def_id") == "mining_camp" and b.get("hp", 1) > 0]
            has_mine_camp = bool(mining_camps)
            distant_miners = len(self._distant_gatherers(f, {"gold", "stone"}, MINING_REFRESH_DISTANCE))
            nearest_gold = min((self._delivery_distance(f, e) for e in known_list if self._resource_kind(e) == "gold"), default=0.0)
            if not has_mine_camp:
                urgent_mine = distant_miners >= 2 and self._food_bridge(f) and any(b.get("def_id") == "barracks" for b in f.buildings)
                self._request_building(f, "mining_camp", 103 if urgent_mine else 58, "gold_delivery")
            elif (len(mining_camps) < MAX_MINING_CAMPS and all(b.get("is_complete") for b in mining_camps)
                  and (distant_miners >= 2 or (distant_miners >= 1 and ("gold" not in known or nearest_gold > 28.0))
                       or ("gold" in known and nearest_gold > 32.0 and len(workers) >= 14))
                  and self._food_bridge(f)):
                raw_mining = [o for o in f.context.get("construction_options", [])
                              if isinstance(o, dict) and o.get("building_def_id") == "mining_camp" and _vec(o.get("pos"))]
                if self._sane_drop_off_sites(f, "mining_camp", raw_mining):
                    priority = 106 if (distant_miners >= 3 or nearest_gold > 36.0) else 102
                    self._request_building(f, "mining_camp", priority, "gold_delivery", len(mining_camps) + 1)

    def _builder_limit(self, f: _DecisionFrame) -> int:
        """Scale construction concurrency with workforce when using the default plan."""
        role = self.roles["construction"]
        base = int(role.plan["max_builders"])
        if role.plan_source != "default_policy":
            return base
        workers = sum(u.get("def_id") == "villager" for u in f.units)
        return min(8, max(base, workers // 6))

    def _foundation_under_way(self, f: _DecisionFrame, name: str) -> bool:
        """One foundation of a kind at a time, except farms once a larger workforce
        needs concurrent plots to outpace farm depletion; unreachable foundations at
        rest do not count."""
        foundations = [
            b for b in f.buildings
            if b.get("def_id") == name and not b.get("is_complete") and not self.kernel.at_rest(b["id"])
        ]
        if name != "farm":
            return bool(foundations)
        workers = sum(u.get("def_id") == "villager" for u in f.units)
        if workers < 12:
            return bool(foundations)
        cap = min(6, self._builder_limit(f))
        pending = sum(
            t["command"]["op"] == "place_building" and t["command"].get("building_def_id") == "farm"
            for t in self.pending.values()
        )
        return len(foundations) + pending >= cap

    def _staff_foundations(self, f: _DecisionFrame) -> int:
        """Send a free worker to every unstaffed foundation; returns the builders now at work."""
        # A builder the arbiter took off its job no longer counts as at work.
        workers = [u for u in f.units if u.get("def_id") == "villager"]
        crew = [u for u in workers if u["id"] not in self.kernel.stalled_builders]
        active = sum(u.get("order") == "BUILD" for u in crew)
        queued = {eid for worker in crew for eid in worker.get("build_queue_ids", [])}
        builder_limit = self._builder_limit(f)
        for foundation in [b for b in f.buildings if not b.get("is_complete") and b.get("def_id") not in FORTIFICATION_TYPES and b["id"] not in queued]:
            if any(u.get("order") == "BUILD" and u.get("target_id") == foundation["id"] for u in crew):
                continue
            if self._in_raid_zone(f, foundation["pos"]) or self.kernel.at_rest(foundation["id"]):
                continue
            available = [u for u in workers if u.get("order", "NONE") in ("NONE", "GATHER") and u.get("gather_state") != "to_drop_off"
                         and float(u.get("carry_amount", 0)) <= .001 and not self.kernel.benched(u["id"])]
            for worker in sorted(available, key=lambda u: _distance(u["pos"], foundation["pos"])):
                if active < builder_limit and self._emit(f, "construction", "build", {"unit_id": worker["id"], "building_id": foundation["id"]}):
                    active += 1
                    break
        return active

    @staticmethod
    def _unlocked_for_saving(f: _DecisionFrame, definition: dict) -> bool:
        # The real catalog's `available` includes affordability. Saving
        # must remain active while wood is below the price, otherwise
        # cheap farms consume every delivery and the workshop never exists.
        if definition.get("blocked_reason") == "资源不足":
            definition = {**definition, "available": True, "blocked_reason": ""}
        return f._unlock(definition)

    def _building_sites(self, f: _DecisionFrame, name: str) -> list[dict]:
        """Legal sites for this building with a free builder, best first."""
        role = self.roles["construction"]
        options = [o for o in f.context.get("construction_options", []) if o.get("building_def_id") == name and _vec(o.get("pos"))]
        if name in ("lumber_camp", "mining_camp"):
            options = self._sane_drop_off_sites(f, name, options)
        distant_workers: list[list[float]] = []
        if name in ("lumber_camp", "mining_camp") and any(b.get("def_id") == name and b.get("hp", 1) > 0 for b in f.buildings):
            kinds = {"wood"} if name == "lumber_camp" else {"gold", "stone"}
            threshold = LUMBER_REFRESH_DISTANCE if name == "lumber_camp" else MINING_REFRESH_DISTANCE
            distant_workers = self._distant_gatherers(f, kinds, threshold)
        def site_score(option):
            if name == "farm":
                # Godot scores the delivery trip to the TC or mill serving this field.
                return -float(option.get("score", 0))
            dist = _distance(option["pos"], f.base)
            zone = option.get("zone", "")
            military = name in MILITARY_BUILDINGS
            core_penalty = max(0, role.plan["farm_reserve_radius"] - dist) * 50 if military else 0
            # Godot labels the broad zone "military"; the model chooses
            # front/flank preference within those authoritative candidates.
            front = [f.base[0], f.base[1]]
            if f.obs.map_bounds:
                front = [(f.obs.map_bounds["min"][i] + f.obs.map_bounds["max"][i]) * .5 for i in (0, 1)]
            target = self.enemy_knowledge.get(self.goals["target_id"], {}).get("pos", front)
            offset, direction = [option["pos"][i] - f.base[i] for i in (0, 1)], [target[i] - f.base[i] for i in (0, 1)]
            cosine = sum(offset[i] * direction[i] for i in (0, 1)) / max(1, math.hypot(*offset) * math.hypot(*direction))
            zone_penalty = (-cosine if role.plan["military_zone"] == "military_front" else abs(cosine)) * 10 if military else 0
            components = option.get("score_components", {})
            path = float(components.get("builder_distance", components.get("travel_distance", 0)))
            worker_bonus = sum(_distance(wp, option["pos"]) <= 28.0 for wp in distant_workers) * 15.0 if distant_workers else 0.0
            return core_penalty + zone_penalty + (abs(dist - 28) if military else dist * .1) + path * .2 - float(option.get("score", 0)) * .2 - worker_bonus
        return [option for option in sorted(options, key=site_score)
                if f.entities.get(option.get("builder_id"), {}).get("order", "NONE") in ("NONE", "GATHER")
                and not self.kernel.benched(option.get("builder_id"))
                and not self._in_raid_zone(f, option["pos"])
                and option.get("preserves_access") is not False and option.get("blocks_corridor") is not True]

    def _defense_scene(self, f: _DecisionFrame) -> dict | None:
        """What the wall builders face this tick; None where the game has no wall segments."""
        role = self.roles["defense"]
        capabilities = f.obs.capabilities or f.context.get("capabilities", {})
        if not capabilities.get("wall_segments"):
            self._status("defense", "waiting", "wall_segments_unsupported")
            return None
        workers = [u for u in f.units if u.get("def_id") == "villager"]
        enemies = [e for e in f.obs.entities if f.enemy(e) and e.get("kind") == "unit" and e.get("def_id") != "villager"]
        approaching = [e for e in enemies if _distance(e["pos"], f.base) <= 40]
        if approaching:
            role.memory["threat_until"] = self.now + 180
        fortifications = [b for b in f.buildings if b.get("def_id") in FORTIFICATION_TYPES]
        # A builder the arbiter took off its job holds neither a slot nor its sections.
        crew = [u for u in workers if u["id"] not in self.kernel.stalled_builders]
        queued = {eid for worker in crew for eid in worker.get("build_queue_ids", [])}
        queued.update(u.get("target_id") for u in crew if u.get("order") == "BUILD")
        unfinished = [b for b in fortifications if not b.get("is_complete")]
        active = [u for u in crew if u.get("order") == "BUILD" or u.get("build_queue_ids")]
        return {"capabilities": capabilities, "workers": workers, "enemies": enemies, "approaching": approaching,
                "fortifications": fortifications, "unfinished": unfinished, "active": active, "queued": queued}

    def _defense_upkeep(self, f: _DecisionFrame, scene: dict) -> bool:
        """Set gate states and staff unfinished sections. True while sections remain unfinished."""
        role, capabilities = self.roles["defense"], scene["capabilities"]
        workers, enemies, approaching, fortifications, unfinished, active, queued = (scene[key] for key in ("workers", "enemies", "approaching", "fortifications", "unfinished", "active", "queued"))
        if capabilities.get("gate_control"):
            for gate in [b for b in fortifications if b.get("def_id") not in WALL_TYPES and b.get("is_complete")]:
                gate_distance = _distance(gate["pos"], f.base)
                needs_passage = any(_distance(u["pos"], gate["pos"]) < 8 or _distance(u["pos"], f.base) > gate_distance + 3 for u in f.units)
                immediate_attack = any(_distance(enemy["pos"], gate["pos"]) < 10 for enemy in enemies)
                mode = "locked" if role.plan["gate_mode"] == "locked" and immediate_attack and not needs_passage else "auto"
                if gate.get("gate_state", "auto") != mode:
                    self._emit(f, "defense", "set_gate_state", {"building_id": gate["id"], "gate_state": mode})
        # Resume a surviving unstaffed section after a builder dies or an order
        # is interrupted, without replacing any ongoing wall-build queue.
        if unfinished:
            for foundation in unfinished:
                if foundation["id"] in queued or self.kernel.at_rest(foundation["id"]) or len(active) >= self.roles["construction"].plan["max_builders"]:
                    continue
                available = [u for u in workers if u.get("order", "NONE") in ("NONE", "GATHER") and not u.get("build_queue_ids")
                             and u.get("gather_state") != "to_drop_off" and float(u.get("carry_amount", 0)) <= .001
                             and not self.kernel.benched(u["id"])
                             and all(min(_distance(u["pos"], enemy["pos"]), _distance(foundation["pos"], enemy["pos"])) >= 8 for enemy in enemies)]
                for worker in sorted(available, key=lambda u: _distance(u["pos"], foundation["pos"])):
                    if self._emit(f, "defense", "build", {"unit_id": worker["id"], "building_id": foundation["id"]}):
                        active.append(worker)
                        break
            self._status("defense", "running", "complete_wall_and_gate_foundations")
            return True
        return False

    def _wall_options(self, f: _DecisionFrame, scene: dict) -> list[dict] | None:
        """Offered wall lines worth building now; None when no wall is due, with the reason as status."""
        role = self.roles["defense"]
        workers, enemies, approaching, fortifications, unfinished, active, queued = (scene[key] for key in ("workers", "enemies", "approaching", "fortifications", "unfinished", "active", "queued"))
        if any(t["role"] == "defense" and t["command"]["op"] == "place_wall" for t in self.pending.values()):
            self._status("defense", "waiting", "wall_receipt_pending")
            return None
        policy = self.doctrine.get("defense_policy", role.plan["policy"])
        threat_active = role.memory.get("threat_until", 0) > self.now
        if policy == "reactive" and not threat_active:
            self._status("defense", "waiting", "monitor_observed_base_approaches")
            return None
        has_production = any(b.get("def_id") in MILITARY_BUILDINGS and b.get("is_complete") for b in f.buildings)
        if len(workers) < (6 if threat_active or policy == "fortify" else 8) or not has_production or not self._food_bridge(f):
            self._status("defense", "waiting", "preserve_opening_food_and_military")
            return None
        perimeter = f.context.get("defense_plan", {})
        if perimeter.get("closed") is True:
            self._status("defense", "ready", "perimeter_closed_maintain_gates")
            return None
        if len(fortifications) >= role.plan["max_segments"]:
            self._status("defense", "waiting", "perimeter_budget_limit_not_closure")
            return None
        if len(active) >= self.roles["construction"].plan["max_builders"]:
            self._status("defense", "waiting", "preserve_economy_builder_capacity")
            return None
        options = []
        for option in f.context.get("defense_options", []):
            if not isinstance(option, dict) or option.get("preserves_access") is not True:
                continue
            count = option.get("segment_count")
            if isinstance(count, bool) or not isinstance(count, int) or not 1 <= count <= 64 or len(fortifications) + count > role.plan["max_segments"]:
                continue
            name = option.get("building_def_id")
            # Once the game fixes a perimeter, retain its material and physical
            # footprint across later model updates. A material preference must
            # not abandon a half-built ring or try overlapping replacements.
            material = perimeter.get("material", role.plan["material"])
            if name not in WALL_TYPES or material != "auto" and name != material:
                continue
            start, end = _vec(option.get("start")), _vec(option.get("end"))
            cost = option.get("cost")
            if start is None or end is None or not isinstance(cost, dict) or not cost or any(r not in RESOURCES or isinstance(amount, bool) or not isinstance(amount, (int, float)) or not math.isfinite(amount) or amount < 0 for r, amount in cost.items()):
                continue
            definition = f.building_defs.get(name, {"available": False})
            # Affordability in the live catalog is not an age/technology lock:
            # retain this offered line as a gathering demand until it is funded.
            if definition.get("available") is False and definition.get("blocked_reason") == "资源不足":
                definition = {**definition, "available": True, "blocked_reason": ""}
            if not f._unlock(definition):
                continue
            worker = f.entities.get(option.get("builder_id"), {})
            if (not worker or worker.get("order", "NONE") not in ("NONE", "GATHER") or self.kernel.benched(worker["id"])
                    or worker.get("build_queue_ids") or worker.get("gather_state") == "to_drop_off"
                    or float(worker.get("carry_amount", 0)) > .001
                    or any(min(_line_distance(enemy["pos"], start, end), _distance(worker["pos"], enemy["pos"])) < 8 for enemy in enemies)):
                continue
            options.append(option)
        return options

    def _wall_score(self, f: _DecisionFrame, option: dict, scene: dict) -> tuple:
        approaching = scene["approaching"]
        affordable = all(f.budget[r] >= value for r, value in option["cost"].items())
        # A safe flank screen facing an observed raid is more useful than
        # adding another front row. Hidden enemies never influence placement.
        approach_distance = min((_line_distance(enemy["pos"], option["start"], option["end"]) for enemy in approaching), default=0)
        return (not affordable, not option.get("repair", False), not option.get("connected", False),
                -float(option.get("priority", 0)), approach_distance, not option.get("include_gate", False), option.get("zone") != "defensive_front",
                option["building_def_id"] != "palisade_wall",
                sum(option["cost"].values()))

    def _place_wall(self, f: _DecisionFrame, options: list[dict], scene: dict, wood_floor: float, food_floor: float) -> bool:
        """Order the best affordable line that leaves the given wood and food in stock."""
        role = self.roles["defense"]
        for option in sorted(options, key=lambda o: self._wall_score(f, o, scene)):
            cost = option["cost"]
            if f.budget["wood"] - cost.get("wood", 0) < wood_floor or f.budget["food"] - cost.get("food", 0) < food_floor:
                continue
            args = {key: option[key] for key in ("builder_id", "building_def_id", "start", "end", "include_gate") if key in option}
            if self._emit(f, "defense", "place_wall", args):
                role.memory.pop("perimeter_scout", None)
                role.memory["last_wall_at"] = self.now
                self._status("defense", "running", "extend_gated_base_perimeter")
                return True
        return False

    def _defense_reveal(self, f: _DecisionFrame, workers: list, enemies: list, allow_new: bool = True) -> bool:
        """Reveal only authoritative nearby boundary probes with one safe worker."""
        role = self.roles["defense"]
        mission = role.memory.get("perimeter_scout", {})
        worker = f.entities.get(mission.get("unit_id"), {})
        if worker and self.leases.get(worker["id"], {}).get("role") == "human":
            role.memory.pop("perimeter_scout", None)
            return False
        if worker and worker.get("order") == "MOVE":
            safe = all(min(_distance(worker["pos"], enemy["pos"]), _distance(mission["pos"], enemy["pos"])) >= 12 for enemy in enemies)
            if safe and self.now < mission.get("until", 0) and _distance(worker["pos"], mission["pos"]) > 2:
                f.actors.add(worker["id"])
                self.leases[worker["id"]] = {"role": "defense", "until": self.now + 15}
                self._status("defense", "running", "reveal_next_perimeter_section")
                return True
            if not safe or self.now >= mission.get("until", 0):
                role.memory.pop("perimeter_scout", None)
                role.memory["probe_pause_until"] = self.now + 20
                op, args = ("stop", {"unit_id": worker["id"]}) if safe else ("move", {"unit_id": worker["id"], "pos": list(f.base)})
                if self._emit(f, "defense", op, args):
                    self._status("defense", "waiting", "perimeter_probe_stalled" if safe else "perimeter_builder_retreat")
                    return True
        # A stale or completed probe is released; the game supplies a new small
        # step from the latest visible geometry instead of a blind long move.
        role.memory.pop("perimeter_scout", None)
        if not allow_new or self.now < role.memory.get("probe_pause_until", 0):
            return False
        for option in f.context.get("defense_scout_options", []):
            uid = option.get("unit_id", option.get("builder_id"))
            candidate = f.entities.get(uid, {})
            pos = _vec(option.get("pos"))
            if (not pos or candidate not in workers or candidate.get("order", "NONE") not in ("NONE", "GATHER")
                    or candidate.get("build_queue_ids") or candidate.get("gather_state") in ("to_drop_off", "searching_resource")
                    or float(candidate.get("carry_amount", 0)) > .001 or _distance(candidate["pos"], pos) > 16
                    or any(min(_distance(candidate["pos"], enemy["pos"]), _distance(pos, enemy["pos"])) < 12 for enemy in enemies)):
                continue
            if self._emit(f, "defense", "move", {"unit_id": uid, "pos": pos}):
                role.memory["perimeter_scout"] = {"unit_id": uid, "pos": pos, "until": self.now + 20}
                self._status("defense", "running", "reveal_next_perimeter_section")
                return True
        return False

    # ------------------------------------------------------------------ raid detection
    def _raiders(self, f: _DecisionFrame) -> list[dict]:
        """Visible enemy units that can hurt workers (not villagers or rams)."""
        if getattr(self, "_raider_frame", None) is not f:
            self._raider_frame = f
            self._raider_cache = []
            for e in f.obs.entities:
                if not f.enemy(e) or e.get("kind") != "unit" or _vec(e.get("pos")) is None:
                    continue
                if e.get("def_id") == "villager" or e.get("def_id") in HARMLESS_TO_WORKERS:
                    continue
                profile = self._targets.profile_of(e)
                if profile is not None and profile.attack > 0:
                    self._raider_cache.append(e)
        return self._raider_cache

    def _raid_reach(self, raider: dict) -> float:
        profile = self._targets.profile_of(raider)
        return max(RAID_REACH, (profile.range if profile else 0.0) + 6.0)

    def _hostile_raiders(self, f: _DecisionFrame) -> list[dict]:
        """Raiders attacking us now, or close enough to strike a worker."""
        if getattr(self, "_hostile_frame", None) is not f:
            self._hostile_frame = f
            ours = {u["id"] for u in f.units} | {b["id"] for b in f.buildings}
            workers = [u for u in f.units if u.get("def_id") == "villager"]
            hostile = []
            for raider in self._raiders(f):
                profile = self._targets.profile_of(raider)
                strike = max(STRIKE_RANGE, (profile.range if profile else 0.0) + 2.0)
                if raider.get("target_id") in ours or any(_distance(raider["pos"], w["pos"]) <= strike for w in workers):
                    hostile.append(raider)
            self._hostile_cache = hostile
        return self._hostile_cache

    def _in_raid_zone(self, f: _DecisionFrame, pos, margin: float = 4.0) -> bool:
        return any(_distance(pos, r["pos"]) <= self._raid_reach(r) + margin for r in self._hostile_raiders(f))

    def _production_plan(self, f: _DecisionFrame) -> dict:
        """Producers in training order and what the first force and the siege train still lack."""
        workers = [u for u in f.units if u.get("def_id") == "villager"]
        _, desired = self._worker_targets(f.age)
        soldiers = [u for u in f.units if u.get("def_id") != "villager" and u.get("def_id") not in SCOUT_TYPES]
        first_force_needed = len(soldiers) < self.goals["sortie_target"] and len(workers) >= 6 and not self.roles["combat"].memory.get("initial_force")
        producers = [b for b in f.buildings if b.get("def_id") in MILITARY_BUILDINGS and b.get("is_complete")]
        train_costs = [f.unit_defs[name].get("cost", {}) for producer in producers for name in producer.get("trainable", []) if name in f.unit_defs and name != "petard" and f._unlock(f.unit_defs[name])]
        # Preserve enough income to reach a legal military price. Otherwise a
        # TC repeatedly spends each 50 food and the 60-food militia never starts.
        reserve = min(train_costs, key=lambda cost: sum(cost.values()), default={}) if first_force_needed else {}
        counts = self._force_counts(f)
        siege_target = self._siege_target(f)
        siege_count = sum(counts[name] for name in DEMOLITION_UNITS)
        siege_candidates = [(b, name) for b in producers for name in b.get("trainable", [])
                            if name in DEMOLITION_UNITS and name in f.unit_defs and f._unlock(f.unit_defs[name])]
        siege_needed = siege_count < siege_target and bool(siege_candidates)
        siege_producers = {b["id"] for b, _ in siege_candidates}
        ordered = sorted(f.buildings, key=lambda b: (0 if siege_needed and b["id"] in siege_producers else
                         1 if (b.get("def_id") != "town_center" if first_force_needed else b.get("def_id") == "town_center") else 2, b["id"]))
        # Keep wood/gold accumulating toward the next siege unit rather than
        # spending every delivery on cheaper escorts. Food remains available.
        siege_reserve = min((f.unit_defs[name].get("cost", {}) for _, name in siege_candidates),
                            key=lambda cost: sum(cost.values()), default={}) if siege_needed else {}
        return {"workers": workers, "desired": desired, "first_force_needed": first_force_needed, "reserve": reserve, "counts": counts,
                "siege_target": siege_target, "siege_count": siege_count, "siege_needed": siege_needed,
                "siege_reserve": siege_reserve, "ordered": ordered}

    def _military_choices(self, f: _DecisionFrame, building: dict, counts: Counter, siege_count: int, siege_target: int) -> list[str]:
        """Units this building may train, most wanted first."""
        candidates = [name for name in building.get("trainable", []) if name in f.unit_defs and name not in ("petard", "villager") and f._unlock(f.unit_defs[name])
                      and (name not in DEMOLITION_UNITS or siege_count < siege_target)
                      and (building.get("def_id") != "siege_workshop" or name in DEMOLITION_UNITS)]
        composition = self.roles["combat"].plan.get("composition", "counter")
        preferred_classes = COMPOSITION_CLASSES.get(composition, set())

        def composition_key(name):
            if composition == "knights":
                return 0 if name in ("knight", "cavalier", "paladin") else 1
            if composition == "counter":
                return -round(self.counter_map.get(name, 0.0), 1)
            return 0 if not preferred_classes or unit_class(name) in preferred_classes else 1

        def unit_score(name):
            siege = name in DEMOLITION_UNITS
            anti_cavalry = name in ("spearman", "pikeman", "halberdier", "skirmisher", "elite_skirmisher")
            # Keep a ram complement rather than rotating into friendly-fire
            # artillery just because that type's current count is zero.
            siege_preference = 0 if "ram" in name else 1 if name in ("trebuchet", "bombard_cannon") else 2
            return (0 if siege and siege_count < siege_target else 1, siege_preference if siege else 0,
                    0 if siege else composition_key(name),
                    counts[name] + (4 if anti_cavalry else 0), -float(f.unit_defs[name].get("attack", 0)))
        return sorted(candidates, key=unit_score)

    @staticmethod
    def _resource_kind(entity: dict) -> str:
        return str(entity.get("resource_type") or ("food" if entity.get("def_id") == "farm" else "")).lower()

    def _delivery_distance(self, f: _DecisionFrame, resource: dict) -> float:
        kind = self._resource_kind(resource)
        fallback = {"town_center": set(RESOURCES), "mill": {"food"}, "lumber_camp": {"wood"}, "mining_camp": {"gold", "stone"}}
        dropoffs = [b["pos"] for b in f.buildings if b.get("is_complete") and
                    kind in ({str(r).lower() for r in b["drop_off_resources"]} if "drop_off_resources" in b else fallback.get(b.get("def_id"), set()))]
        return min((_distance(resource["pos"], p) for p in dropoffs), default=_distance(resource["pos"], f.base))

    def _remember_resources(self, f: _DecisionFrame) -> None:
        """Object permanence for resources the team has observed itself.

        Only used when the observation carries fog geometry: without it the
        game shows everything and memory adds nothing. A remembered site is
        dropped on a depletion/destruction event, or when its cell is visible
        again and the resource is no longer there.
        """
        visibility = f.obs.placement_visibility
        if visibility is None:
            self.resource_memory.clear()
            return
        for entity in f.obs.entities:
            if entity.get("kind") != "resource" or _vec(entity.get("pos")) is None:
                continue
            if float(entity.get("amount", 0)) > 0:
                self.resource_memory[entity["id"]] = {key: entity[key] for key in ("id", "kind", "resource_type", "def_id", "pos", "amount") if key in entity}
                self.resource_memory[entity["id"]]["last_seen"] = self.now
            else:
                self.resource_memory.pop(entity["id"], None)
        for report in self.frame_events:
            if report.get("type") in ("resource_depleted", "entity_died", "entity_destroyed"):
                self.resource_memory.pop(report.get("entity_id"), None)
        for rid, remembered in list(self.resource_memory.items()):
            if rid not in f.entities and footprint_visible(tuple(remembered["pos"]), [1, 1], visibility):
                del self.resource_memory[rid]

    def _known_resources(self, f: _DecisionFrame) -> list[dict]:
        """Visible resources plus remembered, currently unseen ones."""
        visible = [e for e in f.obs.entities if e.get("kind") == "resource" and float(e.get("amount", 0)) > 0 and _vec(e.get("pos"))]
        seen = {e["id"] for e in visible}
        return visible + [r for rid, r in self.resource_memory.items() if rid not in seen]

    def _distant_gatherers(self, f: _DecisionFrame, kinds: set[str], threshold: float) -> list[list[float]]:
        """Positions of resources currently gathered farther than `threshold` from any compatible drop-off."""
        points: list[list[float]] = []
        for worker in f.units:
            if worker.get("def_id") != "villager" or worker.get("order") != "GATHER":
                continue
            resource = f.entities.get(worker.get("last_resource_id"), f.entities.get(worker.get("target_id"), {}))
            kind = str(worker.get("gather_resource_type") or self._resource_kind(resource)).lower()
            if kind not in kinds:
                continue
            point = _vec(resource.get("pos")) or _vec(self.validator.gather_assignments.get(worker["id"], {}).get("pos"))
            if point and self._delivery_distance(f, {"pos": point, "resource_type": kind.upper()}) > threshold:
                points.append(point)
        return points

    def _sane_drop_off_sites(self, f: _DecisionFrame, name: str, options: list[dict]) -> list[dict]:
        """Keep resource camps at unserved own resources, not duplicate bases or scouted enemy forests."""
        kinds = {"lumber_camp": {"wood"}, "mining_camp": {"gold", "stone"}}[name]
        known = self._known_resources(f)
        by_id = {e["id"]: e for e in known}
        enemy_tcs = [e["pos"] for e in self.enemy_knowledge.values() if e.get("def_id") == "town_center"]
        existing_camps = [b["pos"] for b in f.buildings if b.get("def_id") == name and b.get("hp", 1) > 0]
        existing_camps += [
            t["command"]["pos"] for t in self.pending.values()
            if t["command"]["op"] == "place_building"
            and t["command"].get("building_def_id") == name
            and _vec(t["command"].get("pos"))
        ]
        threshold = LUMBER_REFRESH_DISTANCE if name == "lumber_camp" else MINING_REFRESH_DISTANCE
        distant_workers = self._distant_gatherers(f, kinds, threshold)
        sane = []
        for option in options:
            pos = option["pos"]
            if existing_camps and any(_distance(pos, camp_pos) <= CAMP_SERVED_DISTANCE for camp_pos in existing_camps):
                continue
            target = by_id.get(option.get("resource_target_id"))
            if target is None:
                target = min(
                    (e for e in known if self._resource_kind(e) in kinds and _distance(e["pos"], pos) <= 22.0),
                    key=lambda e: _distance(e["pos"], pos),
                    default=None,
                )
            if existing_camps and target is not None and self._delivery_distance(f, target) <= CAMP_SERVED_DISTANCE:
                continue
            wanted = {self._resource_kind(target)} if target else kinds
            candidates = [
                e for e in known
                if self._resource_kind(e) in wanted
                and (not existing_camps or self._delivery_distance(f, e) > CAMP_SERVED_DISTANCE)
            ]
            if not candidates and not existing_camps:
                candidates = [e for e in known if self._resource_kind(e) in wanted]
            if existing_camps and not candidates:
                continue
            nearest = min((_distance(e["pos"], f.base) for e in candidates), default=None)
            distance = _distance(pos, f.base)
            worker_here = any(_distance(wp, pos) <= 28.0 for wp in distant_workers)
            if not worker_here and nearest is not None and distance > nearest + 24:
                continue
            if any(_distance(pos, tc) <= distance for tc in enemy_tcs):
                continue
            sane.append(option)
        return sane

    def _food_bridge(self, f: _DecisionFrame) -> bool:
        if any(b.get("def_id") == "farm" and b.get("is_complete") and float(b.get("amount", 0)) > 0 for b in f.buildings):
            return True
        return sum(float(e.get("amount", 0)) for e in self._known_resources(f)
                   if self._resource_kind(e) == "food" and self._delivery_distance(f, e) <= 48) >= 100

    def _recover_loaded_worker(self, f: _DecisionFrame, worker: dict, resources: list[dict]) -> bool:
        """A healthy delivery keeps its order; a stationary load gets a new route.

        Godot's gather command retains carried resources and deposits them first
        when the next resource type differs. No primitive discard/teleport is used.
        """
        tracking = self.roles["economy"].memory.setdefault("worker_progress", {})
        uid, carried = worker["id"], float(worker.get("carry_amount", 0))
        old = tracking.get(uid)
        if not old or _distance(worker["pos"], old["pos"]) > 1 or abs(carried - old["carried"]) > .05:
            tracking[uid] = {"pos": list(worker["pos"]), "carried": carried, "at": self.now}
            return False
        if carried <= .001 or self.now - old["at"] < 30:
            return False
        kind = str(worker.get("carry_type") or worker.get("gather_resource_type") or "").lower()
        # Switching type explicitly restarts delivery; same-type alternatives
        # are useful when that is the only observed resource still available.
        target = min(resources, key=lambda e: (self._resource_kind(e) == kind,
                     e["id"] in (worker.get("target_id"), worker.get("last_resource_id")),
                     _distance(worker["pos"], e["pos"]) + 2 * self._delivery_distance(f, e)), default=None)
        if target and self._emit(f, "economy", "gather", {"unit_id": uid, "target_id": target["id"]}):
            old["at"] = self.now
            self.debug.append({"category": "MULTI_AGENT", "message": f"economy: recover_stalled_delivery unit={uid}"})
            return True
        return False

    def _economy(self, f: _DecisionFrame) -> None:
        role = self.roles["economy"]
        workers = [u for u in f.units if u.get("def_id") == "villager"]
        resources = [e for e in f.obs.entities if (e.get("kind") == "resource" or e.get("def_id") == "farm" and e.get("team") == f.team and e.get("is_complete"))
                     and float(e.get("amount", 0)) > 0 and _vec(e.get("pos")) and e["id"] not in self.validator.resource_cooldowns
                     and (self._resource_kind(e) != "stone" or self.demands["stone"] > 0)
                     and not self._in_raid_zone(f, e["pos"])]
        ratios = {"food": role.plan["food_workers_ratio"], "wood": .35, "gold": .2, "stone": .05 if self.demands["stone"] else 0}
        surplus_stocks: dict[str, float] = {}
        for r in RESOURCES:
            target_stock = self.demands[r] * 2 + (role.plan["reserve_wood"] if r == "wood" else 100 if r == "food" else 0)
            # Gold and stone are only spent on specific units, buildings and
            # ages: a few hundred unused is already idle labour. Taper smoothly
            # above the surplus threshold instead of flipping 10x on one load.
            idle_stock = 200 if r in ("gold", "stone") else 600
            surplus_stock = max(idle_stock, target_stock * 3)
            surplus_stocks[r] = surplus_stock
            if f.budget[r] > surplus_stock:
                band = max(100.0, surplus_stock * .5)
                floor_mult = .02 if r in ("gold", "stone") else .1
                ratios[r] *= max(floor_mult, 1.0 - (1.0 - floor_mult) * (f.budget[r] - surplus_stock) / band)
            elif f.budget[r] < target_stock:
                ratios[r] += .25 * (target_stock - f.budget[r]) / max(1, target_stock)
        total = max(.1, sum(ratios.values()))
        ratios = {r: value / total for r, value in ratios.items()}
        recall_missions = role.memory.setdefault("recall_missions", {})
        gather_commits = role.memory.setdefault("gather_commits", {})
        by_id = {u["id"]: u for u in workers}
        for uid, mission in list(recall_missions.items()):
            w = by_id.get(uid)
            goal = _vec(w.get("move_goal")) if w else None
            on_move = (w is not None and w.get("order") == "MOVE"
                       and (goal is None or _distance(goal, mission["pos"]) <= 3.0)
                       and self.leases.get(uid, {}).get("role") not in ("human", "defense", "scout"))
            just_arrived = (w is not None and w.get("order", "NONE") == "NONE"
                            and _distance(w["pos"], mission["pos"]) <= 8.0)
            if not (on_move or just_arrived) or self.now - mission.get("at", 0.0) > 60.0:
                recall_missions.pop(uid, None)
        def worker_kind(worker):
            if worker.get("order") == "MOVE" and worker["id"] in recall_missions:
                return recall_missions[worker["id"]]["kind"]
            return str(worker.get("gather_resource_type") or self._resource_kind(f.entities.get(worker.get("target_id"), {}))
                       or self._resource_kind(f.entities.get(worker.get("last_resource_id"), {})) or worker.get("carry_type") or "").lower()
        assigned = {r: sum((u.get("order") == "GATHER" or u.get("order") == "MOVE" and u["id"] in recall_missions)
                           and worker_kind(u) == r for u in workers) for r in RESOURCES}
        used_farms = {uid for u in workers if u.get("order") == "GATHER" for uid in (u.get("target_id"), u.get("last_resource_id"))}
        local_food_goal = any(b.get("def_id") == "farm" for b in f.buildings) or any(name == "farm" for _, name, _ in self.build_requests)
        dropoff_positions = [b["pos"] for b in f.buildings if b.get("is_complete")
                             and (b.get("drop_off_resources") or b.get("def_id") in ("town_center", "mill", "lumber_camp", "mining_camp"))]
        rebalanced = 0
        # Assign idle/released/recalled hands before considering rebalancing active gatherers,
        # and among active gatherers inspect the most overstaffed resource first so a single
        # rebalance slot pulls from surplus gold/stone before needed wood.
        staff_snapshot = max(1, sum(assigned.values()))
        for worker in sorted(
            workers,
            key=lambda u: (
                u.get("order", "NONE") == "GATHER",
                -(assigned.get(worker_kind(u), 0) - ratios.get(worker_kind(u), 0.0) * staff_snapshot),
            ),
        ):
            uid = worker["id"]
            # A builder taken off its job comes back to the economy.
            released = uid in self.kernel.stalled_builders
            if uid in f.actors or worker.get("order") == "BUILD" and not released:
                continue
            if self._recover_loaded_worker(f, worker, resources):
                continue
            if worker.get("gather_state") in ("to_drop_off", "searching_resource") or float(worker.get("carry_amount", 0)) > .001:
                continue
            # Pick a resource type *after* filtering occupied farm slots. A
            # nominal food deficit with no assignable food must not leave every
            # idle villager standing still while wood for new farms is needed.
            available = [e for e in resources if e.get("def_id") != "farm" or e["id"] not in used_farms or worker.get("target_id") == e["id"]]
            affordable_travel = [e for e in available if self._resource_kind(e) != "food" or e.get("def_id") == "farm"
                                 or self._delivery_distance(f, e) <= 64]
            if affordable_travel or local_food_goal:
                available = affordable_travel
            all_remembered = [r for rid, r in self.resource_memory.items() if rid not in f.entities
                              and (self._resource_kind(r) != "stone" or self.demands["stone"] > 0)
                              and not self._in_raid_zone(f, r["pos"])]
            affordable_remembered = [r for r in all_remembered if self._resource_kind(r) != "food"
                                     or self._delivery_distance(f, r) <= 64]
            remembered = affordable_remembered if (affordable_travel or affordable_remembered or local_food_goal) else all_remembered
            # One approach is paid once; delivery repeats every ten resources.
            # Give the compatible drop-off round trip greater weight even if
            # the worker has already wandered near an enemy-side resource.
            trip = lambda e: _distance(worker["pos"], e["pos"]) + 2 * self._delivery_distance(f, e)
            reported = role.memory.get("reported_stalls", {}).get(uid, -100)
            stalled = released or uid in self.validator.stalled_workers or int(worker.get("stuck_frames", 0)) >= 180 or self.now - reported < 3
            recall_aborted = False
            if uid in recall_missions:
                mission = recall_missions[uid]
                mkind, mpos = mission["kind"], mission["pos"]
                was_counted = worker.get("order") == "MOVE"
                if mkind != "stone" or self.demands["stone"] > 0:
                    nearby = [e for e in available if self._resource_kind(e) == mkind
                              and (_distance(e["pos"], mpos) <= 24 or _distance(e["pos"], worker["pos"]) <= 16)]
                    if nearby:
                        target = min(nearby, key=trip)
                        if self._emit(f, "economy", "gather", {"unit_id": uid, "target_id": target["id"]}):
                            role.memory.get("reported_stalls", {}).pop(uid, None)
                            recall_missions.pop(uid, None)
                            gather_commits[uid] = {"kind": mkind, "at": self.now}
                            if not was_counted:
                                assigned[mkind] = assigned.get(mkind, 0) + 1
                            if target.get("def_id") == "farm":
                                used_farms.add(target["id"])
                        continue
                    still_hidden = any(self._resource_kind(r) == mkind and _distance(r["pos"], mpos) <= 6 for r in remembered)
                    if worker.get("order") == "MOVE" and not stalled and still_hidden:
                        continue
                recall_missions.pop(uid, None)
                if was_counted:
                    assigned[mkind] = max(0, assigned.get(mkind, 0) - 1)
                    recall_aborted = True
            kinds = {self._resource_kind(e) for e in available} | {self._resource_kind(r) for r in remembered}
            active_total = sum(ratios.get(r, 0.0) for r in kinds)
            active_ratios = {
                r: (ratios.get(r, 0.0) / active_total if active_total > 1e-9 else 1.0 / len(kinds))
                for r in kinds
            }
            staff_total = sum(assigned.values())
            planning_total = max(1, staff_total if worker.get("order") == "GATHER" else staff_total + 1)
            desired = max(kinds, key=lambda r: active_ratios.get(r, 0.0) * planning_total - assigned.get(r, 0), default="")
            current = worker_kind(worker)
            previous_resource = f.entities.get(worker.get("last_resource_id"), f.entities.get(worker.get("target_id"), {}))
            previous_pos = _vec(previous_resource.get("pos")) or _vec(self.validator.gather_assignments.get(uid, {}).get("pos"))
            remote_food_order = current == "food" and local_food_goal and previous_pos is not None and self._delivery_distance(f, {"pos": previous_pos, "resource_type": "FOOD"}) > 64
            unnecessary_stone = current == "stone" and not self.demands["stone"]
            commit = gather_commits.get(uid)
            recently_committed = commit is not None and commit.get("kind") == current and self.now - commit.get("at", -100.0) < 45.0
            en_route_to_resource = (worker.get("gather_state") == "to_resource" and bool(dropoff_positions)
                                    and min(_distance(worker["pos"], p) for p in dropoff_positions) > 10.0)
            surplus = assigned.get(current, 0) - active_ratios.get(current, 0.0) * planning_total
            deficit = active_ratios.get(desired, 0.0) * planning_total - assigned.get(desired, 0)
            keeps_minimum = assigned.get(current, 0) > 1 or active_ratios.get(current, 0.0) < .08
            desired_in_surplus = desired in surplus_stocks and f.budget.get(desired, 0.0) > surplus_stocks[desired]
            overstaffed = (surplus >= .85 and keeps_minimum and not desired_in_surplus
                           and (deficit >= .75 or assigned.get(desired, 0) == 0 and active_ratios.get(desired, 0.0) * planning_total >= .5))
            rebalance = (worker.get("order") == "GATHER" and current != desired
                         and (unnecessary_stone or (rebalanced < 1 and overstaffed and not recently_committed and not en_route_to_resource)))
            if worker.get("order", "NONE") != "NONE" and not stalled and not rebalance and not remote_food_order and not recall_aborted:
                continue
            target_kind = (current if stalled and worker.get("order") == "GATHER" and current in kinds
                           and not rebalance and not remote_food_order else desired)
            choices = [e for e in available if self._resource_kind(e) == target_kind]
            if stalled and worker.get("order") == "GATHER" and len(choices) > 1:
                choices = [e for e in choices if e["id"] != worker.get("target_id")] or choices
            target = min(choices, key=trip, default=None)
            # The home forest may be out of sight while its workers deliver.
            # Gather orders need a visible target, so walk back into sight of a
            # clearly cheaper remembered site instead of crossing the map.
            recalled = min((r for r in remembered if self._resource_kind(r) == target_kind), key=trip, default=None)
            if recalled is not None and (target is None or trip(recalled) + 20 < trip(target)):
                if self._move(f, "economy", worker, list(recalled["pos"])) or worker.get("order") == "MOVE":
                    role.memory.get("reported_stalls", {}).pop(uid, None)
                    recall_missions[uid] = {"kind": target_kind, "pos": list(recalled["pos"]), "at": self.now}
                    gather_commits[uid] = {"kind": target_kind, "at": self.now}
                    assigned[target_kind] = assigned.get(target_kind, 0) + 1
                    if worker.get("order") == "GATHER":
                        assigned[current] = max(0, assigned.get(current, 0) - 1)
                        if rebalance:
                            rebalanced += 1
                continue
            if target is None and remote_food_order:
                self._move(f, "economy", worker, f.base)
                continue
            if target is None and released:
                self._emit(f, "economy", "stop", {"unit_id": uid})     # nothing to gather: at least leave the job
                continue
            if target and self._emit(f, "economy", "gather", {"unit_id": uid, "target_id": target["id"]}):
                role.memory.get("reported_stalls", {}).pop(uid, None)
                gather_commits[uid] = {"kind": target_kind, "at": self.now}
                assigned[target_kind] = assigned.get(target_kind, 0) + 1
                if worker.get("order") == "GATHER":
                    assigned[current] = max(0, assigned.get(current, 0) - 1)
                    if rebalance:
                        rebalanced += 1
                if target.get("def_id") == "farm":
                    used_farms.add(target["id"])
        role.memory["allocation"] = assigned
        self._status("economy", "running" if resources else "blocked", "demand_balanced_workers" if resources else "need_scouted_resources")

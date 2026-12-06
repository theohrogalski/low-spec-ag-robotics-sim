"""Safety layer between LLM output and execution.

``ActionValidator.check(name, params, view)`` -> ``(ok, reason)``. Every tool
call the model makes passes through it *before* anything executes; a
rejection becomes an ``is_error`` tool_result whose text (``reason``) tells
the model what to fix. Checks (in order):

  1. tool exists in this robot's catalogue (unknown tool -> reject)
  2. skill allowed for this robot kind / capabilities (defence in depth;
     the catalogue already filters)
  3. arguments match the original (unstripped) JSON schema: types,
     required, no extra keys, numeric ranges
  4. semantic rules:
     * battery <= critical_battery: only recharge / return_home / hover_or_wait / queries
     * goto: (x, y) inside prior-map bounds expanded by ``bounds_margin`` m;
       drones: ``min_alt <= z <= max_alt``; ground robots: |z| <= 0.5 if given;
       0 < speed <= spec.max_speed if given
     * pick_fruit / pick_visible: robot must have harvest capability
       (if capabilities known); payload < capacity (capacity > 0);
       pick_fruit belief_id must be an open (not picked / rejected) belief entry
     * scan_tree / pick_visible: tree_id in prior map (if map known); side in {-1, +1}
     * pick_visible: max_fruits >= 1
     * unload: payload > 0; bin_id in prior map if given
     * recharge: battery < full_battery; station_id in prior map if given
     * hover_or_wait: 0 < seconds <= max_wait
     * done_with_task: task_id among this robot's current tasks
     * query_belief: radius > 0 if given; max_results in 1..50
     * report_to_fleet: message 1..500 chars
"""
from __future__ import annotations

import math

from agsim.control.llm.schema import validate
from agsim.control.llm.tools import QUERY_NAMES, skill_allowed
from agsim.control.llm.world import WorldView

SAFE_WHEN_CRITICAL = {"recharge", "return_home", "hover_or_wait"} | set(QUERY_NAMES)


class ActionValidator:
    def __init__(self, cfg: dict | None = None, skills: dict | None = None,
                 schemas: dict[str, dict] | None = None):
        c = dict(cfg or {})
        self.bounds_margin = float(c.get("bounds_margin", 1.0))
        self.min_alt = float(c.get("drone_min_alt", 0.3))
        self.max_alt = float(c.get("drone_max_alt", 8.0))
        self.max_wait = float(c.get("max_wait", 30.0))
        self.critical_battery = float(c.get("critical_battery", 0.08))
        self.full_battery = float(c.get("full_battery", 0.97))
        self.skills = dict(skills or {})
        self.schemas = dict(schemas or {})

    def check(self, name: str, params: dict, view: WorldView) -> tuple[bool, str]:
        if name not in self.schemas:
            return False, f"unknown tool '{name}' for this robot. Available: {sorted(self.schemas)}"
        if name in self.skills:
            ok, why = skill_allowed(self.skills[name], view.kind, view.capabilities)
            if not ok:
                return False, why
        if not isinstance(params, dict):
            return False, "arguments must be a JSON object"
        errs = validate(params, self.schemas[name])
        if errs:
            return False, "invalid arguments: " + "; ".join(errs[:5])
        if view.battery <= self.critical_battery and name not in SAFE_WHEN_CRITICAL:
            return False, (f"battery critical ({view.battery:.2f}); only recharge/return_home/"
                           "hover_or_wait are allowed")
        rule = getattr(self, "_r_" + name, None)
        if rule is not None:
            why = rule(params, view)
            if why:
                return False, why
        return True, ""

    # ------------------------------------------------------------ rules
    @staticmethod
    def _finite(*vals) -> bool:
        return all(isinstance(v, (int, float)) and math.isfinite(v) for v in vals)

    def _r_goto(self, p, v: WorldView):
        x, y = p.get("x"), p.get("y")
        if not self._finite(x, y):
            return "goto x,y must be finite numbers (metres, map frame)"
        if v.bounds is not None:
            x0, y0, x1, y1 = v.bounds
            m = self.bounds_margin
            if not (x0 - m <= x <= x1 + m and y0 - m <= y <= y1 + m):
                return (f"goto target ({x:.1f},{y:.1f}) is outside the orchard bounds "
                        f"x[{x0:.1f},{x1:.1f}] y[{y0:.1f},{y1:.1f}] (+{m} m margin)")
        z = p.get("z")
        if z is not None:
            if not self._finite(z):
                return "goto z must be finite"
            if v.kind == "drone":
                if not (self.min_alt <= z <= self.max_alt):
                    return f"drone altitude z={z:.2f} m outside [{self.min_alt}, {self.max_alt}] m"
            elif abs(z) > 0.5:
                return f"ground robot cannot go to z={z:.2f} m; omit z"
        s = p.get("speed")
        if s is not None:
            if not self._finite(s) or s <= 0:
                return "speed must be > 0 m/s"
            if s > v.max_speed + 1e-9:
                return f"speed {s} m/s exceeds this robot's max_speed {v.max_speed} m/s"
        return ""

    def _harvest_common(self, v: WorldView):
        if v.capabilities and "harvest" not in v.capabilities:
            return f"this robot ({v.kind}) cannot harvest"
        if v.capacity > 0 and v.payload >= v.capacity:
            return f"payload full ({v.payload}/{v.capacity}); call unload first"
        return ""

    def _tree_side(self, p, v: WorldView):
        if "tree_id" in p and not v.has_tree(p["tree_id"]):
            return f"unknown tree_id {p['tree_id']}"
        if "side" in p and int(p["side"]) not in (-1, 1):
            return "side must be +1 or -1"
        return ""

    def _r_pick_fruit(self, p, v: WorldView):
        why = self._harvest_common(v)
        if why:
            return why
        st = v.fruit_status(int(p.get("belief_id", -1)))
        if st is None:
            return f"belief_id {p.get('belief_id')} does not exist; use query_belief to find fruit ids"
        if st == "closed":
            return f"belief_id {p.get('belief_id')} is already picked or rejected"
        return ""

    def _r_pick_visible(self, p, v: WorldView):
        why = self._harvest_common(v) or self._tree_side(p, v)
        if why:
            return why
        if "max_fruits" in p and int(p["max_fruits"]) < 1:
            return "max_fruits must be >= 1"
        return ""

    def _r_scan_tree(self, p, v: WorldView):
        return self._tree_side(p, v)

    def _r_unload(self, p, v: WorldView):
        if v.payload <= 0:
            return "nothing to unload (payload is 0)"
        if p.get("bin_id") is not None and not v.has_id("bins", p["bin_id"]):
            return f"unknown bin_id {p['bin_id']}"
        return ""

    def _r_recharge(self, p, v: WorldView):
        if v.battery >= self.full_battery:
            return f"battery already {v.battery:.2f}; recharging not needed"
        if p.get("station_id") is not None and not v.has_id("stations", p["station_id"]):
            return f"unknown station_id {p['station_id']}"
        return ""

    def _r_hover_or_wait(self, p, v: WorldView):
        s = p.get("seconds")
        if not self._finite(s) or not (0 < s <= self.max_wait):
            return f"seconds must be in (0, {self.max_wait}]"
        return ""

    def _r_done_with_task(self, p, v: WorldView):
        ids = [t["id"] for t in v.tasks]
        if int(p.get("task_id", -1)) not in ids:
            return f"task_id {p.get('task_id')} is not one of your current tasks {ids}"
        return ""

    def _r_query_belief(self, p, v: WorldView):
        r = p.get("radius")
        if r is not None and (not self._finite(r) or r <= 0):
            return "radius must be > 0 m"
        n = p.get("max_results")
        if n is not None and not (1 <= int(n) <= 50):
            return "max_results must be in 1..50"
        return ""

    def _r_report_to_fleet(self, p, v: WorldView):
        msg = p.get("message", "")
        if not (1 <= len(msg) <= 500):
            return "message must be 1..500 characters"
        return ""

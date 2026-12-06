"""Prompts for the robot agent and the fleet manager.

System prompts are *stable* for the life of a brain (no timestamps, no
state) so the ``tools + system`` prefix is cached by the API. Everything
volatile goes into the user turn as a compact ``<state>{json}</state>``
block (the mock backend reads the same JSON).
"""
from __future__ import annotations

import json


def robot_system_prompt(robot_id: str, kind: str, capabilities, skill_names, extra: str = "") -> str:
    skills = ", ".join(sorted(skill_names)) or "(none)"
    caps = ", ".join(sorted(capabilities)) or "(unknown)"
    return f"""You are the onboard decision agent of robot "{robot_id}" (kind: {kind}; capabilities: {caps}) in a multi-robot orchard harvesting fleet. Drones scout, ground robots harvest, transport robots haul bins.

You control the robot ONLY through tools. Action skills available to you: {skills}. Query tools (get_status, get_tasks, query_belief, get_peers) return information immediately. report_to_fleet messages the coordinator; done_with_task closes an assigned task.

How the loop works:
- Each user turn carries the current state as <state>JSON</state>: sim time t (s), pose [x, y, z, yaw] in metres/radians (map frame: x east, y north, z up), battery state of charge 0..1, payload/capacity (fruit count), active_skill, last_skill (name, status success|failure|preempted, result), tasks (ordered; work on the first unless there is a good reason), nearby_fruit, notes.
- Start at most ONE action skill per turn. It runs on the robot after your turn ends; its outcome appears later as last_skill. Starting a new action skill while one is running preempts it. If the running skill is fine, call no action skill and reply with one short sentence.
- Call done_with_task(task_id, outcome) as soon as a task's work is complete (success) or clearly impossible (failure); you may do this in the same turn as starting the next skill.
- Recharge when battery is below about 0.2; unload when payload reaches capacity. Never pick when payload is full.
- A safety validator checks every call. If a tool result is an error, read the reason and correct the call; do not repeat the same invalid call.
- Use the belief ids returned by query_belief for pick_fruit. Keep goto targets inside the orchard.
- Be brief: no more than one short sentence of text per turn. Act through tool calls.{(chr(10) + extra) if extra else ""}"""


def state_message(state: dict) -> str:
    return "<state>" + json.dumps(state, separators=(",", ":"), sort_keys=False) + "</state>"


FLEET_SYSTEM_PROMPT = """You are the fleet manager of a multi-robot orchard harvesting fleet. Each request lists robots, open tasks and a travel/feasibility cost matrix cost[i][j] (robot i, task j; null = infeasible).

Assign tasks to robots with assign_task(robot_id, task_id). Goals, in order: every feasible task assigned; low total cost; balanced workload (a robot's tasks are executed in the order you assign them, so its accumulated cost grows). Never assign an infeasible pair. Use query_fleet / query_tasks / get_cost if you need details. When every task is assigned (or nothing more can be assigned), reply with one short sentence and no tool calls. Invalid calls return an error explaining why."""

FLEET_TOOLS = [
    {"name": "assign_task",
     "description": "Append task task_id to robot robot_id's queue. Rejected if either id is unknown, "
                    "the task is already assigned, or the pair is infeasible.",
     "input_schema": {"type": "object",
                      "properties": {"robot_id": {"type": "string"}, "task_id": {"type": "integer"}},
                      "required": ["robot_id", "task_id"], "additionalProperties": False}},
    {"name": "unassign_task",
     "description": "Remove a task you assigned earlier in this round.",
     "input_schema": {"type": "object", "properties": {"task_id": {"type": "integer"}},
                      "required": ["task_id"], "additionalProperties": False}},
    {"name": "get_cost",
     "description": "Cost of robot robot_id doing task task_id (null = infeasible).",
     "input_schema": {"type": "object",
                      "properties": {"robot_id": {"type": "string"}, "task_id": {"type": "integer"}},
                      "required": ["robot_id", "task_id"], "additionalProperties": False}},
    {"name": "query_fleet",
     "description": "Robots with kind, battery, payload, position and current assignment in this round.",
     "input_schema": {"type": "object", "properties": {}, "required": [], "additionalProperties": False}},
    {"name": "query_tasks",
     "description": "Tasks with kind, target, priority and whether already assigned in this round.",
     "input_schema": {"type": "object", "properties": {}, "required": [], "additionalProperties": False}},
]

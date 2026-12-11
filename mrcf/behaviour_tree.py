"""
behaviour_tree.py — deciding what to do from a behaviour tree written in
advance, instead of asking a model.

The planner (vlm.plan) turns a person's words into steps with a
vision-language model. That needs a model server (a GPU, or a hosted API),
and a command waits half a minute to two minutes for it. A behaviour tree is
the other way to decide: the steps, the checks between them and what to do
when one fails, written once by whoever sets the deployment up, and run as
written when its words are said. No model is asked, so there is nothing to
wait for.

A deployment names its trees in its config: BEHAVIOUR_TREES = {the words
that run it: its tree}. It can have both, trees for the jobs it knows and the
planner for anything else, or only trees (PLANNER = False), so that no model
plans anything. DEPLOYMENT_SPEC.md, "Behaviour trees".

    from mrcf import behaviour_tree as bt

    put_away = bt.Sequence(
        bt.ForEach("thing", ["the red cap", "the blue scoop"],
                   bt.ForceSuccess(bt.Retry(bt.Sequence(
                       bt.Action("pick", object_name="{thing}"),
                       bt.Action("place_in", container="the plastic tub"),
                   ), attempts=2))),
        bt.Action("home"))

or the same tree as plain data, for a config file or a JSON file (build()):

    {"sequence": [
        {"for_each": "thing", "in": ["the red cap", "the blue scoop"],
         "do": {"force_success": {"retry": [
             {"action": "pick", "object_name": "{thing}"},
             {"action": "place_in", "container": "the plastic tub"}], "attempts": 2}}},
        {"action": "home"}]}

Each node, ticked, comes to SUCCESS or FAILURE:

  Action(name, **params)       {"action": name, ...params}
      One registered action (action_registry.ACTIONS), run as a planned step
      is run (controller.execute_plan: the look, the safety check, the
      skill). SUCCESS when it worked. "{thing}" in a parameter is the value
      of the ForEach variable `thing`.
  Condition(name, **params)    {"condition": name, ...params}
      One registered condition (action_registry.CONDITIONS: "nothing_carried",
      "something_carried", "object_exists", "target_exists", ..., and any a
      deployment registers with register_condition), checked against the
      world model. SUCCESS when it holds. It moves nothing.
  Sequence(*children)          {"sequence": [...]}, or a plain list
      Each child in turn. FAILURE at the first that fails.
  Fallback(*children)          {"fallback": [...]}
      Each child in turn until one succeeds. FAILURE when none does.
  Retry(child, attempts=2)     {"retry": child, "attempts": 2}
      The child again until it succeeds: `attempts` tries in all.
  Invert(child)                {"invert": child}
      SUCCESS for FAILURE, and FAILURE for SUCCESS.
  ForceSuccess(child)          {"force_success": child}
      The child, then SUCCESS whatever it came to: a part that may fail
      without failing the rest.
  ForEach(var, items, child)   {"for_each": var, "in": items, "do": child}
      The child once for each item, with `var` set to it. FAILURE at the
      first that fails. The items are a list of words, or Objects(words),
      {"objects": words}: every object on the table when the loop starts
      whose name has all of those words ("*": every one), less any that
      stands inside a container.

There is no RUNNING status: a skill returns once the arm has done it, so a
tick runs to the end. No node loops without a bound (Retry has its attempts,
ForEach its items), so every tree ends. A stop (interlock.MotionStopped) is
not a failure. It passes straight through and the command is abandoned, as
with a plan.

The names in a step are written the way anyone would say them ("the red
cap"). The controller lays each step out on the scene as it is when the step
runs (controller.Deployment.lay_out; the table task finds each thing by name
or kind, as it does for its TASKS). Without that, the names go to the skill
as written, and the scene's loose match finds them (SceneState.find).

problems() checks a tree against the actions and conditions that are
registered: a name that is none of them, a parameter the action does not
take or one it needs left out, a variable no ForEach sets. The controller
runs no tree that has a problem, and says what it is at the start of the
session.
"""

from __future__ import annotations

import inspect
import re
from dataclasses import dataclass, field
from enum import Enum
from typing import TYPE_CHECKING, Callable, Mapping

from mrcf.action_registry import ACTIONS, CONDITIONS

if TYPE_CHECKING:
    from mrcf.scene_state import SceneState


class Status(Enum):
    SUCCESS = "success"
    FAILURE = "failure"


SUCCESS = Status.SUCCESS
FAILURE = Status.FAILURE


class SpecError(ValueError):
    """A tree written as data (build()) that is not a tree: where in it, and why."""


@dataclass
class Context:
    """What a tree is ticked with: the world model, how a step runs, and the ForEach variables."""
    scene_state: "SceneState"
    # One step, an action dict with its names as written, run on the arm: (whether it worked, why not).
    # The controller's (controller._tree_step).
    run: Callable[[dict], "tuple[bool, str]"]
    # (scene_state, obj) -> the container obj stands in, or None (manipulation.inside). None: not asked.
    inside: "Callable | None" = None
    say: Callable[[str], None] = print
    variables: dict = field(default_factory=dict)
    steps: int = 0                       # actions run so far
    failed_step: "dict | None" = None    # the last action that failed, as it was run
    why: str = ""                        # why the last thing to fail did
    depth: int = 0

    def note(self, text: str) -> None:
        self.say("  [Tree] " + "  " * self.depth + text)


# ── Variables ─────────────────────────────────────────────────────────────────

_VARIABLE = re.compile(r"\{([A-Za-z_]\w*)\}")


def fill(value, variables: Mapping):
    """value with each "{name}" in its strings, at any depth, replaced by variables[name] (others left as written)."""
    if isinstance(value, str):
        return _VARIABLE.sub(lambda m: str(variables[m.group(1)]) if m.group(1) in variables else m.group(0), value)
    if isinstance(value, Mapping):
        return {k: fill(v, variables) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [fill(v, variables) for v in value]
    return value


def _variables_in(value) -> set:
    """Every variable "{name}" in value's strings, at any depth."""
    if isinstance(value, str):
        return set(_VARIABLE.findall(value))
    if isinstance(value, Mapping):
        return set().union(*(_variables_in(v) for v in value.values())) if value else set()
    if isinstance(value, (list, tuple)):
        return set().union(*(_variables_in(v) for v in value)) if value else set()
    return set()


def _flat(params: Mapping) -> dict:
    """Parameters as a step takes them: a nested "parameters" dict (the planner's form) flattened into the rest."""
    out = {k: v for k, v in params.items() if k != "parameters"}
    if isinstance(params.get("parameters"), Mapping):
        out.update(params["parameters"])
    elif "parameters" in params:
        out["parameters"] = params["parameters"]
    return out


def _said(name: str, params: Mapping) -> str:
    """A step or a condition in a few words: "pick the red cap", "object_exists the red cap"."""
    return " ".join([name] + [str(v) for v in params.values() if v not in (None, "")])


# ── Nodes ─────────────────────────────────────────────────────────────────────

class Node:
    """A behaviour tree node: tick(ctx) comes to SUCCESS or FAILURE."""

    def tick(self, ctx: Context) -> Status:
        raise NotImplementedError

    def children(self) -> "tuple[Node, ...]":
        return ()

    def label(self) -> str:
        return type(self).__name__.lower()

    def _tick_child(self, child: "Node", ctx: Context) -> Status:
        ctx.depth += 1
        try:
            return child.tick(ctx)
        finally:
            ctx.depth -= 1

    def __repr__(self) -> str:
        inner = ", ".join(repr(c) for c in self.children())
        return f"{type(self).__name__}({inner})"


class Action(Node):
    """One registered action, its parameters as anyone would name things: SUCCESS when it worked."""

    def __init__(self, name: str, /, **params):
        if not isinstance(name, str) or not name.strip():
            raise SpecError(f"an action is named by its registered name, not {name!r}")
        self.name = name
        self.params = _flat(params)

    def step(self, variables: Mapping) -> dict:
        """The action dict to run, its variables filled in."""
        return {"action": self.name, **fill(self.params, variables)}

    def label(self) -> str:
        return _said(self.name, self.params)

    def tick(self, ctx: Context) -> Status:
        step = self.step(ctx.variables)
        said = _said(self.name, {k: v for k, v in step.items() if k != "action"})
        ctx.note(said)
        ctx.steps += 1
        ok, why = ctx.run(step)
        if ok:
            return SUCCESS
        ctx.failed_step, ctx.why = step, why or f"{said} failed"
        ctx.note(f"✗ {said}" + (f": {why}" if why else ""))
        return FAILURE

    def __repr__(self) -> str:
        return f"Action({self.name!r}" + "".join(f", {k}={v!r}" for k, v in self.params.items()) + ")"


class Condition(Node):
    """One registered condition on the world model (action_registry.CONDITIONS): SUCCESS when it holds."""

    def __init__(self, name: str, /, **params):
        if not isinstance(name, str) or not name.strip():
            raise SpecError(f"a condition is named by its registered name, not {name!r}")
        self.name = name
        self.params = _flat(params)

    def label(self) -> str:
        return _said(self.name, self.params) + "?"

    def tick(self, ctx: Context) -> Status:
        params = fill(self.params, ctx.variables)
        said = _said(self.name, params)
        predicate = CONDITIONS.get(self.name)
        if predicate is None:
            ok, reason = False, f"there is no condition called '{self.name}'"
        else:
            try:
                ok, reason = predicate(params, ctx.scene_state)
            except Exception as exc:              # noqa: BLE001 — the check's failure, the tree's to deal with
                ok, reason = False, f"the check raised {type(exc).__name__}: {exc}"
        ctx.note(f"{said}? " + ("yes" if ok else "no" + (f" ({reason})" if reason else "")))
        if ok:
            return SUCCESS
        ctx.why = reason or f"{said} does not hold"
        return FAILURE

    def __repr__(self) -> str:
        return f"Condition({self.name!r}" + "".join(f", {k}={v!r}" for k, v in self.params.items()) + ")"


class _Composite(Node):
    def __init__(self, *children: Node):
        if not children:
            raise SpecError(f"a {type(self).__name__.lower()} needs at least one child")
        for c in children:
            if not isinstance(c, Node):
                raise SpecError(f"a {type(self).__name__.lower()}'s children are nodes, not {c!r}")
        self._children = tuple(children)

    def children(self) -> "tuple[Node, ...]":
        return self._children


class Sequence(_Composite):
    """Each child in turn: FAILURE at the first that fails, else SUCCESS."""

    def tick(self, ctx: Context) -> Status:
        for child in self._children:
            if self._tick_child(child, ctx) is FAILURE:
                return FAILURE
        return SUCCESS


class Fallback(_Composite):
    """Each child in turn until one succeeds: SUCCESS then, FAILURE when none does."""

    def tick(self, ctx: Context) -> Status:
        for k, child in enumerate(self._children, 1):
            if k > 1:
                ctx.note(f"that failed: trying the next way ({k}/{len(self._children)})")
            if self._tick_child(child, ctx) is SUCCESS:
                return SUCCESS
        return FAILURE


class _Decorator(Node):
    def __init__(self, child: Node):
        if not isinstance(child, Node):
            raise SpecError(f"a {type(self).__name__.lower()} wraps a node, not {child!r}")
        self.child = child

    def children(self) -> "tuple[Node, ...]":
        return (self.child,)


class Retry(_Decorator):
    """The child again until it succeeds, `attempts` tries in all."""

    def __init__(self, child: Node, attempts: int = 2):
        super().__init__(child)
        if not isinstance(attempts, int) or isinstance(attempts, bool) or attempts < 1:
            raise SpecError(f"a retry's attempts is a whole number of tries in all, at least 1, not {attempts!r}")
        self.attempts = attempts

    def label(self) -> str:
        return f"retry (up to {self.attempts} tries)"

    def tick(self, ctx: Context) -> Status:
        for k in range(1, self.attempts + 1):
            if k > 1:
                ctx.note(f"again: try {k}/{self.attempts}")
            if self._tick_child(self.child, ctx) is SUCCESS:
                return SUCCESS
        return FAILURE

    def __repr__(self) -> str:
        return f"Retry({self.child!r}, attempts={self.attempts})"


class Invert(_Decorator):
    """SUCCESS for the child's FAILURE, FAILURE for its SUCCESS."""

    def tick(self, ctx: Context) -> Status:
        if self._tick_child(self.child, ctx) is SUCCESS:
            ctx.why = f"{self.child.label()} succeeded, where it was to fail"
            return FAILURE
        return SUCCESS


class ForceSuccess(_Decorator):
    """The child, then SUCCESS whatever it came to."""

    def label(self) -> str:
        return "force_success (may fail)"

    def tick(self, ctx: Context) -> Status:
        if self._tick_child(self.child, ctx) is FAILURE:
            ctx.note("that failed, and may: going on")
        return SUCCESS


# Words that name no object in an Objects query: "every block" is "block".
_QUERY_STOPWORDS = {"the", "a", "an", "all", "every", "each", "any", "of"}


def _tokens(text: str) -> set:
    return {t for t in re.split(r"[^a-z0-9]+", str(text).lower()) if t} - _QUERY_STOPWORDS


class Objects:
    """
    A ForEach's items found on the table when the loop starts: every object
    with a position (not in the gripper), that may be acted on, whose name has
    all of `words` ("*", or no words: every one), less any that stands inside
    a container (Context.inside). Their scene names, in the scene's order.
    """

    def __init__(self, words: str = "*"):
        if not isinstance(words, str):
            raise SpecError(f"objects are asked for by words, not {words!r}")
        self.words = words

    def names(self, ctx: Context) -> list:
        want = set() if self.words.strip() == "*" else _tokens(self.words)
        out = []
        for o in ctx.scene_state.objects:
            if o.position is None or not o.interactable or not o.name:
                continue
            if want and not want <= _tokens(o.name):
                continue
            if ctx.inside is not None and ctx.inside(ctx.scene_state, o):
                continue
            out.append(o.name)
        return list(dict.fromkeys(out))

    def __repr__(self) -> str:
        return f"Objects({self.words!r})"


class ForEach(_Decorator):
    """The child once for each item, `var` set to it: FAILURE at the first that fails, else SUCCESS."""

    def __init__(self, var: str, items, child: Node):
        super().__init__(child)
        if not isinstance(var, str) or not var.isidentifier():
            raise SpecError(f"a for_each's variable is a name like thing, not {var!r}")
        if isinstance(items, str) or not isinstance(items, (list, tuple, Objects)):
            raise SpecError(f"a for_each goes over a list of words or {{\"objects\": words}}, not {items!r}")
        if not isinstance(items, Objects) and not all(isinstance(i, str) for i in items):
            raise SpecError(f"a for_each's list holds words, not {items!r}")
        self.var = var
        self.items = items if isinstance(items, Objects) else list(items)

    def label(self) -> str:
        over = (f"every {self.items.words!r} on the table" if isinstance(self.items, Objects)
                else ", ".join(self.items))
        return f"for each {self.var} in {over}"

    def tick(self, ctx: Context) -> Status:
        items = (self.items.names(ctx) if isinstance(self.items, Objects)
                 else [fill(i, ctx.variables) for i in self.items])
        if not items:
            ctx.note(f"for each {self.var}: there are none")
            return SUCCESS
        missing = object()
        outer = ctx.variables.get(self.var, missing)
        try:
            for k, item in enumerate(items, 1):
                ctx.variables[self.var] = item
                ctx.note(f"{self.var} = {item} ({k}/{len(items)})")
                if self._tick_child(self.child, ctx) is FAILURE:
                    return FAILURE
            return SUCCESS
        finally:
            if outer is missing:
                ctx.variables.pop(self.var, None)
            else:
                ctx.variables[self.var] = outer

    def __repr__(self) -> str:
        return f"ForEach({self.var!r}, {self.items!r}, {self.child!r})"


# ── Trees written as data ─────────────────────────────────────────────────────

_KINDS = ("action", "condition", "sequence", "fallback", "retry", "invert", "force_success", "for_each")


def build(spec, where: str = "the tree") -> Node:
    """
    A tree from plain data (the forms in this module's docstring): a dict with
    one of the node kinds as its key, or a list (a sequence). A Node is taken
    as it is. Raises SpecError, saying where, for anything that is not a tree.
    """
    if isinstance(spec, Node):
        return spec
    if isinstance(spec, (list, tuple)):
        if not spec:
            raise SpecError(f"{where}: an empty list (a sequence needs at least one step)")
        return Sequence(*(build(s, f"{where}[{i}]") for i, s in enumerate(spec)))
    if not isinstance(spec, Mapping):
        raise SpecError(f"{where}: a node is a dict (or a list, a sequence), not {spec!r}")
    kinds = [k for k in _KINDS if k in spec]
    if len(kinds) != 1:
        raise SpecError(f"{where}: a node has exactly one of {', '.join(_KINDS)}; this has "
                        f"{' and '.join(kinds) if kinds else 'none'} (keys: {', '.join(map(str, spec))})")
    kind = kinds[0]
    here = f"{where}.{kind}"
    rest = {k: v for k, v in spec.items() if k != kind}

    def only(*allowed):
        extra = sorted(set(rest) - set(allowed))
        if extra:
            raise SpecError(f"{where}: a {kind} takes no {', '.join(map(repr, extra))}"
                            + (f" (only {', '.join(map(repr, allowed))})" if allowed else ""))

    try:
        if kind == "action":
            return Action(spec["action"], **rest)
        if kind == "condition":
            return Condition(spec["condition"], **rest)
        if kind in ("sequence", "fallback"):
            only()
            children = spec[kind]
            if not isinstance(children, (list, tuple)) or not children:
                raise SpecError(f"{here}: a list of at least one node, not {children!r}")
            built = [build(c, f"{here}[{i}]") for i, c in enumerate(children)]
            return Sequence(*built) if kind == "sequence" else Fallback(*built)
        if kind == "retry":
            only("attempts")
            return Retry(build(spec["retry"], here), attempts=rest.get("attempts", 2))
        if kind in ("invert", "force_success"):
            only()
            child = build(spec[kind], here)
            return Invert(child) if kind == "invert" else ForceSuccess(child)
        only("in", "do")
        for key in ("in", "do"):
            if key not in rest:
                raise SpecError(f"{where}: a for_each needs {key!r} ({{\"for_each\": var, \"in\": items, "
                                "\"do\": node}})")
        items = rest["in"]
        if isinstance(items, Mapping):
            if set(items) != {"objects"}:
                raise SpecError(f"{where}.in: a list of words, or {{\"objects\": words}}, not {items!r}")
            items = Objects(items["objects"])
        return ForEach(spec["for_each"], items, build(rest["do"], f"{where}.do"))
    except SpecError as exc:
        if str(exc).startswith(where):
            raise
        raise SpecError(f"{where}: {exc}") from None
    except TypeError as exc:                          # a parameter name that is not a keyword, and the like
        raise SpecError(f"{where}: {exc}") from None


def trees(spec: "Mapping | None", name: str = "BEHAVIOUR_TREES") -> "dict[str, Node]":
    """{the words that run it: its tree}, each tree built (build()); {} for none. Raises SpecError."""
    if not spec:
        return {}
    if not isinstance(spec, Mapping):
        raise SpecError(f"{name} is {{the words that run it: its tree}}, not {type(spec).__name__}")
    out: "dict[str, Node]" = {}
    for words, tree in spec.items():
        if not isinstance(words, str) or not words.strip():
            raise SpecError(f"{name}: a tree is run by the words it is under, not {words!r}")
        out[words] = build(tree, f"{name}[{words!r}]")
    return out


# ── Checking a tree before it runs ────────────────────────────────────────────

def _signature(fn) -> "inspect.Signature | None":
    try:
        return inspect.signature(fn)
    except (TypeError, ValueError):
        return None


def _action_problems(node: Action, actions: Mapping, bound: frozenset) -> list:
    out = []
    info = actions.get(node.name)
    if info is None:
        return [f"{node.label()}: there is no action called '{node.name}' (/actions lists them)"]
    declared = dict(info.get("parameters") or {})
    sig = _signature(info.get("fn"))
    if sig is not None:
        named = {n: p for n, p in sig.parameters.items()
                 if n not in ("env", "scene_state") and p.kind not in (p.VAR_KEYWORD, p.VAR_POSITIONAL)}
        takes = set(declared) | set(named)
        for key in node.params:
            if key not in takes:
                out.append(f"{node.label()}: {node.name} takes no '{key}'"
                           + (f" (it takes {', '.join(sorted(takes))})" if takes else " (it takes nothing)"))
        # What dispatch would stop to ask for at the keyboard, in the middle of the tree.
        needed = [k for k in declared if (p := sig.parameters.get(k)) is None or p.default is p.empty]
        needed += [k for k, p in named.items() if k not in declared and p.default is p.empty]
        for key in needed:
            if key not in node.params:
                out.append(f"{node.label()}: {node.name} needs '{key}'")
    for var in sorted(_variables_in(node.params) - bound):
        out.append(f"{node.label()}: no for_each around it sets {{{var}}}")
    return out


def problems(tree: Node, actions: "Mapping | None" = None, conditions: "Mapping | None" = None) -> list:
    """
    What would stop tree running as written, said, against the actions and
    conditions registered (action_registry's, unless given): [] when nothing.
    """
    actions = ACTIONS if actions is None else actions
    conditions = CONDITIONS if conditions is None else conditions
    out: list = []

    def walk(node: Node, bound: frozenset) -> None:
        if isinstance(node, Action):
            out.extend(_action_problems(node, actions, bound))
        elif isinstance(node, Condition):
            said = _said(node.name, node.params)
            if node.name not in conditions:
                out.append(f"{said}: there is no condition called '{node.name}' "
                           f"(known: {', '.join(sorted(conditions))})")
            for var in sorted(_variables_in(node.params) - bound):
                out.append(f"{said}: no for_each around it sets {{{var}}}")
        elif isinstance(node, ForEach):
            if not isinstance(node.items, Objects):
                for var in sorted(_variables_in(node.items) - bound):
                    out.append(f"{node.label()}: no for_each around it sets {{{var}}}")
            walk(node.child, bound | {node.var})
            return
        for child in node.children():
            walk(child, bound)

    walk(tree, frozenset())
    return list(dict.fromkeys(out))


def outline(tree: Node, depth: int = 0) -> list:
    """The tree, one node a line, indented by depth: as it was built."""
    lines = ["  " * depth + tree.label()]
    for child in tree.children():
        lines.extend(outline(child, depth + 1))
    return lines


__all__ = ["Status", "SUCCESS", "FAILURE", "SpecError", "Context", "Node", "Action", "Condition", "Sequence",
           "Fallback", "Retry", "Invert", "ForceSuccess", "ForEach", "Objects", "build", "trees", "problems",
           "outline", "fill"]

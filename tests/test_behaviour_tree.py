"""
Behaviour trees (mrcf/behaviour_tree.py): a deployment's jobs written in
advance, run with no model asked. User, 2026-12-10: "someone may not have a GPU
or want to wait for a VLM so they should have the option of setting up a
behaviour tree instead".
"""

import numpy as np
import pytest

from mrcf import behaviour_tree as bt
from mrcf.interlock import MotionStopped
from mrcf.vlm import SceneObject, SceneState, register_action, register_condition


@register_action("_bt_pick", description="test", parameters={"object_name": "what to pick"})
def _bt_pick(env, scene_state, object_name, **_):
    return True


@register_action("_bt_home", description="test", always=True)
def _bt_home(env, scene_state, **_):
    return True


@register_action("_bt_hover", description="test", parameters={"object_name": "over what", "height": "how high"})
def _bt_hover(env, scene_state, object_name, height=None, **_):
    return True


@register_condition("_bt_is_red")
def _bt_is_red(params, scene_state):
    return "red" in str(params.get("object_name")), "it is not red"


def _ctx(fails=(), state=None, **kw):
    """A context whose steps are recorded; a step whose object is in `fails` fails (each name, as often as listed)."""
    ran, left = [], list(fails)

    def run(step):
        ran.append((step["action"], step.get("object_name")))
        if step.get("object_name") in left:
            left.remove(step.get("object_name"))
            return False, f"closed on nothing at {step.get('object_name')}"
        return True, ""
    return bt.Context(state or SceneState(), run=run, say=lambda text: None, **kw), ran


# ── How each node comes out ───────────────────────────────────────────────────

def test_a_sequence_stops_at_its_first_failure_and_says_why():
    ctx, ran = _ctx(fails=["b"])
    tree = bt.Sequence(bt.Action("pick", object_name="a"), bt.Action("pick", object_name="b"),
                       bt.Action("pick", object_name="c"))
    assert tree.tick(ctx) is bt.FAILURE
    assert ran == [("pick", "a"), ("pick", "b")]
    assert ctx.failed_step == {"action": "pick", "object_name": "b"} and "closed on nothing at b" in ctx.why
    assert ctx.steps == 2


def test_a_fallback_takes_the_first_way_that_works():
    ctx, ran = _ctx(fails=["the scoop"])
    tree = bt.Fallback(bt.Action("pick", object_name="the scoop"), bt.Action("pick_by_rim", object_name="the scoop"))
    assert tree.tick(ctx) is bt.SUCCESS
    assert ran == [("pick", "the scoop"), ("pick_by_rim", "the scoop")]
    ctx, ran = _ctx(fails=["x", "x"])
    assert bt.Fallback(bt.Action("pick", object_name="x"), bt.Action("nudge", object_name="x")).tick(ctx) is bt.FAILURE


def test_a_retry_tries_again_up_to_its_attempts_in_all():
    ctx, ran = _ctx(fails=["a", "a"])
    assert bt.Retry(bt.Action("pick", object_name="a"), attempts=3).tick(ctx) is bt.SUCCESS
    assert len(ran) == 3
    ctx, ran = _ctx(fails=["a", "a", "a"])
    assert bt.Retry(bt.Action("pick", object_name="a"), attempts=2).tick(ctx) is bt.FAILURE
    assert len(ran) == 2                                                   # never more than it was given


def test_invert_and_force_success():
    ctx, _ = _ctx(fails=["a"])
    assert bt.Invert(bt.Action("pick", object_name="a")).tick(ctx) is bt.SUCCESS
    assert bt.Invert(bt.Action("pick", object_name="b")).tick(ctx) is bt.FAILURE
    ctx, ran = _ctx(fails=["a"])
    tree = bt.Sequence(bt.ForceSuccess(bt.Action("pick", object_name="a")), bt.Action("pick", object_name="b"))
    assert tree.tick(ctx) is bt.SUCCESS and ran == [("pick", "a"), ("pick", "b")]     # a failed, and the rest went on


def test_for_each_sets_its_variable_for_each_item_and_puts_back_what_was_there():
    ctx, ran = _ctx()
    ctx.variables["thing"] = "outer"
    tree = bt.ForEach("thing", ["the red cap", "the blue scoop"], bt.Sequence(
        bt.Action("pick", object_name="{thing}"), bt.Action("place_in", container="the tub", note="{thing} away")))
    assert tree.tick(ctx) is bt.SUCCESS
    assert ran == [("pick", "the red cap"), ("place_in", None), ("pick", "the blue scoop"), ("place_in", None)]
    assert ctx.variables == {"thing": "outer"}
    ctx, _ = _ctx(fails=["the red cap"])
    assert tree.tick(ctx) is bt.FAILURE and ctx.variables == {}


def test_a_condition_asks_the_world_model_and_moves_nothing():
    held = SceneObject("red_cap", "a cap")                               # no position: in the gripper
    state = SceneState(objects=[held])
    ctx, ran = _ctx(state=state)
    assert bt.Condition("something_carried").tick(ctx) is bt.SUCCESS
    assert bt.Condition("nothing_carried").tick(ctx) is bt.FAILURE and "already carrying red_cap" in ctx.why
    assert bt.Condition("_bt_is_red", object_name="{x}").tick(ctx) is bt.FAILURE      # "{x}" is not red
    ctx.variables["x"] = "the red one"
    assert bt.Condition("_bt_is_red", object_name="{x}").tick(ctx) is bt.SUCCESS
    assert ran == [] and ctx.steps == 0


def test_a_check_that_raises_is_a_failure_not_the_end_of_the_session():
    @register_condition("_bt_broken")
    def broken(params, scene_state):
        raise KeyError("no such thing")

    ctx, _ = _ctx()
    assert bt.Condition("_bt_broken").tick(ctx) is bt.FAILURE and "raised KeyError" in ctx.why
    assert bt.Condition("_bt_no_such_condition").tick(ctx) is bt.FAILURE


def test_a_stop_is_not_a_failure_it_passes_straight_through():
    def run(step):
        raise MotionStopped("a hand over the table")
    ctx = bt.Context(SceneState(), run=run, say=lambda text: None)
    tree = bt.ForceSuccess(bt.Retry(bt.Action("pick", object_name="a"), attempts=3))
    with pytest.raises(MotionStopped):
        tree.tick(ctx)


def test_every_object_on_the_table_by_its_words_less_those_held_or_put_away():
    at = np.array([0.2, 0.0, 0.0])
    state = SceneState(objects=[
        SceneObject("red_block_p", "", position=at), SceneObject("blue_block_d", "", position=at),
        SceneObject("green_block_z", "", position=at), SceneObject("red_bottle", "", position=at),
        SceneObject("yellow_block_q", ""),                                          # in the gripper
        SceneObject("table_edge", "", interactable=False, position=at)])
    ctx, ran = _ctx(state=state, inside=lambda st, o: "tub" if o.name == "green_block_z" else None)
    tree = bt.ForEach("b", bt.Objects("every block"), bt.Action("pick", object_name="{b}"))
    assert tree.tick(ctx) is bt.SUCCESS
    assert [n for _, n in ran] == ["red_block_p", "blue_block_d"]
    assert bt.Objects("*").names(ctx) == ["red_block_p", "blue_block_d", "red_bottle"]
    assert bt.Objects("red").names(ctx) == ["red_block_p", "red_bottle"]
    assert bt.ForEach("b", bt.Objects("cup"), bt.Action("pick", object_name="{b}")).tick(ctx) is bt.SUCCESS


# ── Written as data ───────────────────────────────────────────────────────────

TIDY = {"sequence": [
    {"for_each": "thing", "in": ["the red cap", "the blue scoop"],
     "do": {"force_success": {"retry": [
         {"action": "pick", "object_name": "{thing}"},
         {"action": "place_in", "container": "the plastic tub"}], "attempts": 2}}},
    {"action": "home"}]}


def test_a_tree_written_as_data_is_the_same_tree():
    tree = bt.build(TIDY)
    assert isinstance(tree, bt.Sequence)
    assert bt.outline(tree) == [
        "sequence",
        "  for each thing in the red cap, the blue scoop",
        "    force_success (may fail)",
        "      retry (up to 2 tries)",
        "        sequence",
        "          pick {thing}",
        "          place_in the plastic tub",
        "  home"]
    ctx, ran = _ctx(fails=["the red cap"])
    assert tree.tick(ctx) is bt.SUCCESS
    assert ran == [("pick", "the red cap"), ("pick", "the red cap"), ("place_in", None),
                   ("pick", "the blue scoop"), ("place_in", None), ("home", None)]


def test_steps_in_the_planners_own_form_are_a_tree_too():
    """A task's steps (TASKS), nested parameters and all, are a sequence as they stand."""
    tree = bt.build([{"action": "pick", "parameters": {"object_name": "the cup"}}, {"action": "home"}])
    ctx, ran = _ctx()
    assert tree.tick(ctx) is bt.SUCCESS and ran == [("pick", "the cup"), ("home", None)]
    assert bt.build({"for_each": "b", "in": {"objects": "block"}, "do": {"invert": {"condition": "nothing_carried"}}})
    assert bt.trees(None) == {} and bt.trees({}) == {}
    built = bt.trees({"tidy up": TIDY, "home": {"action": "home"}})
    assert list(built) == ["tidy up", "home"] and isinstance(built["home"], bt.Action)
    node = bt.Action("mark_place", name="shelf")               # an action's own parameter called name
    assert node.step({}) == {"action": "mark_place", "name": "shelf"}


@pytest.mark.parametrize("spec, said", [
    ({"sequence": []}, "BEHAVIOUR_TREES['t'].sequence: a list of at least one node"),
    ([], "BEHAVIOUR_TREES['t']: an empty list"),
    ({"action": "pick", "sequence": [{"action": "home"}]}, "has action and sequence"),
    ({"pick": "the cup"}, "has none (keys: pick)"),
    ({"retry": {"action": "home"}, "attempts": 0}, "attempts is a whole number of tries in all, at least 1"),
    ({"retry": {"action": "home"}, "times": 3}, "a retry takes no 'times' (only 'attempts')"),
    ({"for_each": "x", "in": ["a"]}, "a for_each needs 'do'"),
    ({"for_each": "x", "in": "a, b", "do": {"action": "home"}}, "goes over a list of words"),
    ({"for_each": "x", "in": {"things": "a"}, "do": {"action": "home"}}, "or {\"objects\": words}"),
    ({"for_each": "two words", "in": ["a"], "do": {"action": "home"}}, "variable is a name like thing"),
    ({"sequence": [{"action": "home"}, "pick the cup"]}, "BEHAVIOUR_TREES['t'].sequence[1]: a node is a dict"),
    ({"invert": {"action": 7}}, "BEHAVIOUR_TREES['t'].invert: an action is named by its registered name"),
])
def test_what_is_not_a_tree_is_said_with_where(spec, said):
    with pytest.raises(bt.SpecError) as err:
        bt.trees({"t": spec})
    assert said in str(err.value)


def test_trees_are_named_by_the_words_that_run_them():
    with pytest.raises(bt.SpecError, match="run by the words"):
        bt.trees({"": {"action": "home"}})
    with pytest.raises(bt.SpecError, match="not list"):
        bt.trees([{"action": "home"}])


# ── Checked before it runs ────────────────────────────────────────────────────

def test_what_would_stop_a_tree_is_found_before_it_runs():
    tree = bt.build({"sequence": [
        {"action": "_bt_pik", "object_name": "the cup"},                      # no such action
        {"action": "_bt_pick", "objet_name": "the cup"},                      # a parameter misspelled, and so
        {"action": "_bt_hover", "object_name": "{thing}"},                    # no for_each sets thing
        {"condition": "_bt_is_blue"},
        {"for_each": "b", "in": {"objects": "block"}, "do": [
            {"action": "_bt_pick", "object_name": "{b}"}, {"action": "_bt_home"}]}]})
    found = bt.problems(tree)
    assert found == [
        "_bt_pik the cup: there is no action called '_bt_pik' (/actions lists them)",
        "_bt_pick the cup: _bt_pick takes no 'objet_name' (it takes object_name)",
        "_bt_pick the cup: _bt_pick needs 'object_name'",
        "_bt_hover {thing}: no for_each around it sets {thing}",
        found[4]]
    assert found[4].startswith("_bt_is_blue: there is no condition called '_bt_is_blue' (known: ")
    assert bt.problems(bt.build([{"action": "_bt_hover", "object_name": "a"}, {"condition": "_bt_is_red"}])) == []


def test_the_example_in_the_module_is_a_tree():
    """The module's docstring example, in both forms, as written there."""
    put_away = bt.Sequence(
        bt.ForEach("thing", ["the red cap", "the blue scoop"],
                   bt.ForceSuccess(bt.Retry(bt.Sequence(
                       bt.Action("pick", object_name="{thing}"),
                       bt.Action("place_in", container="the plastic tub"),
                   ), attempts=2))),
        bt.Action("home"))
    assert bt.outline(put_away) == bt.outline(bt.build(TIDY))
    takes = {"pick": {"object_name": "x"}, "place_in": {"container": "x"}, "home": {}}
    actions = {n: {"parameters": p, "fn": lambda env, scene_state, **_: True} for n, p in takes.items()}
    assert bt.problems(put_away, actions=actions) == []

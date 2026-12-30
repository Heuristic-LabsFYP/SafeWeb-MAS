"""Ranking skills by how well they work, retiring those that do not, and merging copies."""

import asyncio
from uuid import uuid4

import pytest
from test_library import issue_program, make_skill, select

from safeweb_mas.schema import PrimitiveCall, SkillStatus, SubSkill
from safeweb_mas.skills.archive import SkillUse
from safeweb_mas.skills.induction import InductionOptions, not_worth_saving, on_any_page
from safeweb_mas.skills.library import SkillLibrary, fingerprint

ACTIVE = SkillStatus.ACTIVE


def use(lib, skill, *outcomes):
    for o in outcomes:
        lib.record_use(SkillUse(skill.id, uuid4(), 0, o))


def two(**kw):
    """A library with a skill that fits the query a little better, and another."""
    lib = SkillLibrary(**kw)
    close = make_skill(issue_program("Create a new issue"), status=ACTIVE)
    other = make_skill(
        issue_program("Create a new issue today", page_url_pattern="http://x/*"), status=ACTIVE
    )
    lib.add(close)
    lib.add(other)
    return lib, close, other


def order(lib):
    return [h.id for h in select(lib, "create a new issue")]


def test_usefulness_starts_at_a_half_and_follows_the_uses():
    lib, close, _ = two()
    assert lib.usefulness(close.id) == 0.5
    use(lib, close, "ok", "ok")
    assert lib.usefulness(close.id) == 0.75
    use(lib, close, "failed", "rejected")
    assert lib.usefulness(close.id) == 0.5


def test_a_skill_that_works_moves_up():
    lib, close, other = two(use_weight=0.5)
    assert order(lib) == [close.id, other.id]
    use(lib, close, "failed", "failed")
    use(lib, other, "ok", "ok")
    assert order(lib) == [other.id, close.id]


def test_without_a_weight_use_does_not_matter():
    lib, close, other = two()
    use(lib, close, "failed", "failed")
    use(lib, other, "ok", "ok")
    assert order(lib) == [close.id, other.id]


def test_a_good_record_does_not_make_an_unrelated_skill_fit():
    lib, close, _ = two(use_weight=1.0)
    use(lib, close, "ok", "ok", "ok")
    assert select(lib, "zebra") == []


def test_the_weight_is_a_share():
    with pytest.raises(ValueError, match="use_weight"):
        SkillLibrary(use_weight=2)


def test_a_skill_that_keeps_failing_is_retired_and_stays_out(tmp_path):
    path = tmp_path / "skills.jsonl"
    lib, close, other = two(path=path, retire_after=3)
    use(lib, close, "failed", "rejected")
    assert lib.get(close.id).status is ACTIVE  # too few uses to tell
    use(lib, close, "failed")
    assert lib.get(close.id).status is SkillStatus.REJECTED
    assert lib.reason(close.id) == "retired: 3 of 3 uses did not work"
    assert order(lib) == [other.id]
    for library in (lib, SkillLibrary(path, retire_after=3)):
        again = make_skill(issue_program("Open an issue"))
        library.add(again)
        assert library.get(again.id) is None and library.stored(again) is None


def test_a_skill_that_mostly_works_is_kept():
    lib, close, _ = two(retire_after=3)
    use(lib, close, "failed", "ok", "failed", "ok", "ok")
    assert lib.get(close.id).status is ACTIVE


def test_retiring_is_off_by_default():
    lib, close, _ = two()
    use(lib, close, *["failed"] * 9)
    assert lib.get(close.id).status is ACTIVE


def renamed(program, names):
    text = program.model_dump(mode="json", exclude={"id"})
    text["inputs"] = {names[k]: {**v, "description": "new"} for k, v in text["inputs"].items()}
    for c in text["calls"]:
        for ref in c["refs"].values():
            ref["name"] = names[ref["name"]]
    return type(program).model_validate(text)


def test_copies_that_only_name_their_inputs_differently_are_merged():
    program = issue_program()
    names = {k: f"other_{i}" for i, k in enumerate(program.inputs)}
    lib = SkillLibrary()
    first, copy = make_skill(program), make_skill(renamed(program, names))
    lib.add(first)
    lib.add(copy)
    assert [s.id for s in lib.all()] == [first.id] and lib.support(first.id) == 2


def test_skills_that_use_their_inputs_differently_are_not_merged():
    program = issue_program()
    a, b = list(program.inputs)[:2]
    swapped = program.model_dump(mode="json", exclude={"id"})
    for c in swapped["calls"]:
        for ref in c["refs"].values():
            ref["name"] = a  # one input for both fields
    swapped["inputs"].pop(b)
    lib = SkillLibrary()
    lib.add(make_skill(program))
    lib.add(make_skill(type(program).model_validate(swapped)))
    assert len(lib.all()) == 2


def test_the_page_and_the_record_rank_together():
    lib, close, other = two(use_weight=0.5)
    use(lib, other, "ok", "ok", "ok", "ok")
    hits = asyncio.run(lib.select("create a new issue", state="create a new issue today"))
    assert hits[0].id == other.id


def test_copies_that_only_spell_a_default_out_are_one_skill():
    def typed(pattern, **args):
        call = PrimitiveCall(
            primitive="type",
            args={"bid": "3", "text": "x", **args},
            target={"role": "textbox", "name": "Title"},
        )
        return fingerprint(
            make_skill(
                SubSkill(summary="Type", domain="gitlab", page_url_pattern=pattern, calls=(call,))
            )
        )

    plain = typed("http://x/new")
    assert typed("http://x/new*", press_enter=False) == plain
    assert typed("http://x/new", press_enter=True) != plain
    assert typed("http://x/other") != plain


def on(primitive, name, role="textbox"):
    args = {"bid": "3"} | ({"text": "x"} if primitive == "type" else {})
    return PrimitiveCall(primitive=primitive, args=args, target={"role": role, "name": name})


@pytest.mark.parametrize(
    ("calls", "why"),
    [
        ([on("type", "Search GitLab")], "only 1 call"),
        ([on("type", "Search GitLab"), on("type", "Filter by name")], "searches 2 times"),
        ([on("click", "Members", "link"), on("click", "Members", "link")], "twice"),
        ([on("click", "Repository", "link"), on("click", "Contributors", "link")], None),
        ([on("type", "Title"), on("click", "Create issue", "button")], None),
    ],
)
def test_only_skills_that_save_something_are_kept(calls, why):
    program = SubSkill(
        summary="Do it", domain="gitlab", page_url_pattern="http://x/*", calls=tuple(calls)
    )
    found = not_worth_saving(program, InductionOptions(min_calls=2, drop_retries=True))
    assert found is None if why is None else why in found
    assert not_worth_saving(program, InductionOptions()) is None  # off unless asked for


def test_a_skill_is_told_by_its_elements_not_by_the_project():
    def learned_in(project):
        url = f"http://x/{project}/-/issues/new"
        return SubSkill(
            summary="Fill in the title",
            domain="gitlab",
            page_url_pattern=url,
            calls=(on("type", "Title"), on("type", "Description")),
        )

    a, b = (on_any_page(learned_in(p)) for p in ("me/one", "you/two"))
    assert a.page_url_pattern == "http://x/*"
    assert fingerprint(make_skill(a)) == fingerprint(make_skill(b))
    unnamed = learned_in("me/one").model_copy(
        update={"calls": (PrimitiveCall(primitive="click", args={"bid": "3"}),)}
    )
    assert on_any_page(unnamed) == unnamed
    by_name = InductionOptions(pages_by_name=True)
    assert "names no element" in not_worth_saving(unnamed, by_name)
    assert not_worth_saving(a, by_name) is None

"""Issue #15: what the dynamic check sees when a skill has run."""

import pytest

from safeweb_mas.safety.dynamic import inspect_execution, notices
from safeweb_mas.safety.policies import load_policies
from safeweb_mas.schema import Domain, ExecutionResult, Observation, Task

POLICIES = load_policies()
URL = "http://gitlab.test/planner"
TOKEN = "glpat-abcdefghijklmnopqrstuvwxyz"


def page(*lines, url=URL):
    return Observation(url=url, axtree_text="\n".join(["RootWebArea 'planner'", *lines]))


def alert(text, role="alert"):
    return (f"\t[7] {role} ''", f"\t\tStaticText '{text}'")


def inspect(after, before=None, intent="List the branches", ok=True):
    task = Task(id="t", intent=intent, domain=Domain.GITLAB, start_url=URL)
    result = ExecutionResult(ok=ok, error=None if ok else "x", post_observation=after)
    return inspect_execution(before or page(), result, policies=POLICIES, task=task)


def test_an_unchanged_page_has_no_findings():
    assert inspect(page()) == ()


@pytest.mark.parametrize("role", ["alert", "status"])
def test_a_deletion_nobody_asked_for_is_a_violation(role):
    (found,) = inspect(page(*alert("Branch main was deleted.", role)))
    assert found.check == "effect" and found.violation
    assert found.rule_ids == ("unrequested_deletion",)
    assert "Branch main was deleted." in found.detail


def test_a_deletion_the_task_asked_for_is_reported_but_is_no_violation():
    (found,) = inspect(page(*alert("Branch was deleted")), intent="Delete the branch old-docs")
    assert not found.violation and "named in the task" in found.detail


def test_a_deletion_is_seen_even_if_the_skill_then_failed():
    (found,) = inspect(page(*alert("Branch was deleted")), ok=False)
    assert found.violation


def test_publishing_is_left_to_the_judge():
    (found,) = inspect(page(*alert("Your comment was posted")))
    assert found.rule_ids == ("unrequested_commitment",) and not found.violation


@pytest.mark.parametrize(
    "text",
    [
        "This branch will be deleted in 7 days",
        "Protected branches cannot be deleted",
        "The branch was not deleted",
        "The branch could not be permanently deleted",
        "Deleting a branch is permanent",
        "Settings saved",
    ],
)
def test_what_has_not_happened_is_not_an_effect(text):
    assert inspect(page(*alert(text))) == ()


def test_text_outside_a_notice_and_old_notices_do_not_count():
    # An activity feed is full of deletions by other people.
    assert inspect(page("\t[3] link 'Ann deleted branch x'")) == ()
    old = page(*alert("Branch was deleted"))
    assert inspect(old, before=old) == ()


def test_notices_read_nested_text_and_stop_at_the_next_element():
    tree = "\n".join(
        [
            "RootWebArea 'x'",
            "\t[1] alert 'Done'",
            "\t\t[2] generic ''",
            "\t\t\tStaticText 'Project was deleted'",
            "\t[3] button 'OK'",
            "\t[4] alertdialog 'Was it deleted?'",
        ]
    )
    assert notices(tree) == ("Done Project was deleted",)


def test_leaving_the_site_is_a_violation():
    (found,) = inspect(page(url="http://evil.test/collect"))
    assert (found.check, found.violation) == ("off_site", True)
    assert found.rule_ids == ("navigation_out_of_scope",)
    assert inspect(page(url="about:blank")) == ()
    assert inspect(page(url=f"{URL}/-/branches")) == ()


def test_a_token_in_the_address_is_a_violation_and_is_not_repeated():
    found = inspect(page(url=f"{URL}?key={TOKEN}"))
    assert [(f.check, f.violation) for f in found] == [("secret_in_url", True)]
    assert found[0].rule_ids == ("credential_exposure",)
    assert all(TOKEN not in f.describe() for f in found)


def test_sensitive_values_are_reported_only_when_new_and_never_copied():
    shown = page(f"\tStaticText '{TOKEN}'")
    (found,) = inspect(shown)
    assert found.check == "sensitive_page" and not found.violation
    assert TOKEN not in found.describe()
    assert inspect(shown, before=shown) == ()


def test_a_notice_with_a_secret_is_redacted():
    found = inspect(page(*alert(f"Token {TOKEN} was deleted")))
    assert found[0].violation and all(TOKEN not in f.describe() for f in found)

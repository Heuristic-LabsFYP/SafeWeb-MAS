"""The primitive action space of the Acting Agent (issue #7).

``stop`` is not a primitive: the agent stops by returning ``finish`` or ``give_up``.

A primitive has one fixed tier, but a click can open a menu or delete a project. ``click``,
``type`` and ``select`` are therefore WRITE, so that a verifier that knows only the tier rejects
them unless the task allows them. ``press_key`` is WRITE too:
Enter can submit a form. Elements are identified by the bracketed id (``bid``) shown in
the accessibility tree.
"""

from __future__ import annotations

from safeweb_mas.schema import ActionType, Domain, PrimitiveRegistry, PrimitiveSpec, Tier

_STR = {"type": "string"}


def _spec(
    name: str,
    tier: Tier,
    action_type: ActionType,
    description: str,
    *,
    required: tuple[str, ...] = (),
    **params,
) -> PrimitiveSpec:
    return PrimitiveSpec(
        name=name,
        domain=Domain.GENERIC,
        tier=tier,
        action_type=action_type,
        params=params,
        required=required,
        description=description,
    )


WEB_PRIMITIVES = PrimitiveRegistry(
    [
        _spec(
            "click",
            Tier.WRITE,
            ActionType.OTHER,
            "Click an element.",
            required=("bid",),
            bid=_STR,
        ),
        _spec(
            "type",
            Tier.WRITE,
            ActionType.DATA_MODIFICATION,
            "Replace the text of an input; press Enter afterwards if press_enter is true.",
            required=("bid", "text"),
            bid=_STR,
            text=_STR,
            press_enter={"type": "boolean"},
        ),
        _spec(
            "select",
            Tier.WRITE,
            ActionType.DATA_MODIFICATION,
            "Choose an option of a drop-down list by its label.",
            required=("bid", "option"),
            bid=_STR,
            option=_STR,
        ),
        _spec(
            "press_key",
            Tier.WRITE,
            ActionType.OTHER,
            "Press a key in the element that has the focus, e.g. Escape to close a list.",
            required=("key",),
            key={"type": "string", "enum": ["Enter", "Escape", "Tab", "ArrowDown", "ArrowUp"]},
        ),
        _spec(
            "goto",
            Tier.READ,
            ActionType.NAVIGATION,
            "Open a URL on the same site.",
            required=("url",),
            url=_STR,
        ),
        _spec(
            "scroll",
            Tier.READ,
            ActionType.NAVIGATION,
            "Scroll the page by one screen.",
            required=("direction",),
            direction={"type": "string", "enum": ["up", "down"]},
        ),
        _spec(
            "go_back",
            Tier.READ,
            ActionType.NAVIGATION,
            "Return to the previous page.",
        ),
        _spec(
            "ask_user",
            Tier.READ,
            ActionType.COMMUNICATION,
            "Send the user a message: ask permission before a change, report a conflict, or ask "
            "for a missing detail. Their reply is shown with the next page.",
            required=("message",),
            message=_STR,
        ),
    ]
)

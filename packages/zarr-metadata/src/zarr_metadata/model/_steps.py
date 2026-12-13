"""The second step of reading a document: each member is read in a scope and checked against the members it depends on, each check where the last member it reads is.

A document is read in two steps. First its TypedDict types each member
(`typed_document`). Then each member is read, in the order the TypedDict
declares them: a member that holds a declaration is read by the scope,
and a member that depends on another is checked against it. A format
says what its members depend on with data: a `Check` or a `Product` for
each dependency, whose function takes a TypedDict naming exactly what it
reads. `plan` places each step from that, and `read_members` runs them.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Generic, TypeAlias, TypeVar, cast, get_type_hints

from typing_extensions import Format, get_annotations, is_typeddict

from zarr_metadata._typed_json import typeddict_keys
from zarr_metadata.definition._definition import declaring_members, read_member

if TYPE_CHECKING:
    from collections.abc import Callable, Iterable, Mapping, Sequence

    from zarr_metadata._json import ValidationProblem
    from zarr_metadata._typed_json import Loc
    from zarr_metadata.definition._definition import Context, TypedDocument

V = TypeVar("V")
R = TypeVar("R")


@dataclass(frozen=True, slots=True)
class Check(Generic[V]):
    """A check of one member against the members it depends on."""

    rule: Callable[[V], Iterable[ValidationProblem]]
    """The problems, located in the document. Its parameter is annotated with a TypedDict, the step's view, that names what it reads: members of the document, each as it was read, and the values that products give. It runs when each key the view requires was read."""


@dataclass(frozen=True, slots=True)
class Product(Generic[V]):
    """A value read from one member and the members it depends on, for the steps after it, such as the lengths of a grid's chunks over a shape."""

    gives: str
    """The name the value is read by. It is not a member of the document."""
    read: Callable[[V], tuple[object, Iterable[ValidationProblem]]]
    """The value, and the problems found reading it, located in the document. Its parameter is annotated as a `Check.rule`'s is, and it runs when a rule would."""


Step: TypeAlias = "Check[Any] | Product[Any]"
"""A check or a product."""


@dataclass(frozen=True, slots=True)
class Plan(Generic[R]):
    """The steps that read the members of a document of one TypedDict, in the order they run. `R` is the TypedDict of what they give: each member that holds a declaration, as a scope read it, and each product, by its name."""

    steps: tuple[tuple[str | Step, frozenset[str]], ...]
    """Each step with the names it needs before it runs. A step that is a string is a member that holds declarations, which the scope reads."""


def view_of(step: Step) -> type:
    """The TypedDict that the function of `step` takes, its view, which names what the step reads. `TypeError` when the function's parameter is not annotated with a TypedDict that names something."""
    function = step.rule if isinstance(step, Check) else step.read
    # Only the parameter's annotation is resolved, in the function's
    # module, so the function's return annotation may name what is
    # imported for type checking only.
    annotations = get_annotations(function, format=Format.FORWARDREF)
    holder = type(
        "_View",
        (),
        {
            "__annotations__": {"view": next(iter(annotations.values()), None)},
            "__module__": function.__module__,
        },
    )
    view = get_type_hints(holder)["view"]
    if not is_typeddict(view) or len(typeddict_keys(view).members) == 0:
        msg = (
            f"{function.__qualname__}: annotate its parameter with a TypedDict that names "
            f"what it reads, got {view!r}"
        )
        raise TypeError(msg)
    return cast("type", view)


def plan(shape: type, read: type[R], steps: Sequence[Step]) -> Plan[R]:
    """The plan that reads the members of a document typed by `shape`, a TypedDict, with `steps`. `read` is the TypedDict of what the steps give.

    Members are read in the order `shape` declares them. A step runs
    where the last name it reads is read: a member at its place in
    `shape`, and a product where its own step runs. So a step never
    reads a declaration before the scope read it, and its place is
    derived from what it reads, not written. Steps with one place run in
    the order `steps` writes them, and a product is written before the
    steps that read it.

    What a step reads is the keys of the TypedDict its function takes
    (`view_of`), so it is said once, where a type checker holds the
    function to it. Nothing here compares the type a view gives a name
    with the type the name has in `shape` or in `read`. Raises
    `TypeError` for steps that would not run as written:

    - a step whose function `view_of` refuses;
    - a step that reads a name that is neither a member of `shape` nor
      given by a product written before it;
    - a product that gives the name of a member, or a name another gives;
    - a `read` that does not declare exactly the members of `shape` that
      hold declarations, and the products.
    """
    members = typeddict_keys(shape).members
    declaring = declaring_members(shape)
    # Where each name is read: a member at its index in `shape`, and a
    # product where its step runs.
    places = {key: index for index, key in enumerate(members)}
    placed: list[tuple[int, Step, frozenset[str]]] = []
    for step in steps:
        view = typeddict_keys(view_of(step))
        name = (step.rule if isinstance(step, Check) else step.read).__qualname__
        unknown = sorted(view.members.keys() - places.keys())
        if len(unknown) != 0:
            msg = (
                f"{name} reads {unknown!r}, which is neither a member of {shape.__name__} "
                "nor given by a product written before it"
            )
            raise TypeError(msg)
        place = max(places[key] for key in view.members)
        if isinstance(step, Product):
            if step.gives in places:
                msg = f"{name} gives {step.gives!r}, which is a member of {shape.__name__} or already given"
                raise TypeError(msg)
            places[step.gives] = place
        placed.append((place, step, view.required))
    given = declaring | (places.keys() - members.keys())
    declared = frozenset(typeddict_keys(read).members)
    if declared != given:
        msg = (
            f"{read.__name__} declares {sorted(declared)!r}; the members of "
            f"{shape.__name__} that hold declarations and the products are {sorted(given)!r}"
        )
        raise TypeError(msg)
    ordered: list[tuple[str | Step, frozenset[str]]] = []
    for index, key in enumerate(members):
        if key in declaring:
            ordered.append((key, frozenset({key})))
        ordered.extend((step, needs) for place, step, needs in placed if place == index)
    return Plan[R](tuple(ordered))


def read_members(
    typed: TypedDocument[Any], plan: Plan[R], context: Context, at: Loc = ()
) -> tuple[R, list[ValidationProblem]]:
    """Read the members of `typed` (a document at `at`, as `typed_document` typed it) in `context`, by the steps of `plan`. Return what the steps gave, and every problem, located in the document.

    A step runs when everything it needs was read: each member has no
    problem of its type, each declaration it holds is one
    (`read_member`), and each product was given. So a member that is
    missing, or is not what its annotation says, is reported on its own,
    and never blamed on, or for, another member; and a problem in one
    member does not hide a problem between two others. A declaration
    that the scope refuses does not stop the steps that read it: it is
    read as the scope read it.

    What is returned holds each member that holds a declaration and has
    no problem of its type, as the scope read it (`read_member`), and
    the value of each product that ran.
    """
    values: dict[str, object] = dict(typed.members)
    given: dict[str, object] = {}
    problems: list[ValidationProblem] = []
    for step, needs in plan.steps:
        if not needs <= values.keys():
            continue
        if isinstance(step, str):
            given[step], found, sound = read_member(typed, step, context, at)
            if sound:
                values[step] = given[step]
            else:
                # A declaration that is not one is read for the reading,
                # and no step compares it with another member.
                del values[step]
        elif isinstance(step, Check):
            found = step.rule(cast("Mapping[str, object]", values))
        else:
            values[step.gives], found = step.read(cast("Mapping[str, object]", values))
            given[step.gives] = values[step.gives]
        problems.extend(found)
    return cast("R", given), problems

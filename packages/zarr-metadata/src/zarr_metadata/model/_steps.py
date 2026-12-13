"""The second step of reading a document: each member is read in a scope and checked against the members it depends on, each check where the last member it reads is.

A document is read in two steps. First its TypedDict types each member
(`typed_document`). Then each member is read, in the order the TypedDict
declares them: a member that holds a declaration is read by the scope,
and a member that depends on another is checked against it. A format
says what its members depend on with data: a `Check` or a `Product` for
each dependency, with a TypedDict, its view, that names exactly what it
reads. `plan` places each step from that, and `read_members` runs them.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Generic, TypeAlias, TypeVar, cast, get_type_hints

from typing_extensions import is_typeddict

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

    view: type[V]
    """A TypedDict that names what the check reads: members of the document, each as it was read, and the values that products give. The check runs when each key the view requires was read. A key it does not require is a member a document may leave out: the check runs without it when the document has none, and does not run when the document has one that could not be read."""
    rule: Callable[[V], Iterable[ValidationProblem]]
    """The problems, located in the document. It takes the view, so a type checker holds it to what the view names."""


@dataclass(frozen=True, slots=True)
class Product(Generic[V]):
    """A value read from one member and the members it depends on, for the steps after it, such as the lengths of a grid's chunks over a shape."""

    view: type[V]
    """A TypedDict that names what the product is read from, as a `Check.view` does. The product is read when a check with that view would run."""
    gives: str
    """The name the value is read by. It is not a member of the document."""
    read: Callable[[V], tuple[object, Iterable[ValidationProblem]]]
    """The value, and the problems found reading it, located in the document."""


Step: TypeAlias = "Check[Any] | Product[Any]"
"""A check or a product."""


@dataclass(frozen=True, slots=True)
class Plan(Generic[R]):
    """The steps that read the members of a document of one TypedDict, in the order they run. `R` is the TypedDict of what they give: each member that holds a declaration, as a scope read it, and each product, by its name."""

    steps: tuple[tuple[str | Step, frozenset[str], frozenset[str]], ...]
    """Each step with the names its view requires, and the names its view does not require. A step that is a string is a member that holds declarations, which the scope reads."""


def _plain(annotation: object) -> object:
    """`annotation` without `Annotated` metadata at any level: the type a type checker compares."""
    holder = type("_Plain", (), {"__annotations__": {"value": annotation}})
    return get_type_hints(holder)["value"]


def plan(shape: type, read: type[R], steps: Sequence[Step]) -> Plan[R]:
    """The plan that reads the members of a document typed by `shape`, a TypedDict, with `steps`. `read` is the TypedDict of what the steps give.

    Members are read in the order `shape` declares them. A step runs
    where the last name its view reads is read: a member at its place in
    `shape`, and a product where its own step runs. So a step never
    reads a declaration before the scope read it, and its place is
    derived from what it reads, not written. Steps with one place run in
    the order `steps` writes them, and a product is written before the
    steps that read it.

    A step's function is passed each name as it was read: a declaration
    or a product as `read` types it, and any other member as `shape`
    does. A type checker holds the function to its view, and cannot
    compare the view with `shape` or `read`, so that is done here.
    Raises `TypeError` for steps that would not run as written:

    - a `read` that does not declare exactly the members of `shape` that
      hold declarations, and the products;
    - a step whose view is not a TypedDict with at least one key;
    - a step that reads a name that is neither a member of `shape` nor
      given by a product written before it;
    - a step whose view gives a name another type than it is read as;
    - a step whose view does not require a name that is not a member a
      document of `shape` may leave out;
    - a product that gives the name of a member, or a name another gives.
    """
    members = typeddict_keys(shape).members
    loose = members.keys() - typeddict_keys(shape).required
    declaring = declaring_members(shape)
    given = typeddict_keys(read).members
    gives = declaring | {step.gives for step in steps if isinstance(step, Product)}
    if frozenset(given) != gives:
        msg = (
            f"{read.__name__} declares {sorted(given)!r}; the members of "
            f"{shape.__name__} that hold declarations and the products are {sorted(gives)!r}"
        )
        raise TypeError(msg)
    # Where each name is read: a member at its index in `shape`, and a
    # product where its step runs.
    places = {key: index for index, key in enumerate(members)}
    placed: list[tuple[int, Step, frozenset[str], frozenset[str]]] = []
    for step in steps:
        if not is_typeddict(step.view) or len(typeddict_keys(step.view).members) == 0:
            msg = f"the view of a step is a TypedDict with at least one key, got {step.view!r}"
            raise TypeError(msg)
        name = step.view.__name__
        view = typeddict_keys(step.view)
        unknown = sorted(view.members.keys() - places.keys())
        if len(unknown) != 0:
            msg = (
                f"{name} reads {unknown!r}, which is neither a member of {shape.__name__} "
                "nor given by a product written before it"
            )
            raise TypeError(msg)
        for key, (annotation, _) in view.members.items():
            has = (members if key in members and key not in declaring else given)[key][0]
            if _plain(annotation) != _plain(has):
                msg = (
                    f"{name} reads {key!r} as {_plain(annotation)!r}; it is read as {_plain(has)!r}"
                )
                raise TypeError(msg)
        place = max(places[key] for key in view.members)
        if isinstance(step, Product):
            if step.gives in places:
                msg = f"{name} gives {step.gives!r}, which is a member of {shape.__name__} or already given"
                raise TypeError(msg)
            places[step.gives] = place
        optional = frozenset(view.members.keys() - view.required)
        if not optional <= loose:
            msg = (
                f"{name} does not require {sorted(optional - loose)!r}; only a member that "
                f"a document of {shape.__name__} may leave out can be read that way"
            )
            raise TypeError(msg)
        placed.append((place, step, view.required, optional))
    ordered: list[tuple[str | Step, frozenset[str], frozenset[str]]] = []
    for index, key in enumerate(members):
        if key in declaring:
            ordered.append((key, frozenset({key}), frozenset()))
        ordered.extend(
            (step, needs, optional) for place, step, needs, optional in placed if place == index
        )
    return Plan[R](tuple(ordered))


def read_members(
    typed: TypedDocument[Any], plan: Plan[R], context: Context, at: Loc = ()
) -> tuple[R, list[ValidationProblem]]:
    """Read the members of `typed` (a document at `at`, as `typed_document` typed it) in `context`, by the steps of `plan`. Return what the steps gave, and every problem, located in the document.

    A step runs when everything its view requires was read: each member
    has no problem of its type, each declaration it holds is one
    (`read_member`), and each product was given. A name its view does
    not require is a member a document may leave out. It stops the step
    in the same way when the document has it, and the step runs without
    it when the document does not. A document that writes a member
    wrongly does not mean what a document without it means. So a member that is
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
    # Each member the document has that could not be read.
    unread = set(typed.mistyped)
    for step, needs, optional in plan.steps:
        if not (needs <= values.keys() and unread.isdisjoint(optional)):
            continue
        if isinstance(step, str):
            given[step], found, sound = read_member(typed, step, context, at)
            if sound:
                values[step] = given[step]
            else:
                # A declaration that is not one is read for the reading,
                # and no step compares it with another member.
                del values[step]
                unread.add(step)
        elif isinstance(step, Check):
            found = step.rule(cast("Mapping[str, object]", values))
        else:
            values[step.gives], found = step.read(cast("Mapping[str, object]", values))
            given[step.gives] = values[step.gives]
        problems.extend(found)
    return cast("R", given), problems

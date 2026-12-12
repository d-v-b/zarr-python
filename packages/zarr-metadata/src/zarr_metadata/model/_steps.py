"""The second step of reading a document: each member is read in a scope and checked against the members it depends on, in an order derived from what each check reads.

A document is read in two steps, whatever its format. First its TypedDict
types each member (`typed_document`). Then each member is read: a member
that holds a declaration is read by the scope, and a member that depends
on another is checked against it. A format says what its members depend
on with data: a `Check` or a `Product` for each dependency, whose
function takes a TypedDict naming exactly what it reads. `plan` derives
the order the steps run in from that, and `read_members` runs them.
"""

from __future__ import annotations

import inspect
from dataclasses import dataclass
from graphlib import TopologicalSorter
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

    at: str
    """The member the check is at: the one its problems belong to. It sets the check's place among the steps."""
    rule: Callable[[V], Iterable[ValidationProblem]]
    """The problems, located in the document. Its parameter is annotated with a TypedDict that names what it reads: members of the document, each as it was read, and the values that products give. It runs when each key that TypedDict requires was read."""


@dataclass(frozen=True, slots=True)
class Product(Generic[V]):
    """A value read from one member and the members it depends on, for the steps after it, such as the lengths of a grid's chunks over a shape."""

    gives: str
    """The name the value is read by. It is not a member of the document."""
    at: str
    """The member the product is at: the one its problems belong to. It sets the product's place among the steps."""
    read: Callable[[V], tuple[object, Iterable[ValidationProblem]]]
    """The value, and the problems found reading it, located in the document. Its parameter is annotated as a `Check.rule`'s is, and it runs when a rule would."""


Step: TypeAlias = "Check[Any] | Product[Any]"
"""A check or a product."""


@dataclass(frozen=True, slots=True)
class Plan(Generic[R]):
    """The steps that read the members of a document of one TypedDict, in the order they run."""

    read: type[R]
    """The TypedDict of what the steps give: each member that holds a declaration, as a scope read it, and each product, by its name."""
    steps: tuple[tuple[str | Step, frozenset[str]], ...]
    """Each step with the names it needs before it runs. A step that is a string is a member that holds declarations, which the scope reads."""


def _plain(annotation: object) -> object:
    """`annotation` without `Annotated` metadata at any level: the type a type checker compares."""
    holder = type("_Plain", (), {"__annotations__": {"value": annotation}})
    return get_type_hints(holder)["value"]


def _function(step: Step) -> Callable[..., object]:
    """The function of `step`: a check's rule, or a product's read."""
    return step.rule if isinstance(step, Check) else step.read


def view_of(step: Step) -> type:
    """The TypedDict that the function of `step` takes, which names what the step reads.

    Raises `TypeError` when the function is not a plain function (one a
    `def` makes, or a wrapper that `functools.wraps` made of one), takes
    anything but one parameter that can be passed by position, or does
    not annotate that parameter with a TypedDict that resolves in its
    module.
    """
    name = getattr(_function(step), "__qualname__", repr(_function(step)))
    # A wrapper says what it takes through the function it wraps.
    function = inspect.unwrap(_function(step))
    if not inspect.isfunction(function):
        msg = (
            f"{name}: a step's function is a plain function, got {function!r}; "
            "write a function that takes what the step reads and calls it"
        )
        raise TypeError(msg)
    code = function.__code__
    if (
        code.co_argcount != 1
        or code.co_kwonlyargcount != 0
        or code.co_flags & (inspect.CO_VARARGS | inspect.CO_VARKEYWORDS) != 0
    ):
        msg = f"{name}: a step's function takes one parameter, what it reads"
        raise TypeError(msg)
    # Only the parameter's annotation is resolved, in the function's
    # module, so the function's return annotation may name what is
    # imported for type checking only.
    try:
        annotations = get_annotations(function, format=Format.FORWARDREF)
        annotation = annotations.get(code.co_varnames[0], inspect.Parameter.empty)
        holder = type(
            "_View",
            (),
            {"__annotations__": {"view": annotation}, "__module__": function.__module__},
        )
        view = get_type_hints(holder)["view"]
    except Exception as error:
        msg = f"{name}: {error}; the type of what it reads must resolve in its module"
        raise TypeError(msg) from error
    if not (isinstance(view, type) and is_typeddict(view)):
        msg = (
            f"{name}: annotate its parameter with a TypedDict that names what it reads, "
            f"got {view!r}"
        )
        raise TypeError(msg)
    return view


def _label(step: Step) -> str:
    """How an error names `step`."""
    if isinstance(step, Product):
        return f"the product {step.gives!r}"
    return f"the check {getattr(step.rule, '__qualname__', repr(step.rule))} at {step.at!r}"


def plan(shape: type, read: type[R], steps: Sequence[Step]) -> Plan[R]:
    """The plan that reads the members of a document typed by `shape`, a TypedDict, with `steps`. `read` is the TypedDict of what the steps give.

    The order is derived, not written. A step runs after every step that
    gives what it reads: after the scope read a member that holds a
    declaration, and after the product that gives a value. Among the
    steps that could run next, the one at the member `shape` declares
    first runs, then the one written first in `steps`. So members are
    read in the order the TypedDict declares them, except where a
    dependency says otherwise. The order `steps` is written in decides
    only which of two steps at one member runs first, when both could.

    What a step reads is the keys of the TypedDict its function takes
    (`view_of`), so it is said once, where a type checker holds the
    function to it. Raises `TypeError` for steps that cannot be planned:

    - a `shape` or a `read` that is not a TypedDict;
    - a step listed twice;
    - a step whose function `view_of` refuses;
    - a step at a member `shape` does not declare, or whose view does
      not require the member it is at;
    - a product that gives the name of a member, or a name another gives;
    - a step that reads a name that is neither a member nor given;
    - a step that reads a name as another type than it has: the type in
      `read` for a declaration or a product, and the type in `shape`
      for any other member;
    - a `read` that does not declare exactly the members of `shape` that
      hold declarations, and the products, or that requires one: a
      member that was not read is not in what the steps give.

    `read` is the one statement of the type each declaration and each
    product is read as: every view is held to it. Nothing here compares
    it with what a product's function returns, or with the annotation
    of the member that holds a declaration; a type checker holds each
    product's function to its own annotation.

    Steps that depend on each other in a circle raise
    `graphlib.CycleError`.
    """
    for named in (shape, read):
        if not is_typeddict(named):
            msg = f"expected a TypedDict, got {named!r}"
            raise TypeError(msg)
    if len(frozenset(steps)) != len(steps):
        msg = "a step is listed twice"
        raise TypeError(msg)
    declared = typeddict_keys(shape).members
    order = {key: index for index, key in enumerate(declared)}
    declaring = declaring_members(shape)
    given = typeddict_keys(read).members
    if len(typeddict_keys(read).required) != 0:
        msg = (
            f"{read.__name__} requires {sorted(typeddict_keys(read).required)!r}; "
            "what the steps give holds a name only when it was read, so no key is required"
        )
        raise TypeError(msg)
    products: dict[str, Product[Any]] = {}
    for step in steps:
        if step.at not in declared:
            msg = f"{_label(step)} is at a member {shape.__name__} does not declare"
            raise TypeError(msg)
        if not isinstance(step, Product):
            continue
        if step.gives in declared or step.gives in products:
            taken = "a member of the document" if step.gives in declared else "given twice"
            msg = f"{_label(step)} gives a name that is {taken}"
            raise TypeError(msg)
        products[step.gives] = step
    if frozenset(given) != declaring | frozenset(products):
        msg = (
            f"{read.__name__} declares {sorted(given)!r}; the members of {shape.__name__} "
            f"that hold declarations and the products are {sorted(declaring | frozenset(products))!r}"
        )
        raise TypeError(msg)
    # A step is a node, and so is each member that holds declarations. An
    # edge runs from a step to each node that gives a name it reads.
    needs: dict[str | Step, frozenset[str]] = {key: frozenset({key}) for key in declaring}
    place: dict[str | Step, tuple[int, int]] = {key: (order[key], -1) for key in declaring}
    sorter: TopologicalSorter[str | Step] = TopologicalSorter()
    for key in declaring:
        sorter.add(key)
    for index, step in enumerate(steps):
        view = typeddict_keys(view_of(step))
        if step.at not in view.required:
            msg = f"{_label(step)} does not require the member it is at"
            raise TypeError(msg)
        for name, (annotation, _) in view.members.items():
            if name not in declared and name not in products:
                msg = f"{_label(step)} reads {name!r}, which is neither a member of {shape.__name__} nor given by a product"
                raise TypeError(msg)
            has = given[name][0] if name in given else declared[name][0]
            if _plain(annotation) != _plain(has):
                msg = f"{_label(step)} reads {name!r} as {_plain(annotation)!r}; it is read as {_plain(has)!r}"
                raise TypeError(msg)
        needs[step] = view.required
        place[step] = (order[step.at], index)
        sorter.add(
            step,
            *(products.get(name, name) for name in view.members if name in given),
        )
    sorter.prepare()
    ready: list[str | Step] = []
    ordered: list[tuple[str | Step, frozenset[str]]] = []
    while sorter.is_active():
        ready.extend(sorter.get_ready())
        ready.sort(key=place.__getitem__)
        first = ready.pop(0)
        ordered.append((first, needs[first]))
        sorter.done(first)
    return Plan(read, tuple(ordered))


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

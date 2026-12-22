"""A request value is sent as the caller wrote it, not checked against a rule in the SDK.

``if region not in REGIONS: raise`` and ``if len(name) > 45: raise`` freeze a server rule at
the version the caller installed, so an older SDK refuses a value the server accepts. The
check finds two things:

* An ``if`` whose test has ``x not in <list>`` and whose body raises. A list is a literal, an
  UPPERCASE name, or another name for either in the same function or at module level.
* An upper limit that is a number, an UPPERCASE name, or a parameter whose default is either:
  in an ``if`` whose body raises, or in a call to ``require_in_range`` or
  ``require_max_length``. ``len(x) > 0`` and ``len(x) > 1``
  are not, because they ask whether there is any item, or more than one. Neither is
  ``500 <= status <= 599``, because larger values pass.

An option the SDK itself invented may have a list or a limit, and so may a limit that HTTP,
protobuf or JSON sets. It takes a trailing ``# sdk-lint: allow value-list - <reason>``. One
marker excuses one list or limit.

Not covered: an ``if x in LIST`` that returns or has an ``else`` that raises,
``get_args(...)``, ``Enum(value)``, dict keys, a list held in an attribute with a lowercase
name, a limit held in any lowercase name other than a parameter with such a default, an
``if size <= MAX`` with an ``else`` that raises, a limit wrapped in a call such as
``int(MAX)``, ``x not in range(...)``, and lower limits.
"""

from __future__ import annotations

import ast
import textwrap
from collections.abc import Iterator, Set
from inspect import signature
from pathlib import Path

import pytest

from pinecone._internal.validation import require_in_range, require_max_length
from tests.unit.architecture._exemptions import (
    Finding,
    files_read_for,
    how_to_mark,
    markers_in,
    without_listed,
    without_marked,
)
from tests.unit.architecture._names import walk_with_owner
from tests.unit.architecture._rules import REPO_ROOT, RULES, enforce

RULE = RULES["6"]

_LIMIT = "the server owns this limit, and the SDK's copy of it is due to go"
KNOWN_VIOLATIONS = {
    "pinecone/_internal/documents_helpers.py _validate_documents: len(docs) > max_documents": _LIMIT,
    "pinecone/_internal/documents_helpers.py _validate_update_documents: len(docs) > _MAX_DOCUMENTS_PER_REQUEST": _LIMIT,
    "pinecone/_internal/imports_helpers.py import_path: len(str_id) > 1000": _LIMIT,
    "pinecone/_internal/indexes_helpers.py validate_byoc_inputs: len(name) > 45": _LIMIT,
    "pinecone/_internal/indexes_helpers.py validate_integrated_inputs: len(name) > 45": _LIMIT,
    "pinecone/_internal/validation.py require_valid_fetch_by_metadata_limit: value > FETCH_BY_METADATA_LIMIT_MAX": _LIMIT,
    "pinecone/_internal/validation.py require_valid_id_prefix: len(value) > ID_PREFIX_MAX_LEN": _LIMIT,
    "pinecone/_internal/validation.py require_valid_list_limit: value > LIST_LIMIT_MAX": _LIMIT,
    "pinecone/_internal/validation.py require_valid_namespace_limit: value > NAMESPACE_LIST_LIMIT_MAX": _LIMIT,
    "pinecone/_internal/validation.py require_valid_namespace_name: len(value) > NAMESPACE_NAME_MAX_LEN": _LIMIT,
    "pinecone/_internal/validation.py require_valid_namespace_prefix: len(value) > NAMESPACE_NAME_MAX_LEN": _LIMIT,
    "pinecone/_internal/validation.py require_valid_resource_name: len(value) > _RESOURCE_NAME_MAX_LEN": _LIMIT,
    "pinecone/_internal/validation.py require_valid_vector_id: len(value) > VECTOR_ID_MAX_LEN": _LIMIT,
    "pinecone/_internal/validation.py validate_index_tags: len(key) > _MAX_TAG_KEY_LEN": _LIMIT,
    "pinecone/_internal/validation.py validate_index_tags: len(tags) > _MAX_TAGS": _LIMIT,
    "pinecone/_internal/validation.py validate_index_tags: len(value) > _MAX_TAG_VAL_LEN": _LIMIT,
    "pinecone/admin/api_keys.py ApiKeys.create: name > 80": _LIMIT,
    "pinecone/admin/invites.py Invites.list: limit > _LIMIT_MAX": _LIMIT,
    "pinecone/admin/projects.py Projects.create: len(name) > 512": _LIMIT,
    "pinecone/admin/projects.py Projects.update: len(name) > 512": _LIMIT,
    "pinecone/admin/service_accounts.py ServiceAccounts.list: limit > _LIMIT_MAX": _LIMIT,
    "pinecone/admin/users.py Users.list: limit > _LIMIT_MAX": _LIMIT,
    "pinecone/async_client/async_index.py AsyncIndex.query: top_k > QUERY_TOP_K_MAX": _LIMIT,
    "pinecone/grpc/__init__.py GrpcIndex.query: top_k > QUERY_TOP_K_MAX": _LIMIT,
    "pinecone/index/__init__.py Index.query: top_k > QUERY_TOP_K_MAX": _LIMIT,
    "pinecone/models/backups/schedules.py _validate_frequency: frequency not in BACKUP_SCHEDULE_FREQUENCIES": "the server owns this list, and the SDK's copy of it is due to go",
    "pinecone/models/documents/document.py _validate_document_id: len(value) > _MAX_ID_LENGTH": _LIMIT,
    "pinecone/models/documents/requests.py FetchDocumentsRequest.__post_init__: self.limit > _MAX_FETCH_LIMIT": _LIMIT,
    "pinecone/models/documents/requests.py ListDocumentsRequest.__post_init__: len(self.prefix) > _MAX_PREFIX_LENGTH": _LIMIT,
    "pinecone/models/documents/requests.py ListDocumentsRequest.__post_init__: self.limit > _MAX_LIST_LIMIT": _LIMIT,
    "pinecone/models/documents/requests.py SearchDocumentsRequest.__post_init__: len(self.score_by) > _MAX_SCORING_METHODS": _LIMIT,
    "pinecone/models/documents/requests.py SearchDocumentsRequest.__post_init__: self.top_k > _MAX_TOP_K": _LIMIT,
    "pinecone/models/documents/requests.py UpdateDocumentsRequest.__post_init__: len(self.documents) > _MAX_DOCUMENTS_PER_REQUEST": _LIMIT,
    "pinecone/models/documents/requests.py UpsertDocumentsRequest.__post_init__: len(self.documents) > _MAX_DOCUMENTS_PER_REQUEST": _LIMIT,
    "pinecone/models/documents/requests.py _validate_id_count: count > _MAX_IDS_PER_REQUEST": _LIMIT,
    "pinecone/models/indexes/requests.py validate_schema_field_name: name_bytes > _MAX_FIELD_NAME_BYTES": _LIMIT,
    "pinecone/schema_builder.py SchemaBuilder.add_dense_vector_field: dimension > _DIMENSION_MAX": _LIMIT,
    "pinecone/schema_builder.py _validate_description: byte_len > _DESCRIPTION_MAX_BYTES": _LIMIT,
    "pinecone/schema_builder.py _validate_field_name: byte_len > _FIELD_NAME_MAX_BYTES": _LIMIT,
}

LIMIT_HELPERS = {
    helper.__name__: list(signature(helper).parameters)
    for helper in (require_in_range, require_max_length)
}
"""Each helper that refuses a value past a limit. The limit is its last parameter."""


_FUNCTIONS = (ast.FunctionDef, ast.AsyncFunctionDef, ast.Lambda)


def _is_list(node: ast.AST, lists: set[str]) -> bool:
    if isinstance(node, ast.Tuple | ast.List | ast.Set):
        return bool(node.elts)
    if isinstance(node, ast.Name):
        return node.id.isupper() or node.id in lists
    if isinstance(node, ast.Attribute):
        return node.attr.isupper()
    if isinstance(node, ast.Call) and isinstance(node.func, ast.Name):
        wraps = node.func.id in ("frozenset", "list", "set", "sorted", "tuple")
        return wraps and any(_is_list(argument, lists) for argument in node.args)
    return False


def _own_nodes(scope: ast.AST) -> Iterator[ast.AST]:
    """Every node of *scope*, except what is inside a function nested in it."""
    for child in ast.iter_child_nodes(scope):
        yield child
        if not isinstance(child, _FUNCTIONS):
            yield from _own_nodes(child)


def _lists_in(scope: ast.AST, outer: set[str]) -> set[str]:
    """Names that hold a fixed list in *scope*: its own, and those of *outer* it keeps."""
    own: set[str] = set()
    if isinstance(scope, _FUNCTIONS):
        own = {node.arg for node in ast.walk(scope.args) if isinstance(node, ast.arg)}
    assigned: list[tuple[set[str], ast.expr]] = []
    for node in _own_nodes(scope):
        if isinstance(node, ast.Assign | ast.AnnAssign) and node.value is not None:
            targets = node.targets if isinstance(node, ast.Assign) else [node.target]
            names = {target.id for target in targets if isinstance(target, ast.Name)}
            assigned.append((names, node.value))
            own |= names
    lists = outer - own
    while more := {n for names, value in assigned if _is_list(value, lists) for n in names} - lists:
        lists |= more
    return lists


def _refusals(test: ast.expr) -> Iterator[ast.Compare]:
    """Each ``x not in y`` that *test* is, or joins with ``and`` or ``or``."""
    if isinstance(test, ast.BoolOp):
        for value in test.values:
            yield from _refusals(value)
    elif isinstance(test, ast.Compare) and isinstance(test.ops[0], ast.NotIn):
        yield test


def _is_limit(node: ast.AST, defaulted: Set[str] = frozenset()) -> bool:
    if isinstance(node, ast.Constant):
        return type(node.value) in (int, float)
    if isinstance(node, ast.Name):
        return node.id.isupper() or node.id in defaulted
    if isinstance(node, ast.Attribute):
        return node.attr.isupper()
    if isinstance(node, ast.UnaryOp):
        return _is_limit(node.operand, defaulted)
    return isinstance(node, ast.BinOp) and all(
        _is_limit(side, defaulted) for side in (node.left, node.right)
    )


def _limits_by_default(scope: ast.AST, outer: set[str]) -> set[str]:
    """Parameters in reach of *scope* whose default is a number or an UPPERCASE name."""
    if not isinstance(scope, _FUNCTIONS):
        return outer
    arguments = scope.args
    own = {node.arg for node in ast.walk(arguments) if isinstance(node, ast.arg)}
    positional = [*arguments.posonlyargs, *arguments.args]
    defaults = [
        *zip(reversed(positional), reversed(arguments.defaults)),
        *zip(arguments.kwonlyargs, arguments.kw_defaults),
    ]
    limits = {parameter.arg for parameter, default in defaults if default and _is_limit(default)}
    return (outer - own) | limits


def _upper_limits(
    test: ast.expr, defaulted: set[str], negated: bool = False
) -> Iterator[tuple[ast.expr, str, ast.expr]]:
    """``(value, ">" or ">=", limit)`` for each value that *test* finds past an upper limit."""
    if isinstance(test, ast.BoolOp):
        for value in test.values:
            yield from _upper_limits(value, defaulted, negated)
    elif isinstance(test, ast.UnaryOp) and isinstance(test.op, ast.Not):
        yield from _upper_limits(test.operand, defaulted, not negated)
    elif isinstance(test, ast.Compare):
        past: tuple[type[ast.cmpop], ...] = (ast.Gt, ast.GtE)
        short: tuple[type[ast.cmpop], ...] = (ast.Lt, ast.LtE)
        if negated:
            past, short = short, past
        sides = [test.left, *test.comparators]
        refuses_a_band = len(test.ops) > 1 and not negated
        if refuses_a_band and _is_limit(sides[0], defaulted) and _is_limit(sides[-1], defaulted):
            return
        for left, op, right in zip(sides, test.ops, sides[1:]):
            refused = ">=" if isinstance(op, ast.GtE | ast.LtE) != negated else ">"
            if isinstance(op, past) and _is_limit(right, defaulted) and not _is_limit(left):
                yield left, refused, right
            elif isinstance(op, short) and _is_limit(left, defaulted) and not _is_limit(right):
                yield right, refused, left


def _helper_limit(call: ast.Call, defaulted: set[str]) -> Iterator[tuple[ast.expr, str, ast.expr]]:
    """``(value, ">", limit)`` if *call* gives a limit helper a limit written in the SDK."""
    name = call.func.attr if isinstance(call.func, ast.Attribute) else ast.unparse(call.func)
    if name in LIMIT_HELPERS:
        parameters = LIMIT_HELPERS[name]
        given = dict(zip(parameters, call.args))
        given |= {keyword.arg: keyword.value for keyword in call.keywords if keyword.arg}
        value, limit = given.get("value"), given.get(parameters[-1])
        if value is not None and limit is not None and _is_limit(limit, defaulted):
            yield value, ">", limit


def _asks_for_any_or_several(value: ast.expr, refused: str, limit: ast.expr) -> bool:
    counts = isinstance(value, ast.Call) and ast.unparse(value.func) == "len"
    return counts and f"{refused} {ast.unparse(limit)}" in ("> 0", ">= 1", "> 1", ">= 2")


def _is_type_call(node: ast.expr) -> bool:
    return isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id == "type"


def _raises(body: list[ast.stmt]) -> bool:
    return any(isinstance(node, ast.Raise) for stmt in body for node in ast.walk(stmt))


def find_server_rules(path: str, source: str) -> list[tuple[str, Finding]]:
    """The name of each value checked against a fixed list or limit, and where."""
    tree = ast.parse(source)
    owners = {id(node): owner for owner, node in walk_with_owner(tree)}
    found = []

    def report(node: ast.If | ast.Call, check: str, detail: str) -> None:
        name = f"{path} {owners[id(node)] or 'module level'}: {check}"
        end = node.body[0].lineno - 1 if isinstance(node, ast.If) else node.end_lineno or 0
        found.append((name, Finding(path, node.lineno, detail, end)))

    def visit(scope: ast.AST, outer: set[str]) -> None:
        lists = _lists_in(scope, outer)
        for node in _own_nodes(scope):
            if isinstance(node, _FUNCTIONS):
                visit(node, lists)
            elif isinstance(node, ast.If) and _raises(node.body):
                for test in _refusals(node.test):
                    if _is_type_call(test.left) or not _is_list(test.comparators[0], lists):
                        continue
                    value, values = ast.unparse(test.left), ast.unparse(test.comparators[0])
                    detail = f"{value} is refused unless it is in {values}"
                    report(node, f"{value} not in {values}", detail)

    def visit_limits(scope: ast.AST, outer: set[str]) -> None:
        defaulted = _limits_by_default(scope, outer)
        for node in _own_nodes(scope):
            if isinstance(node, _FUNCTIONS):
                visit_limits(node, defaulted)
            elif isinstance(node, ast.If | ast.Call):
                if isinstance(node, ast.Call):
                    limits = _helper_limit(node, defaulted)
                elif _raises(node.body):
                    limits = _upper_limits(node.test, defaulted)
                else:
                    continue
                for value_node, refused, limit_node in limits:
                    if _asks_for_any_or_several(value_node, refused, limit_node):
                        continue
                    value, limit = ast.unparse(value_node), ast.unparse(limit_node)
                    detail = f"{value} is refused past the limit {limit}"
                    report(node, f"{value} > {limit}", detail)

    visit(tree, set())
    visit_limits(tree, set())
    return found


def unexcused(path: str, source: str) -> tuple[list[tuple[str, str]], list[str]]:
    """``(name, text)`` for each list or limit no marker excuses, and the marker problems."""
    found = find_server_rules(path, source)
    left, problems = without_marked("value-list", path, source, [finding for _, finding in found])
    for marker in markers_in(source):
        excused = [f for _, f in found if f.line <= marker.line <= max(f.line, f.last_line)]
        if marker.name == "value-list" and len(excused) > 1:
            problems.append(
                f"{path}:{marker.line}  this value-list marker excuses {len(excused)} limits or "
                "lists; split the condition so that each limit or list has a marker of its own"
            )
    return [(name, str(f)) for name, f in found if f in left], problems


def test_request_values_are_not_checked_against_a_server_rule() -> None:
    files = files_read_for("value-list")
    assert len(files) > 100
    found: list[tuple[str, str]] = []
    marker_problems: list[str] = []
    for file in files:
        path = file.relative_to(REPO_ROOT).as_posix()
        left, problems = unexcused(path, file.read_text(encoding="utf-8"))
        found += left
        marker_problems += problems
    violations, stale = without_listed(
        Path(__file__),
        KNOWN_VIOLATIONS,
        found,
    )
    enforce(
        RULE,
        violations,
        change="send the value as the caller wrote it and let the server answer, the way "
        "Indexes.create sends a region",
        exemption="for an option the SDK invented, or a limit that HTTP, protobuf or JSON sets, "
        + how_to_mark("value-list"),
        stale=[*marker_problems, *stale],
    )


@pytest.mark.parametrize(
    "source",
    [
        "if region not in REGIONS:\n    raise ValueError(region)\n",
        "if region not in constants.REGIONS:\n    raise ValueError(region)\n",
        "if region not in ('us', 'eu'):\n    raise ValueError(region)\n",
        "if region not in ['us', 'eu']:\n    raise ValueError(region)\n",
        "if region not in {'us', 'eu'}:\n    raise ValueError(region)\n",
        "if region not in (1, 2):\n    raise ValueError(region)\n",
        "if region not in (Region.US, Region.EU):\n    raise ValueError(region)\n",
        "if region not in (None, *REGIONS):\n    raise ValueError(region)\n",
        "if region not in (*REGIONS,):\n    raise ValueError(region)\n",
        "if region is not None and region not in REGIONS:\n    raise ValueError(region)\n",
        "def f(region):\n    ok = {'us', 'eu'}\n    if region not in ok:\n        raise ValueError\n",
        "ok = frozenset({'us'})\nif region not in ok:\n    raise ValueError(region)\n",
        "ok: set[str] = {'us'}\nif region not in ok:\n    raise ValueError(region)\n",
        "ok = ('us',)\ndef f(region):\n    if region not in ok:\n        raise ValueError\n",
        "ok = ('us',)\nalso = ok\nif region not in also:\n    raise ValueError(region)\n",
        "def f(region):\n    ok = ['us']\n    b = ok\n    c = b\n    if region not in c:\n        raise X\n",
        "try:\n    x()\nexcept KeyError:\n    if region not in REGIONS:\n        raise\n",
    ],
)
def test_check_flags_each_kind_of_list(source: str) -> None:
    ((name, text),), _ = unexcused("example.py", source)
    assert name.startswith("example.py ") and ": region not in " in name
    assert "region is refused unless it is in " in text


@pytest.mark.parametrize(
    ("source", "check"),
    [
        ("if len(name) > 45:\n    raise X\n", "len(name) > 45"),
        ("if len(name) > MAX:\n    raise X\n", "len(name) > MAX"),
        ("if len(name) >= limits.MAX:\n    raise X\n", "len(name) > limits.MAX"),
        ("if len(name) > 2:\n    raise X\n", "len(name) > 2"),
        ("if not len(name) <= 2:\n    raise X\n", "len(name) > 2"),
        ("if len(name) // 1000 >= 1:\n    raise X\n", "len(name) // 1000 > 1"),
        ("if 45 < size:\n    raise X\n", "size > 45"),
        ("if 1 <= size:\n    raise X\n", "size > 1"),
        ("if size > 2 * MAX - 1:\n    raise X\n", "size > 2 * MAX - 1"),
        ("if not 1 <= size <= MAX:\n    raise X\n", "size > MAX"),
        ("if not (size >= 1 and size <= 45):\n    raise X\n", "size > 45"),
        ("if size < 1 or size > MAX:\n    raise X\n", "size > MAX"),
        ("if size is None:\n    pass\nelif size > MAX:\n    raise X\n", "size > MAX"),
        ("require_in_range('limit', limit, 1, 100)\n", "limit > 100"),
        ("require_in_range('limit', limit, 1, MAX)\n", "limit > MAX"),
        ("validation.require_in_range('limit', limit, 1, max_val=MAX)\n", "limit > MAX"),
        ("require_max_length('name', name, 80)\n", "name > 80"),
    ],
)
def test_check_flags_each_kind_of_limit(source: str, check: str) -> None:
    ((name, text),), _ = unexcused("example.py", source)
    assert name == f"example.py module level: {check}"
    assert "is refused past the limit " in text


@pytest.mark.parametrize(
    ("source", "check"),
    [
        ("def f(x, cap=45):\n    if len(x) > cap:\n        raise X\n", "len(x) > cap"),
        ("def f(x, cap=MAX):\n    if len(x) > cap:\n        raise X\n", "len(x) > cap"),
        ("def f(x, cap=limits.MAX):\n    if cap < x:\n        raise X\n", "x > cap"),
        ("def f(x, cap=5, /, y=None):\n    if x > cap:\n        raise X\n", "x > cap"),
        ("def f(x, *, cap=MAX):\n    if not x <= cap:\n        raise X\n", "x > cap"),
        ("def f(x, *, y, cap=45):\n    if x > cap:\n        raise X\n", "x > cap"),
        ("def f(x, cap=45):\n    require_in_range('x', x, 1, cap)\n", "x > cap"),
        ("def f(n=MAX):\n    if not 1 <= n <= MAX:\n        raise X\n", "n > MAX"),
        ("def f(n=10):\n    if n > 100:\n        raise X\n", "n > 100"),
    ],
)
def test_check_flags_a_limit_that_is_a_parameter_default(source: str, check: str) -> None:
    ((name, text),), _ = unexcused("example.py", source)
    assert name == f"example.py f: {check}"
    assert "is refused past the limit " in text


def test_check_flags_a_parameter_default_used_in_a_nested_function() -> None:
    source = textwrap.dedent("""\
        def f(cap=45):
            def g(x):
                if x > cap:
                    raise X
            def h(x, cap):
                if x > cap:
                    raise X
    """)
    ((_, text),), _ = unexcused("example.py", source)
    assert text == "example.py:3  x is refused past the limit cap"


def test_an_entry_excuses_one_limit_in_one_function() -> None:
    source = textwrap.dedent("""\
        class Things:
            def create(self, name):
                if len(name) > 45:
                    raise ValueError(name)
                if len(name) > MAX:
                    raise ValueError(name)

            def update(self, name):
                if len(name) > 45:
                    raise ValueError(name)
    """)
    found, _ = unexcused("example.py", source)
    listed = {"example.py Things.create: len(name) > 45": "a reason"}
    violations, _ = without_listed(Path(__file__), listed, found)
    assert violations == [
        "example.py:5  len(name) is refused past the limit MAX",
        "example.py:9  len(name) is refused past the limit 45",
    ]


def test_an_entry_whose_limit_is_gone_is_stale() -> None:
    listed = {"example.py Things.create: len(name) > 45": "a reason"}
    _, (problem,) = without_listed(Path(__file__), listed, [])
    assert "is exempt but no longer breaks the rule" in problem


@pytest.mark.parametrize(
    "source",
    [
        "if size > MAX:\n    log(size)\n",
        "if size < 1:\n    raise ValueError(size)\n",
        "if 500 <= status <= 599:\n    raise ValueError(status)\n",
        "if 599 >= status >= LOWEST:\n    raise ValueError(status)\n",
        "if not size >= MIN:\n    raise ValueError(size)\n",
        "if len(matches) > 1:\n    raise ValueError(matches)\n",
        "if len(matches) >= 2:\n    raise ValueError(matches)\n",
        "if 1 < len(matches):\n    raise ValueError(matches)\n",
        "if 2 <= len(matches):\n    raise ValueError(matches)\n",
        "if not len(matches) <= 1:\n    raise ValueError(matches)\n",
        "if not len(matches) < 2:\n    raise ValueError(matches)\n",
        "if not 2 > len(matches):\n    raise ValueError(matches)\n",
        "if len(unexpected) > 0:\n    raise ValueError(unexpected)\n",
        "if len(unexpected) >= 1:\n    raise ValueError(unexpected)\n",
        "if 0 < len(unexpected):\n    raise ValueError(unexpected)\n",
        "if 1 <= len(unexpected):\n    raise ValueError(unexpected)\n",
        "if not len(unexpected) <= 0:\n    raise ValueError(unexpected)\n",
        "if not len(unexpected) < 1:\n    raise ValueError(unexpected)\n",
        "if not 1 > len(unexpected):\n    raise ValueError(unexpected)\n",
        "if value > max_val:\n    raise ValueError(value)\n",
        "require_in_range('limit', limit, 1, max_val)\n",
        "def f(x, cap):\n    if x > cap:\n        raise ValueError(x)\n",
        "def f(x, cap=None):\n    if x > cap:\n        raise ValueError(x)\n",
        "def f(x, *, cap, y=5):\n    if x > cap:\n        raise ValueError(x)\n",
        "def f(x, cap, y=5):\n    if x > cap:\n        raise ValueError(x)\n",
        "def f(top_k=10):\n    if top_k < 1:\n        raise ValueError(top_k)\n",
        "def f(top_k=10):\n    if not 1 <= top_k:\n        raise ValueError(top_k)\n",
        "if size > MAX:  # sdk-lint: allow value-list - an SDK option\n    raise ValueError\n",
        "if n < 1 or n > MAX:  # sdk-lint: allow value-list - an SDK option\n    raise ValueError\n",
        "require_in_range('n', n, 1, 64)  # sdk-lint: allow value-list - an SDK option\n",
        "if (\n    size > MAX\n):  # sdk-lint: allow value-list - an SDK option\n    raise ValueError\n",
        "if region not in REGIONS:\n    log(region)\n",
        "if 'type' not in field:\n    raise ValueError(field)\n",
        "if type(weight) not in (int, float):\n    raise TypeError(weight)\n",
        "if key not in self.__struct_fields__:\n    raise KeyError(key)\n",
        "if mode not in MODES:  # sdk-lint: allow value-list - an SDK option\n    raise ValueError\n",
        "def a():\n    names = ['x']\ndef b(k, names):\n    if k not in names:\n        raise KeyError\n",
        "names = ['x']\ndef b(k, names):\n    if k not in names:\n        raise KeyError(k)\n",
        "names = ['x']\ndef b(k, names):\n    n = names\n    if k not in n:\n        raise KeyError\n",
    ],
)
def test_check_accepts(source: str) -> None:
    assert unexcused("example.py", source) == ([], [])


@pytest.mark.parametrize(
    ("source", "problem"),
    [
        ("x = 1  # sdk-lint: allow value-list - no list here\n", "excuses nothing"),
        (
            textwrap.dedent("""\
                if mode not in MODES:  # sdk-lint: allow value-list
                    raise ValueError(mode)
            """),
            "has no reason",
        ),
    ],
)
def test_check_flags_a_marker_that_is_stale_or_has_no_reason(source: str, problem: str) -> None:
    _, (text,) = unexcused("example.py", source)
    assert problem in text


@pytest.mark.parametrize(
    "source",
    [
        "if n > MAX or len(name) > 45:  # sdk-lint: allow value-list - an SDK option\n    raise X\n",
        "if n > MAX or mode not in MODES:  # sdk-lint: allow value-list - an SDK option\n    raise X\n",
    ],
)
def test_check_flags_a_marker_on_more_than_one_limit_or_list(source: str) -> None:
    _, (text,) = unexcused("example.py", source)
    assert text.startswith("example.py:1  this value-list marker excuses 2 limits or lists")
    assert "split the condition so that each limit or list has a marker of its own" in text

"""A blank ``data.columns`` and ``typing.Literal`` in custom model files are
rejected."""

import pytest

from nlsq.cli.data_loaders import DataLoader
from nlsq.cli.errors import DataLoadError
from nlsq.cli.model_validation import validate_model

_LITERAL = "typing.Literal is not allowed"


@pytest.mark.parametrize("file_format", ["csv", "ascii", "npz", "hdf5"])
@pytest.mark.parametrize("blank", [None, "", "   ", "\t"])
def test_blank_columns_is_rejected(tmp_path, blank, file_format):
    data = tmp_path / "d.csv"
    data.write_text("0,1\n1,3\n")
    with pytest.raises(DataLoadError, match=r"data\.columns is blank") as caught:
        DataLoader().load(data, {"format": file_format, "columns": blank})
    assert "delete the 'columns:' line" in str(caught.value.suggestion)


@pytest.mark.parametrize("config", [{}, {"columns": {"x": 0, "y": 1}}])
def test_absent_or_filled_columns_load(tmp_path, config):
    data = tmp_path / "d.csv"
    data.write_text("x,y\n0,1\n1,3\n")
    x, y, _ = DataLoader().load(data, {"format": "csv", **config})
    assert x.tolist() == [0.0, 1.0] and y.tolist() == [1.0, 3.0]


def _model(params: str, header: str = "") -> str:
    return f"{header}\ndef model(x, a, {params}):\n    return a * x\n"


@pytest.mark.parametrize(
    "source",
    [
        _model("k: Literal[1, 2] = 1", "from typing import Literal"),
        _model("k: Literal['a', 'b'] = 'a'", "from typing import Literal"),
        _model("k: Literal['two words'] = 'x'", "from typing import Literal"),
        _model("k: L[1] = 1", "from typing import Literal as L"),
        _model("k: typing.Literal[True] = True", "import typing"),
        _model("k: t.Literal[1] = 1", "import typing as t"),
        _model("k: Literal[1] = 1", "from typing_extensions import Literal"),
        _model("k: Literal[1] = 1", "from typing import *"),
        _model("k: 'Literal[1]' = 1"),
        _model("k: \"Literal['two words']\" = 'x'"),
        _model("k: 'typing.Literal[1]' = 1"),
        _model("b=1", "import typing\nMode = typing.Literal[1]"),
        _model("b=1", "from typing import Literal"),
        _model("b=1", "from some_module import Literal"),
        "from typing import Literal\ndef model(x, a) -> Literal[0]:\n    return a\n",
        "import typing\ntype Mode = typing.Literal[1]\ndef model(x, a):\n    return a\n",
        # the import sits below the function that uses it
        "def model(x, a):\n    k: t.Literal[1] = 1\n    return a\nimport typing as t\n",
        "def model(x, a):\n    k: Literal[1] = 1\n    return a\nfrom typing import *\n",
        # postponed annotations load although `Literal` is never imported
        "from __future__ import annotations\n" + _model("k: Literal['a', 'b'] = 'a'"),
        "from __future__ import annotations\n" + _model("k: Literal[1, 2] = 1"),
        # lazily evaluated types
        _model("b=1", "type Mode = 'Literal[1]'"),
        _model("b=1", "type Mode = Literal[1]"),
        _model("b=1", "from typing import TypeAlias\nMode: TypeAlias = 'Literal[1]'"),
        "import typing\ndef model[T: 'typing.Literal[1]'](x, a):\n    return a\n",
        # the module handed to another name
        _model("k: t.Literal[1] = 1", "import typing\nt = typing"),
        _model("k: u.Literal[1] = 1", "import typing\nt = typing\nu = t"),
        _model(
            "k: ext.Literal[1] = 1", "import typing_extensions\next = typing_extensions"
        ),
        # an alias imported below the function that uses it
        "def model(x, a, k: \"L['two words']\" = 'x'):\n    return a\n"
        "from typing import Literal as L\n",
        _model("k: L['two words'] = 'x'", "from some_module import Literal as L"),
        # call and renamed spellings of lazy types
        _model(
            "b=1", "import typing\nT = typing.TypeVar('T', bound='typing.Literal[1]')"
        ),
        _model(
            "b=1", "from typing import TypeVar\nT = TypeVar('T', 'int', 'Literal[1]')"
        ),
        _model(
            "b=1", "from typing import TypeVar as TV\nT = TV('T', bound='Literal[1]')"
        ),
        _model(
            "b=1", "import typing\nM = typing.TypeAliasType('M', 'typing.Literal[1]')"
        ),
        _model(
            "b=1",
            "from typing import TypeAlias as Alias\nM: Alias = 'typing.Literal[1]'",
        ),
        _model("b=1", "import typing\nM: 'typing.TypeAlias' = 'typing.Literal[1]'"),
        # the annotated type itself is still checked
        _model("k: Annotated[\"Literal[1]\", 'x'] = 1", "from typing import Annotated"),
    ],
)
@pytest.mark.parametrize("strict", [False, True])
def test_typing_literal_is_rejected(tmp_path, source, strict):
    path = tmp_path / "m.py"
    path.write_text(source)
    result = validate_model(path, strict=strict)
    assert not result.is_valid
    assert any(_LITERAL in v for v in result.violations), result.violations
    assert not any("string annotation" in v for v in result.violations)


@pytest.mark.parametrize(
    "source",
    [
        _model("b: Optional[int] = None", "from typing import Optional"),
        _model("b: LiteralString = 'a'", "from typing import LiteralString"),
        _model("b: Literal = None", "class Literal:\n    pass"),
        _model("b=1", "Literal = 3.0"),
        _model("b: 'Literal' = None", "class Literal:\n    pass"),
        _model("b: 'list[Literal]' = None", "class Literal:\n    pass"),
        _model("b=1", "type Mode = 'int | str'"),
        # `Annotated` metadata is a label, not a type
        _model("b: Annotated[float, 'Literal'] = 1.0", "from typing import Annotated"),
        _model("b: A[float, 'Literal'] = 1.0", "from typing import Annotated as A"),
        _model("b=1", "from typing import TypeVar\nT = TypeVar('T', bound='int')"),
        _model("b=1", "from typing import TypeVar\nT = TypeVar('Literal', int, str)"),
        'def model(x, a):\n    "Literal values"\n    return a * x\n',
    ],
)
@pytest.mark.parametrize("strict", [False, True])
def test_lookalikes_are_still_accepted(tmp_path, source, strict):
    path = tmp_path / "m.py"
    path.write_text(source)
    assert validate_model(path, strict=strict).violations == []


def test_dangerous_string_annotation_is_still_rejected(tmp_path):
    path = tmp_path / "m.py"
    path.write_text(_model("b: '__import__(1)' = 1"))
    violations = validate_model(path).violations
    assert any("string annotation" in v for v in violations)

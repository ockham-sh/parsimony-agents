"""A kernel cell can search a large output in code via the core catalog.

This is the end-to-end proof for the codemode search path that replaced the
removed ``output_search`` / ``output_read`` tools: a notebook cell may
``from parsimony import auto_catalog`` (allowed by the framework-import
lint, which only forbids ``parsimony_agents``) and search a DataFrame entirely
in-kernel — BM25, no network — recovering rows by positional code.

The second test pins the workflow the system prompt teaches: resolve a value
with ``search_values``, inspect what came back, constrain exactly with
``filter``, and recover full rows. ``query`` is literal text throughout; there
is no grammar to spell a constraint into.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from parsimony_agents.execution.executor import CodeExecutor
from parsimony_agents.execution.factory import OutputFactory
from parsimony_agents.execution.outputs import ExceptionObject


def _no_exception(out) -> None:
    errs = [o for o in out.outputs if isinstance(o, ExceptionObject)]
    assert not errs, "\n".join(e.value for e in errs)


_FRAME = (
    "import pandas as pd\n"
    "from parsimony import auto_catalog\n"
    "df = pd.DataFrame({\n"
    "    'code': [f'c{i}' for i in range(500)],\n"
    "    'country': ['spain' if i == 317 else 'france' for i in range(500)],\n"
    "    'indicator': ['inflation' if i == 317 else 'growth' for i in range(500)],\n"
    "})\n"
    "cat = auto_catalog(df)\n"
)


@pytest.mark.asyncio
async def test_kernel_searches_a_large_dataframe_via_core_catalog(tmp_path: Path) -> None:
    of = OutputFactory(local_dir=tmp_path)
    ex = CodeExecutor(cwd=str(tmp_path), output_factory=of)
    # A 500-row "metadata output" the agent would otherwise page blindly. The
    # assertions live inside the cell, so any failure surfaces as a kernel
    # ExceptionObject and fails the test.
    code = _FRAME + (
        "hits = cat.search('spain', field='country', limit=5)\n"
        "assert [m.code for m in hits] == ['317'], hits\n"
        "row = df.iloc[int(hits[0].code)]\n"
        "assert row['code'] == 'c317' and row['indicator'] == 'inflation', row.to_dict()\n"
        "broad = cat.search('spain inflation', limit=3)\n"
        "assert broad and broad[0].code == '317', broad\n"
        "print('OK', hits[0].code)\n"
    )
    out = await ex.execute(code)
    _no_exception(out)


@pytest.mark.asyncio
async def test_kernel_resolves_a_value_then_filters_exactly(tmp_path: Path) -> None:
    of = OutputFactory(local_dir=tmp_path)
    ex = CodeExecutor(cwd=str(tmp_path), output_factory=of)
    code = _FRAME + (
        # resolve: which values does this column actually carry?
        "values = cat.search_values('spain', field='country', limit=5)\n"
        "assert values and values[0].value == 'spain', values\n"
        "assert values[0].exact is True, values[0]\n"
        # filter: the resolved value as an exact constraint, no free-text query
        "rows = cat.search(filter={'country': values[0].value}, limit=10)\n"
        "assert [m.code for m in rows] == ['317'], rows\n"
        # recover: the code is the row position in the original frame
        "assert df.iloc[int(rows[0].code)]['code'] == 'c317'\n"
        # a colon in the query is punctuation being matched, never a constraint:
        # the filter is what narrows, so every hit is french despite 'spain'
        "literal = cat.search('country: spain', filter={'country': 'france'}, limit=3)\n"
        "assert all(df.iloc[int(m.code)]['country'] == 'france' for m in literal), literal\n"
        "print('OK', len(rows))\n"
    )
    out = await ex.execute(code)
    _no_exception(out)

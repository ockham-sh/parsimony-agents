"""Guard the catalog-search guidance the model reads against removed grammar.

``parsimony-core`` dropped its query-string DSL: ``query`` is literal text, a
single index is named with ``field=``, and exact constraints go through one
composable ``filter=``. Prompts are silently fragile — nothing fails if a
paragraph keeps teaching a grammar the kernel no longer parses, and the model
would then emit ``search('country: spain')`` and quietly get fuzzy nonsense.

These assertions pin the replacement spelling and forbid the removed one
across every surface the model sees: the system prompt and the large-output
retrieval cue attached to truncated DataFrames.
"""

from __future__ import annotations

import pandas as pd
import pytest

from parsimony_agents.agent.prompts import DEFAULT_DATA_ANALYSIS_PROMPT
from parsimony_agents.execution.dataframe_ref import DataframeRef
from parsimony_agents.execution.outputs import DataFrameObject

# Spellings the kernel no longer honours. ``filter_json`` and ``filters=`` were
# per-connector parameter names collapsed into the singular ``filter``.
# ``fred_series`` is a dead connector name (the real one is ``fred_fetch``).
REMOVED = ("country: spain", "filter_json", "filters=", ".coverage", "m.coverage", "fred_series")


@pytest.mark.parametrize("spelling", REMOVED)
def test_system_prompt_never_teaches_removed_search_grammar(spelling: str) -> None:
    assert spelling not in DEFAULT_DATA_ANALYSIS_PROMPT


def test_system_prompt_teaches_literal_query_field_and_filter() -> None:
    prompt = DEFAULT_DATA_ANALYSIS_PROMPT
    assert "literal text" in prompt
    assert "field='country'" in prompt
    assert "filter={'country': 'spain'}" in prompt
    # The completeness rule must point at the singular filter, not a per-connector alias.
    assert "keep the exact-constraint argument (`filter=`)" in prompt


def test_truncated_dataframe_cue_points_at_the_current_search_contract(tmp_path) -> None:  # noqa: ANN001
    frame = pd.DataFrame({"country": ["spain"] * 400, "value": range(400)})
    ref = DataframeRef.from_pandas(frame, ref="anonymous", local_dir=str(tmp_path))
    rendered = "\n".join(
        block.get("text", "") for block in DataFrameObject(ref=ref).to_llm() if isinstance(block, dict)
    )
    assert "This is a partial view." in rendered, rendered
    assert "literal" in rendered
    assert "field='col'" in rendered
    assert "filter={'col': 'value'}" in rendered
    assert "search('country: spain')" not in rendered

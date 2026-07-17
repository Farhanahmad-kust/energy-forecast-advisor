import ast
from pathlib import Path


def test_streamlit_entrypoint_has_required_workflows_and_valid_syntax():
    source = (Path(__file__).resolve().parents[1] / "app.py").read_text(encoding="utf-8")
    ast.parse(source)
    assert "st.set_page_config" in source
    assert "Single forecast" in source
    assert "CSV sequence" in source
    assert "Model facts" in source
    assert "st.plotly_chart" in source
    assert "st.dataframe" in source

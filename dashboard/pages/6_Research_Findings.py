"""Page 6: Research Findings."""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import streamlit as st

from dashboard.utils import inject_terminal_css, load_json_report

st.set_page_config(page_title="Research Findings | NEPSE Intelligence", layout="wide")
inject_terminal_css()

st.title("Research Findings")

try:
    findings_rep = load_json_report("research_findings.json")
except FileNotFoundError as exc:
    st.error(str(exc))
    st.stop()

st.markdown(
    f'<div class="disclaimer-banner">{findings_rep["disclaimer"]} '
    f'<br/><small>Generated from actual computed pipeline artifacts at {findings_rep["generated_at_utc"]}.</small></div>',
    unsafe_allow_html=True,
)

for item in findings_rep["findings"]:
    st.markdown(f"### {item['id']}. {item['title']}")
    st.markdown(f"**Research Question:** {item['research_question']}")
    st.markdown(f"**Computed Evidence:** {item['evidence']}")
    st.markdown(f"**Statistical Result:** `{item['statistical_result']}`")
    st.markdown(f"**Interpretation:** {item['interpretation']}")
    st.warning(f"**Limitations:** {item['limitations']}")
    st.markdown("---")

"""The page itself: three models, no tabs, and no error for any of the 12 ensembles."""
from pathlib import Path

import pytest

pytest.importorskip("streamlit")
from streamlit.testing.v1 import AppTest        # noqa: E402

APP = str(Path(__file__).resolve().parents[1] / "app.py")


def test_every_model_runs():
    at = AppTest.from_file(APP, default_timeout=120).run()
    assert not at.exception
    assert len(at.tabs) == 0
    assert len(at.selectbox(key="fam").options) == 3
    for fam in ("VGM", "PDI", "IVG"):
        for iset in ("SSC", "SSCBD", "SSCOC", "SSCBDOC"):
            at.selectbox(key="fam").set_value(fam)
            at.selectbox(key="iset").set_value(iset).run()
            assert not at.exception, (fam, iset)
            fc, pwp, paw = (float(m.value) for m in at.metric[:3])
            shown = list(at.dataframe[0].value["Parameter"])
            assert shown[:5] == ["θr", "θs", "α (cm⁻¹)", "n", "Ksat (cm d⁻¹)"]
            assert shown[5:] == (["ω", "λ"] if fam == "PDI" else ["L"])
            assert 0 < pwp < fc < 1 and abs(fc - pwp - paw) < 2e-3

from pathlib import Path
from streamlit.testing.v1 import AppTest


def test_workflows():
    a = AppTest.from_file(
        str(Path(__file__).resolve().parents[1] / "app.py"), default_timeout=45
    ).run()
    assert not a.exception and a.metric[0].value == "92,877"
    a.text_input[0].set_value("P300012").run()
    assert a.metric[0].value == "1"
    a.radio[0].set_value("Transaction simulator").run()
    assert not a.exception
    a.number_input[0].set_value(350.0)
    a.button[0].click().run()
    assert any("350.00" in x.value for x in a.caption), [x.value for x in a.caption]
    a.radio[0].set_value("Explainability").run()
    assert not a.exception and len(a.metric) == 4
    a.text_input[0].set_value("invalid").run()
    assert a.warning
    a.radio[0].set_value("Performance lab").run()
    assert not a.exception
    a.slider[0].set_value(0.1).run()
    assert a.metric[2].value == "3,658"
    a.selectbox[0].set_value("Forest").run()
    a.selectbox[1].set_value("November").run()
    assert not a.exception

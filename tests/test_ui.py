from core.ui import COLORS, LABELS, LeoDesktopApp, UiEvent


def test_ui_exposes_real_assistant_states():
    expected = {"idle", "listening", "transcribing", "thinking", "speaking", "error"}
    assert expected <= COLORS.keys()
    assert expected <= LABELS.keys()
    assert UiEvent("state", ("thinking", "Thinking…")).kind == "state"


def test_desktop_graph_is_not_initialized_at_construction():
    app = LeoDesktopApp.__new__(LeoDesktopApp)
    app.graph = None
    calls = []

    def factory():
        calls.append("built")
        return object()

    app.graph_factory = factory

    assert app.graph is None
    assert calls == []
    assert app._get_graph() is app.graph
    assert app._get_graph() is app.graph
    assert calls == ["built"]

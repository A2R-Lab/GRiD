"""Check graph input copying on CPU without capturing a device graph."""
import threading

import pytest


@pytest.mark.parametrize("fallback", [False, True])
def test_graph_inputs_checked_before_any_copy(monkeypatch, fallback):
    torch = pytest.importorskip("torch")
    from grid_rbd.torch import GraphCallable

    if fallback:
        monkeypatch.delattr(torch, "_foreach_copy_", raising=False)
    graph = GraphCallable.__new__(GraphCallable)
    graph._torch, graph._lock = torch, threading.Lock()
    graph.static_in = [torch.zeros(4, 7), torch.zeros(4, 7)]
    calls = []
    graph._runner, graph.static_out = None, None
    graph.graph = type("Graph", (), {"replay": lambda self: calls.append(True)})()
    valid = torch.ones_like(graph.static_in[0])
    for bad in (valid[:1], valid[:, :5], valid.double(), valid.to("meta"), None):
        with pytest.raises(ValueError, match="input 1"):
            graph(valid, bad)
        assert not calls and not any(x.count_nonzero() for x in graph.static_in)
    graph(valid, valid * 2)
    assert calls == [True]
    assert torch.equal(graph.static_in[0], valid)
    assert torch.equal(graph.static_in[1], valid * 2)
    a, b = graph.static_in
    # DLPack can export an interior pointer as a separate storage base.
    interior = torch.from_dlpack(a[-1:]).expand_as(b)
    assert interior.untyped_storage().data_ptr() != a.untyped_storage().data_ptr()
    for sources in ((b, a), (valid, a.view_as(a)), (a, a), (valid * 3, interior)):
        with pytest.raises(ValueError, match="alias"):
            graph(*sources)
        assert torch.equal(a, valid) and torch.equal(b, valid * 2)
    graph(a, b)
    x = torch.randn(7, 4, requires_grad=True).T
    graph(x, x)
    assert torch.equal(a, x) and torch.equal(b, x)
    assert not a.requires_grad and not b.requires_grad
    assert len(calls) == 3

    # An adjacent export is valid. An earlier one that extends into a is not.
    backing = torch.arange(56.).reshape(8, 7)
    a = graph.static_in[0] = torch.from_dlpack(backing[4:])
    graph(valid, torch.from_dlpack(backing[:4]))
    assert torch.equal(b, backing[:4])
    with pytest.raises(ValueError, match="alias"):
        graph(valid * 3, torch.from_dlpack(backing[1:5]))
    assert torch.equal(a, valid) and torch.equal(b, backing[:4])

    class Stale:
        def ctx_version(self, ctx):
            return 2

    graph._runner, graph._ctx_id, graph._version = Stale(), 10, 1
    with pytest.raises(RuntimeError, match="capture"):
        graph(valid, valid)
    assert torch.equal(a, valid) and torch.equal(b, backing[:4])
    assert len(calls) == 4


def test_failed_capture_releases_runner(monkeypatch):
    import weakref
    from types import SimpleNamespace

    torch = pytest.importorskip("torch")
    from grid_rbd.torch import GraphCallable

    class Runner:
        pass

    def unavailable():
        raise RuntimeError("stream unavailable")

    base = SimpleNamespace(_runner=Runner(), _dispatch_id=lambda: 1)
    ref = weakref.ref(base._runner)
    handle = SimpleNamespace(_base=base, model_version=1)
    monkeypatch.setattr(torch.cuda, "Stream", unavailable)
    with pytest.raises(RuntimeError, match="stream unavailable") as saved:
        GraphCallable(None, (), {}, handle=handle)
    base._runner = None
    assert saved.value.__traceback__ is not None
    assert ref() is None


def test_rejected_input_does_not_keep_discarded_graph_alive():
    import weakref

    torch = pytest.importorskip("torch")
    from grid_rbd.torch import GraphCallable

    graph = GraphCallable.__new__(GraphCallable)
    graph._torch, graph._lock = torch, threading.Lock()
    graph.static_in = [torch.ones(1)]
    ref = weakref.ref(graph)
    with pytest.raises(ValueError, match="input 0") as saved:
        graph(torch.zeros(2))
    assert ref() is graph
    del graph
    assert saved.value.__traceback__ is not None
    assert ref() is None

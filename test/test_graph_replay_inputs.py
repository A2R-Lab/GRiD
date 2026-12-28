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
    graph._replay_admitted = lambda: calls.append(True)
    valid = torch.ones_like(graph.static_in[0])
    for bad in (valid[:1], valid[:, :5], valid.double(), valid.to("meta"), None):
        with pytest.raises(ValueError, match="input 1"):
            graph(valid, bad)
        assert not calls and not any(x.count_nonzero() for x in graph.static_in)
    graph(valid, valid * 2)
    assert calls == [True]
    assert torch.equal(graph.static_in[0], valid)
    assert torch.equal(graph.static_in[1], valid * 2)

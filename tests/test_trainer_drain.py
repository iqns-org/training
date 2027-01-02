from agent.trainer_agent.drain import drain_requested, drain_acknowledged


def test_drain_requested_requires_true_annotation():
    assert not drain_requested({})
    assert not drain_requested({"metadata": {"annotations": {}}})
    assert drain_requested({"metadata": {"annotations": {"quadra.iq/drain": "true"}}})
    assert not drain_requested({"metadata": {"annotations": {"quadra.iq/drain": "false"}}})


def test_drain_acknowledged_reads_ack_annotation():
    assert drain_acknowledged({"metadata": {"annotations": {"quadra.iq/drain-ack": "true"}}})
    assert not drain_acknowledged({"metadata": {"annotations": {}}})

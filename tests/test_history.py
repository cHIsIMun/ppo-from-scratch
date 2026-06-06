from ppo.trainer import History


def test_history_records_and_means():
    h = History()
    h.add(10.0, 100)
    h.add(20.0, 200)
    assert h.returns == [10.0, 20.0]
    assert h.lengths == [100, 200]
    assert h.mean_return() == 15.0


def test_history_mean_empty_is_zero():
    assert History().mean_return() == 0.0

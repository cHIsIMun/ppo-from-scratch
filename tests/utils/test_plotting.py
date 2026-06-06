import os
from ppo.trainer import History
from ppo.utils.plotting import plot_learning_curves


def test_plot_saves_png(tmp_path):
    h1 = History(); [h1.add(float(i), i) for i in range(30)]
    h2 = History(); [h2.add(float(i) * 0.5, i) for i in range(30)]
    out = tmp_path / "curves.png"
    plot_learning_curves({"full": h1, "no-gae": h2}, out_path=str(out), window=5)
    assert os.path.exists(out) and os.path.getsize(out) > 0

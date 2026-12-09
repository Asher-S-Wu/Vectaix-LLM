import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np

from train_h100 import ShuffledBlockSource, restore_sampling


class ScaleResumeTest(unittest.TestCase):
    def sources(self):
        arrays = [np.arange(33), np.arange(100, 165)]
        return (ShuffledBlockSource(arrays, [1, 2], 8, 17),
                ShuffledBlockSource(arrays, [2, 1], 8, 34), np.random.default_rng(116))

    def batches(self, sources, steps, row):
        new, replay, mixed = sources
        for _ in range(steps * row["accum"]):
            count = int(mixed.binomial(row["micro"], row["new_ratio"]))
            parts = []
            if count:
                parts.append(new.sample_batch(count))
            if count < row["micro"]:
                parts.append(replay.sample_batch(row["micro"] - count))
            yield np.concatenate(parts)

    def test_resume_across_shuffles_and_batch_size_change(self):
        live = self.sources()
        first = dict(event="initialize", step=0, micro=2, accum=4, new_ratio=0.8)
        second = dict(event="resume", step=11, micro=4, accum=2, new_ratio=0.8)
        list(self.batches(live, 11, first))
        list(self.batches(live, 6, second))
        self.assertGreater(max(live[0].epochs), 0)
        state = dict(step=17, new_src=live[0].state_dict(), replay_src=live[1].state_dict(),
                     mix_rng=live[2].bit_generator.state)
        recovered = self.sources()
        with TemporaryDirectory() as folder:
            metrics = Path(folder) / "metrics.jsonl"
            rolled_back = dict(second, step=12, micro=8, accum=1)
            metrics.write_text("".join(json.dumps(r) + "\n" for r in (first, rolled_back, second)))
            restore_sampling(*recovered, state, metrics)
        for actual, expected in zip(self.batches(recovered, 10, second), self.batches(live, 10, second), strict=True):
            np.testing.assert_array_equal(actual, expected)


if __name__ == "__main__":
    unittest.main()

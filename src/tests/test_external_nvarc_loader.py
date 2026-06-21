import importlib.util
from pathlib import Path


def _load_external_arc_loader():
    path = Path("external/nvarc_notebook/arc_loader.py").resolve()
    spec = importlib.util.spec_from_file_location("external_arc_loader_test", path)
    module = importlib.util.module_from_spec(spec)
    assert spec is not None and spec.loader is not None
    spec.loader.exec_module(module)
    return module


def test_unlabeled_training_text_uses_last_support_pair_as_challenge():
    arc_loader = _load_external_arc_loader()

    class Formatter:
        def fmt_train(self, train, last_is_challenge=False):
            if last_is_challenge:
                support = train[:-1]
                challenge = train[-1]
                return f"support={len(support)};heldout={challenge['output'][0][0]}"
            return f"train={len(train)};"

        def fmt_query(self, test):
            return f"query={test[0]['input'][0][0]};"

        def fmt_reply(self, reply):
            return f"reply={reply[0][0]};"

    ds = arc_loader.ArcDataset(
        queries={
            "task": {
                "train": [
                    {"input": [[1]], "output": [[2]]},
                    {"input": [[3]], "output": [[4]]},
                ],
                "test": [{"input": [[9]]}],
            }
        }
    )

    row = ds.get("task", Formatter())

    assert row["input"] == "train=2;query=9;"
    assert row["text"] == "support=1;heldout=4"


def test_labeled_training_text_uses_actual_reply():
    arc_loader = _load_external_arc_loader()

    class Formatter:
        def fmt_train(self, train, last_is_challenge=False):
            return f"train={len(train)};"

        def fmt_query(self, test):
            return f"query={test[0]['input'][0][0]};"

        def fmt_reply(self, reply):
            return f"reply={reply[0][0]};"

    ds = arc_loader.ArcDataset(
        queries={
            "task": {
                "train": [{"input": [[1]], "output": [[2]]}],
                "test": [{"input": [[9]]}],
            }
        },
        replies={"task": [[[7]]]},
    )

    row = ds.get("task", Formatter())

    assert row["input"] == "train=1;query=9;"
    assert row["text"] == "train=1;query=9;reply=[7];"

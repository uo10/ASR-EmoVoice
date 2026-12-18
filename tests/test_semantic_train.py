import io
import json
import tarfile

import pytest

from core.schemas import DATASET_LABELS
from semantic.training_data import LABELS, fingerprint, read_splits, vote_distribution


def annotations():
    return {
        name: {
            "emotion": "happy" if name == "A" else "sad",
            "Confidence_degree": 9 if name == "A" else 3,
        }
        for name in "ABCDE"
    }


@pytest.fixture
def dataset(tmp_path):
    metadata = tmp_path / "metadata.csv"
    archive = tmp_path / "Text.tar"
    rows = ["sample_id,emotion,split"]
    with tarfile.open(archive, "w") as tar:
        for group, split in [
            ("G00002", "train"),
            ("G00001", "val"),
            ("G00003", "test"),
        ]:
            key = f"{group}/session/speaker/turn"
            rows.append(f"{key},happy,{split}")
            obj = {
                "file_name": key + ".txt",
                "content": "[laughing]你好",
                "emotion_result": "happy",
                "data": annotations(),
            }
            data = json.dumps(obj).encode()
            info = tarfile.TarInfo(key + ".json")
            info.size = len(data)
            tar.addfile(info, io.BytesIO(data))
    metadata.write_text("\n".join(rows), encoding="utf-8")
    return metadata, archive


def test_shared_split_and_votes(dataset):
    splits = read_splits(*dataset)
    assert [rows[0]["group"] for rows in splits.values()] == [
        "G00002",
        "G00001",
        "G00003",
    ]
    row = splits["train"][0]
    assert row["text"] == "你好"
    assert LABELS[row["labels"]] == "happy"
    assert row["vote_distribution"][LABELS.index("happy")] == pytest.approx(9 / 21)
    assert sum(row["vote_distribution"]) == pytest.approx(1)


def test_reject_leakage(dataset):
    metadata, archive = dataset
    metadata.write_text(metadata.read_text().replace(",test", ",train"))
    with pytest.raises(ValueError, match="split"):
        read_splits(metadata, archive)


def test_bad_confidence():
    ratings = annotations()
    ratings["B"]["Confidence_degree"] = 0
    with pytest.raises(ValueError, match="confidence"):
        vote_distribution(ratings)


@pytest.mark.parametrize(
    "preset", ["bert", "macbert", "macbert-large", "macbert-large-original"]
)
def test_train_and_reload(dataset, tmp_path, monkeypatch, preset):
    pytest.importorskip("torch")
    pytest.importorskip("accelerate")
    hf = pytest.importorskip("transformers")
    from semantic import train
    from semantic.macbert import MacBERTEmotion

    metadata, archive = dataset
    protocol = json.loads(train.PROTOCOL.read_text(encoding="utf-8"))
    protocol["dataset_sha256"] = fingerprint(read_splits(*dataset))
    local = tmp_path / "protocol.json"
    local.write_text(json.dumps(protocol))
    monkeypatch.setattr(train, "PROTOCOL", local)
    model = tmp_path / "model"
    model.mkdir()
    vocab = model / "vocab.txt"
    vocab.write_text("[PAD]\n[UNK]\n[CLS]\n[SEP]\n[MASK]\n你\n好\n", encoding="utf-8")
    hf.BertTokenizerFast(vocab_file=str(vocab)).save_pretrained(model)
    config = hf.BertConfig(
        vocab_size=7,
        hidden_size=8,
        num_attention_heads=2,
        num_hidden_layers=1,
        intermediate_size=16,
    )
    hf.BertModel(config).save_pretrained(model)
    args = train.parse_args(
        [
            "--preset",
            preset,
            "--model-dir",
            str(model),
            "--epochs",
            "1",
            "--output-dir",
            str(tmp_path / "run"),
            "--metadata",
            str(metadata),
            "--text-tar",
            str(archive),
        ]
    )
    assert args.batch_size * args.grad_accum == 32
    export = train.train(args)
    scores = MacBERTEmotion(export, device="cpu").score("你好")
    assert set(scores) == set(DATASET_LABELS)
    assert sum(scores.values()) == pytest.approx(1)
    assert (export.parent / "best_accuracy/config.json").is_file()

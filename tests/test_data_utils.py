import pytest
import torch

from embedder.data_utils import (
    build_user_sequences,
    create_dataloaders,
    csv_to_tensor,
)


@pytest.fixture
def interactions(tmp_path):
    histories = {
        "u1": ["A", "B", "C", "D", "E", "F"],
        "u2": ["E", "F", "A", "B", "C", "D"],
        "short": ["R", "S", "T"],
        "cold_valid": ["A", "B", "C", "X", "F"],
        "cold_test": ["A", "B", "C", "D", "Y"],
    }
    rows = [
        f"{user},{item},{index % 5 + 1},{1690000000123 + index * 1000}\n"
        for user, history in histories.items()
        for index, item in enumerate(history)
    ]
    csv = tmp_path / "reviews.csv"
    csv.write_text("user_id,parent_asin,rating,timestamp\n" + "".join(rows[::-1]))
    output = tmp_path / "reviews.pt"
    return csv_to_tensor(csv, output), output


def sample_for(dataset, user):
    user_id = dataset.sequences.user_mapping.index(user)
    index = dataset.user_ids.tolist().index(user_id)
    return dataset[index]


def decode(dataset, items):
    return [dataset.sequences.item_mapping[index] for index in items.tolist()]


def test_stable_chronological_sequences_and_padding_offsets():
    data = {
        "user_indices": torch.tensor([2, 1, 1, 2, 1]),
        "item_indices": torch.tensor([5, 1, 2, 4, 3]),
        "timestamps": torch.tensor([20, 20, 10, 10, 20]),
        "user_mapping": [None, "u1", "u2"],
        "item_mapping": [None, "A", "B", "C", "D", "E"],
    }
    sequences = build_user_sequences(data)
    assert sequences.offsets.tolist() == [0, 0, 3, 5]
    assert sequences.items.tolist() == [2, 1, 3, 4, 5]
    assert sequences.timestamps.tolist() == [10, 20, 20, 10, 20]
    assert sequences.num_users == 2
    assert sequences.num_items == 5


def test_every_rating_is_kept(interactions):
    data, _ = interactions
    sequences = build_user_sequences(data)
    assert len(sequences.items) == len(data["ratings"]) == 25
    assert sorted(data["ratings"].unique().tolist()) == [1, 2, 3, 4, 5]
    user_id = data["user_mapping"].index("u1")
    start, end = sequences.offsets[user_id : user_id + 2]
    assert decode_history(sequences, sequences.items[start:end]) == list("ABCDEF")


def decode_history(sequences, items):
    return [sequences.item_mapping[index] for index in items.tolist()]


def test_train_next_item_targets_and_masks(interactions):
    data, _ = interactions
    dataset = create_dataloaders(data, max_len=6)["train"].dataset
    sample = sample_for(dataset, "u1")
    assert decode(dataset, sample["input_ids"]) == [None, None, None, "A", "B", "C"]
    assert decode(dataset, sample["targets"]) == [None, None, None, "B", "C", "D"]
    assert sample["padding_mask"].tolist() == [True, True, True, False, False, False]
    assert sample["loss_mask"].tolist() == [False, False, False, True, True, True]
    assert torch.equal(dataset.causal_mask, torch.triu(torch.ones(6, 6, dtype=torch.bool), 1))
    assert sample["input_ids"].dtype == sample["targets"].dtype == torch.int64


def test_evaluation_contexts_and_held_out_targets(interactions):
    data, _ = interactions
    loaders = create_dataloaders(data, max_len=6)
    valid = sample_for(loaders["valid"].dataset, "u1")
    test = sample_for(loaders["test"].dataset, "u1")
    assert decode(loaders["valid"].dataset, valid["input_ids"]) == [None, None, "A", "B", "C", "D"]
    assert decode(loaders["test"].dataset, test["input_ids"]) == [None, "A", "B", "C", "D", "E"]
    assert data["item_mapping"][valid["targets"]] == "E"
    assert data["item_mapping"][test["targets"]] == "F"


def test_truncation_keeps_full_seen_history_in_batches(interactions):
    data, path = interactions
    loaders = create_dataloaders(path, max_len=2, batch_size=10)
    train = sample_for(loaders["train"].dataset, "u1")
    assert decode(loaders["train"].dataset, train["input_ids"]) == ["B", "C"]
    assert decode(loaders["train"].dataset, train["targets"]) == ["C", "D"]
    batch = next(iter(loaders["test"]))
    row = batch["user_ids"].tolist().index(data["user_mapping"].index("u1"))
    start, end = batch["seen_offsets"][row : row + 2]
    assert decode(loaders["test"].dataset, batch["input_ids"][row]) == ["D", "E"]
    assert decode(loaders["test"].dataset, batch["seen_items"][start:end]) == list("ABCDE")
    assert batch["targets"].ndim == 1
    assert batch["seen_offsets"].shape == (len(batch["user_ids"]) + 1,)


def test_short_histories_and_cold_items_are_reported(interactions):
    data, _ = interactions
    loaders = create_dataloaders(data, max_len=5)
    assert [len(loaders[split].dataset) for split in ("train", "valid", "test")] == [4, 3, 3]
    for split in ("train", "valid", "test"):
        assert loaders[split].dataset.num_short_users == 1
    assert loaders["valid"].dataset.num_cold_targets == 1
    assert loaders["test"].dataset.num_cold_targets == 1
    catalog = loaders["train"].dataset.catalog_mask
    assert not catalog[0]
    assert {data["item_mapping"][index] for index in catalog.nonzero().flatten()} == set("ABCDEF")
    test = sample_for(loaders["test"].dataset, "cold_valid")
    assert decode(loaders["test"].dataset, test["input_ids"]) == [None, None, "A", "B", "C"]
    assert decode(loaders["test"].dataset, test["seen_items"]) == list("ABCX")


def test_shuffle_is_reproducible_and_evaluation_order_is_fixed(interactions):
    data, _ = interactions
    first = create_dataloaders(data, batch_size=2, seed=123)
    second = create_dataloaders(data, batch_size=2, seed=123)
    for split in ("train", "valid", "test"):
        first_order = torch.cat([batch["user_ids"] for batch in first[split]])
        second_order = torch.cat([batch["user_ids"] for batch in second[split]])
        assert torch.equal(first_order, second_order)
        if split != "train":
            assert torch.equal(first_order, first[split].dataset.user_ids)


@pytest.mark.parametrize("kwargs", [{"batch_size": 0}, {"max_len": 0}, {"num_workers": -1}])
def test_invalid_loader_arguments(interactions, kwargs):
    data, _ = interactions
    with pytest.raises(ValueError):
        create_dataloaders(data, **kwargs)


def test_no_training_pairs_is_an_explicit_error(tmp_path):
    csv = tmp_path / "short.csv"
    csv.write_text("user_id,parent_asin,rating,timestamp\nu,A,1,1\nu,B,2,2\nu,C,3,3\n")
    data = csv_to_tensor(csv, tmp_path / "short.pt")
    with pytest.raises(ValueError, match="four or more"):
        create_dataloaders(data)

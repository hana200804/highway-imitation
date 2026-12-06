import pytest
import torch

from hwil.models import CausalTransformerPolicy, build_model


@pytest.fixture(params=["mlp", "transformer"])
def policy(request):
    settings = {"type": request.param, "hidden_dims": [128, 128]}
    if request.param == "transformer":
        settings = {
            "type": "transformer",
            "neighbor_hidden_dim": 32,
            "d_model": 64,
            "nhead": 4,
            "num_layers": 2,
            "dim_feedforward": 128,
            "dropout": 0.1,
        }
    config = {"model": settings, "sequence": {"history_frames": 5, "prediction_steps": 10}}
    return build_model(config).eval()


@pytest.fixture
def batch():
    generator = torch.Generator().manual_seed(123)
    mask = torch.rand(3, 5, 8, generator=generator) > 0.3
    mask[0, -1] = False
    return {
        "ego_hist": torch.randn(3, 5, 6, generator=generator),
        "nbr_hist": torch.randn(3, 5, 8, 6, generator=generator).masked_fill(~mask[..., None], 0),
        "nbr_mask": mask,
        "target": torch.randn(3, 10, 2, generator=generator),
    }


@torch.no_grad()
def test_policy_output_shape_and_masked_neighbors(policy, batch):
    original = policy(batch)
    changed = {
        **batch,
        "nbr_hist": batch["nbr_hist"].masked_fill(~batch["nbr_mask"][..., None], torch.nan),
    }

    assert original.shape == batch["target"].shape
    assert original.isfinite().all()
    torch.testing.assert_close(policy(changed), original, rtol=0, atol=0)


@torch.inference_mode()
def test_language_trims_only_batch_wide_trailing_padding(batch):
    model = CausalTransformerPolicy(
        history_frames=5,
        prediction_steps=10,
        neighbor_hidden_dim=8,
        d_model=16,
        nhead=4,
        num_layers=2,
        dim_feedforward=32,
        dropout=0.0,
        language=True,
        instruction_vocab_size=8,
        instruction_max_length=6,
    ).eval()
    ids = torch.tensor([[0, 0, 0, 0, 0, 0], [5, 0, 4, 0, 0, 0], [2, 3, 0, 0, 0, 0]])
    mask = ids != 0
    embedded = model.instruction_embedding(ids) + model.instruction_position(torch.arange(6))
    full = model(batch, prefix_tokens=embedded, prefix_mask=mask)
    compact = model({**batch, "instr_tokens": ids, "instr_mask": mask})
    torch.testing.assert_close(compact, full, atol=1e-6, rtol=1e-6)
    empty = model({**batch, "instr_tokens": ids, "instr_mask": torch.zeros_like(mask)})
    no_prefix = model.waypoint_head(model.encode_history(batch)[:, -1]).reshape(3, 10, 2)
    assert torch.equal(empty, no_prefix)


@torch.no_grad()
def test_policy_history_dependence(policy, batch):
    if isinstance(policy, CausalTransformerPolicy):
        old_hidden = policy.encode_history(batch)
        batch["ego_hist"][:, -1] += 10
        batch["nbr_hist"][:, -1] -= 10
        new_hidden = policy.encode_history(batch)

        torch.testing.assert_close(old_hidden[:, :-1], new_hidden[:, :-1], rtol=0, atol=0)
        assert not torch.allclose(old_hidden[:, -1], new_hidden[:, -1])
    else:
        original = policy(batch)
        batch["ego_hist"][:, :-1] += 10
        batch["nbr_hist"][:, :-1] -= 10
        batch["nbr_mask"][:, :-1] = ~batch["nbr_mask"][:, :-1]

        torch.testing.assert_close(policy(batch), original, rtol=0, atol=0)


@torch.no_grad()
def test_transformer_prefix_padding_and_causality(batch):
    policy = CausalTransformerPolicy(
        history_frames=5,
        prediction_steps=10,
        neighbor_hidden_dim=8,
        d_model=16,
        nhead=4,
        num_layers=2,
        dim_feedforward=32,
        dropout=0.1,
    ).eval()
    prefix = torch.randn(3, 2, 16, generator=torch.Generator().manual_seed(7))
    mask = torch.tensor([[False, False], [True, False], [True, True]])
    hidden = policy.encode_history(batch, prefix_tokens=prefix, prefix_mask=mask)
    perturbed_prefix = prefix.masked_fill(~mask[..., None], torch.nan)
    batch["ego_hist"][:, -1] += 10
    changed = policy.encode_history(batch, prefix_tokens=perturbed_prefix, prefix_mask=mask)

    assert hidden.shape == (3, 5, 16)
    torch.testing.assert_close(hidden[0, :-1], policy.encode_history(batch)[0, :-1])
    torch.testing.assert_close(hidden[:, :-1], changed[:, :-1], rtol=0, atol=0)
    assert not torch.allclose(hidden[:, -1], changed[:, -1])


def test_language_preserves_phase_four_weights_and_output(batch):
    config = {
        "model": {
            "type": "transformer",
            "neighbor_hidden_dim": 8,
            "d_model": 16,
            "nhead": 4,
            "num_layers": 2,
            "dim_feedforward": 32,
            "dropout": 0.1,
        },
        "sequence": {"history_frames": 5, "prediction_steps": 10},
    }
    torch.manual_seed(5)
    baseline = build_model(config).eval()
    torch.manual_seed(5)
    config["model"]["language"] = False
    disabled = build_model(config).eval()

    assert baseline.state_dict().keys() == disabled.state_dict().keys()
    for name, value in baseline.state_dict().items():
        assert torch.equal(value, disabled.state_dict()[name])

    mask = batch["nbr_mask"][..., None]
    neighbors = baseline.neighbor_encoder(batch["nbr_hist"].masked_fill(~mask, 0.0))
    pooled = neighbors.masked_fill(~mask, -torch.inf).amax(dim=2)
    pooled = pooled.masked_fill(~mask.any(dim=2), 0.0)
    frames = baseline.frame_projection(torch.cat((batch["ego_hist"], pooled), dim=-1))
    tokens = frames + baseline.time_embedding(torch.arange(5))
    causal_mask = torch.ones(5, 5, dtype=torch.bool).triu(1)
    phase_four = baseline.waypoint_head(baseline.encoder(tokens, mask=causal_mask)[:, -1])
    assert torch.equal(phase_four.reshape(3, 10, 2), disabled(batch))


@torch.no_grad()
def test_language_ids_use_prefix_and_mask(batch):
    policy = CausalTransformerPolicy(
        history_frames=5,
        prediction_steps=10,
        neighbor_hidden_dim=8,
        d_model=16,
        nhead=4,
        num_layers=2,
        dim_feedforward=32,
        dropout=0.0,
        language=True,
        instruction_vocab_size=8,
        instruction_max_length=3,
    ).eval()
    batch["instr_tokens"] = torch.tensor([[0, 0, 0], [2, 3, 0], [4, 2, 3]])
    batch["instr_mask"] = batch["instr_tokens"] != 0
    original = policy(batch)
    changed_padding = batch["instr_tokens"].masked_fill(~batch["instr_mask"], 7)
    assert torch.equal(policy({**batch, "instr_tokens": changed_padding}), original)
    changed_command = batch["instr_tokens"].clone()
    changed_command[1, 0] = 6
    assert not torch.allclose(policy({**batch, "instr_tokens": changed_command})[1], original[1])
    assert original.isfinite().all()

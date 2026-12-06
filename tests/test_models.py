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

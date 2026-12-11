from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pygame
import pytest
import torch
from highway_env.envs.common.observation import GrayscaleObservation

from hwil.config import load_config
from hwil.data import collect_episode, load_data_config
from hwil.dataset import Normalizer, WindowDataset, build_window
from hwil.eval import LearnedDriver, evaluate_episode, load_eval_config
from hwil.language import Instruction, WordTokenizer
from hwil.language_dataset import LanguageWindowDataset
from hwil.models import PixelPolicy, build_model
from hwil.models_pixels import PixelHistoryEncoder, _pool_weights
from hwil.pixels import build_pixel_history, load_pixel_config
from hwil.train import load_training_config

CONFIGS = Path(__file__).resolve().parents[1] / "configs"


@pytest.fixture
def grayscale_frames(monkeypatch):
    was_initialized = pygame.display.get_init()
    try:
        try:
            pygame.display.init()
        except pygame.error as error:
            pytest.skip(f"SDL display driver unavailable: {error}")
        if pygame.display.get_driver() == "dummy":
            pytest.skip("HighwayEnv disables drawing with the SDL dummy driver")

        frames = []
        observe = GrayscaleObservation.observe

        def record(observation_type):
            obs = observe(observation_type)
            frames.append(obs[-1].copy())
            return obs

        monkeypatch.setattr(GrayscaleObservation, "observe", record)
        yield frames
    finally:
        if not was_initialized:
            pygame.display.quit()


def _synthetic_episode():
    steps = np.arange(18)
    ego = np.zeros((len(steps), 6), dtype=np.float32)
    ego[:, 0] = steps * 4
    ego[:, 3:5] = 20
    return {
        "ego": ego,
        "t": (steps + 1) * 0.2,
        "neighbors": np.zeros((len(steps), 8, 5), dtype=np.float32),
        "neighbor_mask": np.zeros((len(steps), 8), dtype=np.bool_),
    }


def test_pixel_config_resolves_stack_and_exact_observation_settings():
    config = load_pixel_config(CONFIGS / "pixels.yaml")
    assert config["env"]["id"] == "highway-v0"
    env_settings = config["env"]["config"]
    assert env_settings["simulation_frequency"] == 15
    assert env_settings["policy_frequency"] == 5
    assert env_settings["duration"] == 30
    assert config["sequence"]["history_frames"] == 5
    assert env_settings["observation"] == {
        "type": "GrayscaleObservation",
        "observation_shape": (160, 64),
        "stack_size": 5,
        "weights": [0.2989, 0.5870, 0.1140],
        "scaling": 1.5,
        "centering_position": [0.3, 0.5],
    }


@torch.inference_mode()
def test_pixel_encoder_is_deterministic_and_fits_the_existing_waypoint_head():
    config = load_pixel_config(CONFIGS / "pixels.yaml")
    observation = config["env"]["config"]["observation"]
    baseline = load_training_config(CONFIGS / "model_transformer.yaml")
    d_model = baseline["model"]["d_model"]
    k = config["sequence"]["history_frames"]
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(12)
        head = build_model(baseline).waypoint_head
        torch.manual_seed(42)
        first = PixelHistoryEncoder(history_frames=k, d_model=d_model)
        torch.manual_seed(42)
        second = PixelHistoryEncoder(history_frames=k, d_model=d_model)
        frames = torch.randint(0, 256, (2, k, *observation["observation_shape"]), dtype=torch.uint8)
    embedding = first(frames)
    assert embedding.shape == (2, 64)
    assert embedding.isfinite().all()
    torch.testing.assert_close(embedding, second(frames), rtol=0, atol=0)
    assert head(embedding).unflatten(-1, (-1, 2)).shape == (2, 10, 2)
    with pytest.raises(ValueError, match="shape"):
        first(frames[:, :-1])


def test_pixel_history_excludes_future_frames_and_rejects_incomplete_windows():
    frames = np.broadcast_to(np.arange(12, dtype=np.uint8)[:, None, None], (12, 8, 4)).copy()
    poisoned = frames.copy()
    poisoned[8:] = 255
    history = build_pixel_history(poisoned, t=7, history_frames=5)
    np.testing.assert_array_equal(history, build_pixel_history(frames, t=7, history_frames=5))
    np.testing.assert_array_equal(history[:, 0, 0], [3, 4, 5, 6, 7])
    for invalid_t in (-1, 3, len(frames)):
        with pytest.raises(ValueError, match="full history"):
            build_pixel_history(frames, t=invalid_t, history_frames=5)


def test_pixel_windows_share_the_kinematics_anchor_and_ignore_future_frames():
    episode = _synthetic_episode()
    frames = np.broadcast_to(np.arange(18, dtype=np.uint8)[:, None, None], (18, 8, 4)).copy()
    episode["pixels"] = frames
    dataset = WindowDataset([episode])
    normalizer = Normalizer.fit(dataset)
    kinematics = WindowDataset([{k: v for k, v in episode.items() if k != "pixels"}])
    assert normalizer.to_dict() == Normalizer.fit(kinematics).to_dict()
    dataset.with_normalizer(normalizer)

    # The third window ends at frame 6. All future pixels differ between these datasets.
    frames_after_t = frames.copy()
    frames_after_t[7:] = 255
    poisoned = {**episode, "pixels": frames_after_t}
    sample = dataset[2]
    assert sample["meta"]["t"] == 6
    assert sample["pixels"].shape == (5, 8, 4)
    assert sample["pixels"].dtype == torch.uint8
    torch.testing.assert_close(sample["pixels"][:, 0, 0], torch.arange(2, 7, dtype=torch.uint8))
    torch.testing.assert_close(sample["pixels"], WindowDataset([poisoned])[2]["pixels"])
    torch.testing.assert_close(sample["pixels"], dataset.get_unnormalized(2)["pixels"])
    np.testing.assert_array_equal(sample["pixels"].numpy(), build_window(poisoned, 6)["pixels"])
    torch.testing.assert_close(dataset.get_unnormalized(2)["target"], kinematics[2]["target"])
    assert "pixels" not in kinematics[2]
    with pytest.raises(ValueError, match="aligned"):
        WindowDataset([{**episode, "pixels": frames[:-1]}])


@torch.inference_mode()
def test_speed_conditioning_uses_only_the_pixel_anchor_and_feeds_the_head():
    episode = _synthetic_episode()
    episode["ego"][:, 3] = np.arange(18) + 10
    episode["pixels"] = np.zeros((18, 8, 4), dtype=np.uint8)
    poisoned = {**episode, "ego": episode["ego"].copy(), "pixels": episode["pixels"].copy()}
    poisoned["ego"][7:, 3] = 999
    poisoned["pixels"][7:] = 255
    assert "ego_speed" not in WindowDataset([episode])[2]
    dataset = WindowDataset([episode], include_ego_speed=True)
    sample = dataset[2]
    changed = WindowDataset([poisoned], include_ego_speed=True)[2]
    for key in ("pixels", "ego_speed"):
        torch.testing.assert_close(sample[key], changed[key])
    torch.testing.assert_close(sample["ego_speed"], torch.tensor([16.0]))
    np.testing.assert_array_equal(
        sample["ego_speed"].numpy(), build_window(episode, 6, include_ego_speed=True)["ego_speed"]
    )

    model = build_model(load_training_config(CONFIGS / "model_pixels_speed.yaml"))
    model.fit_ego_speed_normalizer(torch.tensor([[10.0], [14.0]]), std_floor=0.01)
    model.waypoint_head.weight.zero_()
    model.waypoint_head.weight[:, -1] = 1.0
    model.waypoint_head.bias.zero_()
    pixels = sample["pixels"].repeat(2, 1, 1, 1)
    speed = torch.stack((sample["ego_speed"], torch.tensor([12.0])))
    assert model.waypoint_head.in_features == 65
    output = model({"pixels": pixels, "ego_speed": speed})
    assert output.shape == (2, 10, 2)
    torch.testing.assert_close(output[:, 0, 0], torch.tensor([2.0, 0.0]))
    with pytest.raises(ValueError, match="ego_speed"):
        model({"pixels": pixels, "ego_speed": speed[:, 0]})

    default = build_model(load_training_config(CONFIGS / "model_pixels.yaml"))
    torch.testing.assert_close(
        default({"pixels": pixels, "ego_speed": speed}), default({"pixels": pixels}), rtol=0, atol=0
    )


def test_online_speed_input_is_aligned_with_latest_post_step_image():
    config = load_eval_config(CONFIGS / "eval_closed_loop_pixels_speed.yaml")
    config["env"] = config["traffic_envs"]["normal"]
    model = build_model(load_training_config(CONFIGS / "model_pixels_speed.yaml"))
    episode = _synthetic_episode()
    normalizer = Normalizer.fit(WindowDataset([episode]))
    driver = LearnedDriver(config, model, normalizer)
    env = SimpleNamespace(vehicle=SimpleNamespace(speed=0.0))
    k = config["sequence"]["history_frames"]
    episode["pixels"] = np.zeros((len(episode["ego"]), 8, 4), dtype=np.uint8)
    for step in range(1, k + 2):
        env.vehicle.speed = 20.0 + step
        observation = np.zeros((k, 8, 4), dtype=np.uint8)
        observation[-1] = step
        if step == 2:
            with pytest.raises(ValueError, match="constant grayscale frame"):
                driver._input_batch(env, step, observation)
        observation[-1, 0, 0] = step + 1
        batch = driver._input_batch(env, step, observation)
        if step == 1:
            assert batch is None
            continue
        episode["pixels"][step - 2] = observation[-1]
        episode["ego"][step - 2, 3] = env.vehicle.speed
        if step <= k:
            assert batch is None
    offline = WindowDataset([episode], include_ego_speed=True)[0]
    assert batch is not None
    assert batch["ego_speed"].shape == (1, 1)
    for key in ("pixels", "ego_speed"):
        torch.testing.assert_close(batch[key][0], offline[key])


def test_frozen_vision_history_and_text_head_can_be_combined():
    episode = _synthetic_episode()
    features = np.arange(len(episode["ego"]) * 3, dtype=np.float32).reshape(-1, 3)
    episode["vision_features"] = features
    dataset = WindowDataset([episode], include_ego_speed=True)
    sample = dataset[2]
    torch.testing.assert_close(sample["vision_features"], torch.from_numpy(features[2:7]))
    assert "pixels" not in sample

    config = load_training_config(CONFIGS / "model_siglip_vision_text.yaml")
    config["model"].update(vision_embedding_dim=3, text_embedding_dim=2)
    model = build_model(config)
    prediction = model(
        {
            "vision_features": sample["vision_features"].unsqueeze(0),
            "ego_speed": sample["ego_speed"].unsqueeze(0),
            "instr_features": torch.tensor([[0.25, 0.75]]),
        }
    )
    assert prediction.shape == (1, 10, 2)


def test_deterministic_pool_weights_match_adaptive_average_pooling():
    pixels = torch.arange(3 * 7 * 20, dtype=torch.float32).reshape(3, 7, 20)
    rows = _pool_weights(7, 4, pixels)
    columns = _pool_weights(20, 8, pixels)
    torch.testing.assert_close(
        (rows @ pixels) @ columns.T,
        torch.nn.functional.adaptive_avg_pool2d(pixels, (4, 8)),
    )


def test_online_vision_stub_encodes_each_frame_once_in_causal_order():
    config = load_eval_config(CONFIGS / "eval_siglip_vision.yaml")
    config["env"] = config["traffic_envs"]["normal"]
    model_config = load_training_config(CONFIGS / "model_siglip_vision.yaml")
    model_config["model"]["vision_embedding_dim"] = 1
    model = build_model(model_config)
    normalizer = Normalizer.fit(WindowDataset([_synthetic_episode()]))
    env = SimpleNamespace(vehicle=SimpleNamespace(speed=23.0))
    seen = []

    def encode(frames):
        seen.append(int(frames[0, 0, 0]))
        return torch.tensor([[seen[-1]]], dtype=torch.float32)

    driver = LearnedDriver(config, model, normalizer, vision_encoder=encode)
    for step in range(1, 8):
        frames = np.zeros((5, 8, 4), dtype=np.uint8)
        frames[-1, 0, 0] = step
        batch = driver._input_batch(env, step, frames)
        if step < 6:
            assert batch is None
        else:
            torch.testing.assert_close(
                batch["vision_features"].flatten(),
                torch.arange(step - 4, step + 1, dtype=torch.float32),
            )
    assert seen == [2, 3, 4, 5, 6, 7]


@torch.inference_mode()
def test_pixel_language_fusion_uses_causal_windows_and_unmasked_tokens(tmp_path):
    config = load_training_config(CONFIGS / "model_pixels_speed_language.yaml")
    annotations = load_config(CONFIGS / "language.yaml")
    pool = annotations["paraphrases"]["held_out"]
    tokenizer = WordTokenizer.fit(annotations["paraphrases"]["train"], **annotations["tokenizer"])
    config["model"].update(
        instruction_vocab_size=tokenizer.vocab_size, instruction_max_length=tokenizer.max_length
    )
    episode = _synthetic_episode()
    episode["pixels"] = np.arange(18 * 8 * 4, dtype=np.uint8).reshape(18, 8, 4)
    windows = WindowDataset([episode], include_ego_speed=True)
    path = tmp_path / "test.npz"
    np.savez(
        path,
        episode_id=windows.raw_windows.episode_id,
        t=windows.raw_windows.t,
        instruction=[Instruction.SPEED_UP] * len(windows),
        text=[pool[Instruction.SPEED_UP][0]] * len(windows),
    )
    dataset = LanguageWindowDataset(windows, path, tokenizer, annotations, split="test", seed=0)
    sample = dataset[0]
    keys = ("pixels", "ego_speed", "instr_tokens", "instr_mask")
    batch = {key: sample[key][None, ...] for key in keys}
    poisoned = {key: value.copy() for key, value in episode.items()}
    t = int(windows.raw_windows.t[0])
    poisoned["pixels"][t + 1 :] = 255
    poisoned["ego"][t + 1 :, 3] = 999
    future_windows = WindowDataset([poisoned], include_ego_speed=True)
    future_sample = LanguageWindowDataset(
        future_windows, path, tokenizer, annotations, split="test", seed=0
    )[0]
    for key in keys:
        torch.testing.assert_close(sample[key], future_sample[key])

    model = build_model(config)
    # Route the masked mean of one embedding coordinate to all waypoints.
    token_id = int(sample["instr_tokens"][sample["instr_mask"]][0])
    model.instruction_embedding.weight.zero_()
    model.instruction_embedding.weight[token_id, 0] = 2.0
    fusion = model.instruction_fusion[0]
    fusion.weight.zero_()
    fusion.bias.zero_()
    fusion.weight[0, -config["model"]["d_model"]] = 1.0
    model.waypoint_head.weight.zero_()
    model.waypoint_head.weight[:, 0] = 1.0
    model.waypoint_head.bias.zero_()
    output = model(batch)
    assert output.shape == (1, 10, 2)
    assert (output > 0).all()
    padded = {
        **batch,
        "instr_tokens": batch["instr_tokens"].masked_fill(~batch["instr_mask"], token_id),
    }
    torch.testing.assert_close(model(padded), output)
    other_id = (token_id + 1) % tokenizer.vocab_size
    other = {**batch, "instr_tokens": torch.full_like(batch["instr_tokens"], other_id)}
    torch.testing.assert_close(model(other), torch.zeros_like(output))
    empty = {**batch, "instr_mask": torch.zeros_like(batch["instr_mask"])}
    torch.testing.assert_close(model(empty), torch.zeros_like(output))

    for name in ("model_pixels.yaml", "model_pixels_speed.yaml"):
        default = build_model(load_training_config(CONFIGS / name))
        assert not any(key.startswith("instruction_") for key in default.state_dict())
        torch.testing.assert_close(default(batch), default({key: batch[key] for key in keys[:2]}))


@pytest.mark.smoke
def test_pixel_collection_saves_one_post_step_frame_without_changing_expert(grayscale_frames):
    baseline = load_data_config(CONFIGS / "data_v1.yaml")
    config = load_data_config(CONFIGS / "data_pixels_v1.yaml")
    assert config["sequence"] == baseline["sequence"]
    assert config["data"] == {**baseline["data"], "version": "v1-pixels"}
    for settings in (baseline, config):
        settings["env"]["config"].update(duration=0.4, vehicles_count=2)

    original = collect_episode(baseline, seed=3).arrays
    pixels = collect_episode(config, seed=3).arrays

    assert list(pixels) == [*original, "pixels"]
    for key, values in original.items():
        assert pixels[key].tobytes() == values.tobytes()
    assert pixels["pixels"].dtype == np.uint8
    assert pixels["pixels"].shape == (2, 160, 64)
    assert len(grayscale_frames) == 4  # Constructor reset, seeded reset, two steps.
    assert np.ptp(pixels["pixels"], axis=(1, 2)).all()
    np.testing.assert_array_equal(pixels["pixels"], grayscale_frames[2:])


@pytest.mark.smoke
def test_pixel_collection_rejects_black_frames(grayscale_frames, monkeypatch):
    observe = GrayscaleObservation.observe
    monkeypatch.setattr(GrayscaleObservation, "observe", lambda env: np.zeros_like(observe(env)))
    config = load_data_config(CONFIGS / "data_pixels_v1.yaml")
    config["env"]["config"].update(duration=0.4, vehicles_count=2)

    with pytest.raises(ValueError, match="constant grayscale frame"):
        collect_episode(config, seed=3)


@pytest.mark.smoke
def test_closed_loop_pixel_policy_uses_only_post_step_frames(grayscale_frames):
    config = load_eval_config(CONFIGS / "eval_closed_loop_pixels.yaml")
    baseline = load_eval_config(CONFIGS / "eval_closed_loop.yaml")
    assert config["evaluation"] == {**baseline["evaluation"], "policies": ["expert", "pixels"]}
    config["env"] = config["traffic_envs"]["normal"]
    config["env"]["config"].update(duration=1.4, vehicles_count=0, action=config["learned_action"])
    model = build_model(load_training_config(CONFIGS / "model_pixels.yaml")).eval()
    normalizer = Normalizer.fit(WindowDataset([_synthetic_episode()]))
    batches = []
    model.register_forward_pre_hook(lambda _model, args: batches.append(args[0]["pixels"].clone()))

    result = evaluate_episode(config, 100_000, (model, normalizer))

    assert isinstance(model, PixelPolicy)
    assert result["steps_survived"] == 7
    assert result["warmup_steps"] == 5
    assert result["safety_checks"] == len(batches) == 2
    assert len(grayscale_frames) == 9
    for index, batch in enumerate(batches, start=2):
        assert batch.shape == (1, 5, 160, 64)
        assert batch.dtype == torch.uint8
        np.testing.assert_array_equal(batch[0].numpy(), grayscale_frames[index : index + 5])

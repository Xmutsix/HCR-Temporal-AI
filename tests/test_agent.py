"""Regression tests for the HCR Temporal Agent v2."""
from pathlib import Path

import pytest
import torch
import torch.nn.functional as F
import yaml

from hcr_ai.agent import HCRTemporalAgent
from hcr_ai.policy import TemporalActionPolicy
from hcr_ai.vision import FoveatedEncoder

CONFIG = Path(__file__).parents[1] / "config" / "default.yaml"
WIDTH, HEIGHT = 640, 360


@pytest.fixture
def agent():
    torch.manual_seed(0)
    return HCRTemporalAgent(yaml.safe_load(CONFIG.read_text(encoding="utf-8")))


def test_gaze_can_learn_to_find_the_car():
    torch.manual_seed(0)
    encoder = FoveatedEncoder()

    def frames_with_a_car(n):
        car = 0.2 + 0.6 * torch.rand(n, 2)
        frames = 0.5 * torch.ones(n, 3, 90, 160)
        for frame, (x, y) in zip(frames, car * torch.tensor([160, 90])):
            yy, xx = slice(int(y) - 15, int(y) + 15), slice(int(x) - 10, int(x) + 10)
            frame[:, yy, xx] = 0.95
        return frames, car

    def look(frames):
        return encoder.gaze(encoder.peripheral_net(frames))[0]

    params = [*encoder.peripheral_net.parameters(), *encoder.gaze.parameters()]
    optimizer = torch.optim.AdamW(params, lr=2e-3)
    for _ in range(150):
        frames, car = frames_with_a_car(16)
        loss = F.mse_loss(look(frames), car)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

    encoder.eval()
    frames, car = frames_with_a_car(200)
    with torch.no_grad():
        miss = (look(frames) - car).norm(dim=1).mean()
    blind_guess = (car - car.mean(0)).norm(dim=1).mean()
    assert miss < blind_guess / 3


@pytest.mark.parametrize("scale", [1.0, 2.0])
@pytest.mark.parametrize("center", [(0.5, 0.5), (0.0, 0.0), (1.0, 1.0)])
def test_fovea_is_undistorted_on_screen_and_sharper_than_medium(center, scale):
    encoder = FoveatedEncoder()
    ys, xs = torch.meshgrid(torch.arange(HEIGHT), torch.arange(WIDTH), indexing="ij")
    image = torch.stack([xs, ys]).float()[None]
    window = encoder.fovea_window(image, torch.tensor([center]), torch.tensor([[scale]]))
    x, y = encoder.crop(image, *window)[0]
    step_x, step_y = x[0].diff(), y[:, 0].diff()
    assert step_x.min() > 0 and step_y.min() > 0
    assert step_x.mean().item() == pytest.approx(step_y.mean().item(), rel=0.01)
    assert step_x.mean() < WIDTH / encoder.medium[0]


def test_policy_learns_time_aligned_action_horizon():
    torch.manual_seed(2)
    policy = TemporalActionPolicy(dim=32, horizon=6)
    optimizer = torch.optim.AdamW(policy.parameters(), lr=3e-3)
    conditions = torch.zeros(64, 32)
    conditions[:32, 0] = -1.0
    conditions[32:, 0] = 1.0
    targets = torch.zeros(64, 6, 2)
    targets[:32, :, 1] = 1.0  # brake
    targets[32:, :, 0] = 1.0  # gas
    for _ in range(250):
        loss = policy.loss(conditions, targets)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
    predicted = policy.sample(conditions)
    assert predicted[:32, :, 1].mean() > 0.8
    assert predicted[:32, :, 0].mean() < 0.2
    assert predicted[32:, :, 0].mean() > 0.8
    assert predicted[32:, :, 1].mean() < 0.2


def test_model_is_approximately_twenty_million_parameters(agent):
    count = agent.parameter_count()
    assert 18_000_000 <= count <= 24_000_000, count


def test_training_path_matches_runtime_path(agent):
    agent.eval()
    frames = torch.rand(1, 3, 3, HEIGHT, WIDTH)
    results = [agent.act(frames[:, step]) for step in range(3)]
    with torch.no_grad():
        latent, _ = agent(frames)
        predicted = agent.policy.sample(latent)
    assert torch.allclose(predicted, results[-1]["actions"], atol=1e-5)


def test_reset_forgets_the_previous_race(agent):
    agent.eval()
    old_race, new_race = torch.rand(2, 1, 3, HEIGHT, WIDTH)
    agent.reset()
    agent.act(old_race)
    agent.reset()
    actual = agent.act(new_race)["actions"]
    agent.reset()
    expected = agent.act(new_race)["actions"]
    assert torch.allclose(actual, expected, atol=1e-5)


def test_training_reaches_visual_temporal_and_policy_parameters(agent):
    latent, _ = agent(torch.rand(1, 4, 3, HEIGHT, WIDTH))
    targets = torch.rand(1, 12, 2)
    agent.policy.loss(latent, targets).backward()
    missing = [name for name, p in agent.named_parameters()
               if p.grad is None or not torch.isfinite(p.grad).all()]
    assert not missing, missing

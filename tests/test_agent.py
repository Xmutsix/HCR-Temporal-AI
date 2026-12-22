"""Checks that the agent can see, plan, remember and be trained.

Run from the project folder: python -m pytest
No phone or GPU needed.
"""
from pathlib import Path

import pytest
import torch
import torch.nn.functional as F
import yaml

from hcr_ai.agent import HCRTemporalAgent
from hcr_ai.policy import DiffusionActionPolicy
from hcr_ai.vision import FoveatedEncoder

CONFIG = Path(__file__).parents[1] / "config" / "default.yaml"
WIDTH, HEIGHT = 640, 360


@pytest.fixture
def agent():
    torch.manual_seed(0)
    return HCRTemporalAgent(yaml.safe_load(CONFIG.read_text(encoding="utf-8")))


def test_gaze_can_learn_to_find_the_car():
    """Fails if the encoder drops positions, e.g. with global average pooling."""
    torch.manual_seed(0)
    encoder = FoveatedEncoder()

    def frames_with_a_car(n):
        # A bright car on a calm grey field: enough contrast for a one-line sprite,
        # and still impossible if positions are averaged away (regression guard).
        car = 0.2 + 0.6 * torch.rand(n, 2)  # centre, as fractions of the frame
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
    image = torch.stack([xs, ys]).float()[None]  # each pixel stores its own position

    window = encoder.fovea_window(image, torch.tensor([center]), torch.tensor([[scale]]))
    x, y = encoder.crop(image, *window)[0]
    step_x, step_y = x[0].diff(), y[:, 0].diff()

    assert step_x.min() > 0 and step_y.min() > 0  # 0 would be smeared border padding
    assert step_x.mean().item() == pytest.approx(step_y.mean().item(), rel=0.01)
    assert step_x.mean() < WIDTH / encoder.medium[0]


def test_policy_picks_one_of_two_valid_plans():
    """Gas or brake both work here; averaging them would be a third, wrong plan."""
    torch.manual_seed(0)
    policy = DiffusionActionPolicy(dim=16)
    gas = torch.tensor([1.0, 0.0]).expand(12, 2)
    brake = torch.tensor([0.0, 1.0]).expand(12, 2)
    plans = torch.stack([gas, brake])

    optimizer = torch.optim.AdamW(policy.parameters(), lr=1e-3)
    for _ in range(1000):
        loss = policy.loss(torch.zeros(256, 16), plans[torch.randint(2, (256,))])
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

    sampled = policy.sample(torch.zeros(500, 16))
    to_gas, to_brake = ((sampled - p).abs().amax(dim=(1, 2)) for p in plans)
    assert (torch.minimum(to_gas, to_brake) < 0.25).float().mean() > 0.85
    assert 0.3 < (to_gas < to_brake).float().mean() < 0.7


def test_training_path_matches_runtime_path(agent):
    agent.eval()
    frames = torch.rand(1, 3, 3, HEIGHT, WIDTH)
    for step in range(3):
        result = agent.act(frames[:, step])
    with torch.no_grad():
        latent, _ = agent(frames)
        predicted = agent.world_model(latent)
    assert torch.allclose(predicted, result["predicted_state"], atol=1e-5)


def test_reset_forgets_the_previous_race(agent):
    agent.eval()
    old_race, new_race = torch.rand(2, 1, 3, HEIGHT, WIDTH)
    fresh = agent.act(new_race)["predicted_state"]
    agent.act(old_race)
    agent.reset()
    assert torch.allclose(agent.act(new_race)["predicted_state"], fresh)


def test_training_reaches_every_part_except_the_world_model(agent):
    """The world model has no training objective yet; update this when it gets one."""
    latent, _ = agent(torch.rand(2, 2, 3, HEIGHT, WIDTH))
    agent.policy.loss(latent, torch.rand(2, 12, 2)).backward()
    untrained = {name.split(".")[0] for name, p in agent.named_parameters()
                 if p.grad is None or not p.grad.any()}
    assert untrained == {"world_model"}

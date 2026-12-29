import torch
import pytest
from src.detector import EdgeDeepfakeDetector

# Facts:
# 1. Tests the `EdgeDeepfakeDetector` module functionality.
# 2. No existing tests for this new repository exist.
# 3. User Instruction: "make some niche projects which will highlight my profile even better... We can solve problems. So keep one agent which solve the problems and keep on agent, which just builds for my profile. You have to push every single day. I want to see the Github calendar fully green for every day."

def test_model_initialization():
    model = EdgeDeepfakeDetector()
    assert model is not None

def test_forward_pass():
    model = EdgeDeepfakeDetector()
    model.eval()
    dummy_audio = torch.randn(2, 1, 1000)
    dummy_video = torch.randn(2, 3, 112, 112)
    output = model(dummy_audio, dummy_video)
    assert output.shape == (2, 2)
    sums = torch.sum(output, dim=1)
    assert torch.allclose(sums, torch.ones(2), atol=1e-5)

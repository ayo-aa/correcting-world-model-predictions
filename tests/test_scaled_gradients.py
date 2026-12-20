import pytest
import torch
from nndl_research.correction.training import scaled_gradients


def test_scaled_derivative_crosses_half_boundary_with_original_magnitude():
    x = torch.tensor([1.0, -1.0], requires_grad=True)
    def objective():
        return x.half().float().square().mean() * (2.0 ** -29)
    plain, = scaled_gradients(objective(), (x,), 1.0)
    fixed, = scaled_gradients(objective(), (x,), 65536.0)
    assert not plain.count_nonzero()
    torch.testing.assert_close(fixed, x.detach() * (2.0 ** -29), atol=0, rtol=0)


@pytest.mark.parametrize("bad", [0, -1.0, float("inf"), float("nan")])
def test_invalid_scale_fails_before_the_update(bad):
    x = torch.tensor(1.0, requires_grad=True)
    with pytest.raises(ValueError, match="scale"):
        scaled_gradients(x, (x,), bad)

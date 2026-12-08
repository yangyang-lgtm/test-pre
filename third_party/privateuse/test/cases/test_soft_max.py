from numpy import tri
import torch
import triton
import triton.language as tl
from ..conftest import make_inputs, device, F32_ATOL, F32_RTOL, ACC_ATOL, ACC_RTOL, LOWP_ATOL, LOWP_RTOL, SUM_ATOL, SUM_RTOL
from torch.testing._internal.common_utils import (
    TestCase,
    instantiate_parametrized_tests,
    parametrize
)


@triton.jit
def softmax_kernel(out_ptr, input_ptr, M, N, TILE_N: tl.constexpr):
    pid_m = tl.program_id(0)
    m = tl.full([TILE_N], value=float('-inf'), dtype=tl.float32)
    z = tl.full([TILE_N], value=0.0, dtype=tl.float32)

    for start_n in range(0, N, TILE_N):
        cols = tl.arange(0, TILE_N) + start_n
        mask = cols < N
        offset = pid_m * N + cols
        inp = tl.load(input_ptr + offset, mask, other=float('-inf'))
        m_new = tl.maximum(m, inp)
        all_neg_inf = m_new == float('-inf')
        z = tl.where(all_neg_inf, z, z * tl.exp(m - m_new) + tl.exp(inp - m_new))
        m = m_new
    m_reduced = tl.max(m, 0)
    z = tl.sum(z * tl.exp(m - m_reduced), 0)
    m = m_reduced

    for start_n in range(0, N, TILE_N):
        cols = tl.arange(0, TILE_N) + start_n
        mask = cols < N
        offset = pid_m * N + cols
        inp = tl.load(input_ptr + offset, mask, other=float('-inf'))
        o = tl.exp(inp - m) / z
        tl.store(out_ptr + offset, o, mask)


def softmax(input: torch.Tensor, dim: int):
    dim = dim % input.dim()
    M = 1
    N = input.shape[dim]
    for i in range(dim):
        M *= input.shape[i]
    input = input.contiguous()
    out = torch.empty_like(input)
    grid = lambda meta: (M, 1, 1)
    TILE_N = 128
    softmax_kernel[grid](out, input, M, N, TILE_N)
    return out


class TestSoftMax(TestCase):
    @parametrize("shape", [(32, 356)])
    def test_softmax(self, shape):
        cpu_x, private_x = make_inputs(shape, torch.float32)
        cpu_z = torch.softmax(cpu_x, dim=1)
        private_z = softmax(private_x, dim=1)
        print(cpu_z - private_z.cpu())


instantiate_parametrized_tests(TestSoftMax)

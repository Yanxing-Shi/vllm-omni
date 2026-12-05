# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

import pytest
import torch
import torch.nn.functional as F

from tests.helpers.mark import hardware_test
from vllm_omni.diffusion.attention.backends.registry import DiffusionAttentionBackendEnum
from vllm_omni.diffusion.attention.backends.sparge_attn import SpargeAttentionBackend, SpargeAttentionImpl
from vllm_omni.platforms import current_omni_platform

pytestmark = [pytest.mark.core_model, pytest.mark.diffusion]

if not (current_omni_platform.is_rocm() and torch.cuda.is_available()):
    pytest.skip("ROCm is unavailable", allow_module_level=True)

pytest.importorskip("kernels", reason="kernels is unavailable")
if "gfx950" not in torch.cuda.get_device_properties(current_omni_platform.get_torch_device()).gcnArchName:
    pytest.skip("the ck-sparge-attn kernel is built for gfx950 only", allow_module_level=True)


@pytest.fixture(scope="module", autouse=True)
def ck_kernel():
    try:
        SpargeAttentionBackend.validate_available()
    except ImportError as exc:
        pytest.skip(str(exc))


@hardware_test(res={"rocm": "MI325"}, num_cards=1)
def test_rocm_platform_selects_sparge_attn():
    path = current_omni_platform.get_diffusion_attn_backend_cls("SPARGE_ATTN", 128)
    assert path == DiffusionAttentionBackendEnum.SPARGE_ATTN.get_path()


@hardware_test(res={"rocm": "MI325"}, num_cards=1)
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
@pytest.mark.parametrize(
    ("q_heads", "kv_heads", "q_len", "kv_len", "causal"),
    [
        (12, 4, 1024, 512, False),
        (4, 4, 512, 512, True),
        (4, 4, 4000, 77, False),
    ],
)
def test_real_ck_topk_one_matches_sdpa(q_heads, kv_heads, q_len, kv_len, causal, dtype):
    torch.manual_seed(0)
    head_dim = 128
    scale = head_dim**-0.5
    impl = SpargeAttentionImpl(
        q_heads,
        head_dim,
        scale,
        causal=causal,
        num_kv_heads=kv_heads,
        backend_kwargs={"sparge_topk": 1.0},
    )
    assert impl.q_block_tokens == 256
    assert impl.k_block_tokens == 64
    query = torch.randn(1, q_len, q_heads, head_dim, device="cuda", dtype=dtype)
    key = torch.randn(1, kv_len, kv_heads, head_dim, device="cuda", dtype=dtype)
    value = torch.randn(1, kv_len, kv_heads, head_dim, device="cuda", dtype=dtype)

    actual = impl.forward(query, key, value)
    query_ref = query.transpose(1, 2).float()
    key_ref = key.transpose(1, 2).float()
    value_ref = value.transpose(1, 2).float()
    if q_heads != kv_heads:
        repeat = q_heads // kv_heads
        key_ref = key_ref.repeat_interleave(repeat, dim=1)
        value_ref = value_ref.repeat_interleave(repeat, dim=1)
    expected = F.scaled_dot_product_attention(
        query_ref,
        key_ref,
        value_ref,
        dropout_p=0.0,
        is_causal=causal,
        scale=scale,
    ).transpose(1, 2)

    assert torch.isfinite(actual).all()
    cosine = F.cosine_similarity(actual.float().flatten(2), expected.flatten(2), dim=-1).mean().item()
    assert cosine > 0.999, f"cosine similarity {cosine:.6f} is below 0.999"


@hardware_test(res={"rocm": "MI325"}, num_cards=1)
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
def test_real_ck_topk_selects_blocks(dtype):
    torch.manual_seed(0)
    head_dim = 128
    scale = head_dim**-0.5
    query = torch.randn(2, 2048, 4, head_dim, device="cuda", dtype=dtype)
    key = torch.randn(2, 2048, 4, head_dim, device="cuda", dtype=dtype)
    value = torch.randn(2, 2048, 4, head_dim, device="cuda", dtype=dtype)

    dense = SpargeAttentionImpl(4, head_dim, scale, backend_kwargs={"sparge_topk": 1.0}).forward(query, key, value)
    sparse = SpargeAttentionImpl(4, head_dim, scale, backend_kwargs={"sparge_topk": 0.25}).forward(query, key, value)

    assert sparse.shape == query.shape and sparse.dtype == dtype
    assert torch.isfinite(sparse).all()
    cosine = F.cosine_similarity(sparse.float().flatten(2), dense.float().flatten(2), dim=-1).mean().item()
    assert 0.4 < cosine < 0.6, f"cosine similarity {cosine:.6f} is not near sqrt(0.25) for top-k 0.25"


@hardware_test(res={"rocm": "MI325"}, num_cards=1)
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
def test_real_ck_peaked_attention_matches_sdpa(dtype):
    torch.manual_seed(0)
    head_dim = 128
    scale = head_dim**-0.5
    query = torch.randn(1, 1024, 4, head_dim, device="cuda", dtype=dtype)
    value = torch.randn(1, 1024, 4, head_dim, device="cuda", dtype=dtype)

    impl = SpargeAttentionImpl(4, head_dim, scale, backend_kwargs={"sparge_topk": 1.0})
    actual = impl.forward(query, query, value)
    expected = F.scaled_dot_product_attention(
        query.transpose(1, 2).float(),
        query.transpose(1, 2).float(),
        value.transpose(1, 2).float(),
        scale=scale,
    ).transpose(1, 2)

    cosine = F.cosine_similarity(actual.float(), expected, dim=-1).min().item()
    assert cosine > 0.999, f"per-token cosine similarity {cosine:.6f} is below 0.999"


@hardware_test(res={"rocm": "MI325"}, num_cards=1)
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
def test_real_ck_topk_keeps_the_dominant_blocks(dtype):
    torch.manual_seed(0)
    head_dim = 128
    scale = head_dim**-0.5
    direction = F.normalize(torch.randn(head_dim, device="cuda"), dim=0)
    query = (torch.randn(2, 2048, 4, head_dim, device="cuda") + 10.0 * direction).to(dtype)
    key = torch.randn(2, 2048, 4, head_dim, device="cuda")
    key[:, 512:768] += 10.0 * direction
    key = key.to(dtype)
    value = torch.randn(2, 2048, 4, head_dim, device="cuda", dtype=dtype)

    impl = SpargeAttentionImpl(4, head_dim, scale, backend_kwargs={"sparge_topk": 0.25})
    actual = impl.forward(query, key, value)
    expected = F.scaled_dot_product_attention(
        query.transpose(1, 2).float(),
        key.transpose(1, 2).float(),
        value.transpose(1, 2).float(),
        scale=scale,
    ).transpose(1, 2)

    cosine = F.cosine_similarity(actual.float(), expected, dim=-1).min().item()
    assert cosine > 0.99, f"per-token cosine similarity {cosine:.6f} is below 0.99"


@hardware_test(res={"rocm": "MI325"}, num_cards=1)
def test_real_ck_accepts_strided_inputs_without_mutating_them():
    torch.manual_seed(0)
    head_dim = 128
    scale = head_dim**-0.5
    query = torch.randn(1, 2048, 4, head_dim, device="cuda", dtype=torch.bfloat16)[:, ::2]
    key = torch.randn(1, 2048, 4, head_dim, device="cuda", dtype=torch.bfloat16)[:, ::2]
    value = torch.randn(1, 2048, 4, head_dim, device="cuda", dtype=torch.bfloat16)[:, ::2]
    assert not query.is_contiguous()
    originals = [tensor.clone() for tensor in (query, key, value)]

    impl = SpargeAttentionImpl(4, head_dim, scale, backend_kwargs={"sparge_topk": 1.0})
    actual = impl.forward(query, key, value)
    expected = impl.forward(query.contiguous(), key.contiguous(), value.contiguous())

    assert torch.equal(actual, expected)
    for tensor, original in zip((query, key, value), originals):
        assert torch.equal(tensor, original)


@hardware_test(res={"rocm": "MI325"}, num_cards=1)
def test_real_ck_rejects_more_than_65536_kv_tokens():
    head_dim = 128
    query = torch.randn(1, 256, 1, head_dim, device="cuda", dtype=torch.bfloat16)
    key = torch.randn(1, 65600, 1, head_dim, device="cuda", dtype=torch.bfloat16)

    impl = SpargeAttentionImpl(1, head_dim, head_dim**-0.5, backend_kwargs={"sparge_topk": 1.0})
    with pytest.raises(RuntimeError, match="65536"):
        impl.forward(query, key, key)

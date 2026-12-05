# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

import sys
import types
from dataclasses import replace

import pytest
import torch

from vllm_omni.diffusion.attention.backends import sparge_attn
from vllm_omni.diffusion.attention.backends.abstract import AttentionMetadata
from vllm_omni.diffusion.attention.backends.registry import DiffusionAttentionBackendEnum
from vllm_omni.diffusion.attention.backends.sparge_attn import (
    SpargeAttentionBackend,
    SpargeAttentionImpl,
)
from vllm_omni.diffusion.attention.capabilities import (
    CompilationMode,
    ExecutionContext,
    ParallelStrategy,
    SupportStatus,
)
from vllm_omni.platforms import current_omni_platform

pytestmark = [pytest.mark.core_model, pytest.mark.diffusion, pytest.mark.cpu]


@pytest.fixture(autouse=True)
def isolated_compiler_cache():
    torch.compiler.reset()
    yield
    torch.compiler.reset()


@pytest.fixture(autouse=True)
def xpu_platform(monkeypatch):
    monkeypatch.setattr(sparge_attn, "_on_rocm", lambda: False)


@pytest.fixture
def rocm_platform(monkeypatch):
    monkeypatch.setattr(sparge_attn, "_on_rocm", lambda: True)


@pytest.fixture
def fake_hub_kernel(monkeypatch, rocm_platform):
    calls = []

    def kernel(query, key, value, **kwargs):
        calls.append((query, key, value, kwargs))
        return query.clone()

    module = types.SimpleNamespace(sparge_sage_attn=kernel)
    monkeypatch.setattr(sparge_attn, "_get_rocm_hub_module", lambda: module)
    return calls


@pytest.fixture
def fake_ark(monkeypatch):
    package = types.ModuleType("auto_round_kernel")
    calls = []

    def kernel(query, key, value, **kwargs):
        calls.append((query, key, value, kwargs))
        return query.clone()

    setattr(package, "sparge_sage2_attn_meansim_topk_xpu", kernel)
    monkeypatch.setitem(sys.modules, "auto_round_kernel", package)
    return package, calls


def test_registry_resolves_sparge_backend():
    assert DiffusionAttentionBackendEnum.SPARGE_ATTN.get_class() is SpargeAttentionBackend
    assert SpargeAttentionBackend.get_name() == "SPARGE_ATTN"
    assert SpargeAttentionBackend.supported_platforms == ("xpu", "rocm")
    assert SpargeAttentionBackend.get_supported_head_sizes() == [64, 128]


def test_validate_available_reports_missing_package(monkeypatch):
    monkeypatch.setitem(sys.modules, "auto_round_kernel", None)
    with pytest.raises(ImportError, match="pip install auto-round-lib"):
        SpargeAttentionBackend.validate_available()


def test_validate_available_reports_missing_kernel(monkeypatch):
    package = types.ModuleType("auto_round_kernel")
    monkeypatch.setitem(sys.modules, "auto_round_kernel", package)
    with pytest.raises(ImportError, match="ARK XPU sparse attention kernel"):
        SpargeAttentionBackend.validate_available()


def test_validate_available_accepts_ark_kernel(fake_ark):
    SpargeAttentionBackend.validate_available()


@pytest.mark.parametrize(
    ("head_size", "kwargs", "expected"),
    [
        (128, {}, (256, 256, 64)),
        (64, {}, (128, 64, 64)),
        (128, {"sparge_q_block_tokens": 64}, (0, 64, 64)),
        (128, {"sparge_q_block_tokens": 64, "sparge_q_tile_override": 64}, (64, 64, 64)),
    ],
)
def test_head_dimension_defaults(head_size, kwargs, expected):
    impl = SpargeAttentionImpl(8, head_size, head_size**-0.5, num_kv_heads=2, backend_kwargs=kwargs)
    assert (impl.q_tile_override, impl.q_block_tokens, impl.k_block_tokens) == expected


def test_forward_uses_nhd_layout_and_configured_tuning(fake_ark):
    _, calls = fake_ark
    impl = SpargeAttentionImpl(
        8,
        128,
        0.125,
        num_kv_heads=2,
        backend_kwargs={
            "sparge_topk": 0.25,
            "sparge_q_block_tokens": 256,
            "sparge_k_block_tokens": 64,
            "sparge_q_tile_override": 256,
        },
    )
    query = torch.randn(1, 16, 8, 128, dtype=torch.float16)
    key = torch.randn(1, 16, 2, 128, dtype=torch.float16)
    value = torch.randn(1, 16, 2, 128, dtype=torch.float16)
    output = impl.forward_xpu(query, key, value)

    assert output.shape == query.shape
    assert len(calls) == 1
    called_query, called_key, called_value, kwargs = calls[0]
    assert called_query.stride() == query.contiguous().stride()
    assert called_key.stride() == key.contiguous().stride()
    assert called_value.stride() == value.contiguous().stride()
    assert kwargs == {
        "is_causal": False,
        "scale": 0.125,
        "smooth_k": True,
        "simthreshd1": -1.0,
        "topk": 0.25,
        "attention_sink": False,
        "tensor_layout": "NHD",
        "q_tile_override": 256,
        "sparse_q_block_tokens": 256,
        "sparse_k_block_tokens": 64,
    }


def test_forward_compiles_as_custom_op(fake_ark):
    impl = SpargeAttentionImpl(4, 64, 0.125)
    query = torch.randn(1, 16, 4, 64, dtype=torch.float16)
    expected = impl.forward_xpu(query, query, query)
    actual = torch.compile(impl.forward_xpu, fullgraph=True)(query, query, query)
    torch.testing.assert_close(actual, expected)


def test_masks_are_rejected(fake_ark):
    impl = SpargeAttentionImpl(4, 64, 0.125)
    query = torch.randn(1, 16, 4, 64, dtype=torch.float16)
    metadata = AttentionMetadata(attn_mask=torch.ones(1, 16, dtype=torch.bool))
    with pytest.raises(ValueError, match="attn_mask is not supported"):
        impl.forward_xpu(query, query, query, metadata)


def test_packed_metadata_is_rejected(fake_ark):
    impl = SpargeAttentionImpl(4, 64, 0.125)
    query = torch.randn(1, 16, 4, 64, dtype=torch.float16)
    metadata = AttentionMetadata(extra={"cu_seqlens_q": torch.tensor([0, 16], dtype=torch.int32)})
    with pytest.raises(ValueError, match="packed variable-length attention"):
        impl.forward_xpu(query, query, query, metadata)


@pytest.mark.parametrize("q_heads,kv_heads,expected", [(8, 8, True), (40, 8, True), (8, 40, False), (8, 3, False)])
def test_cross_head_geometry(q_heads, kv_heads, expected):
    assert SpargeAttentionBackend.supports_cross_head_geometry(q_heads, kv_heads) is expected


@pytest.mark.parametrize(
    "kwargs,match",
    [
        ({"sparge_topk": 0.0}, "top-k ratio"),
        ({"sparge_k_block_tokens": 128}, "k_block_tokens=64"),
        ({"sparge_q_block_tokens": 64, "sparge_q_tile_override": 256}, "requires q_tile_override"),
    ],
)
def test_invalid_tuning_is_rejected(kwargs, match):
    with pytest.raises(ValueError, match=match):
        SpargeAttentionImpl(8, 128, 0.125, backend_kwargs=kwargs)


def test_invalid_head_dimension_is_rejected():
    with pytest.raises(ValueError, match="supports head sizes"):
        SpargeAttentionImpl(8, 96, 0.125)


def test_valid_execution_path_supports_fullgraph():
    impl = SpargeAttentionImpl(8, 64, 0.125, num_kv_heads=2)
    query = torch.empty(1, 16, 8, 64, dtype=torch.bfloat16)
    key = torch.empty(1, 16, 2, 64, dtype=torch.bfloat16)
    context = ExecutionContext(platform="xpu", require_fullgraph=True)
    result = impl.resolve_execution_path(context, query, key, key, None)
    assert result.support.status is SupportStatus.SUPPORTED
    assert result.compilation_mode is CompilationMode.CUSTOM_OP
    assert result.requested_support(context).status is SupportStatus.SUPPORTED


def test_mask_execution_path_is_unsupported():
    impl = SpargeAttentionImpl(4, 64, 0.125)
    query = torch.empty(1, 16, 4, 64, dtype=torch.float16)
    metadata = AttentionMetadata(attn_mask=torch.ones(1, 16, dtype=torch.bool))
    result = impl.resolve_execution_path(ExecutionContext(platform="xpu"), query, query, query, metadata)
    assert result.support.status is SupportStatus.UNSUPPORTED
    assert result.support.reason == "SPARGE_ATTN: attn_mask is not supported"


def test_mismatched_value_dtype_is_unsupported():
    impl = SpargeAttentionImpl(4, 64, 0.125)
    query = torch.empty(1, 16, 4, 64, dtype=torch.float16)
    value = torch.empty(1, 16, 4, 64, dtype=torch.bfloat16)
    result = impl.resolve_execution_path(ExecutionContext(platform="xpu"), query, query, value, None)
    assert result.support.status is SupportStatus.UNSUPPORTED
    assert result.support.reason == "SPARGE_ATTN: Q, K, and V dtypes must match."


@pytest.mark.parametrize("parallel_strategy", [ParallelStrategy.RING, ParallelStrategy.HYBRID_ULYSSES_RING])
def test_ring_execution_path_is_unsupported(parallel_strategy):
    impl = SpargeAttentionImpl(4, 64, 0.125)
    query = torch.empty(1, 16, 4, 64, dtype=torch.float16)
    context = ExecutionContext(platform="xpu", parallel_strategy=parallel_strategy)
    result = impl.resolve_execution_path(context, query, query, query, None)
    assert result.support.status is SupportStatus.UNSUPPORTED
    assert "ring sequence parallelism" in result.support.reason


@pytest.mark.parametrize(
    "change",
    [
        {"parallel_strategy": ParallelStrategy.ULYSSES},
        {"piecewise": True},
        {"paged_kv": True},
    ],
)
def test_unverified_execution_path_is_not_advertised(change):
    impl = SpargeAttentionImpl(4, 64, 0.125)
    query = torch.empty(1, 16, 4, 64, dtype=torch.float16)
    context = replace(ExecutionContext(platform="xpu"), **change)
    result = impl.resolve_execution_path(context, query, query, query, None)
    assert result.support.status is SupportStatus.UNMIGRATED


def test_rocm_validate_available_reports_missing_kernels_package(monkeypatch, rocm_platform):
    monkeypatch.setitem(sys.modules, "kernels", None)
    with pytest.raises(ImportError, match="pip install kernels"):
        SpargeAttentionBackend.validate_available()


@pytest.mark.parametrize(("arch", "supported"), [("gfx950:sramecc+:xnack-", True), ("gfx942:sramecc+:xnack-", False)])
def test_rocm_validate_available_checks_device_arch(monkeypatch, fake_hub_kernel, arch, supported):
    monkeypatch.setitem(sys.modules, "kernels", types.ModuleType("kernels"))
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "get_device_properties", lambda _: types.SimpleNamespace(gcnArchName=arch))
    if supported:
        SpargeAttentionBackend.validate_available()
    else:
        with pytest.raises(ImportError, match="built for gfx950 only"):
            SpargeAttentionBackend.validate_available()


def test_rocm_validate_available_reports_kernel_load_failure(monkeypatch, rocm_platform):
    def get_kernel(repo_id, version):
        raise OSError("offline")

    kernels = types.ModuleType("kernels")
    setattr(kernels, "get_kernel", get_kernel)
    monkeypatch.setitem(sys.modules, "kernels", kernels)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(
        torch.cuda, "get_device_properties", lambda _: types.SimpleNamespace(gcnArchName="gfx950:sramecc+:xnack-")
    )
    sparge_attn._get_rocm_hub_module.cache_clear()
    with pytest.raises(ImportError, match="could not load.*offline.*LOCAL_KERNELS"):
        SpargeAttentionBackend.validate_available()


def test_rocm_uses_the_xpu_defaults(rocm_platform):
    assert SpargeAttentionBackend.get_supported_head_sizes() == [128]
    impl = SpargeAttentionImpl(8, 128, 128**-0.5, num_kv_heads=2)
    assert (impl.q_tile_override, impl.q_block_tokens, impl.k_block_tokens) == (256, 256, 64)


@pytest.mark.parametrize(
    "head_size,kwargs,match",
    [
        (64, {}, "on ROCm supports head sizes"),
        (128, {"sparge_q_block_tokens": 64}, "on ROCm supports q_block_tokens"),
        (128, {"sparge_k_block_tokens": 128}, "requires k_block_tokens=64"),
        (128, {"sparge_q_tile_override": 128}, "requires q_tile_override=256"),
    ],
)
def test_rocm_invalid_tuning_is_rejected(rocm_platform, head_size, kwargs, match):
    with pytest.raises(ValueError, match=match):
        SpargeAttentionImpl(8, head_size, 0.125, backend_kwargs=kwargs)


def test_rocm_forward_calls_hub_kernel_with_the_configured_blocks(fake_hub_kernel):
    impl = SpargeAttentionImpl(8, 128, 0.125, num_kv_heads=2, backend_kwargs={"sparge_topk": 0.25})
    query = torch.randn(1, 16, 8, 128, dtype=torch.bfloat16)
    key = torch.randn(1, 16, 2, 128, dtype=torch.bfloat16)
    value = torch.randn(1, 16, 2, 128, dtype=torch.bfloat16)
    output = impl.forward_hip(query, key, value)

    assert output.shape == query.shape
    assert len(fake_hub_kernel) == 1
    *_, kwargs = fake_hub_kernel[0]
    assert kwargs == {
        "is_causal": False,
        "scale": 0.125,
        "smooth_k": True,
        "simthreshd1": -1.0,
        "topk": 0.25,
        "pvthreshd": 0.0,
        "attention_sink": False,
        "tensor_layout": "NHD",
        "q_block_tokens": 256,
        "k_block_tokens": 64,
        "quantize_v": False,
    }


def test_rocm_forward_dispatches_to_the_hub_kernel(monkeypatch, fake_hub_kernel):
    monkeypatch.setattr(type(current_omni_platform), "is_rocm", lambda self: True)
    impl = SpargeAttentionImpl(4, 128, 0.125)
    query = torch.randn(1, 16, 4, 128, dtype=torch.bfloat16)

    output = impl.forward(query, query, query)

    assert output.shape == query.shape
    assert len(fake_hub_kernel) == 1


def test_rocm_forward_compiles_as_custom_op(fake_hub_kernel):
    impl = SpargeAttentionImpl(4, 128, 0.125)
    query = torch.randn(1, 16, 4, 128, dtype=torch.bfloat16)
    expected = impl.forward_hip(query, query, query)
    actual = torch.compile(impl.forward_hip, fullgraph=True)(query, query, query)
    torch.testing.assert_close(actual, expected)


def test_rocm_masks_are_rejected(fake_hub_kernel):
    impl = SpargeAttentionImpl(4, 128, 0.125)
    query = torch.randn(1, 16, 4, 128, dtype=torch.bfloat16)
    metadata = AttentionMetadata(attn_mask=torch.ones(1, 16, dtype=torch.bool))
    with pytest.raises(ValueError, match="attn_mask is not supported"):
        impl.forward_hip(query, query, query, metadata)


def test_rocm_valid_execution_path_supports_fullgraph(rocm_platform):
    impl = SpargeAttentionImpl(8, 128, 0.125, num_kv_heads=2)
    query = torch.empty(1, 16, 8, 128, dtype=torch.bfloat16)
    key = torch.empty(1, 16, 2, 128, dtype=torch.bfloat16)
    context = ExecutionContext(platform="rocm", require_fullgraph=True)
    result = impl.resolve_execution_path(context, query, key, key, None)
    assert result.support.status is SupportStatus.SUPPORTED
    assert result.compilation_mode is CompilationMode.CUSTOM_OP
    assert result.path == "sparge_int8"


@pytest.mark.parametrize(("head_dim", "kv_len", "match"), [(64, 16, "head dimension"), (128, 65537, "65536")])
def test_rocm_execution_path_rejects_unsupported_inputs(rocm_platform, head_dim, kv_len, match):
    impl = SpargeAttentionImpl(1, 128, 0.125)
    query = torch.empty(1, 16, 1, head_dim, dtype=torch.bfloat16)
    key = torch.empty(1, kv_len, 1, head_dim, dtype=torch.bfloat16)
    result = impl.resolve_execution_path(ExecutionContext(platform="rocm"), query, key, key, None)
    assert result.support.status is SupportStatus.UNSUPPORTED
    assert match in result.support.reason

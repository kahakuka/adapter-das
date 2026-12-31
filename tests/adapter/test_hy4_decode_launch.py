# SPDX-License-Identifier: Apache-2.0
import json
import pytest

from hcu_adapter.infra.hy4_decode import matches


def args():
    return [
        "/usr/bin/vllm", "serve", "/model/Hy4-Channel-INT4-w4a8",
        "--tensor-parallel-size", "2", "--data-parallel-size", "8",
        "--data-parallel-size-local", "8", "--enable-expert-parallel",
        "--all2all-backend", "deepep_low_latency", "--moe-backend", "deep_gemm",
        "--attention-backend", "FLASHMLA_SPARSE", "--quantization", "compressed-tensors",
        "--dtype", "bfloat16", "--max-num-seqs", "13", "--max-num-batched-tokens=78",
        "--limit-mm-per-prompt", '{"image":0,"video":0}',
        "--speculative-config", json.dumps(dict(method="dfly", enforce_eager=False,
            num_speculative_tokens=5, rejection_sample_method="synthetic",
            synthetic_acceptance_length=4.0)),
        "--kv-transfer-config", json.dumps(dict(kv_connector="DecodeBenchConnector",
            kv_role="kv_both", kv_connector_extra_config={"startup_fill": True})),
        "--compilation-config", json.dumps(dict(mode=0, cudagraph_mode="FULL_AND_PIECEWISE",
            cudagraph_capture_sizes=[1, 2, 4, *range(6, 79, 6)])),
    ]


def test_hy4_decode_only():
    assert matches(args())
    assert not matches(args() + ["--max-num-seqs", "12"])
    assert not matches(args() + ["--max-num-batched-tokens=72"])
    assert not matches(["vllm", "serve", "/model/other"])
    assert not matches(args() + ["--enforce-eager"])
    assert not matches(args() + ["--tensor-parallel-size", "1"])
    assert not matches(args() + ["--kv-transfer-config", "{"])


@pytest.mark.parametrize("flag,key,value", [
    ("--speculative-config", "num_speculative_tokens", 3),
    ("--speculative-config", "synthetic_acceptance_length", 5),
    ("--speculative-config", "enforce_eager", True),
    ("--kv-transfer-config", "kv_role", "kv_producer"),
    ("--kv-transfer-config", "kv_connector_extra_config", {"startup_fill": False}),
    ("--kv-transfer-config", "kv_connector", "MooncakeConnector"),
])
def test_reject_other_launches(flag, key, value):
    argv = args()
    i = argv.index(flag) + 1
    argv[i] = json.dumps({**json.loads(argv[i]), key: value})
    assert not matches(argv)

@pytest.mark.parametrize("dp,local,valid", [
    ("4", "4", True), ("8", "8", True), ("4", "8", False),
    ("8", "4", False), ("2", "2", False),
])
def test_single_node_decode_topology(dp, local, valid):
    argv = args() + ["--data-parallel-size", dp, "--data-parallel-size-local", local]
    assert matches(argv) is valid


@pytest.mark.parametrize("dp", ["4", "8"])
def test_decode_15_requests(dp):
    argv = args() + ["--data-parallel-size", dp, "--data-parallel-size-local", dp,
                     "--max-num-seqs", "15", "--max-num-batched-tokens=90"]
    assert not matches(argv)
    graph = json.loads(argv[argv.index("--compilation-config") + 1])
    graph["cudagraph_capture_sizes"].extend([84, 90])
    argv.extend(["--compilation-config", json.dumps(graph)])
    assert matches(argv)
    assert not matches(argv + ["--max-num-batched-tokens=78"])

# SPDX-License-Identifier: Apache-2.0
"""Select the single-node HY4 DecodeBench profile before vLLM imports."""
import json
import os
from pathlib import Path

ACTIVE = False


def _profile_dp(argv):
    if len(argv) < 3 or Path(argv[0]).name != "vllm" or argv[1] != "serve":
        return False
    if Path(argv[2]).name.lower() != "hy4-channel-int4-w4a8":
        return False
    args = {}
    for i, arg in enumerate(argv[3:], 3):
        if arg.startswith("--"):
            key, eq, value = arg.partition("=")
            args[key] = value if eq else (argv[i+1] if i+1 < len(argv) else "")
    dp = args.get("--data-parallel-size")
    if dp not in ("4", "8"):
        return False
    seqs = args.get("--max-num-seqs")
    if seqs not in ("13", "15"):
        return False
    capacity = int(seqs) * 6
    required = {
        "--tensor-parallel-size": "2", "--data-parallel-size": dp,
        "--data-parallel-size-local": dp, "--max-num-seqs": seqs,
        "--max-num-batched-tokens": str(capacity), "--all2all-backend": "deepep_low_latency",
        "--moe-backend": "deep_gemm", "--attention-backend": "FLASHMLA_SPARSE",
        "--quantization": "compressed-tensors", "--dtype": "bfloat16",
    }
    if ("--enable-expert-parallel" not in args or "--enforce-eager" in args
            or any(args.get(key) != value for key, value in required.items())):
        return False
    try:
        spec = json.loads(args["--speculative-config"])
        kv = json.loads(args["--kv-transfer-config"])
        graph = json.loads(args["--compilation-config"])
        limits = json.loads(args["--limit-mm-per-prompt"])
    except (KeyError, ValueError):
        return False
    return (
        spec == dict(method="dfly", num_speculative_tokens=5, enforce_eager=False,
                     rejection_sample_method="synthetic", synthetic_acceptance_length=4.0)
        and kv == dict(kv_connector="DecodeBenchConnector", kv_role="kv_both",
                       kv_connector_extra_config={"startup_fill": True})
        and graph == dict(mode=0, cudagraph_mode="FULL_AND_PIECEWISE",
                          cudagraph_capture_sizes=[1, 2, 4, *range(6, capacity + 1, 6)])
        and limits == {"image": 0, "video": 0}
    ) and int(dp)


def matches(argv):
    return bool(_profile_dp(argv))


def install_decode(argv):
    global ACTIVE
    inherited = os.environ.get("_HCU_HY4_DECODE")
    if ACTIVE:
        return
    if not inherited:
        dp = _profile_dp(argv)
        if not dp:
            return
        os.environ["_HCU_HY4_DP"] = str(dp)
    try:
        from hcu_vllm_das.hy4_decode import install

        install(inherited)
        ACTIVE = True
    except Exception as error:
        # sitecustomize normally ignores exceptions. Never run a partial profile.
        raise SystemExit(f"Cannot initialize HY4 DecodeBench: {error}") from error

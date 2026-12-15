# LacunAI over MCP

LacunAI exposes its local model-editing service over **stdio MCP**. The CLI and MCP tools use the same `core.service.Service` implementation, including checkpoint validation, mandatory snapshots, evaluation and restoration. This is a local subprocess server; it does not call hosted model APIs.

## Install and start

From a checkout, install the transport into your chosen Python environment:

```sh
python -m pip install -e '.[mcp]'
python -m lacunai --workspace /absolute/path/lacunai-runs mcp serve
```

The equivalent installed command is `lacunai --workspace /absolute/path/lacunai-runs mcp serve`. Use an absolute workspace path and the Python executable from the environment where LacunAI is installed. The MCP client starts and owns the subprocess; do not also start a second server for the same connection.

The MCP extra does **not** install the model runtime. For model operations, install `.[mcp,model]` and supply an existing local supported checkpoint and target specification. Installation alone does not download a model or run inference. The built-in model runtime is currently CPU float32 for supported Qwen2/Llama architectures.

## Client configuration

For clients using an `mcpServers` JSON configuration, replace the paths below:

```json
{
  "mcpServers": {
    "lacunai": {
      "command": "/absolute/path/venv/bin/python",
      "args": [
        "-m", "lacunai",
        "--workspace", "/absolute/path/lacunai-runs",
        "mcp", "serve"
      ]
    }
  }
}
```

These are configuration examples, not a claim that a particular client installation has been configured or tested. The Python environment must contain LacunAI; a checkout's working directory alone is not an installation.

## Tools and execution boundaries

| Tool | Behavior |
| --- | --- |
| `lacunai_map` | Run local inference to build a target fingerprint and map. |
| `lacunai_locate` | Run local inference and activation patching to localize a target. |
| `lacunai_erase` | Plan an edit; `apply=true` is required for weight writes. |
| `lacunai_verify` | Authenticate a recorded run, then evaluate it with local inference. |
| `lacunai_restore` | Authenticate a recorded run, then plan restoration; `apply=true` is required to restore checkpoint bytes. |
| `lacunai_runs` | List recorded runs and maps without model inference. |
| `lacunai_forget` | Use the weight pipeline, optionally followed by configured state clearing. |

`apply` defaults to false for erase, forget and restore. `in_place` defaults to false for editing. Map, locate and verify perform inference when called; they are not dry-run operations. Model commands accept runtime limits, seeds and thread counts through their tool schemas.

Verify and restore accept an optional `trusted_public_key` path. The CLI equivalent is `--trusted-public-key /absolute/path/public.key`. With the option omitted, both commands trust the workspace's `signing/public.key`, preserving local-workspace verification. For independent provenance, pin a copy of the intended signer's 32-byte raw Ed25519 public key outside the workspace, under a separate principal's control, and pass its absolute path to every verify or restore request. Every signed report in a linked run chain must match that key; a workspace key from another signer does not override it. The key path is selected by the caller, never taken from a report. An unsigned interrupted run cannot be restored in independent-trust mode because it has no authenticated report; local recovery remains available without this option.

The workspace still signs newly produced verification and restoration reports with its own private key. To keep those new reports independently verifiable, protect the workspace's raw `signing/private.key` from principals who control run artifacts, and pin its matching public key independently before trusting them. If the externally trusted input signer differs from the workspace signer, a new report has the workspace signer's identity and requires its own independent trust decision. File permissions alone do not establish independent provenance against a principal who controls the workspace signing material.

`lacunai_erase` and `lacunai_forget` accept `gradient_data`, an absolute JSON-file path, for seven experimental methods: `npo-kl`, `grad-diff-kl`, `undial-kl`, `npo-kl-repair`, `grad-diff-kl-repair`, `undial-kl-repair`, and `grad-diff-kl-repair2`. The CLI equivalent is `--gradient-data`. It is required even for a plan and is rejected for non-gradient methods. The file binds development-only forget/retain examples to the exact source checkpoint fingerprint; withheld evaluation examples are rejected. All seven methods are limited to the final Qwen2 MLP `up_proj.weight` matrix in CPU float32 and require strength `1`, relative-change bound `0.25`, seed `42`, and `2` threads. Base-step maxima are 128 for the first three methods, 120 for the single-repair variants, and 112 for `grad-diff-kl-repair2` (which adds two repair rounds). These constraints are rejected before a model is loaded or an erase/forget run is created. Defaults remain valid for supported methods. A successful dry-run validates inputs without loading a model or establishing scientific efficacy.

`max_seconds` is a cooperative wall-clock budget. The runtime checks it at explicit check points between operations and within gradient loops; progress reports alone do not check the budget. It cannot interrupt a synchronous model load or a long inference/training call already in progress. Such a call may run past the budget, with timeout observed at the next check.

Scientific verdicts and operational errors are returned as structured data. Clients must inspect `verdict`, `status` and `error`; successful MCP transport does not mean the scientific experiment passed. A missing restore run, for example, returns `status: failed` and an error rather than creating a run or changing weights.

Optional state clearing requires the `state` extra and an explicit state configuration. It is limited to configured local session/sandbox stores, preserves guarded snapshots and keep lists, and follows successful weight verification. Clearing is **store scoped**, not selective deletion of a semantic fact. See the [optional state integration](migration.md) for installation provenance and boundaries.

Protocol messages use stdout; progress and diagnostics use stderr. Avoid wrappers that merge stderr into stdout, which would corrupt the MCP stream.

## Verification and current limits

`tests/test_mcp_stdio.py` starts `python -m lacunai ... mcp serve` through the installed MCP SDK client. It initializes the real protocol, checks tool discovery and apply defaults, calls the production service to list an empty workspace, checks a missing-run restoration failure, and confirms the connection still handles the next request. It uses no mocked service, downloaded checkpoint or model inference. This transport smoke test does not establish editing efficacy or deployment into a specific agent client.

Schema-two connected targets are accepted through the same CLI/MCP operations. Standalone `erase`, `forget` and `verify` do not accept a matched retain-only reference. They therefore cannot satisfy the connected contract's reference-dependent acceptance criteria: missing reference evidence produces an inconclusive verdict unless observed recovery or collateral damage establishes failure. Failed baseline qualification takes priority as inconclusive, with observed failures preserved. Applied CLI edits and verification return a nonzero exit code for either verdict; MCP callers must inspect the returned fields. Optional state clearing is skipped when weight verification does not pass.

Use `scripts/connected_fact_pilot.py` for the complete connected experimental protocol. It supplies planting qualification, matched controls, frozen-candidate final evaluation, benign relearning and restoration; those orchestration phases are not separate MCP tools. CLI/MCP runtime arguments currently expose finite integer time limits; the pilot's explicit no-overall-deadline configuration is separate.

LacunAI currently provides stdio only. The vLLM adapter prepares a validated serving command but does not start or reload a server; live vLLM serving remains unverified. Signed reports establish artifact integrity, not permanent information erasure. Originals and backups retain their original information.


The explicit `npo-kl-repair` and `grad-diff-kl-repair` variants add eight retain-only SGD repair updates after the requested base updates. Base steps are limited to 1–120, keeping total updates at most 128. The original methods remain unchanged. Repair is part of the candidate; the later benign-relearning evaluation remains separate and may recover the target. Neither repair nor a dry-run establishes unlearning.

`undial-kl` and `undial-kl-repair` are experimental UnDIAL adaptations with fixed logit demotion 3 and the same retain-KL objective and source/tensor bounds. They are not reproductions of the paper's full training setup. The repair variant adds eight retain-only SGD updates and requires 32 retain examples; subsequent benign-relearning verification is separate. Follow-up batches may explicitly select the exact `npo-kl-repair` / `undial-kl-repair` pair; existing cohorts remain unchanged.

`grad-diff-kl-repair2` is an experimental second repair pass: two rounds of eight retain-only SGD updates, with checkpoint-precision rounding between rounds. It permits at most 112 base updates and retains the original global change bound. Its performance must be measured independently.

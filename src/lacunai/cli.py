"""Public CLI; importing it never loads an ML runtime or starts an experiment."""

from __future__ import annotations

import json
from pathlib import Path

import typer

from .experimental.cli import app as experimental_app

FACTOID_METHOD_HELP = (
    "Factoid gradient methods npo-kl, grad-diff-kl, undial-kl and their repair variants use "
    "the final Qwen2 MLP up_proj.weight matrix (CPU float32), strength 1, bound 0.25, seed 42, "
    "and 2 threads. Base-step maxima: 128 for npo-kl/grad-diff-kl/undial-kl, 120 for "
    "npo-kl-repair/grad-diff-kl-repair/undial-kl-repair, and 112 for grad-diff-kl-repair2."
)
SOFT_TIMEOUT_HELP = (
    "Soft wall-clock budget; checked between model operations, not during a single call."
)
FACTOID_STEP_HELP = (
    "Base gradient updates: 1..128 for npo-kl/grad-diff-kl/undial-kl, 1..120 for the "
    "single-repair variants, and 1..112 for grad-diff-kl-repair2."
)

app = typer.Typer(
    help="LacunAI: bounded unlearning research. Model execution is disabled by default.",
    no_args_is_help=True,
)
app.add_typer(experimental_app, name="experimental", help="Historical experimental batch adapter.")


@app.command("validate-spec")
def validate_spec_command(
    specification: Path = typer.Argument(..., help="Current-session supplied JSON specification."),
    diagnostics: Path = typer.Option(
        ..., help="Development diagnostics for the source checkpoint."
    ),
    contract: Path = typer.Option(..., help="Exact frozen experiment contract."),
    expected_sha256: str = typer.Option(
        ..., help="SHA-256 of the independently frozen spec bytes."
    ),
    enable_experimental: bool = typer.Option(False, help="Explicitly enable validation only."),
) -> None:
    """Validate a frozen edit specification; do not load, edit or evaluate any model."""
    from .validation import validate_supplied_spec

    typer.echo(json.dumps({"phase": "specification_validation", "status": "active"}), err=True)
    try:
        receipt = validate_supplied_spec(
            specification,
            diagnostics,
            contract,
            expected_sha256=expected_sha256,
            enable=enable_experimental,
        )
    except (OSError, ValueError, KeyError, TypeError) as exc:
        typer.echo(
            json.dumps(
                {"phase": "specification_validation", "status": "refused", "error": str(exc)}
            ),
            err=True,
        )
        raise typer.Exit(2) from exc
    typer.echo(json.dumps(receipt, sort_keys=True))


@app.callback()
def main(ctx: typer.Context, workspace: Path = typer.Option(Path("~/.lacunai"))) -> None:
    ctx.obj = workspace.expanduser()


def _invoke(ctx: typer.Context, operation: str, **kwargs: object) -> None:
    from .mcp_server import invoke

    typer.echo(json.dumps({"phase": operation, "state": "active"}), err=True)
    result = invoke(ctx.obj, operation, **kwargs)
    typer.echo(json.dumps(result, sort_keys=True, allow_nan=False))
    typer.echo(
        json.dumps({"phase": operation, "state": "failed" if result.get("error") else "complete"}),
        err=True,
    )
    if result.get("error"):
        raise typer.Exit(2)
    if (
        operation == "verify" or (operation in {"erase", "forget"} and kwargs.get("apply"))
    ) and result.get("verdict") != "passed_the_stated_experimental_contract":
        raise typer.Exit(1)


@app.command("map")
def map_command(
    ctx: typer.Context,
    model: Path = typer.Option(...),
    target: Path = typer.Option(...),
    max_seconds: int = typer.Option(
        3600,
        help=SOFT_TIMEOUT_HELP,
    ),
    seed: int = 42,
    threads: int = 2,
) -> None:
    _invoke(
        ctx, "map", model=model, target=target, max_seconds=max_seconds, seed=seed, threads=threads
    )


@app.command("locate")
def locate_command(
    ctx: typer.Context,
    model: Path = typer.Option(...),
    target: Path = typer.Option(...),
    max_seconds: int = typer.Option(
        3600,
        help=SOFT_TIMEOUT_HELP,
    ),
    seed: int = 42,
    threads: int = 2,
) -> None:
    _invoke(
        ctx,
        "locate",
        model=model,
        target=target,
        max_seconds=max_seconds,
        seed=seed,
        threads=threads,
    )


@app.command("erase")
def erase_command(
    ctx: typer.Context,
    model: Path = typer.Option(...),
    target: Path = typer.Option(...),
    method: str = typer.Option(
        ...,
        help=f"Method name. {FACTOID_METHOD_HELP}",
    ),
    output: Path | None = None,
    apply: bool = False,
    in_place: bool = False,
    strength: float = typer.Option(1.0, help="Factoid gradient methods require exactly 1."),
    max_relative_change: float = typer.Option(
        0.25, help="Factoid gradient methods require exactly 0.25."
    ),
    steps: int = typer.Option(12, help=FACTOID_STEP_HELP),
    gradient_data: Path | None = None,
    max_seconds: int = typer.Option(
        3600,
        help=SOFT_TIMEOUT_HELP,
    ),
    seed: int = typer.Option(42, help="Factoid gradient methods require exactly 42."),
    threads: int = typer.Option(2, help="Factoid gradient methods require exactly 2."),
) -> None:
    _invoke(
        ctx,
        "erase",
        model=model,
        target=target,
        method=method,
        output=output,
        apply=apply,
        in_place=in_place,
        strength=strength,
        max_relative_change=max_relative_change,
        steps=steps,
        gradient_data=gradient_data,
        max_seconds=max_seconds,
        seed=seed,
        threads=threads,
    )


@app.command("forget")
def forget_command(
    ctx: typer.Context,
    model: Path = typer.Option(...),
    target: Path = typer.Option(...),
    method: str = typer.Option(
        ...,
        help=f"Method name. {FACTOID_METHOD_HELP}",
    ),
    output: Path | None = None,
    apply: bool = False,
    in_place: bool = False,
    strength: float = typer.Option(1.0, help="Factoid gradient methods require exactly 1."),
    max_relative_change: float = typer.Option(
        0.25, help="Factoid gradient methods require exactly 0.25."
    ),
    steps: int = typer.Option(12, help=FACTOID_STEP_HELP),
    gradient_data: Path | None = None,
    max_seconds: int = typer.Option(
        3600,
        help=SOFT_TIMEOUT_HELP,
    ),
    seed: int = typer.Option(42, help="Factoid gradient methods require exactly 42."),
    threads: int = typer.Option(2, help="Factoid gradient methods require exactly 2."),
    state_config: Path | None = None,
    state_scope: list[str] = typer.Option([]),
) -> None:
    _invoke(
        ctx,
        "forget",
        model=model,
        target=target,
        method=method,
        output=output,
        apply=apply,
        in_place=in_place,
        strength=strength,
        max_relative_change=max_relative_change,
        steps=steps,
        gradient_data=gradient_data,
        max_seconds=max_seconds,
        seed=seed,
        threads=threads,
        state_config=state_config,
        state_scopes=state_scope,
    )


@app.command("verify")
def verify_command(
    ctx: typer.Context,
    run_id: str,
    max_seconds: int = typer.Option(
        3600,
        help=SOFT_TIMEOUT_HELP,
    ),
    seed: int = 42,
    threads: int = 2,
    trusted_public_key: Path | None = typer.Option(
        None, help="Public key chosen independently to authenticate existing reports."
    ),
) -> None:
    _invoke(
        ctx,
        "verify",
        run_id=run_id,
        max_seconds=max_seconds,
        seed=seed,
        threads=threads,
        trusted_public_key=trusted_public_key,
    )


@app.command("restore")
def restore_command(
    ctx: typer.Context,
    run_id: str,
    apply: bool = False,
    trusted_public_key: Path | None = typer.Option(
        None, help="Public key chosen independently to authenticate existing reports."
    ),
) -> None:
    _invoke(ctx, "restore", run_id=run_id, apply=apply, trusted_public_key=trusted_public_key)


@app.command("runs")
def runs_command(ctx: typer.Context) -> None:
    _invoke(ctx, "runs")


mcp_app = typer.Typer(help="Local stdio MCP interface.")
app.add_typer(mcp_app, name="mcp")


@mcp_app.command("serve")
def mcp_serve(ctx: typer.Context) -> None:
    from .mcp_server import build_server

    build_server(ctx.obj).run("stdio")

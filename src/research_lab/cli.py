from __future__ import annotations

import json
from typing import Optional

import typer

from research_lab.config import LabConfig
from research_lab.control.director import ResearchService, create_or_get_director

app = typer.Typer(help="Auto Agentic LLM Research Lab CLI")


def _service() -> ResearchService:
    config = LabConfig.from_env()
    return ResearchService(config=config)


def _call(method: str, *args, use_ray: bool = True, **kwargs):
    config = LabConfig.from_env()
    if use_ray:
        try:
            import ray

            actor = create_or_get_director(config)
            return ray.get(getattr(actor, method).remote(*args, **kwargs))
        except Exception:
            pass
    return getattr(ResearchService(config=config), method)(*args, **kwargs)


@app.command()
def ingest(
    limit: int = typer.Option(50, help="Maximum number of new source entries to ingest."),
    local: bool = typer.Option(False, help="Bypass Ray actor and run in-process."),
) -> None:
    payload = _call("ingest", limit=limit, use_ray=not local)
    typer.echo(json.dumps(payload, indent=2))


@app.command()
def iterate(
    approve_1b: bool = typer.Option(False, help="Allow 1B stage in this iteration."),
    local: bool = typer.Option(False, help="Bypass Ray actor and run in-process."),
) -> None:
    payload = _call("iterate", approve_1b=approve_1b, use_ray=not local)
    typer.echo(json.dumps(payload, indent=2))


@app.command()
def promote(
    approve_1b: bool = typer.Option(False, help="Explicitly approve 1B stage promotion."),
    local: bool = typer.Option(False, help="Bypass Ray actor and run in-process."),
) -> None:
    payload = _call("promote", approve_1b=approve_1b, use_ray=not local)
    typer.echo(json.dumps(payload, indent=2))


@app.command()
def reflect(
    experiment_id: Optional[str] = typer.Option(None, help="Experiment ID to reflect on."),
    local: bool = typer.Option(False, help="Bypass Ray actor and run in-process."),
) -> None:
    payload = _call("reflect", experiment_id=experiment_id, use_ray=not local)
    typer.echo(json.dumps(payload, indent=2))


@app.command()
def resume(
    approve_1b: bool = typer.Option(False, help="Allow 1B stage if resuming promotion pass."),
    local: bool = typer.Option(False, help="Bypass Ray actor and run in-process."),
) -> None:
    payload = _call("resume", approve_1b=approve_1b, use_ray=not local)
    typer.echo(json.dumps(payload, indent=2))


@app.command()
def report(
    limit: int = typer.Option(20, help="How many rows to include."),
    local: bool = typer.Option(False, help="Bypass Ray actor and run in-process."),
) -> None:
    payload = _call("report", limit=limit, use_ray=not local)
    typer.echo(json.dumps(payload, indent=2))


if __name__ == "__main__":
    app()

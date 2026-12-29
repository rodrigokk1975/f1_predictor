"""Interface de linha de comando (CLI) do `f1predict` construída com Typer + Rich."""

from __future__ import annotations

from pathlib import Path
from typing import Literal

import pandas as pd
import typer
from rich.console import Console
from rich.panel import Panel
from rich.table import Table

from f1predict import __version__
from f1predict.config import AppConfig, PredictionMode
from f1predict.data.fetcher import DataFetchError, F1DataFetcher
from f1predict.data.grid_loader import GridFileError
from f1predict.evaluation.backtest import format_backtest_markdown_report, run_temporal_backtest
from f1predict.logging_utils import configure_logging
from f1predict.service import LineupUnavailableError, predict_race

app = typer.Typer(
    name="f1predict",
    help=(
        "Previsão da ordem de chegada de corridas de Fórmula 1 com FastF1, Jolpica-F1 "
        "e validação temporal rigorosa."
    ),
    no_args_is_help=True,
)
console = Console()


def _render_prediction_table(result_df: pd.DataFrame, mode: PredictionMode) -> Table:
    table = Table(show_header=True, header_style="bold cyan")
    table.add_column("Pos", justify="right", style="bold")
    table.add_column("Piloto", style="white")
    table.add_column("Equipe", style="magenta")
    table.add_column("Grid", justify="right")
    table.add_column("Pódio (%)", justify="right", style="green")
    table.add_column("Vitória (%)", justify="right", style="yellow")
    table.add_column("Faixa (80%)", justify="center")

    for _, row in result_df.iterrows():
        pos = str(int(row["predicted_position"]))
        code = str(row.get("driver_code", ""))
        name = str(row.get("driver_name", row["driver_id"]))
        pilot_label = f"{code} - {name}" if code and code not in name else name
        team = str(row.get("team_name", row.get("constructor_id", "")))

        if mode == PredictionMode.POST_QUALIFYING and pd.notna(row.get("grid_position")):
            grid_str = f"P{int(row['grid_position'])}"
        else:
            grid_str = "—"

        p_pod = f"{float(row.get('p_podium', 0.0)) * 100:.1f}%"
        p_win = f"{float(row.get('p_win', 0.0)) * 100:.1f}%"
        band = f"P{int(row.get('pos_p10', row['predicted_position']))}–P{int(row.get('pos_p90', row['predicted_position']))}"
        table.add_row(pos, pilot_label, team, grid_str, p_pod, p_win, band)

    return table


def _render_backtest_table(summary_df: pd.DataFrame, title: str) -> Table:
    table = Table(title=title, show_header=True, header_style="bold cyan")
    table.add_column("Modelo", style="white")
    table.add_column("Corridas", justify="right")
    table.add_column("MAE Pos.", justify="right", style="bold")
    table.add_column("Δ Base", justify="right")
    table.add_column("MAE (Fim)", justify="right")
    table.add_column("Spearman", justify="right")
    table.add_column("Kendall", justify="right")
    table.add_column("NDCG@10", justify="right")
    table.add_column("Vencedor", justify="right", style="yellow")
    table.add_column("Pódio@3", justify="right", style="green")
    table.add_column("Brier", justify="right")

    for _, row in summary_df.iterrows():
        delta = row["mae_delta_vs_baseline"]
        delta_str = "—" if bool(row["is_baseline"]) or pd.isna(delta) else f"{delta:+.3f}"
        table.add_row(
            str(row["display_name"]),
            str(int(row["races"])),
            f"{row['mae']:.3f}",
            delta_str,
            f"{row['mae_finished_only']:.3f}",
            f"{row['spearman_rho']:.3f}",
            f"{row['kendall_tau']:.3f}",
            f"{row['ndcg_at_10']:.3f}",
            f"{row['winner_hit_rate'] * 100:.1f}%",
            f"{row['podium_recall_at_3'] * 100:.1f}%",
            f"{row['podium_brier']:.4f}",
        )
    return table


@app.command()
def version() -> None:
    """Exibe a versão atual do pacote f1predict."""
    console.print(f"f1predict {__version__}")


@app.command()
def predict(
    year: int = typer.Option(..., "--year", "-y", help="Temporada da corrida (ex.: 2025, 2026)."),
    round_number: int | None = typer.Option(
        None, "--round", "-r", help="Número da etapa no calendário (alternativo a --event)."
    ),
    event: str | None = typer.Option(
        None, "--event", "-e", help="Nome do GP ou circuito (ex.: 'São Paulo', 'Interlagos', 'Monaco')."
    ),
    mode: PredictionMode = typer.Option(
        PredictionMode.AUTO,
        "--mode",
        "-m",
        help="Modo de previsão: auto, post-qualifying ou pre-weekend.",
    ),
    model: str = typer.Option(
        "auto",
        "--model",
        help="Modelo: auto, grid_baseline, form_circuit_baseline, ridge, lgbm_regressor, lgbm_ranker.",
    ),
    grid_file: Path | None = typer.Option(
        None,
        "--grid-file",
        help="CSV com pilotos/equipes para corridas futuras cujo grid ainda não está disponível.",
    ),
    weather_file: Path | None = typer.Option(
        None,
        "--weather-file",
        help="CSV externo opcional de previsão meteorológica futura (separado da FastF1).",
    ),
    output: Path | None = typer.Option(
        None, "--output", "-o", help="Caminho para salvar a tabela prevista em CSV."
    ),
    warmup_years: int = typer.Option(
        3, "--warmup-years", help="Temporadas anteriores carregadas como base histórica."
    ),
    enrich_sessions: bool = typer.Option(
        True,
        "--enrich-sessions/--no-enrich-sessions",
        help="Ativa enriquecimento com sessões FastF1 (treinos, classificação, voltas, pneus e SC).",
    ),
    cache_dir: Path = typer.Option(Path("data"), "--cache-dir", help="Diretório raiz de cache local."),
    verbose: bool = typer.Option(False, "--verbose", "-v", help="Ativa logs detalhados."),
) -> None:
    """Prevê a ordem final de chegada de uma corrida específica."""
    configure_logging(verbose=verbose)
    if round_number is None and event is None:
        console.print("[bold red]Erro:[/bold red] Informe `--round` ou `--event` para escolher a corrida.")
        raise typer.Exit(code=2)

    cfg = AppConfig(cache_root=cache_dir, enrich_sessions=enrich_sessions)
    try:
        res = predict_race(
            year=year,
            round_number=round_number,
            event_name=event,
            mode=mode,
            model_name=model,
            grid_file=grid_file,
            weather_file=weather_file,
            warmup_years=warmup_years,
            enrich_sessions=enrich_sessions,
            config=cfg,
        )
    except (DataFetchError, GridFileError, LineupUnavailableError, ValueError) as exc:
        console.print(f"[bold red]Não foi possível gerar a previsão:[/bold red] {exc}")
        raise typer.Exit(code=1) from exc

    header_lines = [
        f"[bold]{res.year} R{res.round_number:02d} — {res.event_name}[/bold] (circuito: `{res.circuit_id}`)",
        f"Modo solicitado: [cyan]{res.requested_mode.value}[/cyan] → efetivo: [bold green]{res.effective_mode.value}[/bold green]",
        f"Modelo: [bold]{res.model_display_name}[/bold] (`{res.model_name}`)",
        f"Cache: {res.cache_summary}",
    ]
    console.print(Panel("\n".join(header_lines), title="f1predict — Previsão de Corrida"))
    console.print(_render_prediction_table(res.predictions, res.effective_mode))

    for note in res.data_notes:
        console.print(f"[dim]• {note}[/dim]")
    for fb in res.fallback_notes:
        console.print(f"[yellow]! Fallback: {fb}[/yellow]")
    console.print(f"[dim]• {res.weather_note}[/dim]")
    console.print(
        "[dim]Nota: previsões são probabilísticas (baseadas em resíduos históricos) e não garantem resultados. "
        "FastF1 é um projeto não oficial sem associação com a Fórmula 1.[/dim]"
    )

    if output is not None:
        output.parent.mkdir(parents=True, exist_ok=True)
        export_cols = [
            c
            for c in (
                "predicted_position",
                "driver_id",
                "driver_code",
                "driver_name",
                "team_name",
                "grid_position",
                "p_podium",
                "p_win",
                "p_points",
                "expected_position",
                "pos_p10",
                "pos_p90",
                "model_score",
                "uncertainty_source",
            )
            if c in res.predictions.columns
        ]
        res.predictions[export_cols].to_csv(output, index=False)
        console.print(f"[bold green]CSV salvo em:[/bold green] {output}")


@app.command()
def backtest(
    start_year: int = typer.Option(2021, "--start-year", help="Ano inicial da avaliação temporal."),
    end_year: int = typer.Option(2025, "--end-year", help="Ano final da avaliação temporal."),
    warmup_years: int = typer.Option(
        3, "--warmup-years", help="Temporadas anteriores carregadas apenas para aquecimento/treino."
    ),
    mode: Literal["both", "post-qualifying", "pre-weekend"] = typer.Option(
        "both", "--mode", "-m", help="Modo avaliado: both, post-qualifying ou pre-weekend."
    ),
    retrain_frequency: Literal["race", "season"] = typer.Option(
        "race",
        "--retrain-frequency",
        help="Frequência de retreinamento no walk-forward: race (por corrida) ou season (por temporada).",
    ),
    enrich_sessions: bool = typer.Option(
        False,
        "--enrich-sessions/--no-enrich-sessions",
        help="Inclui resumos de sessões FastF1 (use `fetch --enrich-sessions` antes para acelerar).",
    ),
    output_dir: Path | None = typer.Option(
        Path("outputs/backtest"), "--output-dir", "-o", help="Diretório para salvar CSVs e relatório Markdown."
    ),
    cache_dir: Path = typer.Option(Path("data"), "--cache-dir", help="Diretório raiz de cache local."),
    verbose: bool = typer.Option(False, "--verbose", "-v", help="Ativa logs detalhados."),
) -> None:
    """Executa validação temporal walk-forward comparando baselines e modelos de ML."""
    configure_logging(verbose=verbose)
    cfg = AppConfig(cache_root=cache_dir, enrich_sessions=enrich_sessions)
    fetcher = F1DataFetcher(config=cfg)

    load_start = max(2014, start_year - warmup_years)
    console.print(
        f"Carregando dados históricos {load_start}–{end_year} "
        f"(avaliação em {start_year}–{end_year}, aquecimento em {load_start}–{start_year - 1})..."
    )

    try:
        ds = fetcher.load_historical_window(
            start_year=load_start,
            end_year=end_year,
            enrich_sessions=enrich_sessions,
        )
    except DataFetchError as exc:
        console.print(f"[bold red]Falha ao obter dados para backtest:[/bold red] {exc}")
        raise typer.Exit(code=1) from exc

    # Busca histórica estendida para circuitos que apareceram no período com <3 edições anteriores
    if not ds.schedules.empty:
        eval_sched = ds.schedules[
            (ds.schedules["year"] >= start_year) & (ds.schedules["year"] <= end_year)
        ]
        circuits_to_check = []
        for cid, grp in eval_sched.groupby("circuit_id"):
            first_y = int(grp["year"].min())
            j_cid = str(grp["jolpica_circuit_id"].iloc[0]) if "jolpica_circuit_id" in grp.columns else str(cid)
            circuits_to_check.append((str(cid), j_cid, first_y))
        extra_r_frames = []
        extra_q_frames = []
        for cid, j_cid, first_y in circuits_to_check:
            existing = 0
            existing_years: set[int] = set()
            if not ds.race_results.empty:
                sub = ds.race_results[
                    (ds.race_results["circuit_id"] == cid) & (ds.race_results["year"] < first_y)
                ]
                existing = int(sub[["year", "round"]].drop_duplicates().shape[0])
                existing_years = {int(y) for y in sub["year"].unique().tolist()}
            if existing < cfg.min_circuit_history_races:
                er, eq = fetcher.get_extended_circuit_history(
                    circuit_id=cid,
                    before_year=first_y,
                    jolpica_circuit_id=j_cid,
                    max_races=cfg.target_circuit_history_races,
                    existing_years=existing_years,
                )
                if not er.empty:
                    extra_r_frames.append(er)
                if not eq.empty:
                    extra_q_frames.append(eq)
        if extra_r_frames:
            ds.race_results = (
                pd.concat([ds.race_results, *extra_r_frames], ignore_index=True)
                .drop_duplicates(subset=["year", "round", "driver_id"])
                .sort_values(["year", "round", "finish_position"], na_position="last")
                .reset_index(drop=True)
            )
        if extra_q_frames:
            ds.qualifying = (
                pd.concat([ds.qualifying, *extra_q_frames], ignore_index=True)
                .drop_duplicates(subset=["year", "round", "driver_id"])
                .sort_values(["year", "round", "quali_position"], na_position="last")
                .reset_index(drop=True)
            )

    modes_to_run = (
        [PredictionMode.POST_QUALIFYING, PredictionMode.PRE_WEEKEND]
        if mode == "both"
        else [PredictionMode(mode)]
    )

    results = []
    for m in modes_to_run:
        res = run_temporal_backtest(
            race_results_all=ds.race_results,
            qualifying_all=ds.qualifying,
            sprints_all=ds.sprints,
            pit_stops_all=ds.pit_stops,
            session_race_all=ds.session_race,
            session_weekend_all=ds.session_weekend,
            start_year=start_year,
            end_year=end_year,
            train_min_year=load_start,
            mode=m,
            retrain_frequency=retrain_frequency,
        )
        results.append(res)
        console.print(_render_backtest_table(res.summary_table, f"Backtest ({m.value}) {start_year}–{end_year}"))
        acc = res.accounting
        console.print(
            f"[dim]Exceções ({m.value}): {acc.get('total_dnf', 0)} DNF, "
            f"{acc.get('total_dsq', 0)} DSQ, {acc.get('total_dns_excluded', 0)} DNS excluídos.[/dim]"
        )

    console.print(f"[dim]Cache: {fetcher.cache.stats.summary()}[/dim]")

    if output_dir is not None:
        output_dir.mkdir(parents=True, exist_ok=True)
        report_md = format_backtest_markdown_report(results)
        report_path = output_dir / "backtest_report.md"
        report_path.write_text(report_md, encoding="utf-8")
        for res in results:
            res.summary_table.to_csv(output_dir / f"summary_{res.mode.value}.csv", index=False)
            res.race_level_metrics.to_csv(output_dir / f"races_{res.mode.value}.csv", index=False)
            res.predictions.to_csv(output_dir / f"predictions_{res.mode.value}.csv", index=False)
        console.print(f"[bold green]Relatório e CSVs salvos em:[/bold green] {output_dir}")


@app.command()
def fetch(
    start_year: int = typer.Option(2018, "--start-year", help="Temporada inicial a baixar."),
    end_year: int = typer.Option(2025, "--end-year", help="Temporada final a baixar."),
    enrich_sessions: bool = typer.Option(
        True,
        "--enrich-sessions/--no-enrich-sessions",
        help="Baixa e faz cache de resumos de sessões FastF1 (treinos, classificação e corridas).",
    ),
    max_enriched_races: int | None = typer.Option(
        None,
        "--max-enriched-races",
        help="Limita o enriquecimento FastF1 às N corridas mais recentes da janela.",
    ),
    cache_dir: Path = typer.Option(Path("data"), "--cache-dir", help="Diretório raiz de cache local."),
    verbose: bool = typer.Option(False, "--verbose", "-v", help="Ativa logs detalhados."),
) -> None:
    """Pré-aquece o cache local com dados da FastF1 e Jolpica-F1."""
    configure_logging(verbose=verbose)
    cfg = AppConfig(cache_root=cache_dir, enrich_sessions=enrich_sessions)
    fetcher = F1DataFetcher(config=cfg)
    ds = fetcher.load_historical_window(
        start_year=start_year,
        end_year=end_year,
        enrich_sessions=enrich_sessions,
        max_enriched_recent_races=max_enriched_races,
    )
    console.print(
        Panel(
            f"Calendários: {len(ds.schedules)} etapas\n"
            f"Resultados de corrida: {len(ds.race_results)} registros\n"
            f"Classificações: {len(ds.qualifying)} registros\n"
            f"Sessões de corrida enriquecidas: {ds.session_race[['year', 'round']].drop_duplicates().shape[0] if not ds.session_race.empty else 0}\n"
            f"Sessões de fim de semana (FP/Q) enriquecidas: {ds.session_weekend[['year', 'round']].drop_duplicates().shape[0] if not ds.session_weekend.empty else 0}\n"
            f"Cache: {fetcher.cache.stats.summary()}",
            title=f"f1predict — Cache atualizado ({start_year}–{end_year})",
        )
    )

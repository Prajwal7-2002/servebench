"""M3: run.json round-trips, reports render, and the CLI works end to end."""

import json
import math

import pytest
from conftest import plain
from typer.testing import CliRunner

from servebench.cli import app, parse_levels
from servebench.metrics import summarize
from servebench.report import html_report, load_run, markdown, save_run, write_report
from servebench.results import Environment, LevelResult, RequestResult, RunConfig, RunResult

runner = CliRunner()


def sample_run(label, mode="concurrency", levels=(1, 2, 4), slow=1.0) -> RunResult:
    lvs = []
    for v in levels:
        reqs = []
        for i in range(10):
            ttft = 0.1 * slow * (1 if math.isinf(v) else v) + 0.001 * i
            e2e = ttft + 0.02 * 31
            reqs.append(
                RequestResult(
                    index=i,
                    start=0.0,
                    ttft=ttft,
                    e2e=e2e,
                    output_tokens=32,
                    chunk_times=[ttft + 0.02 * k for k in range(32)],
                )
            )
        lvs.append(
            LevelResult(
                mode=mode,
                value=v,
                duration=2.0,
                requests=reqs,
                summary=summarize(reqs, 2.0, 500, 50),
            )
        )
    return RunResult(
        label=label,
        config=RunConfig(url="http://x/v1", model="m", mode=mode, levels=list(levels)),
        environment=Environment(
            servebench_version="0",
            python="3",
            platform="test",
            timestamp="2026-10-16T00:00:00+00:00",
        ),
        levels=lvs,
    )


def test_run_json_round_trip_with_inf(tmp_path):
    run = sample_run("a", mode="rate", levels=(1, math.inf))
    path = tmp_path / "a.json"
    save_run(run, path)
    json.loads(path.read_text())  # strict JSON, no bare Infinity
    back = load_run(path)
    assert math.isinf(back.levels[1].value)
    assert back.levels[1].label == "rate=inf"
    assert back.levels[0].summary == run.levels[0].summary


def test_markdown_and_html_reports(tmp_path):
    runs = [sample_run("ollama"), sample_run("llamacpp", slow=2)]
    md = markdown(runs, tmp_path / "img", "img/")
    assert (tmp_path / "img" / "sweep.png").stat().st_size > 10_000
    assert "## ollama" in md and "## llamacpp" in md and "| c=4 |" in md
    page = html_report(runs)
    assert page.count("data:image/png;base64,") == 4  # light + dark for two figures
    assert "prefers-color-scheme: dark" in page


def test_report_refuses_mixed_modes(tmp_path):
    with pytest.raises(ValueError, match="concurrency"):
        write_report([sample_run("a"), sample_run("b", mode="rate")], tmp_path / "r.html")


def test_parse_levels():
    assert parse_levels("1, 2,4") == [1, 2, 4]
    assert parse_levels("0.5,inf") == [0.5, math.inf]


def test_cli_run_and_report_against_mock_server(server, tmp_path):
    server.cfg.ttft, server.cfg.itl = 0.03, 0.005
    out = tmp_path / "mock.json"
    res = runner.invoke(
        app,
        [
            "run",
            "--url",
            server.url,
            "--model",
            "mock-model",
            "--concurrency",
            "1,2",
            "--num-requests",
            "4",
            "--input-len",
            "32",
            "--output-len",
            "8",
            "--warmup",
            "1",
            "--out",
            str(out),
        ],
    )
    assert res.exit_code == 0, res.output
    run = load_run(out)
    assert run.label == "mock"
    assert [lv.value for lv in run.levels] == [1, 2]
    assert all(lv.summary.completed == 4 for lv in run.levels)
    assert run.environment.server_models == ["mock-model"]
    assert run.levels[0].requests[0].prompt_tokens == 32  # synthetic prompt length

    html = tmp_path / "report.html"
    res = runner.invoke(
        app, ["report", str(out), str(out), "--out", str(html), "--slo-ttft-ms", "1"]
    )
    assert res.exit_code == 0, res.output
    assert html.exists()


def test_cli_rerun_replays_saved_configuration_and_seed(server, tmp_path):
    source = tmp_path / "source.json"
    original = runner.invoke(
        app,
        [
            "run",
            "--url",
            server.url,
            "--model",
            "mock-model",
            "--concurrency",
            "1,2",
            "--num-requests",
            "3",
            "--input-len",
            "24",
            "--output-len",
            "4",
            "--warmup",
            "0",
            "--seed",
            "812",
            "--gpu-index",
            "2",
            "--no-gpu",
            "--out",
            str(source),
        ],
    )
    assert original.exit_code == 0, original.output

    secret = "rerun-api-key-not-saved"
    output = tmp_path / "source-rerun.json"
    rerun = runner.invoke(
        app,
        [
            "rerun",
            str(source),
            "--model",
            "mock-model-override",
            "--api-key",
            secret,
        ],
    )

    assert rerun.exit_code == 0, rerun.output
    result = load_run(output)
    assert result.label == "source (rerun)"
    assert result.config.url == server.url
    assert result.config.model == "mock-model-override"
    assert result.config.levels == [1, 2]
    assert result.config.num_requests == 3
    assert result.config.input_len == 24
    assert result.config.output_len == 4
    assert result.config.seed == 812
    assert result.config.gpu_index == 2
    assert result.config.gpu_telemetry is False
    assert [level.summary.completed for level in result.levels] == [3, 3]
    assert secret not in output.read_text(encoding="utf-8")

    overwrite = runner.invoke(app, ["rerun", str(source), "--out", str(source)])
    assert overwrite.exit_code != 0
    assert "must not overwrite the source" in plain(overwrite.output)


def test_cli_needs_exactly_one_mode():
    res = runner.invoke(app, ["run", "--url", "http://x/v1", "--model", "m"])
    assert res.exit_code != 0


@pytest.mark.parametrize("width", [80, 88])
def test_terminal_table_never_truncates_numbers(width):
    from rich.console import Console

    from servebench.report import print_run

    # big values on purpose: 5-digit latencies and throughput, like a server under overload
    run = sample_run("a-fairly-long-run-label", levels=(1, 16, 128))
    run.levels[-1].summary.output_throughput = 12345.6
    console = Console(width=width, record=True)
    print_run(run, console)
    text = console.export_text()
    assert "…" not in text  # no ellipsis anywhere
    lines = text.splitlines()
    assert any("c=128" in ln and "12345.6" in ln and "12809" in ln for ln in lines)


def test_cli_warns_about_unknown_model(server, tmp_path):
    server.cfg.ttft, server.cfg.itl = 0.01, 0.002
    res = runner.invoke(
        app,
        [
            "run",
            "--url",
            server.url,
            "--model",
            "not-pulled:0.5b",
            "--concurrency",
            "1",
            "--num-requests",
            "1",
            "--output-len",
            "2",
            "--warmup",
            "0",
        ],
    )
    assert res.exit_code == 0, res.output
    assert "does not list model 'not-pulled:0.5b'" in res.output
    assert "mock-model" in res.output


def test_cli_warns_about_localhost(server):
    server.cfg.ttft, server.cfg.itl = 0.01, 0.002
    url = server.url.replace("127.0.0.1", "localhost")
    res = runner.invoke(
        app,
        [
            "run",
            "--url",
            url,
            "--model",
            "mock-model",
            "--concurrency",
            "1",
            "--num-requests",
            "1",
            "--output-len",
            "2",
            "--warmup",
            "0",
        ],
    )
    assert res.exit_code == 0, res.output
    assert "Use 127.0.0.1" in res.output


def test_tick_labels_skip_crowded_values_on_log_axis():
    from servebench.report import _tick_labels

    assert _tick_labels([1, 2, 4, 8, 9, 10, 12, 16], None, True) == [
        "1",
        "2",
        "4",
        "8",
        "",
        "10",
        "12",
        "16",
    ]
    assert _tick_labels([1, 2, 3], None, False) == ["1", "2", "3"]
    assert _tick_labels([1, 2, 4], 4, True) == ["1", "2", "inf"]


def test_report_missing_file_is_a_clean_error(tmp_path):
    res = runner.invoke(app, ["report", str(tmp_path / "nope.json")])
    assert res.exit_code != 0
    assert "does not exist" in plain(res.output)


def test_schema_version_written_and_old_files_still_load(tmp_path):
    run = sample_run("a")
    path = tmp_path / "a.json"
    save_run(run, path)
    data = json.loads(path.read_text())
    assert data["schema_version"] == 1
    del data["schema_version"]  # a file from before the field existed
    path.write_text(json.dumps(data))
    assert load_run(path).schema_version == 1


def test_newer_or_broken_run_files_give_clear_errors(tmp_path):
    from servebench.report import RunFileError

    run = sample_run("a")
    newer = tmp_path / "newer.json"
    save_run(run, newer)
    data = json.loads(newer.read_text())
    data["schema_version"] = 99
    newer.write_text(json.dumps(data))
    with pytest.raises(RunFileError, match="newer servebench"):
        load_run(newer)

    junk = tmp_path / "junk.json"
    junk.write_text("not json at all")
    with pytest.raises(RunFileError, match="not a servebench run file"):
        load_run(junk)

    wrong = tmp_path / "wrong.json"
    wrong.write_text('{"label": "x"}')
    with pytest.raises(RunFileError, match="not a valid servebench run file"):
        load_run(wrong)

    res = runner.invoke(app, ["report", str(newer)])
    assert res.exit_code != 0 and "newer servebench" in plain(res.output), res.output


def test_reasoning_warning_in_report(server):
    from servebench.report import warnings_for

    server.cfg.ttft, server.cfg.itl, server.cfg.reasoning_tokens = 0.02, 0.005, 6
    res = runner.invoke(
        app,
        [
            "run",
            "--url",
            server.url,
            "--model",
            "mock-model",
            "--concurrency",
            "1",
            "--num-requests",
            "2",
            "--output-len",
            "8",
            "--warmup",
            "0",
        ],
    )
    assert res.exit_code == 0, res.output
    assert "Reasoning model: 75% of output chunks" in res.output
    assert not any("Reasoning" in w for w in warnings_for(sample_run("plain")))


def test_cli_duration(server, tmp_path):
    server.cfg.ttft, server.cfg.itl = 0.01, 0.002
    out = tmp_path / "timed.json"
    res = runner.invoke(
        app,
        [
            "run",
            "--url",
            server.url,
            "--model",
            "mock-model",
            "--concurrency",
            "2",
            "--duration",
            "0.4",
            "--output-len",
            "2",
            "--warmup",
            "0",
            "--out",
            str(out),
        ],
    )
    assert res.exit_code == 0, res.output
    run = load_run(out)
    assert run.config.duration == 0.4 and run.levels[0].summary.completed > 4

    res = runner.invoke(
        app,
        ["run", "--url", server.url, "--model", "mock-model", "--rate", "inf", "--duration", "1"],
    )
    assert res.exit_code != 0 and "finite rates" in plain(res.output), res.output


def test_each_run_gets_fresh_prompts_unless_seeded(server, tmp_path):
    # a fixed default seed made a second run hit the server's prompt cache (Ollama: TTFT
    # 43 ms fresh vs 20 ms repeated), so the default is a new random seed per run
    server.cfg.ttft, server.cfg.itl = 0.01, 0.002
    args = [
        "run",
        "--url",
        server.url,
        "--model",
        "mock-model",
        "--concurrency",
        "1",
        "--num-requests",
        "1",
        "--output-len",
        "2",
        "--warmup",
        "0",
    ]
    seeds = []
    for i in range(2):
        out = tmp_path / f"r{i}.json"
        res = runner.invoke(app, [*args, "--out", str(out)])
        assert res.exit_code == 0 and "--seed" in res.output
        seeds.append(load_run(out).config.seed)
    assert seeds[0] != seeds[1]
    out = tmp_path / "fixed.json"
    res = runner.invoke(app, [*args, "--seed", "42", "--out", str(out)])
    assert load_run(out).config.seed == 42 and "repeats these exact prompts" not in res.output

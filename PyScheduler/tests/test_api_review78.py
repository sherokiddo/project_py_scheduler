"""Регрессионная матрица по замечаниям PR #78 (SilverPulse)."""
import pytest

from API_MODULE import (
    SimulationAPI, SimulationSpec, BSConfig, SchedulerConfig, StatsConfig,
    TrafficConfig, BearerProfile,
)
from SIMULATION_RUNNER import SimulationRunner


def api():
    return SimulationAPI(runner_factory=lambda: SimulationRunner())


@pytest.mark.parametrize("kw", [
    dict(height=float("nan")), dict(height=-1), dict(bandwidth=7),
])
def test_bs_guards(kw):
    with pytest.raises(ValueError):
        BSConfig(**kw)


@pytest.mark.parametrize("kw", [
    dict(pcfich=True), dict(max_dl_ue_tti=True),
    dict(max_dl_cce_allowance=0), dict(window_size=0),
])
def test_scheduler_guards(kw):
    with pytest.raises(ValueError):
        SchedulerConfig(**kw)


def test_duration_bool_rejected():
    with pytest.raises(ValueError):
        SimulationSpec(duration=True)


def test_pcfich_1_4_only_2_3():
    bad = SimulationSpec(bs=BSConfig(bandwidth=1.4), scheduler=SchedulerConfig(pcfich=4))
    assert any("pcfich" in e for e in api().validate(bad))
    ok = SimulationSpec(bs=BSConfig(bandwidth=1.4), scheduler=SchedulerConfig(pcfich=3))
    assert api().validate(ok) == []


def test_traffic_nan_rate_rejected():
    with pytest.raises(ValueError):
        TrafficConfig(packet_rate=float("nan"))


def test_periodic_ignores_packet_rate():
    TrafficConfig(model_type="Periodic", packet_interval=10, packet_size=100, packet_rate=-5)


def test_bitrate_format():
    with pytest.raises(ValueError):
        TrafficConfig(model_type="ConstBitrate", bitrate="not_a_bitrate", packet_size=100)


def test_mmpp_and_sc_hidden():
    assert "MMPP" not in api().list_traffic_models()
    assert not [m for m in api().list_channel_models() if m.endswith("-SC")]


def test_stats_disabled_ignores_stale_csv(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    (tmp_path / "reuse.csv").write_text("dl_throughput_sum_kbps\n999,0\n", encoding="utf-8")
    spec = SimulationSpec(duration=20, seed=1,
                          stats=StatsConfig(enabled=False, file_prefix="reuse"))
    res = api().run(spec)
    assert res.csv_path is None
    assert res.avg_cell_throughput_kbps == 0.0


def test_qos_csv_and_jain_exposed(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    spec = api().get_default_spec("qos")
    spec.duration = 50
    spec.stats.file_prefix = "q"
    res = api().run(spec)
    assert res.qos_csv_path is not None
    assert res.to_files()["qos"] == res.qos_csv_path
    assert res.jain_fairness is not None


def test_buffer_mode_derived_from_scenario():
    spec = SimulationSpec(scenario="qos", duration=50,
                          scheduler=SchedulerConfig(algorithm="QosAware"))
    assert spec.bs.use_simple_buffer is None
    assert api().validate(spec) == []


@pytest.mark.parametrize("scenario,flag", [
    ("qos", True),
    ("simple", False),
])
def test_buffer_flag_contradiction_rejected(scenario, flag):
    with pytest.raises(ValueError):
        SimulationSpec(scenario=scenario, bs=BSConfig(use_simple_buffer=flag))


@pytest.mark.parametrize("scenario,flag", [
    ("qos", False),
    ("simple", True),
])
def test_buffer_flag_consistent_accepted(scenario, flag):
    SimulationSpec(scenario=scenario, bs=BSConfig(use_simple_buffer=flag))
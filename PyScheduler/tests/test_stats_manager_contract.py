import csv
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

# Ensure PyScheduler directory is importable
PYSCHEDULER_DIR = Path(__file__).resolve().parent.parent
if str(PYSCHEDULER_DIR) not in sys.path:
    sys.path.insert(0, str(PYSCHEDULER_DIR))

from STATS_MANAGER import (
    BaseStatsCollector,
    ChannelStatsCollector,
    LegacyAmcCollector,
    LegacyBufferCollector,
    LegacyPdcchCollector,
    LegacyQosCollector,
    LegacySchedulerCollector,
    LevelsConfig,
    MetricLevel,
    MobilityStatsCollector,
    StatisticsConfig,
    StatsManager,
    StatsManagerConfig,
)


def test_dead_export_flags_removed():
    for field_name in (
        "export_csv",
        "export_json",
        "export_detailed_csv",
        "export_detailed_json",
    ):
        assert field_name not in StatisticsConfig.__dataclass_fields__
        assert field_name not in StatsManagerConfig.__dataclass_fields__
        with pytest.raises(TypeError):
            StatisticsConfig(**{field_name: True})
        with pytest.raises(TypeError):
            StatsManagerConfig(**{field_name: True})


@pytest.mark.parametrize("fmt", ["csv", "json", " CSV ", "Json"])
def test_export_format_valid_values(fmt):
    cfg = StatisticsConfig(export_format=fmt, export_detailed_format=fmt)
    assert cfg.export_format == fmt.strip().lower()
    assert cfg.export_detailed_format == fmt.strip().lower()

    legacy_cfg = StatsManagerConfig(export_format=fmt, export_detailed_format=fmt).to_statistics_config()
    assert legacy_cfg.export_format == fmt.strip().lower()
    assert legacy_cfg.export_detailed_format == fmt.strip().lower()


@pytest.mark.parametrize("bad_fmt", ["xlsx", "xml", "", 123])
def test_export_format_invalid_raises(bad_fmt):
    with pytest.raises(ValueError):
        StatisticsConfig(export_format=bad_fmt)
    with pytest.raises(ValueError):
        StatisticsConfig(export_detailed_format=bad_fmt)
    with pytest.raises(ValueError):
        StatsManagerConfig(export_format=bad_fmt).to_statistics_config()
    with pytest.raises(ValueError):
        StatsManagerConfig(export_detailed_format=bad_fmt).to_statistics_config()


def test_config_interval_and_history_max_len_validation():
    with pytest.raises(ValueError):
        StatisticsConfig(collect_interval=0)
    with pytest.raises(ValueError):
        StatisticsConfig(history_max_len=0)


def test_qos_default_level_consistent_across_configs():
    levels = LevelsConfig()
    legacy_cfg = StatsManagerConfig().to_statistics_config()
    assert levels.qos == MetricLevel.NONE
    assert legacy_cfg.levels.qos == MetricLevel.NONE
    assert LegacyQosCollector.default_level == MetricLevel.NONE


def test_none_level_skips_collector_without_zero_columns():
    class CustomCollector(BaseStatsCollector):
        default_level = MetricLevel.BASIC

        def __init__(self):
            super().__init__("custom")
            self.called = False

        def collect_aggregated(self, tti, level):
            self.called = True
            return {"cust_metric": 1}

    col = CustomCollector()
    mgr = StatsManager(config=StatisticsConfig())
    mgr.register_collector(col, level=MetricLevel.NONE)
    mgr.collect(0)

    assert col.called is False
    assert mgr.get_history() == [{"tti": 0}]


def test_default_level_respected_when_levels_field_is_none():
    class CustomChannel(BaseStatsCollector):
        default_level = MetricLevel.ADVANCED

        def __init__(self):
            super().__init__("channel")

        def collect_aggregated(self, tti, level):
            return {"ch_level": int(level)}

    mgr = StatsManager(config=StatisticsConfig())
    mgr.register_collector(CustomChannel())
    assert mgr.config.levels.get_level("channel") == MetricLevel.ADVANCED
    mgr.collect(0)
    assert mgr.get_history()[0]["ch_level"] == int(MetricLevel.ADVANCED)


def test_legacy_scheduler_collector_priority_and_detailed():
    class MockScheduler:
        lte_grid = SimpleNamespace(rb_per_slot=50, num_rb=100, bandwidth=10.0)

        def get_stats(self):
            return {
                "tti": 5,
                "sch_eligible_ue_count": 2,
                "sch_active_ue_count": 2,
                "dl_rb_allocated_count": 10,
                "dl_rb_per_ue_avg": 5.0,
                "dl_prb_utilization_pct": 20.0,
                "buffer_size_sum_bytes": 1500,
                "sch_total_time_us": 42.0,
                "sch_priority_list": [
                    {"UE_ID": 1, "priority": 0.9},
                    {"UE_ID": 2, "priority": 0.3},
                ],
                "ue_priorities": {1: 0.9, 2: 0.3},
                "ue_buffer_sizes": {1: 1000, 2: 500},
                "ue_transmitted_bits": {1: 4096, 2: 2048},
            }

    sched = MockScheduler()
    collector = LegacySchedulerCollector(sched)
    collector.record_schedule_result(
        5,
        {
            "allocation": {1: [0, 1, 2, 3, 4, 5], 2: [6, 7, 8, 9]},
            "statistics": {},
        },
    )

    basic = collector.collect_aggregated(5, MetricLevel.BASIC)
    assert "sch_priority_min" not in basic
    assert "sch_priority_max" not in basic
    assert "sch_priority_std" not in basic

    adv = collector.collect_aggregated(5, MetricLevel.ADVANCED)
    assert adv["sch_priority_min"] == 0.3
    assert adv["sch_priority_max"] == 0.9
    assert adv["sch_priority_std"] == 0.3

    detailed = collector.collect_detailed(5, MetricLevel.FULL)
    assert detailed is not None
    assert detailed[1]["rb_allocated"] == 6
    assert detailed[1]["priority"] == 0.9
    assert detailed[1]["buffer_size_bytes"] == 1000
    assert detailed[1]["bits_transmitted"] == 4096
    assert detailed[2]["rb_allocated"] == 4


def test_legacy_amc_collector_matches_scheduler_py_keys():
    class MockAmc:
        def get_stats(self):
            return {
                "dl_capacity_bits_sum_tti": 12000,
                "dl_transmitted_bits_sum_tti": 8000,
                "dl_throughput_sum_kbps": 8000.0,
                "dl_bits_per_rb_avg": 400.0,
                "dl_cqi_wb_avg_idx": 11.5,
                "dl_sinr_avg": 18.2,
                "dl_ue_throughputs": {1: 5_000_000.0, 2: 3_000_000.0},
                "ue_cqi": {1: 13, 2: 10},
                "ue_cqi_sbb": {1: [13, 12], 2: [10, 9]},
                "ue_sinr": {1: 21.0, 2: 15.4},
                "ue_rb_allocated": {1: 12, 2: 8},
            }

    sched = SimpleNamespace(
        amc=MockAmc(),
        lte_grid=SimpleNamespace(rb_per_slot=50, bandwidth=10.0),
    )
    collector = LegacyAmcCollector(sched)

    agg_basic = collector.collect_aggregated(1, MetricLevel.BASIC)
    assert agg_basic["dl_transmitted_bits_sum_tti"] == 8000
    assert agg_basic["dl_cqi_wb_avg_idx"] == 11.5
    assert agg_basic["dl_bits_per_rb_avg"] == 400.0
    assert agg_basic["dl_throughput_sum_kbps"] == 8000.0

    agg_adv = collector.collect_aggregated(1, MetricLevel.ADVANCED)
    assert agg_adv["dl_spectral_efficiency_bps_hz"] == 0.8
    assert agg_adv["dl_fairness_jain_index"] is not None

    detailed = collector.collect_detailed(1, MetricLevel.FULL)
    assert detailed is not None
    assert detailed[1] == {
        "cqi": 13,
        "cqi_sbb": [13, 12],
        "sinr": 21.0,
        "rb_allocated": 12,
        "throughput_bps": 5_000_000.0,
    }


def test_legacy_amc_collector_falls_back_when_get_stats_has_no_detailed_data():
    class EmptyAmc:
        def get_stats(self):
            return {
                "dl_ue_throughputs": {},
                "ue_cqi": {},
                "ue_cqi_sbb": {},
                "ue_sinr": {},
                "ue_rb_allocated": {},
            }

    sched = SimpleNamespace(
        amc=EmptyAmc(),
        _last_schedule_result={
            "statistics": {
                "user_throughput": {1: 2500},
                "user_max_throughput": {1: 4000},
            }
        },
    )
    collector = LegacyAmcCollector(sched)
    detailed = collector.collect_detailed(1, MetricLevel.FULL)
    assert detailed == {1: {"throughput_bps": 2500, "max_throughput_bps": 4000}}


def test_legacy_pdcch_collector_keys_and_detailed():
    class MockPdcch:
        def get_stats(self):
            return {
                "pdcch_cce_total_count": 32,
                "pdcch_cce_allocated_count": 12,
                "pdcch_blocked_ue_count": 1,
                "pdcch_cce_utilization_pct": 37.5,
                "pdcch_ue_cce_allocations": {1: 4, 2: 8},
            }

    sched = SimpleNamespace(pdcch_manager=MockPdcch())
    collector = LegacyPdcchCollector(sched)

    agg_basic = collector.collect_aggregated(0, MetricLevel.BASIC)
    assert agg_basic["pdcch_cce_total_count"] == 32
    assert agg_basic["pdcch_cce_allocated_count"] == 12
    assert agg_basic["pdcch_blocked_ue_count"] == 1
    assert "pdcch_cce_utilization_pct" not in agg_basic

    agg_adv = collector.collect_aggregated(0, MetricLevel.ADVANCED)
    assert agg_adv["pdcch_cce_utilization_pct"] == 37.5

    detailed = collector.collect_detailed(0, MetricLevel.FULL)
    assert detailed == {1: {"cce_allocated": 4}, 2: {"cce_allocated": 8}}


def test_channel_collector_prefixes_and_none_sinr_guard():
    ue_coll = SimpleNamespace(
        GET_ALL_USERS=lambda: [
            SimpleNamespace(UE_ID=1, SINR=None, cqi=None),
            SimpleNamespace(UE_ID=2, SINR=15.25, cqi=10),
        ]
    )
    col = ChannelStatsCollector(ue_coll)
    detailed = col.collect_detailed(0, MetricLevel.FULL)
    assert detailed == {
        1: {"ch_sinr": 0.0, "ch_cqi": 0},
        2: {"ch_sinr": 15.25, "ch_cqi": 10},
    }


def test_history_max_len_and_deepcopy_immutability():
    mutable_state = {"val": 10}

    class MutableCollector(BaseStatsCollector):
        def __init__(self):
            super().__init__("mutable")

        def collect_aggregated(self, tti, level):
            return {"mut_nested": mutable_state}

        def collect_detailed(self, tti, level):
            return {1: {"nested": mutable_state}}

    mgr = StatsManager(config=StatisticsConfig(history_max_len=2))
    mgr.register_collector(MutableCollector(), level=MetricLevel.FULL)

    mgr.collect(0)
    mutable_state["val"] = 99
    mgr.collect(1)
    mutable_state["val"] = 777
    mgr.collect(2)

    hist = mgr.get_history()
    assert [h["tti"] for h in hist] == [1, 2]
    assert hist[0]["mut_nested"]["val"] == 99
    assert hist[1]["mut_nested"]["val"] == 777

    det = mgr.get_detailed_history()
    assert det[0]["ue_metrics"]["1"]["nested"]["val"] == 99


def test_qos_with_and_without_provider_and_end_to_end_export(tmp_path):
    # 1. Without buffer_provider: no qos_history
    mgr_no_qos = StatsManager(
        config=StatisticsConfig(
            output_dir=str(tmp_path),
            file_prefix="no_qos",
            levels=LevelsConfig(qos=MetricLevel.BASIC),
        )
    )
    mgr_no_qos.collect(0)
    assert len(mgr_no_qos.qos_history) == 0

    # 2. With LayeredBufferManager-like provider + Scheduler + AMC + PDCCH
    class MockBufferManager:
        def get_stats(self):
            return {
                "total_buffer_size": 900,
                "total_packets_added": 5,
                "total_packets_dropped": 1,
                "global_packets_dropped": 0,
                "total_packets_expired": 0,
                "avg_delay_per_ue_per_qci": {1: {1: 2.5}},
                "oldest_delay_per_ue_per_qci": {1: {1: 4.0}},
                "buffer_size_per_ue_per_qci": {1: {1: 600}, 2: {5: 300}},
                "extracted_bytes_per_ue_per_qci": {1: {1: 500}, 2: {5: 250}},
                "packets_ext_per_ue_per_qci": {1: {1: 2}, 2: {5: 1}},
                "packets_ext_late_per_ue_per_qci": {1: {1: 0}, 2: {5: 0}},
                "packets_added_per_ue_per_qci": {1: {1: 3}, 2: {5: 2}},
                "packets_dropped_per_ue_per_qci": {1: {1: 1}, 2: {5: 0}},
                "packets_expired_per_ue_per_qci": {1: {1: 0}, 2: {5: 0}},
                "packets_added_per_ue": {1: 3, 2: 2},
                "packets_dropped_per_ue": {1: 1, 2: 0},
                "packets_expired_per_ue": {1: 0, 2: 0},
            }

    class MockAmc:
        def get_stats(self):
            return {
                "dl_capacity_bits_sum_tti": 8000,
                "dl_transmitted_bits_sum_tti": 6000,
                "dl_cqi_wb_avg_idx": 12.0,
                "dl_bits_per_rb_avg": 300.0,
                "dl_throughput_sum_kbps": 6000.0,
                "dl_sinr_avg": 18.25,
                "dl_ue_throughputs": {1: 4_000_000, 2: 2_000_000},
                "ue_cqi": {1: 14, 2: 10},
                "ue_cqi_sbb": {1: [14, 13], 2: [10, 9]},
                "ue_sinr": {1: 22.5, 2: 14.0},
                "ue_rb_allocated": {1: 12, 2: 8},
            }

    class MockPdcch:
        def get_stats(self):
            return {
                "pdcch_cce_total_count": 40,
                "pdcch_cce_allocated_count": 10,
                "pdcch_cce_utilization_pct": 25.0,
                "pdcch_ue_cce_allocations": {1: 4, 2: 6},
            }

    class MockScheduler:
        lte_grid = SimpleNamespace(rb_per_slot=50, num_rb=100, bandwidth=10.0)
        amc = MockAmc()
        pdcch_manager = MockPdcch()

        def get_stats(self):
            return {
                "tti": 0,
                "sch_eligible_ue_count": 2,
                "sch_active_ue_count": 2,
                "dl_rb_allocated_count": 20,
                "dl_rb_per_ue_avg": 10.0,
                "dl_prb_utilization_pct": 40.0,
                "buffer_size_sum_bytes": 900,
                "sch_total_time_us": 50.0,
                "sch_priority_list": [{"UE_ID": 1, "priority": 0.75}, {"UE_ID": 2, "priority": 0.5}],
                "ue_priorities": {1: 0.75, 2: 0.5},
                "ue_buffer_sizes": {1: 600, 2: 300},
                "ue_transmitted_bits": {1: 4000, 2: 2000},
            }

    cfg = StatisticsConfig(
        output_dir=str(tmp_path),
        file_prefix="sim",
        export_format="csv",
        export_detailed_format="csv",
        levels=LevelsConfig(
            scheduler=MetricLevel.FULL,
            amc=MetricLevel.FULL,
            pdcch=MetricLevel.FULL,
            buffer=MetricLevel.FULL,
            qos=MetricLevel.BASIC,
        ),
    )
    mgr = StatsManager(scheduler=MockScheduler(), config=cfg, buffer_provider=MockBufferManager())
    mgr.record_schedule_result(
        0,
        {"allocation": {1: list(range(12)), 2: list(range(8))}, "statistics": {}},
    )
    mgr.collect(0)

    files = mgr.export_all(locale="ru")
    assert len(files) == 3

    with open(tmp_path / "sim.csv", newline="", encoding="utf-8") as f:
        agg_rows = list(csv.DictReader(f, delimiter=";"))
    assert len(agg_rows) == 1
    assert agg_rows[0]["dl_transmitted_bits_sum_tti"] == "6000"
    assert agg_rows[0]["pdcch_cce_total_count"] == "40"
    assert agg_rows[0]["pdcch_cce_allocated_count"] == "10"
    assert agg_rows[0]["buf_occupancy_total_bytes"] == "900"
    assert "," in agg_rows[0]["dl_sinr_avg"]

    with open(tmp_path / "sim_detailed.csv", newline="", encoding="utf-8") as f:
        det_rows = {int(r["ue_id"]): r for r in csv.DictReader(f, delimiter=";")}
    assert det_rows[1]["rb_allocated"] == "12"
    assert det_rows[1]["cce_allocated"] == "4"
    assert det_rows[1]["cqi"] == "14"
    assert det_rows[1]["priority"] == "0,75"
    assert det_rows[1]["buffer_size_bytes"] == "600"
    assert det_rows[1]["bits_transmitted"] == "4000"
    assert det_rows[2]["cce_allocated"] == "6"

    with open(tmp_path / "sim_qos.csv", newline="", encoding="utf-8") as f:
        qos_rows = list(csv.DictReader(f, delimiter=";"))
    assert len(qos_rows) == 2
    assert qos_rows[0]["bits_transmitted"] == "4000"  # 500 bytes * 8 bits

    # JSON export
    json_cfg = StatisticsConfig(
        output_dir=str(tmp_path),
        file_prefix="sim_json",
        export_format="json",
        export_detailed_format="json",
        levels=cfg.levels,
    )
    mgr_json = StatsManager(scheduler=MockScheduler(), config=json_cfg, buffer_provider=MockBufferManager())
    mgr_json.collect(0)
    json_files = mgr_json.export_all()
    assert len(json_files) == 3
    assert json.loads((tmp_path / "sim_json.json").read_text(encoding="utf-8"))[0]["pdcch_cce_allocated_count"] == 10


def test_detailed_merge_preserves_nonzero_and_deduplicates_qos(tmp_path):
    class FirstCollector(BaseStatsCollector):
        def __init__(self):
            super().__init__("first")

        def collect_detailed(self, tti, level):
            return {
                1: {
                    "rb_allocated": 12,
                    "buffer_size_bytes": 0,
                    "throughput_bps": 4_000_000,
                }
            }

        def collect_custom_records(self, tti, level):
            return {
                "tti": tti,
                "qos_ue_metrics": {
                    "1": {"buffer_size": {1: 600}, "bytes_transmitted": {1: 500}},
                },
            }

    class SecondCollector(BaseStatsCollector):
        def __init__(self):
            super().__init__("second")

        def collect_detailed(self, tti, level):
            return {
                1: {
                    "rb_allocated": 0,
                    "buffer_size_bytes": 600,
                    "throughput_bps": 0,
                }
            }

        def collect_custom_records(self, tti, level):
            return {
                "tti": tti,
                "qos_ue_metrics": {
                    "1": {"buffer_size": {1: 600}, "bytes_transmitted": {1: 500}},
                },
            }

    mgr = StatsManager(
        config=StatisticsConfig(
            output_dir=str(tmp_path),
            file_prefix="dedup",
            auto_register_legacy=False,
        )
    )
    mgr.register_collector(FirstCollector(), level=MetricLevel.FULL)
    mgr.register_collector(SecondCollector(), level=MetricLevel.FULL)
    mgr.collect(0)

    det = mgr.get_detailed_history()
    assert len(det) == 1
    assert det[0]["ue_metrics"]["1"]["rb_allocated"] == 12
    assert det[0]["ue_metrics"]["1"]["buffer_size_bytes"] == 600
    assert det[0]["ue_metrics"]["1"]["throughput_bps"] == 4_000_000

    assert len(mgr.qos_history) == 1
    mgr.export_qos_csv(str(tmp_path / "dedup_qos.csv"), locale="ru")
    with open(tmp_path / "dedup_qos.csv", newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f, delimiter=";"))
    assert len(rows) == 1
    assert rows[0]["bits_transmitted"] == "4000"

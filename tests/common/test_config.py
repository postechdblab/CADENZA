"""
T-CFG-01~07 — CadenzaConfig tests.
"""
from __future__ import annotations

import pytest

from cadenza.common.config import (
    CadenzaConfig,
    CommonConfig,
    ExecutionConfig,
    LogicalConfig,
)
from cadenza.planner.physical.config import PhysicalConfig


# ── T-CFG-01 ──────────────────────────────────────────────────────────────────

def test_cfg_01_default_creates_all_sub_configs():
    cfg = CadenzaConfig.default()
    assert isinstance(cfg.common, CommonConfig)
    assert isinstance(cfg.logical, LogicalConfig)
    assert isinstance(cfg.physical, PhysicalConfig)
    assert isinstance(cfg.execution, ExecutionConfig)


# ── T-CFG-02 ──────────────────────────────────────────────────────────────────

def test_cfg_02_instances_are_independent():
    cfg_a = CadenzaConfig.default()
    cfg_b = CadenzaConfig.default()
    cfg_a.common.sample_size = 999
    assert cfg_b.common.sample_size == 100  # unchanged


def test_cfg_02_modifying_sub_config_does_not_affect_other_instance():
    cfg_a = CadenzaConfig.default()
    cfg_b = CadenzaConfig.default()
    cfg_a.execution.batch_size = 1
    assert cfg_b.execution.batch_size == 64


# ── T-CFG-03 ──────────────────────────────────────────────────────────────────

def test_cfg_03_summary_returns_non_empty_string():
    cfg = CadenzaConfig.default()
    s = cfg.summary()
    assert isinstance(s, str)
    assert len(s) > 0


def test_cfg_03_summary_contains_section_headers():
    cfg = CadenzaConfig.default()
    s = cfg.summary()
    assert "CommonConfig" in s
    assert "LogicalConfig" in s
    assert "ExecutionConfig" in s


# ── T-CFG-04 ──────────────────────────────────────────────────────────────────

def test_cfg_04_oracle_model_default_is_none():
    cfg = CommonConfig()
    assert cfg.oracle_model is None


def test_cfg_04_direct_exec_model_default_is_none():
    cfg = CommonConfig()
    assert cfg.direct_exec_model is None


# ── T-CFG-05 ──────────────────────────────────────────────────────────────────

def test_cfg_05_physical_config_accessible():
    cfg = CadenzaConfig.default()
    assert isinstance(cfg.physical, PhysicalConfig)
    assert cfg.physical.bo_n_trials == 5


def test_cfg_05_physical_config_quality_evaluator_default_none():
    cfg = CadenzaConfig.default()
    assert cfg.physical.quality_evaluator is None


# ── T-CFG-06 ──────────────────────────────────────────────────────────────────

def test_cfg_06_execution_batch_size_default():
    cfg = ExecutionConfig()
    assert cfg.batch_size == 64


def test_cfg_06_execution_batch_size_settable():
    cfg = ExecutionConfig(batch_size=128)
    assert cfg.batch_size == 128


# ── T-CFG-07 ──────────────────────────────────────────────────────────────────

def test_cfg_07_logical_b_log_default():
    cfg = LogicalConfig()
    assert cfg.b_log == 3
    assert cfg.b_ref == 2


def test_cfg_07_logical_planning_model_default_none():
    cfg = LogicalConfig()
    assert cfg.planning_model is None

"""Tests for the Raon offline inference example."""

import argparse
import importlib.util
import os
import sys
from contextlib import nullcontext
from pathlib import Path
from types import ModuleType
from unittest.mock import patch

import pytest

pytestmark = [pytest.mark.core_model, pytest.mark.cpu]

EXAMPLE = Path(__file__).parents[3] / "examples" / "offline_inference" / "raon" / "end2end.py"
SANITY_SCRIPT = EXAMPLE.with_name("sanity_axk1_local.sh")


def _load_example():
    vllm = ModuleType("vllm")
    vllm_utils = ModuleType("vllm.utils")
    argparse_utils = ModuleType("vllm.utils.argparse_utils")
    argparse_utils.FlexibleArgumentParser = argparse.ArgumentParser
    vllm_omni = ModuleType("vllm_omni")
    vllm_omni.AsyncOmni = nullcontext
    vllm_omni.Omni = nullcontext

    stubs = {
        "vllm": vllm,
        "vllm.utils": vllm_utils,
        "vllm.utils.argparse_utils": argparse_utils,
        "vllm_omni": vllm_omni,
    }
    spec = importlib.util.spec_from_file_location("raon_offline_end2end", EXAMPLE)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    with patch.dict(sys.modules, stubs), patch.dict(os.environ):
        sys.modules[spec.name] = module
        spec.loader.exec_module(module)
    return module


raon_offline_end2end = _load_example()


def test_axk1_sanity_disables_unsupported_mla_backend():
    script = SANITY_SCRIPT.read_text()

    export_offset = script.index("export VLLM_MLA_DISABLE=1")
    inference_offset = script.index('python "$SCRIPT_DIR/end2end.py"')

    assert export_offset < inference_offset


def test_model_cli_defaults_to_raon_9b(monkeypatch):
    monkeypatch.setattr(sys, "argv", ["end2end.py"])

    args = raon_offline_end2end.parse_args()
    model_name, _ = raon_offline_end2end._build_inputs(args)

    assert model_name == "KRAFTON/Raon-Speech-9B"


def test_model_cli_override_is_used_to_build_inputs(monkeypatch):
    local_model = "/models/A.X-K2-Raon-Speech-21B-A3B"
    monkeypatch.setattr(sys, "argv", ["end2end.py", "--model", local_model])

    args = raon_offline_end2end.parse_args()
    model_name, inputs = raon_offline_end2end._build_inputs(args)

    assert model_name == local_model
    assert len(inputs) == 1

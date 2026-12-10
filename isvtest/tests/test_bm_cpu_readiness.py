# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Tests for bare-metal CPU readiness probes."""

from pathlib import Path
from unittest.mock import Mock

import pytest
from paramiko import SSHException

from isvtest.validations import bm_cpu_readiness as readiness


@pytest.mark.parametrize(
    ("arch", "size", "names", "expected"),
    [
        ("x86_64", "4096", "", "on x86_64: 4096 bytes"),
        ("x86_64", "1024", "", "Expected 4096 bytes"),
        ("aarch64", "65536", "NVIDIA GB200", "on GB200: 65536 bytes"),
        ("aarch64", "4096", "NVIDIA GB200", "Expected 65536 bytes"),
        ("aarch64", "65536", "NVIDIA GB300", "on GB300: 65536 bytes"),
        ("aarch64", "4096", "NVIDIA GB300", "Expected 65536 bytes"),
        ("aarch64", "4096", "NVIDIA B300", "No page-size expectation"),
        ("aarch64", "16384", "", "No page-size expectation"),
    ],
)
def test_page_size(monkeypatch: pytest.MonkeyPatch, arch: str, size: str, names: str, expected: str) -> None:
    """Compare base page size only when a platform expectation is known."""
    outputs = [(0, size, ""), (0, arch, "")]
    if arch == "aarch64":
        outputs.append((0, names, "") if names else (127, "", "nvidia-smi unavailable"))
    probe = Mock(side_effect=outputs)
    monkeypatch.setattr(readiness, "run_ssh_command", probe)

    result = readiness.BmPageSizeCheck(config={"local": True}).execute()

    assert result["passed"]
    assert expected in result["output"]
    assert ("WARNING" in result["output"]) is expected.startswith("Expected ")
    assert probe.call_count == len(outputs)


@pytest.mark.parametrize("probe_error", [TimeoutError(), SSHException()])
def test_page_size_probe_exception(monkeypatch: pytest.MonkeyPatch, probe_error: Exception) -> None:
    """An interrupted read skips the advisory."""
    monkeypatch.setattr(readiness, "run_ssh_command", Mock(side_effect=probe_error))
    with pytest.raises(pytest.skip.Exception, match="page size unavailable"):
        readiness.BmPageSizeCheck(config={"local": True}).execute()


@pytest.mark.parametrize("size", ["", "0", "64 KiB", "4096\n65536"])
def test_page_size_unavailable(monkeypatch: pytest.MonkeyPatch, size: str) -> None:
    """Missing and malformed page-size values skip the advisory."""
    monkeypatch.setattr(readiness, "run_ssh_command", Mock(return_value=(0, size, "")))
    with pytest.raises(pytest.skip.Exception, match="page size unavailable"):
        readiness.BmPageSizeCheck(config={"local": True}).execute()


def test_host_unavailable(monkeypatch: pytest.MonkeyPatch) -> None:
    """A missing or unreachable provider target skips the advisory."""
    monkeypatch.setattr(readiness, "open_host_session", Mock(side_effect=SSHException("unreachable")))
    with pytest.raises(pytest.skip.Exception, match="host or SSH key unavailable"):
        readiness.BmCpuIdleStateCheck().execute()
    with pytest.raises(pytest.skip.Exception, match="SSH connection unavailable"):
        readiness.BmCpuIdleStateCheck(config={"step_output": {"public_ip": "test-host", "key_path": "key"}}).execute()


@pytest.fixture
def cpu_sysfs(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> Path:
    """Point the real shell probes at synthetic sysfs entries with a sparse online list."""
    for attr in ("_GOVERNORS", "_IDLE_STATES"):
        probe = getattr(readiness, attr).replace("/sys/devices/system/cpu", str(tmp_path))
        monkeypatch.setattr(readiness, attr, probe)
    (tmp_path / "online").write_text("0,2-3\n")
    return tmp_path


def _write_sysfs(root: Path, path: str, value: str) -> None:
    """Write a synthetic sysfs attribute."""
    attribute = root / path
    attribute.parent.mkdir(parents=True, exist_ok=True)
    attribute.write_text(f"{value}\n")


def test_cpu_governors(cpu_sysfs: Path) -> None:
    """Report mixed governors and missing online data, ignoring offline CPUs."""
    _write_sysfs(cpu_sysfs, "cpu0/cpufreq/scaling_governor", "performance")
    _write_sysfs(cpu_sysfs, "cpu1/cpufreq/scaling_governor", "powersave")
    _write_sysfs(cpu_sysfs, "cpu2/cpufreq/scaling_governor", "schedutil")

    result = readiness.BmCpuGovernorCheck(config={"local": True}).execute()

    assert result["passed"]
    assert result["output"].startswith(
        "WARNING: Review the CPU power policy for dedicated benchmarking (performance recommended). "
        "Current CPU governors are performance on 1 CPU(s), schedutil on 1 CPU(s)."
    )
    assert "unavailable on CPUs 3" in result["output"]
    assert "powersave" not in result["output"]


def test_disabled_and_missing_idle_states(cpu_sysfs: Path) -> None:
    """Check all online CPUs and aggregate disabled and missing states by name."""
    for cpu in (0, 1, 2, 3):
        _write_sysfs(cpu_sysfs, f"cpu{cpu}/cpuidle/state0/name", "C1")
        _write_sysfs(cpu_sysfs, f"cpu{cpu}/cpuidle/state0/disable", "0")
    for cpu in (1, 2, 3):
        _write_sysfs(cpu_sysfs, f"cpu{cpu}/cpuidle/state1/name", "C6")
        _write_sysfs(cpu_sysfs, f"cpu{cpu}/cpuidle/state1/disable", "1")

    result = readiness.BmCpuIdleStateCheck(config={"local": True, "expected_idle_states": ["C1", "C6"]}).execute()

    assert result["passed"]
    assert result["output"] == (
        "WARNING: CPU idle state C6 is disabled on CPUs 2,3. WARNING: Expected CPU idle state C6 is missing on CPUs 0."
    )


@pytest.mark.parametrize(
    "state_names",
    [
        pytest.param(("POLL", "C1E", "C6", "C10"), id="intel-idle"),
        pytest.param(("C1", "C2"), id="amd-acpi-idle"),
        pytest.param(("WFI",), id="arm-wfi"),
        pytest.param(("C1", "C3"), id="arm-acpi-lpi"),
    ],
)
def test_idle_state_flags_follow_linux_inventory(cpu_sysfs: Path, state_names: tuple[str, ...]) -> None:
    """Read every exposed flag and report disabled states by their Linux names."""
    for cpu in (0, 2, 3):
        for index, name in enumerate(state_names):
            _write_sysfs(cpu_sysfs, f"cpu{cpu}/cpuidle/state{index}/name", name)
            _write_sysfs(cpu_sysfs, f"cpu{cpu}/cpuidle/state{index}/disable", "0")

    check = readiness.BmCpuIdleStateCheck(config={"local": True})
    enabled = check.execute()

    assert enabled["passed"]
    assert enabled["output"] == (
        f"All {3 * len(state_names)} exposed CPU idle-state flags are enabled across 3 online CPUs."
    )

    for index in range(len(state_names)):
        _write_sysfs(cpu_sysfs, f"cpu2/cpuidle/state{index}/disable", "1")

    disabled = readiness.BmCpuIdleStateCheck(config={"local": True}).execute()

    assert disabled["passed"]
    for name in state_names:
        assert f"WARNING: CPU idle state {name} is disabled on CPUs 2." in disabled["output"]
    assert "are enabled across" not in disabled["output"]


def test_incomplete_idle_states(cpu_sysfs: Path) -> None:
    """Retain readable findings and distinguish incomplete coverage from enablement."""
    _write_sysfs(cpu_sysfs, "cpu0/cpuidle/state0/disable", "1")
    _write_sysfs(cpu_sysfs, "cpu2/cpuidle/state0/name", "C1")
    _write_sysfs(cpu_sysfs, "cpu2/cpuidle/state0/disable", "invalid")

    result = readiness.BmCpuIdleStateCheck(config={"local": True, "expected_idle_states": ["C1"]}).execute()

    assert result["passed"]
    assert "state0 is disabled on CPUs 0" in result["output"]
    assert "Incomplete CPU idle-state data on CPUs 0,2,3" in result["output"]
    assert "Expected CPU idle state C1 is missing" not in result["output"]


def test_idle_states_unavailable(cpu_sysfs: Path) -> None:
    """Skip when Linux exposes no idle-state data."""
    assert (cpu_sysfs / "online").is_file()
    with pytest.raises(pytest.skip.Exception, match="idle-state flags unavailable"):
        readiness.BmCpuIdleStateCheck(config={"local": True}).execute()

# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Read-only CPU and kernel readiness advisories for bare metal."""

from __future__ import annotations

import re
from abc import abstractmethod
from collections import Counter
from contextlib import closing
from typing import TYPE_CHECKING, ClassVar

import pytest
from paramiko import SSHException

from isvtest.core.nvidia import parse_gpu_names_csv
from isvtest.core.ssh import get_ssh_config, is_local_execution, open_host_session, run_ssh_command
from isvtest.core.validation import BaseValidation

if TYPE_CHECKING:
    from paramiko import SSHClient

    from isvtest.core.ssh import LocalExecutor


_CPU_SYSFS = r"""
root=/sys/devices/system/cpu
read -r online 2>/dev/null < "$root/online" || exit 1
printf '%s\n' "$online"
"""
_GOVERNORS = (
    _CPU_SYSFS
    + r"""
for cpu in "$root"/cpu[0-9]*; do
    [ -d "$cpu" ] || continue
    read -r governor 2>/dev/null < "$cpu/cpufreq/scaling_governor" || continue
    printf '%s\t%s\n' "${cpu##*/cpu}" "$governor"
done
"""
)
_IDLE_STATES = (
    _CPU_SYSFS
    + r"""
for cpu in "$root"/cpu[0-9]*; do
    for state in "$cpu"/cpuidle/state[0-9]*; do
        [ -d "$state" ] || continue
        read -r name 2>/dev/null < "$state/name" || name=
        read -r disabled 2>/dev/null < "$state/disable" || disabled=
        printf '%s\t%s\t%s\t%s\n' "${cpu##*/cpu}" "${state##*/}" "$name" "$disabled"
    done
done
"""
)
_PROBE_ERRORS = (OSError, SSHException, EOFError)


def _probe(ssh: SSHClient | LocalExecutor, command: str, timeout: int) -> str:
    """Read command output, or return empty text when the probe is unavailable."""
    try:
        code, stdout, _ = run_ssh_command(ssh, command, timeout=timeout)
    except _PROBE_ERRORS:
        return ""
    return stdout.strip("\r\n") if code == 0 else ""


def _cpu_snapshot(stdout: str) -> tuple[set[int], dict[int, list[str]], bool]:
    """Read online CPU IDs and collect their tab-delimited probe rows."""
    header, _, body = stdout.partition("\n")
    header = header.strip()
    if not re.fullmatch(r"[0-9]+(?:-[0-9]+)?(?:,[0-9]+(?:-[0-9]+)?)*", header):
        pytest.skip("Online CPU list unavailable")

    online: set[int] = set()
    for interval in header.split(","):
        start, separator, end = interval.partition("-")
        first_cpu = int(start)
        if separator:
            last_cpu = int(end)
            online.update(range(first_cpu, last_cpu + 1))
        else:
            online.add(first_cpu)
    if not online:
        pytest.skip("Online CPU list unavailable")

    rows: dict[int, list[str]] = {}
    malformed = False
    for line in body.splitlines():
        cpu, sep, value = line.partition("\t")
        if not sep:
            malformed = True
            continue
        try:
            cpu_id = int(cpu)
        except ValueError:
            malformed = True
            continue
        if cpu_id in online:
            rows.setdefault(cpu_id, []).append(value)
    return online, rows, malformed


def _format_cpu_ids(cpus: set[int]) -> str:
    """List individual CPU IDs in ascending order."""
    return ",".join(str(cpu) for cpu in sorted(cpus))


class _BareMetalHostAdvisory(BaseValidation):
    """Run an advisory against the host selected by the provider."""

    timeout: ClassVar[int] = 15

    def run(self) -> None:
        """Open the existing host session and skip if the target is unavailable."""
        ssh_config = get_ssh_config(self.config, self.config.get("inventory", {}))
        if not is_local_execution(self.config) and not (ssh_config["ssh_host"] and ssh_config["ssh_key_path"]):
            pytest.skip("Bare-metal host or SSH key unavailable")
        try:
            ssh = open_host_session(ssh_config, self.config, timeout=self.timeout)
        except _PROBE_ERRORS:
            pytest.skip("Bare-metal host SSH connection unavailable")

        with closing(ssh):
            self.check_host(ssh)

    @abstractmethod
    def check_host(self, ssh: SSHClient | LocalExecutor) -> None:
        """Read host telemetry and report a result."""


class BmCpuGovernorCheck(_BareMetalHostAdvisory):
    """Check governors across the online CPUs for benchmarking readiness."""

    description: ClassVar[str] = "Report CPU governor differences from the performance setting"

    def check_host(self, ssh: SSHClient | LocalExecutor) -> None:
        """Report governor counts and identify incomplete coverage."""
        online, rows, malformed = _cpu_snapshot(_probe(ssh, _GOVERNORS, self.timeout))
        governors = {
            cpu: values[0] for cpu, values in rows.items() if len(values) == 1 and re.fullmatch(r"\w+", values[0])
        }
        if not governors:
            pytest.skip("CPU governor data unavailable")

        counts = Counter(governors.values())
        observed = ", ".join(f"{name} on {count} CPU(s)" for name, count in sorted(counts.items()))
        if counts.keys() != {"performance"}:
            details = [
                f"WARNING: Review the CPU power policy for dedicated benchmarking (performance recommended). "
                f"Current CPU governors are {observed}."
            ]
        else:
            details = [f"Observed CPU governors: {observed}."]
        if missing := online - governors.keys():
            details.append(f"CPU governor data unavailable on CPUs {_format_cpu_ids(missing)}.")
        if malformed:
            details.append("CPU governor probe returned malformed data.")
        self.set_passed(" ".join(details))


class BmCpuIdleStateCheck(_BareMetalHostAdvisory):
    """Check every idle state exposed on every online logical CPU."""

    description: ClassVar[str] = "Report disabled or missing CPU idle states"

    def check_host(self, ssh: SSHClient | LocalExecutor) -> None:
        """Warn about disabled states and configured states absent from readable inventories."""
        expected = self.config.get("expected_idle_states", [])
        if not isinstance(expected, list):
            pytest.skip("expected_idle_states must be a list")

        for name in expected:
            if not isinstance(name, str):
                pytest.skip("expected_idle_states entries must be strings")
            if not name.strip():
                pytest.skip("expected_idle_states entries must contain a non-blank state name")

        online, rows, malformed = _cpu_snapshot(_probe(ssh, _IDLE_STATES, self.timeout))
        incomplete = online - rows.keys()
        disabled: dict[str, set[int]] = {}
        missing: dict[str, set[int]] = {}
        flags_read = 0
        for cpu, values in rows.items():
            names: set[str] = set()
            inventory_readable = True
            for value in values:
                fields = value.split("\t")
                if len(fields) != 3 or not re.fullmatch(r"state[0-9]+", fields[0]):
                    incomplete.add(cpu)
                    inventory_readable = False
                    continue
                state, name, flag = fields
                if name:
                    names.add(name)
                else:
                    incomplete.add(cpu)
                    inventory_readable = False
                if flag in {"0", "1"}:
                    flags_read += 1
                    if flag == "1":
                        disabled.setdefault(name or state, set()).add(cpu)
                else:
                    incomplete.add(cpu)
            if inventory_readable:
                for expected_name in expected:
                    if expected_name not in names:
                        missing.setdefault(expected_name, set()).add(cpu)

        if not flags_read and not missing:
            pytest.skip("CPU idle-state flags unavailable")

        details = []
        for name, cpus in sorted(disabled.items()):
            cpu_ids = _format_cpu_ids(cpus)
            details.append(f"WARNING: CPU idle state {name} is disabled on CPUs {cpu_ids}.")
        for name, cpus in sorted(missing.items()):
            cpu_ids = _format_cpu_ids(cpus)
            details.append(f"WARNING: Expected CPU idle state {name} is missing on CPUs {cpu_ids}.")
        if incomplete:
            incomplete_cpu_ids = _format_cpu_ids(incomplete)
            details.append(f"Incomplete CPU idle-state data on CPUs {incomplete_cpu_ids}.")
        if malformed:
            details.append("CPU idle-state probe returned malformed data.")
        if not details:
            details.append(
                f"All {flags_read} exposed CPU idle-state flags are enabled across {len(online)} online CPUs."
            )
        self.set_passed(" ".join(details))


class BmPageSizeCheck(_BareMetalHostAdvisory):
    """Check the Linux base page size against the host platform's expectation."""

    description: ClassVar[str] = "Report Linux base page size and platform-specific mismatches"

    def check_host(self, ssh: SSHClient | LocalExecutor) -> None:
        """Compare a valid host measurement against the x86-64 or GB200/GB300 value."""
        raw_size = _probe(ssh, "getconf PAGE_SIZE", self.timeout).strip()
        if not re.fullmatch(r"[1-9][0-9]{0,9}", raw_size):
            pytest.skip("Linux base page size unavailable or malformed")

        size = int(raw_size)
        arch = _probe(ssh, "uname -m", self.timeout).strip()
        platform = arch or "unknown architecture"
        expected = None
        if arch == "x86_64":
            expected = 4096
        elif arch == "aarch64":
            names = _probe(ssh, "nvidia-smi --query-gpu=name --format=csv,noheader", self.timeout)
            models = {
                match.group()
                for name in parse_gpu_names_csv(names)
                for match in re.finditer(r"\bGB(?:200|300)\b", name.upper())
            }
            if models:
                platform = "/".join(sorted(models))
                expected = 65536

        observed = f"Linux base page size on {platform}: {size} bytes."
        if expected is None:
            self.set_passed(f"{observed} No page-size expectation for this platform.")
        elif size != expected:
            self.set_passed(f"WARNING: {observed} Expected {expected} bytes.")
        else:
            self.set_passed(observed)

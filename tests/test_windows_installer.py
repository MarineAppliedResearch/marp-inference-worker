# test_windows_installer.py
# Created: 2026-12-09
# Author: Isaac Travers
#
# Checks the commands the Windows installer writes into its shortcuts (#92).
# The installer is not built or run here. These tests read `windows-installer.iss`
# the way Inno Setup does, then hand each shortcut's command line to the real
# PowerShell with a stand-in launcher, which is exactly what Windows does at login.
#
# What belongs here: anything about what the Windows installer puts on a machine.

# json writes the small files an installed worker is started from.
import json

# os.environ finds the Windows system directory Inno Setup calls {sys}.
import os

# subprocess runs PowerShell with a shortcut's command line, verbatim.
import subprocess

# sys says whether this machine has a PowerShell to run.
import sys

# venv makes the stand-in runtime the launcher starts.
import venv

# Path finds the script from this file.
from pathlib import Path

import pytest


# The installer script, two levels up from this file.
_SCRIPT = Path(__file__).resolve().parent.parent / "packaging" / "windows-installer.iss"

# The setup script the installer runs once its payload is unpacked.
_BOOTSTRAP = _SCRIPT.parent / "bootstrap-windows.ps1"


# _inno_fields()
# Splits one Inno Setup section line into its named parameters.
# Inputs: a line such as `Name: "x"; Parameters: "a ""b"" c"`.
# Output: a mapping of parameter name to its value, as Inno Setup reads it.
#
# Inno's own rule: a value may be wrapped in double quotes, and inside one a doubled
# quote stands for a single quote. Nothing else is an escape -- `&quot;` is copied
# into the shortcut as eight characters, which is the defect this file exists for.
def _inno_fields(line: str) -> dict[str, str]:

    fields: dict[str, str] = {}
    i = 0
    while i < len(line):
        # The name runs to the colon.
        colon = line.index(":", i)
        name = line[i:colon].strip()
        i = colon + 1
        while line[i] == " ":
            i += 1

        # A quoted value ends at a quote that is not doubled.
        if line[i] == '"':
            value = []
            i += 1
            while True:
                if line[i] == '"' and line[i + 1:i + 2] == '"':
                    value.append('"')
                    i += 2
                elif line[i] == '"':
                    i += 1
                    break
                else:
                    value.append(line[i])
                    i += 1
            fields[name] = "".join(value)
        else:
            end = line.find(";", i)
            end = len(line) if end < 0 else end
            fields[name] = line[i:end].strip()
            i = end

        # Past the separator to the next name.
        i = line.find(";", i)
        if i < 0:
            break
        i += 1

    return fields


# _launch_entries()
# Every shortcut and post-install command that starts the launcher.
# Inputs: none.
# Output: (section, fields) pairs, from [Icons] and [Run].
def _launch_entries() -> list[tuple[str, dict[str, str]]]:

    entries = []
    section = ""
    for raw in _SCRIPT.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if line.startswith("[") and line.endswith("]"):
            section = line
            continue
        if section in ("[Icons]", "[Run]") and line and not line.startswith(";"):
            fields = _inno_fields(line)
            if "launcher.ps1" in fields.get("Parameters", ""):
                entries.append((section, fields))
    return entries


# test_there_is_something_to_check()
# Verifies the parser found the shortcuts, so the tests below cannot pass on nothing.
# Inputs: none.
# Output: pytest pass/fail result.
def test_there_is_something_to_check() -> None:

    names = {fields.get("Name") for _section, fields in _launch_entries()}

    assert "{userstartup}\\MARP Inference Worker" in names
    assert "{group}\\MARP Worker" in names
    assert len(_launch_entries()) == 7


# test_every_shortcut_names_the_launcher_as_one_argument()
# Verifies each command line quotes the launcher's path with real quotes (#92).
# Inputs: none.
# Output: pytest pass/fail result.
#
# The installed Startup shortcut read `-File &quot;C:\...\launcher.ps1&quot;`, so
# PowerShell looked for a file whose name began `&quot;` and the worker never started
# after the 2026-12-08 restart.
@pytest.mark.parametrize("section, fields", _launch_entries(), ids=lambda v: v if isinstance(v, str) else v.get("Name", "run"))
def test_every_shortcut_names_the_launcher_as_one_argument(section, fields) -> None:

    parameters = fields["Parameters"]

    assert "&quot;" not in parameters
    assert '-File "{app}\\launcher.ps1"' in parameters


# test_powershell_finds_the_launcher_from_every_shortcut()
# Verifies, with the real PowerShell, that each shortcut's command reaches the launcher.
# Inputs: tmp_path, and each [Icons]/[Run] entry.
# Output: pytest pass/fail result.
#
# The string check above says what the text is; this says what Windows does with it.
# A stand-in launcher.ps1 records the arguments it was given, so the test also sees
# that `-Screen window` or `-Control stop` arrived as the launcher's own parameters.
@pytest.mark.skipif(sys.platform != "win32", reason="a Windows shortcut runs Windows PowerShell")
@pytest.mark.parametrize("section, fields", _launch_entries(), ids=lambda v: v if isinstance(v, str) else v.get("Name", "run"))
def test_powershell_finds_the_launcher_from_every_shortcut(tmp_path, section, fields) -> None:

    record = tmp_path / "launched.txt"
    (tmp_path / "launcher.ps1").write_text(
        "param([string]$Screen, [string]$Control)\n"
        f"Set-Content -LiteralPath '{record}' -Value \"screen=$Screen control=$Control\"\n",
        encoding="utf-8",
    )

    # The constants Inno Setup expands when it writes the shortcut.
    system = Path(os.environ.get("SystemRoot", r"C:\Windows")) / "System32"
    program = fields["Filename"].replace("{sys}", str(system))
    arguments = fields["Parameters"].replace("{app}", str(tmp_path))

    # One string, as a shortcut holds it: Windows splits it, not Python.
    completed = subprocess.run(f'"{program}" {arguments}', capture_output=True, text=True, timeout=60)

    assert record.is_file(), f"PowerShell never ran the launcher: {completed.stderr.strip()}"

    # What followed the path in the shortcut, e.g. `-Screen window`, as the launcher saw it.
    flag, value = fields["Parameters"].split('launcher.ps1" ', 1)[1].split()
    screen = value if flag == "-Screen" else ""
    control = value if flag == "-Control" else ""
    assert record.read_text(encoding="utf-8-sig").strip() == f"screen={screen} control={control}"


# _run_with_setup_functions()
# Runs PowerShell lines against functions lifted out of the setup script.
# Inputs: a working folder, the function names to lift, and the lines to run.
# Output: what the lines printed, stripped.
#
# PowerShell's own parser finds the functions, so the test runs the shipped code
# without running setup.
def _run_with_setup_functions(folder: Path, names: list[str], lines: str) -> str:

    wanted = ", ".join(f"'{name}'" for name in names)
    script = folder / "run.ps1"
    script.write_text(
        "$ErrorActionPreference = 'Stop'\n"
        "Set-StrictMode -Version Latest\n"
        f"$Ast = [Management.Automation.Language.Parser]::ParseFile('{_BOOTSTRAP}', [ref]$null, [ref]$null)\n"
        f"foreach ($Wanted in @({wanted})) {{\n"
        "$Found = $Ast.Find({ $args[0] -is [Management.Automation.Language.FunctionDefinitionAst] -and "
        "$args[0].Name -eq $Wanted }, $true)\n"
        "Invoke-Expression $Found.Extent.Text\n"
        "}\n"
        f"{lines}",
        encoding="utf-8-sig",
    )

    powershell = Path(os.environ.get("SystemRoot", r"C:\Windows")) / "System32/WindowsPowerShell/v1.0/powershell.exe"
    completed = subprocess.run(
        [str(powershell), "-NoProfile", "-ExecutionPolicy", "Bypass", "-File", str(script)],
        capture_output=True, text=True, timeout=60,
    )
    assert completed.returncode == 0, completed.stderr
    return completed.stdout.strip()


# _read_version_with_setup()
# Reads a file's version with the setup script's own Get-FileVersion.
# Inputs: a working folder, and the version text the file carries (None for no file).
# Output: what the function returned, as text; empty when it returned nothing.
def _read_version_with_setup(folder: Path, version_text: str | None) -> str:

    library = folder / "runtime.dll"
    build = ""
    if version_text is not None:
        source = f'[assembly: System.Reflection.AssemblyFileVersion("{version_text}")] public class Stub {{}}'
        build = f"Add-Type -TypeDefinition '{source}' -OutputAssembly '{library}' -OutputType Library -IgnoreWarnings\n"

    return _run_with_setup_functions(
        folder,
        ["Get-FileVersion"],
        f"{build}"
        f"$Version = Get-FileVersion '{library}'\n"
        "if ($Version) { \"$($Version.GetType().Name) $Version\" }\n",
    )


# test_setup_reads_a_version_whose_text_is_not_a_number()
# Verifies setup reads the runtime's version whatever words follow it.
# Inputs: tmp_path, the version text in the file, and the version expected back.
# Output: pytest pass/fail result.
#
# Visual C++ 14.13 carries "built by: VCTOOLSREL" after its number, and setup stopped
# at stage 2 of 8 on the machine that had it.
@pytest.mark.skipif(sys.platform != "win32", reason="the setup script runs in Windows PowerShell")
@pytest.mark.parametrize("version_text, expected", [
    ("14.13.26118.0 built by: VCTOOLSREL", "Version 14.13.26118.0"),
    ("14.44.35211.0", "Version 14.44.35211.0"),
    (None, ""),
])
def test_setup_reads_a_version_whose_text_is_not_a_number(tmp_path, version_text, expected) -> None:

    assert _read_version_with_setup(tmp_path, version_text) == expected


# test_setup_never_parses_a_version_from_its_text()
# Verifies no line of the setup script reads the free-form FileVersion text again.
# Inputs: none.
# Output: pytest pass/fail result.
def test_setup_never_parses_a_version_from_its_text() -> None:

    assert "VersionInfo.FileVersion" not in _BOOTSTRAP.read_text(encoding="utf-8")


# test_setup_asks_the_driver_when_nvidia_smi_cannot_say()
# Verifies setup only believes nvidia-smi's compute capability when it is a number.
# Inputs: tmp_path, what nvidia-smi prints, and the capability expected back.
# Output: pytest pass/fail result.
#
# Driver 457.85 prints a sentence about compute_cap, and a good card ran on the
# processor. Both readers are stand-ins, so no NVIDIA card is needed here.
@pytest.mark.skipif(sys.platform != "win32", reason="the setup script runs in Windows PowerShell")
@pytest.mark.parametrize("printed, expected", [
    ("8.9", "8.9"),
    ('Field "compute_cap" is not a valid field to query.', "7.5"),
    ("", "7.5"),
])
def test_setup_asks_the_driver_when_nvidia_smi_cannot_say(tmp_path, printed, expected) -> None:

    answer = _run_with_setup_functions(
        tmp_path,
        ["Get-ComputeCapability"],
        f"function nvidia-smi.exe {{ '{printed}' }}\n"
        "function Get-DriverCapability { '7.5' }\n"
        "Get-ComputeCapability\n",
    )

    assert answer == expected


# test_an_installed_worker_shows_its_own_watch_page()
# Verifies the launcher leaves the worker to serve the watch page it ships.
# Inputs: tmp_path.
# Output: pytest pass/fail result.
#
# The launcher pointed the window at the video player's own page, which draws the job
# number and nothing else. The worker's page, with the project, dive and line on it,
# was installed beside it and never opened. The real launcher runs here, against a
# stand-in worker that records which page it was told to use.
@pytest.mark.skipif(sys.platform != "win32", reason="the launcher is Windows PowerShell")
def test_an_installed_worker_shows_its_own_watch_page(tmp_path) -> None:

    # An install as setup leaves it: the launcher, its two settings files and a runtime.
    (tmp_path / "launcher.ps1").write_bytes((_SCRIPT.parent / "launcher-windows.ps1").read_bytes())
    (tmp_path / "active.json").write_text(json.dumps({"release": "test"}), encoding="utf-8")
    (tmp_path / "config.json").write_text(
        json.dumps({"coordinator_url": "https://marp.invalid", "api_port": 8010}), encoding="utf-8")
    venv.create(tmp_path / "versions" / "test" / "runtime", with_pip=False)

    # A stand-in for the worker's launcher module, found ahead of the real one.
    record = tmp_path / "page.txt"
    package = tmp_path / "stand-in" / "marp_inference_worker" / "installation"
    package.mkdir(parents=True)
    (package.parent / "__init__.py").write_text("", encoding="utf-8")
    (package / "__init__.py").write_text("", encoding="utf-8")
    (package / "launcher.py").write_text(
        "import os, pathlib\n"
        f"pathlib.Path({str(record)!r}).write_text(os.environ.get('MARP_PLAYER_HOST_DIR', 'its own'))\n",
        encoding="utf-8",
    )

    environment = {key: value for key, value in os.environ.items() if key != "MARP_PLAYER_HOST_DIR"}
    environment["PYTHONPATH"] = str(tmp_path / "stand-in")
    powershell = Path(os.environ.get("SystemRoot", r"C:\Windows")) / "System32/WindowsPowerShell/v1.0/powershell.exe"
    completed = subprocess.run(
        [str(powershell), "-NoProfile", "-ExecutionPolicy", "Bypass", "-File", str(tmp_path / "launcher.ps1")],
        capture_output=True, text=True, timeout=60, env=environment,
    )

    assert record.is_file(), completed.stderr
    assert record.read_text() == "its own"


# test_setup_uses_the_python_that_is_there()
# Verifies MARP is asked for Python only when there is none, whatever uv says.
# Inputs: tmp_path, and whether this install has a Python already.
# Output: pytest pass/fail result.
#
# uv can fail to make a shortcut to a Python it has already installed, and says so with a
# failing exit code. Setup took that for a missing Python, asked MARP, and stopped, which
# left a computer that had been working with its worker switched off. The real step runs
# here, with a uv that always fails and a MARP that hands over a Python when asked.
@pytest.mark.skipif(sys.platform != "win32", reason="setup is Windows PowerShell")
@pytest.mark.parametrize("installed", [True, False])
def test_setup_uses_the_python_that_is_there(tmp_path, installed) -> None:

    script = _BOOTSTRAP.read_text(encoding="utf-8-sig")
    step = script[script.index("Write-Stage 4 "):script.index("$Runtime = Join-Path $VersionRoot")]

    # Two versions, because the newer one sorts first as text and must still be chosen by number.
    root = tmp_path / "python"
    names = [f"cpython-3.12.{patch}-windows-x86_64-none" for patch in (9, 14)]
    for name in names if installed else []:
        (root / name).mkdir(parents=True)
        (root / name / "python.exe").write_bytes(b"")
    (tmp_path / "uv.cmd").write_text("@echo error: Failed to create the link 1>&2\n@exit /b 2\n", encoding="ascii")

    harness = tmp_path / "step.ps1"
    harness.write_text(f"""
Set-StrictMode -Version Latest
$ErrorActionPreference = 'Stop'
$env:UV_PYTHON_INSTALL_DIR = '{root}'
$DownloadRoot = '{tmp_path}\\downloads'
$Uv = '{tmp_path}\\uv.cmd'
function Write-Stage($Number, $Message) {{}}
function Read-Payload($Name) {{ Get-Content -LiteralPath '{_SCRIPT.parent}\\$Name'.Replace('$Name', $Name) -Raw | ConvertFrom-Json }}
function Get-FromMarp($Lock, $Destination) {{
    Write-Host "asked MARP for $($Lock.name)"
    New-Item -ItemType Directory -Force -Path (Split-Path -Parent $Destination), '{root}\\{names[1]}' | Out-Null
    Set-Content -LiteralPath '{root}\\{names[1]}\\python.exe' -Value ''
}}
{step}
Write-Host "using $ManagedPython"
""", encoding="utf-8-sig")
    powershell = Path(os.environ.get("SystemRoot", r"C:\Windows")) / "System32/WindowsPowerShell/v1.0/powershell.exe"
    completed = subprocess.run([str(powershell), "-NoProfile", "-ExecutionPolicy", "Bypass", "-File", str(harness)],
                               capture_output=True, text=True, timeout=60)

    assert completed.returncode == 0, completed.stdout + completed.stderr
    assert f"using {root}\\{names[1]}\\python.exe" in completed.stdout
    assert ("asked MARP for cpython-3.12" in completed.stdout) is not installed

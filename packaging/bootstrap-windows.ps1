[CmdletBinding()]
param(
    [Parameter(Mandatory)][string]$PayloadRoot,
    [Parameter(Mandatory)][string]$InstallRoot,
    [string]$CoordinatorUrl,
    [string]$ActivationCodeFile,
    [switch]$CheckOnly,
    [switch]$PrepareOnly,
    [switch]$GoBack
)

# bootstrap-windows.ps1
# Installs the MARP Inference Worker on a volunteer's computer.
#
# The installer is small and fetches what this particular machine needs, rather
# than carrying every runtime for every machine. What it fetches is decided
# here, from what the computer actually has: whether there is an NVIDIA GPU,
# what it can do, and whether the driver is new enough for the CUDA build that
# would serve it. A machine with no usable GPU installs the CPU runtime and
# works slowly rather than being refused (#38).
#
# Everything it downloads is pinned and hash-verified. Nothing asks the
# volunteer a question, and nothing requires Python, a browser, a CUDA toolkit
# or Visual Studio to be installed beforehand.
#
# -PrepareOnly is how an installed worker updates itself: it builds the new version
# beside the one that is running and stops there. The running worker, its settings and
# which version starts next are left alone; the launcher makes the switch.
#
# -GoBack is what the installer runs when setup did not finish, for whatever reason: it puts
# the worker that was here before back and starts it. It exits 3 when there was none.

$ErrorActionPreference = 'Stop'
Set-StrictMode -Version Latest
$ProgressPreference = 'SilentlyContinue'
$SetupLog = Join-Path $InstallRoot 'setup.log'
if ($PrepareOnly) { $SetupLog = Join-Path $InstallRoot 'state\logs\update.log' }
New-Item -ItemType Directory -Force -Path $InstallRoot, (Split-Path -Parent $SetupLog) | Out-Null
# Going back adds to the log of the setup that failed, rather than wiping the reason.
Start-Transcript -LiteralPath $SetupLog -Force -Append:$GoBack | Out-Null
trap {
    Write-Error ($_ | Out-String)
    try { Stop-Transcript | Out-Null } catch {}
    exit 1
}
# An update has no window to put a title on.
if (-not $PrepareOnly) { $Host.UI.RawUI.WindowTitle = 'MARP Inference Worker Setup' }
Write-Host '============================================================' -ForegroundColor Cyan
Write-Host '              MARP Inference Worker Setup' -ForegroundColor Cyan
Write-Host ' Marine Applied Research GPU volunteer worker installation' -ForegroundColor Cyan
Write-Host '============================================================' -ForegroundColor Cyan
$StateRoot = Join-Path $InstallRoot 'state'
$DownloadRoot = Join-Path $StateRoot 'setup-downloads'

function Write-Stage([int]$Number, [string]$Message) {
    Write-Host ''
    Write-Host "[$Number/8] $Message" -ForegroundColor Cyan
}

function Read-Payload([string]$Name) {
    Get-Content -LiteralPath (Join-Path $PayloadRoot $Name) -Raw | ConvertFrom-Json
}

function Get-Sha256([string]$Path) {
    (Get-FileHash -LiteralPath $Path -Algorithm SHA256).Hash.ToLowerInvariant()
}

# Get-FileVersion()
# Reads a file's version from its numeric fields, never from its version text.
# Inputs: a path. Output: a [version], or $null when the file is absent.
#
# The text is free-form: Visual C++ 14.13 reads "14.13.26118.0 built by:
# VCTOOLSREL", which [version] refuses, and that ended setup at stage 2.
function Get-FileVersion([string]$Path) {
    if (-not (Test-Path -LiteralPath $Path)) { return $null }
    $Info = (Get-Item -LiteralPath $Path).VersionInfo
    New-Object Version $Info.FileMajorPart, $Info.FileMinorPart, $Info.FileBuildPart, $Info.FilePrivatePart
}

# Assert-Download()
# Refuses a file that is not exactly what its lock says, wherever it came from.
# Inputs: the lock entry and the file's path. Output: none; it throws.
function Assert-Download($Lock, [string]$Path) {
    if ((Get-Item -LiteralPath $Path).Length -ne [int64]$Lock.size_bytes) { throw "$($Lock.name) download has the wrong size." }
    if ((Get-Sha256 $Path) -ne $Lock.sha256) { throw "$($Lock.name) download failed SHA-256 verification." }
}

# Get-FromMarp()
# Fetches MARP's own copy of a file, for when the site it comes from cannot be reached.
# Inputs: the lock entry and where to put it. Output: none; it throws when MARP has none.
#
# -k because a MARP server may use a certificate it made itself. What makes the file safe to
# use is the SHA-256 carried in this installer, not who sent it. A broken download carries on.
function Get-FromMarp($Lock, [string]$Destination) {
    if (-not $MarpUrl) { throw 'There is no MARP server to ask.' }
    New-Item -ItemType Directory -Force -Path (Split-Path -Parent $Destination) | Out-Null
    $Address = "$MarpUrl/worker-files/$($Lock.sha256)/$([uri]::EscapeDataString(($Lock.url -split '/')[-1]))"
    foreach ($Attempt in 1..4) {
        & curl.exe -k -f -L -s -S -C - --connect-timeout 30 -o $Destination $Address
        if ($LASTEXITCODE -eq 0) {
            try { Assert-Download $Lock $Destination; return } catch { Remove-Item -LiteralPath $Destination -Force }
        }
        Start-Sleep -Seconds (2 * $Attempt)
    }
    throw "MARP could not send $($Lock.name) either."
}

function Get-VerifiedArchive($Lock, [string]$Destination) {
    New-Item -ItemType Directory -Force -Path (Split-Path -Parent $Destination) | Out-Null
    try {
        Invoke-WebRequest -Uri $Lock.url -OutFile $Destination -UseBasicParsing
        Assert-Download $Lock $Destination
    } catch {
        Write-Host "$($Lock.name) could not be fetched from its own site ($($_.Exception.Message)); asking MARP for it."
        if (Test-Path -LiteralPath $Destination) { Remove-Item -LiteralPath $Destination -Force }
        Get-FromMarp $Lock $Destination
    }
}

# Get-PackagesFromMarp()
# Fetches the Python packages one or more parts of this install need, into one folder.
# Inputs: the names downloads.json files them under. Output: the folder.
function Get-PackagesFromMarp([string[]]$NeededBy) {
    $Folder = Join-Path $DownloadRoot 'packages'
    $Wanted = @((Read-Payload 'downloads.json').files | Where-Object { $_.kind -eq 'package' -and @($_.for | Where-Object { $NeededBy -contains $_ }).Count })
    $Done = 0
    foreach ($File in $Wanted) {
        $Done++
        $Path = Join-Path $Folder $File.name
        if ((Test-Path -LiteralPath $Path) -and (Get-Sha256 $Path) -eq $File.sha256) { continue }
        Write-Host "  $Done of $($Wanted.Count): $($File.name) ($([math]::Ceiling($File.size_bytes / 1MB)) MB)"
        Get-FromMarp $File $Path
    }
    $Folder
}

function Stop-InstalledProcesses {
    $InstallPrefix = [System.IO.Path]::GetFullPath($InstallRoot).TrimEnd('\') + '\'
    $Processes = Get-CimInstance Win32_Process -ErrorAction SilentlyContinue | Where-Object {
        $_.ExecutablePath -and $_.ExecutablePath.StartsWith($InstallPrefix, [System.StringComparison]::OrdinalIgnoreCase)
    }
    foreach ($Process in $Processes) {
        Stop-Process -Id $Process.ProcessId -Force -ErrorAction SilentlyContinue
    }
    if ($Processes) {
        Write-Host 'Stopped the installed MARP worker so it can be updated.'
        Start-Sleep -Milliseconds 500
    }
}

# What says which worker this computer runs, and as whom. Everything else setup writes is in
# the new version's own folder.
$BeforeRoot = Join-Path $StateRoot 'before-setup'
$WorkerFiles = @('active.json', 'config.json', 'launcher.ps1', 'state\worker-credential.dpapi', 'state\worker-identity.json',
    'state\activated-server.txt', 'state\coordinator-certificate.pem', 'state\coordinator-trust.pem')

# Save-InstalledWorker()
# Keeps a copy of those files, so a setup that does not finish can be undone.
# Inputs: none. Output: none. Does nothing on a computer with no worker yet.
function Save-InstalledWorker {
    if (Test-Path -LiteralPath $BeforeRoot) { Remove-Item -LiteralPath $BeforeRoot -Recurse -Force }
    if (-not (Test-Path -LiteralPath (Join-Path $InstallRoot 'active.json'))) { return }
    New-Item -ItemType Directory -Force -Path $BeforeRoot | Out-Null
    foreach ($File in $WorkerFiles) {
        $Path = Join-Path $InstallRoot $File
        if (Test-Path -LiteralPath $Path) { Copy-Item -LiteralPath $Path -Destination $BeforeRoot }
    }
}

# Restore-InstalledWorker()
# Puts the worker that was here before setup back, stopping whatever setup had started.
# Inputs: none. Output: $true when there is a worker to start, $false when there was none.
#
# The new version removes the old one once it answers. Setup can still fail after that, and
# then the new one is the only worker there is, so it is the one to start.
function Restore-InstalledWorker {
    if (-not (Test-Path -LiteralPath (Join-Path $BeforeRoot 'active.json'))) { return $false }
    $Before = (Get-Content -LiteralPath (Join-Path $BeforeRoot 'active.json') -Raw | ConvertFrom-Json).release
    if (Test-Path -LiteralPath (Join-Path $InstallRoot "versions\$Before\manifest.json")) {
        Stop-InstalledProcesses
        foreach ($File in $WorkerFiles) {
            $Path = Join-Path $InstallRoot $File
            $Kept = Join-Path $BeforeRoot (Split-Path -Leaf $File)
            if (Test-Path -LiteralPath $Kept) { Copy-Item -LiteralPath $Kept -Destination $Path -Force }
            elseif (Test-Path -LiteralPath $Path) { Remove-Item -LiteralPath $Path -Force }
        }
        Write-Host "Setup did not finish. Going back to version $Before."
    }
    Remove-Item -LiteralPath $BeforeRoot -Recurse -Force
    $true
}

# Start-InstalledWorker()
# Starts the version active.json names, the way the Startup shortcut does.
# Inputs: none. Output: the launcher's process. What it prints goes to the two startup logs.
function Start-InstalledWorker {
    $Launcher = Join-Path $InstallRoot 'launcher.ps1'
    Start-Process -FilePath "$env:SystemRoot\System32\WindowsPowerShell\v1.0\powershell.exe" `
        -ArgumentList "-NoProfile -WindowStyle Hidden -ExecutionPolicy Bypass -File `"$Launcher`" -Screen window" -PassThru `
        -RedirectStandardOutput (Join-Path $StateRoot 'worker-startup.stdout.log') `
        -RedirectStandardError (Join-Path $StateRoot 'worker-startup.stderr.log') -WindowStyle Hidden
}

if ($GoBack) {
    $Code = 3
    if (Restore-InstalledWorker) {
        Start-InstalledWorker | Out-Null
        Write-Host 'Started the worker again.'
        $Code = 0
    }
    Stop-Transcript | Out-Null
    exit $Code
}
# A copy left by a setup that was cut off by a restart is not this setup's to go back to.
if (-not $CheckOnly -and -not $PrepareOnly -and (Test-Path -LiteralPath $BeforeRoot)) { Remove-Item -LiteralPath $BeforeRoot -Recurse -Force }

# The variant table is all the check needs; the manifest is read later,
# because it is written by the build and only a real install requires it.
# Reading it here made -CheckOnly unreachable from anything except a built
# payload -- which defeats the point of checking before you commit to a
# download.
$RuntimeTable = Read-Payload 'runtime-variants.json'

# Get-DriverCapability()
# Asks the NVIDIA driver itself what the first GPU can do.
# Inputs: none. Output: text such as "7.5", or $null when the driver cannot say.
function Get-DriverCapability {
    try {
        Add-Type -Namespace Marp -Name NvCuda -MemberDefinition @'
[DllImport("nvcuda.dll")] public static extern int cuInit(uint flags);
[DllImport("nvcuda.dll")] public static extern int cuDeviceGet(out int device, int ordinal);
[DllImport("nvcuda.dll")] public static extern int cuDeviceGetAttribute(out int value, int attribute, int device);
'@
        $Device = 0; $Major = 0; $Minor = 0
        if ([Marp.NvCuda]::cuInit(0) -ne 0) { return $null }
        if ([Marp.NvCuda]::cuDeviceGet([ref]$Device, 0) -ne 0) { return $null }
        # 75 and 76 are the major and minor compute capability in NVIDIA's cuda.h.
        if ([Marp.NvCuda]::cuDeviceGetAttribute([ref]$Major, 75, $Device) -ne 0) { return $null }
        if ([Marp.NvCuda]::cuDeviceGetAttribute([ref]$Minor, 76, $Device) -ne 0) { return $null }
        return "$Major.$Minor"
    } catch {
        return $null
    }
}

# Get-ComputeCapability()
# Reads the first GPU's compute capability.
# Inputs: none. Output: text such as "7.5", or $null when nothing can say.
#
# An older nvidia-smi does not know the compute_cap field and prints a sentence
# in its place, so anything but a number is not an answer and the driver is asked.
function Get-ComputeCapability {
    $Text = "$(& nvidia-smi.exe --query-gpu=compute_cap --format=csv,noheader,nounits | Select-Object -First 1)".Trim()
    if ($Text -match '^\d+\.\d+$') { return $Text }
    return Get-DriverCapability
}

# Chooses the runtime from what this computer has.
#
# Three facts, read from the machine: is there an NVIDIA GPU, what capability
# does it report, and is the driver new enough for the CUDA build that would
# serve it. Anything failing all the CUDA variants gets the CPU one rather than
# a refusal -- a slow worker is worth more than no worker, and a volunteer who
# cannot install has no way to find out why.
function Select-Variant {

    $Variants = $RuntimeTable.variants
    $Cpu = $Variants | Where-Object { $_.name -eq 'cpu' } | Select-Object -First 1

    if (-not (Get-Command nvidia-smi.exe -ErrorAction SilentlyContinue)) {
        return @{ Variant = $Cpu; Reason = 'no NVIDIA driver is present' }
    }

    $CapabilityText = Get-ComputeCapability
    $DriverText = (& nvidia-smi.exe --query-gpu=driver_version --format=csv,noheader | Select-Object -First 1)
    if (-not $CapabilityText -or -not $DriverText) {
        return @{ Variant = $Cpu; Reason = 'the GPU did not report a usable capability' }
    }
    $CapabilityText = $CapabilityText.Trim()
    $DriverText = $DriverText.Trim()

    $Capability = 0.0
    $Driver = 0.0
    $Invariant = [Globalization.CultureInfo]::InvariantCulture
    $Number = [Globalization.NumberStyles]::Number
    [void][double]::TryParse($CapabilityText, $Number, $Invariant, [ref]$Capability)
    [void][double]::TryParse($DriverText, $Number, $Invariant, [ref]$Driver)
    Write-Host "This computer reports compute capability $CapabilityText and driver $DriverText."

    foreach ($Variant in $Variants) {
        if ($Variant.name -eq 'cpu') { continue }

        # A range rather than a membership test, deliberately. CUDA
        # minor-version compatibility runs a binary on later minor versions of
        # the same major family: an RTX 4080 SUPER reports 8.9, which is in no
        # arch list we ship, and runs on sm_86 kernels. Testing membership would
        # refuse a card that has been working for weeks.
        if ($Capability -lt [double]$Variant.minimum_compute_capability) { continue }
        if ($Variant.PSObject.Properties.Name -contains 'maximum_compute_capability' -and
            $Capability -gt [double]$Variant.maximum_compute_capability) { continue }

        # The driver check exists because of a failure that otherwise looks like
        # success: CUDA wheels newer than the driver install perfectly and then
        # cannot see the card at all, with cudaGetDeviceCount() returning
        # cudaErrorNotSupported. The worker reports healthy and never uses the
        # GPU. Recorded in .marp/handoff.md for a CUDA 13 runtime on a 573.13
        # driver.
        if ($Driver -lt [double]$Variant.minimum_driver_version) {
            Write-Host ("  $($Variant.name) wants driver $($Variant.minimum_driver_version) or newer.")
            continue
        }

        return @{ Variant = $Variant; Reason = "compute capability $CapabilityText, driver $DriverText" }
    }

    Write-Host ''
    Write-Host 'MARP cannot use this GPU, so work will run on the processor instead.' -ForegroundColor Yellow
    Write-Host 'Updating the NVIDIA driver from nvidia.com may let MARP use the GPU.' -ForegroundColor Yellow
    return @{ Variant = $Cpu; Reason = 'no CUDA runtime matches this GPU and driver' }
}

# -CheckOnly answers "will this work on my computer" in a couple of seconds.
#
# The alternative is a volunteer finding out twenty minutes and several
# gigabytes in, which is the position the Linux side fixed first. It reports
# what was found and what would be installed, then exits without touching
# anything -- no download, no install, no enrolment.
if ($CheckOnly) {
    Write-Host ''
    Write-Host 'Checking whether this computer can run MARP...' -ForegroundColor Cyan
    $Selection = Select-Variant
    $Variant = $Selection.Variant
    Write-Host ''
    Write-Host "MARP would install the $($Variant.name) runtime, because $($Selection.Reason)." -ForegroundColor Green
    if ($Variant.name -eq 'cpu') {
        Write-Host 'That runs on the processor: much slower than a graphics card, and still useful.'
        Write-Host 'A newer NVIDIA driver from nvidia.com may let MARP use a GPU instead.'
    } else {
        Write-Host "GPUs this runtime serves: $($Variant.architectures)"
        Write-Host "Oldest NVIDIA driver it needs: $($Variant.minimum_driver_version)"
    }

    # The runtime the volunteer already has decides whether setup will ask for
    # administrator approval, and that is worth knowing before they start.
    $Installed = Join-Path $env:SystemRoot 'System32\msvcp140.dll'
    $Required = [version](Read-Payload 'vcredist-windows-x64.lock.json').file_version
    $Present = Get-FileVersion $Installed
    if ($Present -and $Present -ge $Required) {
        Write-Host "Visual C++ runtime $Present is present; setup will not need administrator approval."
    } else {
        $Found = if ($Present) { "$Present" } else { 'none' }
        Write-Host "Visual C++ runtime found: $Found. Setup will install $Required and ask for administrator approval once." -ForegroundColor Yellow
    }

    Write-Host ''
    Write-Host 'Nothing was installed or downloaded. Run setup normally to install.'
    Stop-Transcript | Out-Null
    exit 0
}

if (-not $CoordinatorUrl -and -not $PrepareOnly) { throw 'A coordinator address is required to install.' }
# No activation code file is the normal case now: the worker joins the server openly (2026-12-24).

$BootstrapManifest = Read-Payload 'bootstrap-manifest.json'

Write-Stage 1 'Looking at what this computer has...'
$Selection = Select-Variant
$Variant = $Selection.Variant
if (-not $Variant) { throw 'No runtime could be selected for this computer.' }
$ComputeRuntime = $Variant.name
$RequirementsLock = $Variant.lock
# The table's version unless the variant carries its own, as cu118 must.
$TorchVersion = $RuntimeTable.torch_version
if ($Variant.PSObject.Properties.Name -contains 'torch_version') { $TorchVersion = $Variant.torch_version }
Write-Host "Selected the $ComputeRuntime runtime, because $($Selection.Reason)."
if ($ComputeRuntime -eq 'cpu') {
    Write-Host 'MARP will run on the processor. This is much slower than a GPU but still useful.'
}

# The MARP server, which has a copy of everything below for when its own site cannot be
# reached. An update is not told the address: the worker being updated has it.
$MarpUrl = $CoordinatorUrl
$ConfigPath = Join-Path $InstallRoot 'config.json'
if (-not $MarpUrl -and (Test-Path -LiteralPath $ConfigPath)) { $MarpUrl = (Get-Content -LiteralPath $ConfigPath -Raw | ConvertFrom-Json).coordinator_url }
$MarpUrl = "$MarpUrl".TrimEnd('/')

$ReleaseKey = "$($BootstrapManifest.version)-$ComputeRuntime"

# The version in use now, when there is one.
$ActiveRelease = $null
$ActivePath = Join-Path $InstallRoot 'active.json'
if (Test-Path -LiteralPath $ActivePath) { $ActiveRelease = (Get-Content -LiteralPath $ActivePath -Raw | ConvertFrom-Json).release }

if ($PrepareOnly) {
    if ($ActiveRelease -in @($ReleaseKey, "$ReleaseKey-again")) { throw "Version $ActiveRelease is the one running, so there is nothing to update." }
} else {
    # Installing the version that is already here builds a second copy of it, because the
    # first is what to go back to. The worker removes the one it does not run.
    if ($ActiveRelease -eq $ReleaseKey) { $ReleaseKey = "$ReleaseKey-again" }
    Save-InstalledWorker
    Stop-InstalledProcesses
    # An update waiting to be switched to would be started in place of what is installed here.
    $Waiting = Join-Path $StateRoot 'pending-update.json'
    if (Test-Path -LiteralPath $Waiting) { Remove-Item -LiteralPath $Waiting -Force }
}
$VersionRoot = Join-Path $InstallRoot "versions\$ReleaseKey"
if (Test-Path -LiteralPath $VersionRoot) { Remove-Item -LiteralPath $VersionRoot -Recurse -Force }
New-Item -ItemType Directory -Force -Path $VersionRoot, $StateRoot, $DownloadRoot | Out-Null

# The Visual C++ runtime, before anything imports torch, and only when what is
# already installed is too old.
#
# **Load-bearing rather than hygiene.** torch's DLLs link the MSVC runtime and
# will not load against an old one: a machine here carried 14.28 from 2020 and
# `import torch` failed outright with OSError WinError 1114 naming c10.dll. The
# error points at a torch DLL and says nothing about the runtime, so a volunteer
# hitting it reports a broken package.
#
# Installing it needs administrator rights, and nothing else in this installer
# does -- so it is checked first and elevation is asked for only when it is
# genuinely needed. Most current machines skip this in silence.
Write-Stage 2 'Checking the Microsoft Visual C++ runtime...'
$RedistributableLock = Read-Payload 'vcredist-windows-x64.lock.json'
$InstalledRuntime = Join-Path $env:SystemRoot 'System32\msvcp140.dll'
$RequiredVersion = [version]$RedistributableLock.file_version
$InstalledVersion = Get-FileVersion $InstalledRuntime
if ($InstalledVersion -and $InstalledVersion -ge $RequiredVersion) {
    Write-Host "Visual C++ runtime $InstalledVersion is already present."
} else {
    $Found = if ($InstalledVersion) { "$InstalledVersion" } else { 'none' }
    # An update runs with nobody watching, and must not put an approval prompt in front of them.
    if ($PrepareOnly) { throw "This version needs Visual C++ runtime $RequiredVersion and this computer has $Found. Run the MARP installer once to update it." }
    Write-Host "Visual C++ runtime found: $Found; installing $RequiredVersion (this asks for administrator approval)."
    $Redistributable = Join-Path $DownloadRoot 'vc_redist.x64.exe'
    Get-VerifiedArchive $RedistributableLock $Redistributable
    $Redistribution = Start-Process -FilePath $Redistributable `
        -ArgumentList '/install', '/quiet', '/norestart' -Verb RunAs -Wait -PassThru
    # 0 installed, 1638 a newer one is already there, 3010 installed and wants a
    # reboot. None is a failure; everything else is.
    if ($Redistribution.ExitCode -notin @(0, 1638, 3010)) {
        throw ("The Visual C++ runtime failed to install (exit code $($Redistribution.ExitCode)). " +
            'MARP cannot run without it.')
    }
}

Write-Stage 3 'Downloading the setup tools...'
$UvLock = Read-Payload 'uv-windows-x64.lock.json'
$UvArchive = Join-Path $DownloadRoot 'uv.zip'
Get-VerifiedArchive $UvLock $UvArchive
$UvRoot = Join-Path $DownloadRoot 'uv'
if (Test-Path -LiteralPath $UvRoot) { Remove-Item -LiteralPath $UvRoot -Recurse -Force }
# -Force as well as the removal above. A reinstall died here once -- "the file
# uv\uv.exe already exists" -- leaving a complete new version that was never
# switched to, because the bootstrap stops before it writes active.json.
#
# **That run was almost certainly not a real defect.** It was launched from an
# agent whose %LOCALAPPDATA% is junctioned into an MSIX LocalCache, so the same
# directory was reachable by two names and the removal and the extraction were
# not necessarily looking at the same path. A volunteer double-clicking the
# installer has no such layer. Kept anyway: an extraction that overwrites is
# correct regardless, since the archive is verified against its lock above, so
# whatever is already there is either identical or stale.
#
# An extraction that overwrites is correct whatever the cause: the archive is
# verified against its lock above, so whatever is already there is either
# identical or stale.
Expand-Archive -LiteralPath $UvArchive -DestinationPath $UvRoot -Force
$Uv = Join-Path $UvRoot 'uv.exe'

$env:UV_PYTHON_INSTALL_DIR = Join-Path $InstallRoot 'python'
$env:UV_CACHE_DIR = Join-Path $StateRoot 'uv-cache'
Write-Stage 4 'Installing Python...'

# Get-ManagedPython()
# Finds the newest Python 3.12 this install has.
# Inputs: none. Output: the path of its python.exe, or $null when there is none.
#
# Sorted by patch NUMBER rather than by name: as text, 3.12.9 comes after 3.12.14. Collected
# and then indexed, because ending the pipeline with `Select-Object -First 1` puts
# `PS>TerminatingError(): "The pipeline has been stopped."` in the log of an install that is
# working fine, and a volunteer saw it.
function Get-ManagedPython {
    $Found = @(
        Get-ChildItem -LiteralPath $env:UV_PYTHON_INSTALL_DIR -Directory -ErrorAction SilentlyContinue |
            Where-Object { $_.Name -match '^cpython-3\.12\.(\d+)-windows-x86_64-none$' } |
            ForEach-Object {
                [PSCustomObject]@{
                    Patch = [int]$Matches[1]
                    Path  = Join-Path $_.FullName 'python.exe'
                }
            } |
            Where-Object { Test-Path -LiteralPath $_.Path } |
            Sort-Object Patch -Descending
    )
    if ($Found.Count) { $Found[0].Path } else { $null }
}

# Whether there is a Python afterwards is what counts, never uv's exit code: with one already
# installed it can fail to make a shortcut to it (os error 448) and say so with a failure.
$PreviousErrorPreference = $ErrorActionPreference
$ErrorActionPreference = 'Continue'
& $Uv python install 3.12 2>$null | Out-Null
$ErrorActionPreference = $PreviousErrorPreference
$ManagedPython = Get-ManagedPython
if (-not $ManagedPython) {
    Write-Host 'Python could not be fetched from its own site; asking MARP for it.'
    $PythonFile = @((Read-Payload 'downloads.json').files | Where-Object { $_.kind -eq 'python' -and $_.for -contains 'windows' })[0]
    # Laid out as the site is, because uv looks for it at the same place beneath the mirror.
    $Mirror = Join-Path $DownloadRoot 'python-mirror'
    Get-FromMarp $PythonFile (Join-Path $Mirror "$(($PythonFile.url -split '/')[-2])\$($PythonFile.name)")
    $ErrorActionPreference = 'Continue'
    & $Uv python install 3.12 --mirror ([uri]$Mirror).AbsoluteUri 2>$null | Out-Null
    $ErrorActionPreference = $PreviousErrorPreference
    Remove-Item -LiteralPath $Mirror -Recurse -Force
    $ManagedPython = Get-ManagedPython
}
if (-not $ManagedPython) { throw 'Python 3.12 installation failed.' }
$Runtime = Join-Path $VersionRoot 'runtime'
& $ManagedPython -m venv --without-pip $Runtime
if ($LASTEXITCODE -ne 0) { throw 'Worker runtime creation failed.' }
$Python = Join-Path $Runtime 'Scripts\python.exe'

Write-Stage 5 "Installing the $ComputeRuntime runtime. This is the longest step..."
# cython-bbox has no Windows wheel on PyPI and needs a C compiler to build,
# which a volunteer's machine must never need. It was compiled at build time and
# travels in the payload.
$Wheel = Get-ChildItem -LiteralPath (Join-Path $PayloadRoot 'wheels') -Filter 'cython_bbox-*.whl' | Select-Object -First 1
if (-not $Wheel) { throw 'The prebuilt ByteTrack dependency is missing.' }
& $Uv pip install --python $Python --no-deps $Wheel.FullName
if ($LASTEXITCODE -ne 0) { throw 'ByteTrack dependency installation failed.' }
# --torch-backend, never --index-url: the latter replaces PyPI outright, so
# the PyTorch index becomes the only source and every ordinary dependency
# vanishes. A real install died on "altgraph was not found in the package
# registry" for exactly that reason.
# PyTorch is most of what is on disk. Versions with the same one share its files with
# the download cache, so it is kept there -- until this version needs a different one,
# when the old copy would only sit there for good.
$ActiveManifest = if ($ActiveRelease) { Join-Path $InstallRoot "versions\$ActiveRelease\manifest.json" }
if ($ActiveManifest -and (Test-Path -LiteralPath $ActiveManifest)) {
    $Installed = Get-Content -LiteralPath $ActiveManifest -Raw | ConvertFrom-Json
    if ($Installed.torch_version -ne $TorchVersion -or $Installed.compute_runtime -ne $ComputeRuntime) {
        & $Uv cache clean torch torchvision
    }
}
& $Uv pip sync --python $Python (Join-Path $PayloadRoot $RequirementsLock) --torch-backend $Variant.torch_backend
if ($LASTEXITCODE -ne 0) {
    Write-Host 'The packages could not all be fetched from their own sites; asking MARP for them.'
    $Packages = Get-PackagesFromMarp @('windows', "windows-$ComputeRuntime")
    & $Uv pip sync --python $Python (Join-Path $PayloadRoot $RequirementsLock) --no-index --find-links $Packages
    if ($LASTEXITCODE -ne 0) { throw "Installing the $ComputeRuntime runtime failed." }
}

$SourceRoot = Join-Path $VersionRoot 'source'
Write-Stage 6 'Installing the MARP worker and video display...'
Expand-Archive -LiteralPath (Join-Path $PayloadRoot 'worker-source.zip') -DestinationPath $SourceRoot -Force
& $Uv pip install --python $Python --no-deps --editable $SourceRoot
if ($LASTEXITCODE -ne 0) {
    # Building it needs setuptools, which is a download too.
    $Packages = Get-PackagesFromMarp @('windows')
    & $Uv pip install --python $Python --no-deps --no-index --find-links $Packages --editable $SourceRoot
    if ($LASTEXITCODE -ne 0) { throw 'MARP worker installation failed.' }
}
# Installed now, and gigabytes that nothing reads again.
$PackageFolder = Join-Path $DownloadRoot 'packages'
if (Test-Path -LiteralPath $PackageFolder) { Remove-Item -LiteralPath $PackageFolder -Recurse -Force }

Copy-Item -LiteralPath (Join-Path $PayloadRoot 'player') -Destination $VersionRoot -Recurse -Force
$ChromeLock = Read-Payload 'chromium-windows-x64.lock.json'
$ChromeArchive = Join-Path $DownloadRoot 'chromium.zip'
$ChromeDestination = New-Item -ItemType Directory -Force -Path (Join-Path $VersionRoot 'chromium')
# Which download each version's browser came from, so the next version can tell it is the
# same one and share the files rather than fetch 350 MB again.
$ChromeSource = Get-ChildItem -LiteralPath (Join-Path $InstallRoot 'versions') -Directory |
    Where-Object { $_.FullName -ne $VersionRoot } |
    ForEach-Object { Join-Path $_.FullName 'chromium' } |
    Where-Object {
        $Mark = Join-Path $_ 'marp-source.txt'
        (Test-Path -LiteralPath $Mark) -and (Get-Content -LiteralPath $Mark -Raw).Trim() -eq $ChromeLock.sha256
    } | Select-Object -First 1
if ($ChromeSource) {
    Write-Host 'The video display is unchanged, so its files are shared with the version before.'
    foreach ($File in Get-ChildItem -LiteralPath $ChromeSource -Recurse -File -Force) {
        $Shared = Join-Path $ChromeDestination $File.FullName.Substring($ChromeSource.Length + 1)
        New-Item -ItemType Directory -Force -Path (Split-Path -Parent $Shared) | Out-Null
        New-Item -ItemType HardLink -Path $Shared -Target $File.FullName | Out-Null
    }
} else {
    Get-VerifiedArchive $ChromeLock $ChromeArchive
    $ChromeExtract = Join-Path $DownloadRoot 'chromium'
    if (Test-Path -LiteralPath $ChromeExtract) { Remove-Item -LiteralPath $ChromeExtract -Recurse -Force }
    Expand-Archive -LiteralPath $ChromeArchive -DestinationPath $ChromeExtract -Force
    Copy-Item -Path (Join-Path $ChromeExtract 'chrome-win\*') -Destination $ChromeDestination -Recurse -Force
    Remove-Item -LiteralPath $ChromeExtract -Recurse -Force
    Set-Content -LiteralPath (Join-Path $ChromeDestination 'marp-source.txt') -Value $ChromeLock.sha256 -Encoding ascii
}

# Chromium's subprocesses use Windows AppContainers. Grant those built-in
# identities read and execute on the packaged browser only.
foreach ($Sid in @('*S-1-15-2-1', '*S-1-15-2-2')) {
    & icacls.exe $ChromeDestination /grant:r "${Sid}:(OI)(CI)RX" /T /C | Out-Null
    if ($LASTEXITCODE -ne 0) { throw 'Failed to grant the Chromium sandbox access to the video display.' }
}

@{
    version = $BootstrapManifest.version
    platform = 'windows'
    architecture = 'x86_64'
    compute_runtime = $ComputeRuntime
    torch_version = $TorchVersion
    entrypoint = 'runtime/Scripts/marp-worker.exe'
    # The commit this build came from, carried through from the payload so the
    # INSTALLED worker can name it. Without this an installed worker has no
    # .git to ask and reports its package version instead, so every run of
    # every 0.1.8 build records the same `train_script_commit` and the column
    # cannot distinguish two builds of one version (#268).
    worker_commit = $BootstrapManifest.worker_commit
} | ConvertTo-Json | Set-Content -LiteralPath (Join-Path $VersionRoot 'manifest.json') -Encoding utf8

Copy-Item -LiteralPath (Join-Path $PayloadRoot 'launcher-windows.ps1') -Destination (Join-Path $InstallRoot 'launcher.ps1') -Force

# An update ends here: the version is ready, and the running worker switches to it when
# its jobs are done. Written last, so its presence means everything above succeeded.
if ($PrepareOnly) {
    Remove-Item -LiteralPath $UvArchive, $ChromeArchive -Force -ErrorAction SilentlyContinue
    @{ release = $ReleaseKey } | ConvertTo-Json |
        Set-Content -LiteralPath (Join-Path $StateRoot 'prepared-update.json') -Encoding utf8
    Write-Host "Version $ReleaseKey is ready."
    Stop-Transcript | Out-Null
    exit 0
}

# CUDA being visible is weaker than CUDA being usable. A wheel built without
# this GPU's kernels reports a healthy device and fails on the first job, so a
# real kernel is launched and synchronized before the machine is called ready.
# The CPU variant has nothing to prove here and skips it. Checked before the switch:
# once the new version answers it removes the old one, and there is no going back.
if ($ComputeRuntime -ne 'cpu') {
    & $Python -c "import torch; x = torch.ones(1, device='cuda'); assert x.item() == 1; torch.cuda.synchronize()"
    if ($LASTEXITCODE -ne 0) {
        throw "$ComputeRuntime installed, but this computer cannot execute CUDA work with it."
    }
}

@{ coordinator_url = $CoordinatorUrl.TrimEnd('/'); screen = 'window'; api_port = 8010 } |
    ConvertTo-Json | Set-Content -LiteralPath (Join-Path $InstallRoot 'config.json') -Encoding utf8
@{ release = $ReleaseKey } | ConvertTo-Json |
    Set-Content -LiteralPath (Join-Path $InstallRoot 'active.json') -Encoding utf8

# Both halves of the worker must agree where the credential lives.
#
# `marp-worker-activate` defaults to the per-user application directory while
# the job loop defaults to `data/worker` relative to its working directory. An
# installer setting neither activates successfully, writes the credential where
# the worker will not look, and then fails with "this worker is not activated"
# -- which reads as a credential problem, is a path problem, and consumes the
# volunteer's single-use enrolment on the way past.
$env:MARP_COORDINATOR_URL = $CoordinatorUrl
$env:MARP_WORKER_STATE_DIR = $StateRoot

Write-Stage 7 'Connecting this computer to MARP...'
$CredentialPath = Join-Path $StateRoot 'worker-credential.dpapi'
$IdentityPath = Join-Path $StateRoot 'worker-identity.json'
# Joins the server unless this computer already has a credential for that same
# server; a different server than before means joining again. A server that is
# not reachable now does not fail setup: the worker joins by itself when it starts.
$ActivateArguments = @('-m', 'marp_inference_worker.worker_main', '--activate',
    '--coordinator-url', $CoordinatorUrl, '--state-dir', $StateRoot)
if ($ActivationCodeFile -and (Test-Path -LiteralPath $ActivationCodeFile)) {
    $ActivateArguments += @('--activate-code-file', $ActivationCodeFile)
}
# Stderr from Python must not end setup under 'Stop'; the exit code is the answer.
$Previous = $ErrorActionPreference
$ErrorActionPreference = 'Continue'
try { & $Python @ActivateArguments } finally { $ErrorActionPreference = $Previous }
if ($LASTEXITCODE -ne 0) {
    Write-Host "Could not reach $CoordinatorUrl to join it now; the worker will join when it starts." -ForegroundColor Yellow
}

# Say what enrolling produced, rather than leaving a silent stage.
#
# This printed nothing at all on a successful enrolment, so the transcript of a
# machine that enrolled correctly was indistinguishable from one that had not.
# A volunteer sending us their setup.log had nothing in it to read, and neither
# did we.
if (Test-Path -LiteralPath $IdentityPath) {
    try {
        $Identity = Get-Content -LiteralPath $IdentityPath -Raw | ConvertFrom-Json
        Write-Host "This computer is enrolled with MARP as worker $($Identity.worker_id)."
    } catch {
        Write-Host 'This computer is enrolled with MARP.'
    }
} else {
    throw 'Enrolment reported success but wrote no worker identity.'
}

Write-Stage 8 'Starting the worker and checking it answers...'
$StartupError = Join-Path $StateRoot 'worker-startup.stderr.log'
$WorkerProcess = Start-InstalledWorker
# Test-PortOpen()
# True when something is accepting TCP connections on a local port.
# Inputs: the port number, and how long to wait for the connection.
# Output: $true if the port accepted a connection, $false otherwise.
#
# This exists to keep the wait below quiet. Invoke-RestMethod against a port
# nothing is listening on raises a TERMINATING error, and `catch` does not keep
# that out of the transcript -- Start-Transcript records it as
# `PS>TerminatingError(Invoke-RestMethod)` whether or not it was handled. A
# volunteer on a Blackwell laptop read three of those directly above "installed
# and ready" and could not tell whether their machine had worked. A socket
# connect that fails writes nothing anywhere, so the worker's ordinary startup
# time stops looking like three errors.
function Test-PortOpen {
    param([int]$Port, [int]$TimeoutMs = 500)
    $Client = New-Object System.Net.Sockets.TcpClient
    try {
        return $Client.ConnectAsync('127.0.0.1', $Port).Wait($TimeoutMs)
    } catch {
        return $false
    } finally {
        $Client.Close()
    }
}

# Wait for the worker to answer, quietly, and say how long it took.
#
# The worker has to import torch before it binds its port, which takes tens of
# seconds on a cold filesystem cache. That is normal, so it is announced rather
# than left as an unexplained pause -- and the port is checked before any HTTP
# call is made, so the normal case adds nothing alarming to the transcript.
Write-Host 'Waiting for the worker to start. It loads PyTorch first, which takes a moment.'
$Healthy = $false
$Waited = 0
$Deadline = 180
while ($Waited -lt $Deadline) {
    if ($WorkerProcess.HasExited) { break }
    if (Test-PortOpen -Port 8010) {
        try {
            $Health = Invoke-RestMethod -Uri 'http://127.0.0.1:8010/health' -TimeoutSec 5 -ErrorAction Stop
            $Status = Invoke-RestMethod -Uri 'http://127.0.0.1:8010/status' -TimeoutSec 5 -ErrorAction Stop
            if ($Health.status -eq 'ok' -and $Status.capabilities -and $Status.enrolled) { $Healthy = $true; break }
        } catch {
            # The port is open but the app is not serving yet. Rare and brief.
        }
    }
    Start-Sleep -Seconds 2
    $Waited += 2
}
if ($Healthy) { Write-Host "The worker answered after about $Waited seconds." }
if (-not $Healthy) {
    if (Test-Path -LiteralPath $StartupError) {
        Write-Host 'Worker startup error:' -ForegroundColor Red
        Get-Content -LiteralPath $StartupError | Write-Host
    }
    if (Get-Process -Id $WorkerProcess.Id -ErrorAction SilentlyContinue) {
        Stop-Process -Id $WorkerProcess.Id -Force -ErrorAction SilentlyContinue
    }
    throw ("The worker installed but never answered in $Deadline seconds, so MARP cannot " +
        'confirm it is working. Nothing here is a half-install: run setup again, and if it ' +
        "fails the same way send us $SetupLog.")
}

Remove-Item -LiteralPath $UvArchive, $ChromeArchive -Force -ErrorAction SilentlyContinue
if (Test-Path -LiteralPath $BeforeRoot) { Remove-Item -LiteralPath $BeforeRoot -Recurse -Force }
Write-Host ''
# The banner names what was actually checked.
#
# "installed and ready" on its own is a claim with nothing behind it -- the same
# sentence whether the worker enrolled or not. Naming the worker and the runtime
# makes it a report rather than an assurance.
$Ready = "MARP Inference Worker is installed and running ($ComputeRuntime)"
if ($Status -and $Status.worker_id) { $Ready += ", enrolled as worker $($Status.worker_id)" }
Write-Host "$Ready." -ForegroundColor Green
if ($ComputeRuntime -ne 'cpu') {
    # Precisely what was proven, and no more. A kernel allocated, executed and
    # synchronized on this GPU is what separates "torch imported" from "this
    # card can run our work" -- it is the check that catches a wheel built
    # without this GPU's kernels. It is still one allocation: it does not
    # demonstrate a full job, sustained load or behaviour under memory
    # pressure, so it is not worded as though it did.
    Write-Host 'A CUDA kernel ran on its graphics card, so PyTorch works here.' -ForegroundColor Green
}
Stop-Transcript | Out-Null

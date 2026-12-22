# WSL and Docker diagnosis (Windows host)

Read-only diagnosis, 2026-12-22, Windows 10 Pro 19045.6466, non-elevated shell. Nothing was
changed, installed, or rebooted. The Linux refit (`Dockerfile.research`, `.github/workflows/refit.yml`)
needs a working Docker engine; this note records why it was not available here and what the
owner must do by hand.

## What was observed

| Check | Result |
|---|---|
| `wsl --status`, `wsl -l -v` | Work. Default distro `docker-desktop` (v2, Running). `CognateG` and `CognatePilot` are Stopped. |
| `wsl -e echo hi`, `wsl -d docker-desktop -e ...` | Work (exit 0). |
| `wsl -d CognateG -e echo ok` | **Fails**: `Failed to attach disk '\\?\G:\arjuncodess\cognate\runtime\linux\CognateG\ext4.vhdx' to WSL2: ... I/O device error. Error code: Wsl/Service/CreateInstance/MountDisk/0x8007045d`. |
| `wsl --version` | WSL 3.0.5.0, kernel 6.18.58.1-1, Windows 10.0.19045.6466. |
| `.wslconfig` | Custom `kernel=` and `kernelModules=` under `%LOCALAPPDATA%\Temp\mints-wsl-kernel\...` (files exist at the time of the check, but live in Temp). `memory=8GB`, `swap=0`. |
| Services | `WslService` Running (Automatic), `vmcompute` Running, `hns` Running, `LxssManager` Stopped (Manual, normal on WSL 2), `com.docker.service` Stopped (Manual, normal). |
| Hypervisor | `Win32_ComputerSystem.HypervisorPresent = True`. |
| Windows optional features | **Could not be read**: `Get-WindowsOptionalFeature` returns "requires elevation" in this shell. WSL 2 clearly runs, so the Microsoft-Windows-Subsystem-Linux and VirtualMachinePlatform features are effectively on; confirm in an elevated shell (step 5). |
| Token | Not elevated. `BUILTIN\Administrators` is "deny only" (filtered token). `docker-users` is present. |
| Docker CLI | `docker version` once returned a full Client and Server (Docker Desktop 4.80.0, Engine 29.6.1). A few minutes later the same command failed: `open //./pipe/dockerDesktopLinuxEngine: The system cannot find the file specified`. At that point no `Docker Desktop` or `com.docker.backend` process existed. |
| C: free space | **0 bytes** at the start of the check (several reads over 15 s), later 8.9 GB. It was fluctuating while other work ran. |
| G: | Volume is listed but has 0 GB free and `Test-Path G:\` is False. |
| Docker Desktop VM log (`%LOCALAPPDATA%\Docker\log\vm\init.log`, 2026-12-22 16:59 UTC = 22:29 local) | Repeated `input/output error` writing to `/var/lib/docker/...` (container config, `local-kv.db`, overlayfs). Docker's last API activity (`monitor.log`) is 22:30:26 local. |
| `docker_data.vhdx` | `%LOCALAPPDATA%\Docker\wsl\disk\docker_data.vhdx`, 8.26 GB, on C:. `ext4.vhdx` for `docker-desktop` is on C: too. |

## Findings

**1. Docker engine unreachable (reproduced).** The engine pipe
`\\.\pipe\dockerDesktopLinuxEngine` exists only while the Docker Desktop app (`Docker Desktop.exe`,
`com.docker.backend.exe`) is running. When checked, neither process was running, so the pipe was
gone. That is "Docker Desktop is not started", not a missing install: the CLI, context
(`desktop-linux`), WSL distro and vhdx are all intact, and the engine answered earlier in the same
session.

**Likely cause of the stop (inference, not proven).** Docker's own VM log shows disk write
`input/output error` at 22:29 local, and C: (which holds both Docker vhdx files and `%TEMP%`)
reported 0 bytes free around then. When the host volume cannot grow a dynamic VHDX, the guest
filesystem gets I/O errors and Docker Desktop stops or enters an error state. The timing fits;
there is no log line that says "host disk full" explicitly.

**2. `E_ACCESSDENIED` from WSL (not reproduced).** In this shell every WSL command that was tried
succeeded or failed with a different error. I therefore cannot confirm the cause. Candidate causes
that match the evidence, most likely first:

1. The caller runs in a restricted or sandboxed process. A filtered token (Administrators
   "deny only"), an AppContainer, or a job object with a restricted token can launch `wsl.exe`
   but not talk to `WslService`/HCS, which returns `0x80070005` (`E_ACCESSDENIED`). The tool that
   produced the failure may be running in a different security context from this shell.
2. Registered distros whose disks are unreachable. `CognateG` lives on `G:\...`, a volume with
   0 GB free and no usable root (`Test-Path G:\` is False). It fails with `0x8007045d`
   (I/O device error), not access denied, but any command that enumerates or starts all distros
   can surface a failure like this.
3. The custom kernel in `.wslconfig` points into `%TEMP%`. If Temp is cleaned, or the volume is
   full while WSL starts, the VM start fails. The files existed at check time, so this is not the
   active cause now, but it is fragile.

## Manual repair steps (owner, elevated PowerShell unless stated)

Do these in order and re-test after each one.

1. **Free disk space on C: first.** Target at least 20 GB free. Check with
   `Get-Volume -DriveLetter C`. Free space on G: as well if `CognateG`/`CognatePilot` are needed.
   Nothing else below is reliable on a full volume.
2. **Start Docker Desktop** from the Start menu (normal, non-elevated user session) and wait for
   the whale icon to report "Engine running". Then `docker version` should show a Server section.
   If it is stuck on "starting" or "paused":
   - Quit it from the tray, then `wsl --shutdown`, then start it again.
   - If it still fails with I/O errors, use Docker Desktop > Troubleshoot > "Clean / Purge data".
     This deletes local images and containers, so only do it knowingly. The research image
     is rebuilt from `Dockerfile.research`.
3. **Run the tools from a normal, non-sandboxed terminal** (Windows Terminal or PowerShell as your
   user). If an agent or IDE tool gets `E_ACCESSDENIED`, run the same `wsl` command by hand to
   confirm the host is fine; the failure is then the tool's restricted token, not WSL.
4. **Optional: stop the unreachable distros from interfering.** In an elevated shell:
   `wsl --list --verbose`. If `CognateG`/`CognatePilot` are not needed while G: is offline, leave
   them Stopped. Do not run `wsl --unregister`: it permanently deletes the distro's disk. Bring G:
   back online (reconnect or free space), then `wsl -d CognateG -e echo ok`.
5. **Confirm the Windows features** (elevated):
   ```powershell
   Get-WindowsOptionalFeature -Online -FeatureName Microsoft-Windows-Subsystem-Linux,VirtualMachinePlatform,Microsoft-Hyper-V-All |
     Select FeatureName,State
   ```
   WSL 2 needs `Microsoft-Windows-Subsystem-Linux` and `VirtualMachinePlatform` Enabled. If either
   is Disabled: `dism.exe /online /enable-feature /featurename:VirtualMachinePlatform /all /norestart`
   (and the same for `Microsoft-Windows-Subsystem-Linux`), then reboot.
6. **Move the custom kernel out of Temp.** Copy
   `%LOCALAPPDATA%\Temp\mints-wsl-kernel\extracted\PFiles64\WSL\tools\{kernel,modules.vhd}` to a
   stable folder (for example `C:\wsl-kernel\`), edit `%USERPROFILE%\.wslconfig` to point at the new
   paths, then `wsl --shutdown`. Or remove the `kernel=`/`kernelModules=` lines to use the
   WSL-installed kernel.
7. **If WSL itself still returns `0x80070005` in a normal terminal:**
   `wsl --update`, then `wsl --shutdown`, then confirm your user is in the local `docker-users`
   group (it is, as of this check) and that no third-party security product is blocking
   `wslservice.exe`/`vmcompute`. A reboot is the last resort.
8. **Verify:** `wsl -l -v`, `wsl -d docker-desktop -e echo ok`, `docker version`, then
   `docker run --rm hello-world`.

## What this does not establish

- The exact Windows optional-feature state (needs elevation).
- The original `E_ACCESSDENIED` call context and message, which were not observable from this shell.
- That disk exhaustion caused the Docker stop; the logs only fit that explanation.

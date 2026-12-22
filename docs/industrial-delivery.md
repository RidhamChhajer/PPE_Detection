# Bekaert PPE Detection industrial delivery

## Current candidate

The first deployment targets one 64-bit Windows PC and two USB cameras (upper and lower body). Runtime setup needs internet access to install the selected PyTorch build and pinned dependencies. Once setup is complete, monitoring, media tests, the dashboard, and local PDFs work offline. Daily email is attempted only at its configured time, when the mail provider is reachable. Updates are checked manually over the internet.

The generated `dist/PPE_Detection_Setup.exe` contains the application, compiled frontend, private Python base runtime, verified model files and desktop controller. Run it as an installation administrator. It selects CUDA 12.8 or CPU PyTorch, installs locked dependencies, checks the GPU operation and verifies all three models on a synthetic frame before activating the release. It does not require existing Python, Node.js or Git at the factory. A disconnected first installation is not supported by this candidate.

This is an unsigned Windows installer for QA. Actual Windows installation, independent CUDA runtime, model readiness, combined-model image and video exports, PDF reports, backup, restore and graceful relaunch were verified on the development PC with an NVIDIA RTX 2050. Version 1.0.1 includes the publisher key for signed online updates and the repeated-launch fix. Complete the approved software/model/branding usage-rights review, sign the installer and test on the actual supported Bekaert PC before industrial deployment. Python 3.10.11 is the runtime used for this build and must be reviewed against Bekaert's supported security baseline. The pilot must validate both USB cameras under actual lighting and workload.

## Installation and operation

1. Stop any existing PPE application and close the old service. Keep its factory data backed up.
2. On the target Windows PC, connect to the internet and run the installer. Follow the wizard. Setup may take several minutes, especially for CUDA packages. The setup log records runtime setup output.
3. Open **PPE Detection** using the desktop or Start menu shortcut. The launcher opens `http://127.0.0.1:8876` and remains in the Windows system tray.
4. Open Settings, assign the upper and lower USB cameras, save, and check the inference/model status. Start detection from Live.
5. Closing the browser leaves the service running. Use Stop detection to release cameras. Use Exit application from the browser or system tray to stop the service.
6. Configure email delivery if required. With no internet at the scheduled time, a delivery is skipped; use the PDF export whenever needed.

## Data and recovery

The installed program and per-version private runtime live under Program Files/PPE Detection/releases. The active and previous release are tracked using `active-release.json` in the installation directory. Factory data is under ProgramData/PPE Detection and is preserved by updates and uninstallation.

The application retains 30 days of inspection records and violation images. Synthetic benchmark records are excluded from production statistics. Email delivery does not delete any records. Backups include the inspection database, settings, encrypted email configuration and JPEG evidence. Backups themselves are retained until the operator removes them.

Use **Software & Data → Create backup** after stopping monitoring. Download the resulting ZIP and maintain an approved copy under Bekaert's backup policy. Use **Restore data from backup** in the tray: choose a ZIP, confirm, and the launcher stops the service, validates the database, backs up current data and restores the selected backup. It then reopens the application. Credentials use Windows account-scoped protection; re-enter them if restoring under another account or on another machine.

Before deployment, Bekaert IT should restrict ProgramData/PPE Detection access to the dedicated operator account and administrators. The QA installer provides local Users write access to this folder so the installer can run under administrative credentials while the application runs as its normal operator. LAN access is not enabled.

## Developer builds

Run in the project's virtual environment:

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements-dev.txt
.\.venv\Scripts\python.exe -m pytest
npm --prefix frontend ci
npm --prefix frontend run build
.\.venv\Scripts\python.exe tools\build_installer.py --iscc 'C:\Program Files (x86)\Inno Setup 6\ISCC.exe'
```

Use the tested 64-bit Python 3.10.11 for the installer runtime. `requirements.lock.txt` pins the tested dependencies; setup selects exact CPU or CUDA Torch wheels. Use an approved Inno Setup compiler. The build outputs `dist/PPE_Detection_Setup.exe` and does not publish any release.

## Configure and publish an online release

1. Set independent application and model versions in `release.json`. The first baseline is 1.0.0 for the application and each model. Use a new version whenever an asset changes.
2. Obtain/approve the publisher signing key, keeping the private key outside the project. If a key is needed, generate it in a private location using `python -m tools.sign_release --key C:\path\outside\workspace\publisher.pem --generate-key`. Retain the public key displayed by the command. Secure the private PEM with restricted permissions and controlled backups.
3. Set `PPE_RELEASE_PUBLIC_KEY` to the public key in the trusted build environment, or set the public key in `release.json`. Rebuild the installer with that key embedded. Set `manifest_url` to the approved HTTPS release endpoint. Never put a private token or key in the application.
4. Sign and timestamp the installer with the approved Windows code-signing certificate before manifest generation. Stage only the release assets to publish (application installer and/or individual model files) in a release assets folder.
5. Use `python -m tools.sign_release --key C:\path\outside\workspace\publisher.pem --assets dist --base-url https://approved-host/release-assets --notes "Release notes" --minimum-app 1.0.0 --maximum-app 1.999.999`. It calculates sizes and SHA-256 hashes and signs the manifest. Adjust compatibility range to match validated versions. Publish the generated manifest and its exact assets under the approved endpoint.
6. Complete the GitHub release/tag and record the approved software and model versions. The included workflow builds an unsigned QA installer and does not publish it automatically.

The Update Center validates the signed manifest, compatible versions and asset hashes. Model updates stage a complete set of three model files, validate actual prediction before atomically selecting the candidate, and retain the previous model directory. A failed candidate leaves the existing selection intact. Application upgrades launch the verified installer. The installer activates a new version only after private runtime/model checks; the launcher can fall back to the previous activated release if startup fails. Application and model updates can be performed in sequence. A configuration with no publisher public key reports that updates are not configured.

## Pilot acceptance still required

- Fresh Windows installation without Python or Node, both GPU and CPU setup paths, uninstall and in-place upgrade.
- Both actual USB cameras running for an extended shift, disconnect/reconnect, live inference rate, detection accuracy and incident capture.
- Confirm approved PC hardware, Windows account permissions, third-party deployment rights, email handling and release signing/distribution.
- Verify signed release checks and interruption/rollback behavior using the approved release endpoint. Verify backup restore and that upgrades preserve production records.

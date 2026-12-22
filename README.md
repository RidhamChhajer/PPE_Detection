# AI-Based PPE Monitoring & Warning System

**Bekaert industrial PPE inspection project** · Windows · On-premise AI inference

A camera-based personal protective equipment (PPE) inspection application designed for a single Windows workstation. The system combines two USB camera views with trained YOLO26m detection models, local compliance analytics, violation evidence, and automated reporting.

All detection and inspection processing takes place on the workstation. Internet access is required for initial installation, online software updates, and scheduled email delivery. Everyday monitoring and local reporting work offline.

## Table of contents

- [Features](#features)
- [System requirements](#system-requirements)
- [Installation and operation](#installation-and-operation)
- [AI models](#ai-models)
- [Data, backups and updates](#data-backups-and-updates)
- [Development setup](#development-setup)
- [Troubleshooting](#troubleshooting)
- [Deployment status](#deployment-status)

## Features

| Feature | Description |
| --- | --- |
| Live monitoring | Upper-body and lower-body USB camera views, independent preview and inference, camera reconnection, and configurable capture settings. |
| PPE detection | Safety goggles, prohibited wrist accessories, and safety footwear detection. |
| Worker tracking | YOLO11n person tracking, worker counters, and violation evidence capture. |
| Daily dashboard | Inspection statistics, compliance rates, PPE category breakdown, hourly trends, and incident history. |
| Test media | Image and video analysis using either PPE detector or both. Annotated MP4 exports contain no audio. |
| Reporting | Downloadable PDF audit reports and scheduled email through SMTP or EmailJS. |
| Software management | Desktop launcher, system tray, graceful shutdown, version information, signed release verification, and backup/restore tools. |

## System requirements

| Component | Requirement |
| --- | --- |
| Operating system | 64-bit Windows 10 or Windows 11 |
| Cameras | Two compatible USB cameras, assigned to upper and lower inspection views |
| GPU | Compatible NVIDIA GPU and driver for CUDA 12.8 acceleration; CPU fallback is available |
| RAM | 8 GB recommended minimum; validate the actual inspection workload |
| Storage | At least 8 GB free for installation, plus sufficient space for inspection records and backups |
| Network | Internet access during installation; optional for normal operation |
| Browser | A supported modern browser such as Chrome or Edge |

Python, Node.js and Git are not required on an installed workstation. The installer provisions a private Python runtime and the required AI dependencies.

## Installation and operation

### 1. Install using the Windows installer

1. Download `PPE_Detection_Setup.exe` from the [latest GitHub release](https://github.com/RidhamChhajer/PPE_Detection/releases/latest). The locally built candidate is available at `dist/PPE_Detection_Setup.exe`.
2. Close any previously running PPE Detection service and connect the PC to the internet.
3. Double-click the installer, approve the Windows administrator prompt, and follow the installation wizard.
4. Wait for setup to install the appropriate PyTorch runtime, application dependencies and verify all three model files. CUDA packages can take several minutes to install.
5. Launch **PPE Detection** from the desktop shortcut or Start menu.

The application opens automatically in your browser at **[http://127.0.0.1:8876](http://127.0.0.1:8876)**. A system tray icon provides controls for reopening the dashboard, stopping monitoring and exiting the service.

### 2. Configure camera detection

1. Connect the upper-body and lower-body USB cameras.
2. Open **Settings** and assign the devices to their respective views.
3. Configure resolution, frame rate and detection thresholds as required.
4. Save settings and confirm that both PPE models and the inference device are ready.
5. Open **Live** and select **Start detection**.

Stop detection before modifying camera settings. Camera capabilities depend on the selected device and driver. Review the actual capture resolution and FPS after connection, and calibrate inference thresholds against representative footage.

### 3. Operate the application

| Action | Behaviour |
| --- | --- |
| Start detection | Starts monitoring the configured cameras. |
| Stop detection | Stops monitoring and releases the cameras. |
| Close browser | Leaves the backend and any active monitoring running. |
| Exit application | Stops monitoring and shuts down the local service. |
| Open desktop shortcut | Starts the service or reopens the existing dashboard. |

### 4. Generate reports or test footage

- Use **Daily Dashboard** to review inspection results, download PDF reports, and configure daily email delivery. Scheduled email is attempted at the selected time when the provider is reachable.
- Use **Test media** to analyse JPEG, PNG and supported video files up to 250 MB. Completed video exports are limited to 1 GB. Download test outputs before clearing the job or exiting the application. Media tests are separate from live inspection statistics.

## AI models

| Checkpoint | Architecture | Detection classes |
| --- | --- | --- |
| `upper.pt` | YOLO26m | `goggles`, `no_goggles`, `empty_wrist`, `not_empty_wrist` |
| `lower.pt` | YOLO26m | `SAFETY_SHOE`, `NOT_SAFETY_SHOE` |
| `yolo11n.pt` | YOLO11n | Person tracking |

Earplug detection is under development and requires a six-class upper-body model and application integration. The current upper-body release supports the four classes listed above.

### Model validation results

The supplied checkpoint validation results are recorded in [`models/metadata.json`](models/metadata.json).

| Model | Precision | Recall | mAP@50 | mAP@50–95 |
| --- | ---: | ---: | ---: | ---: |
| Upper body | 0.745 | 0.709 | 0.734 | 0.358 |
| Footwear | 0.932 | 0.863 | 0.934 | 0.705 |

These metrics describe the supplied validation datasets. Independent industrial acceptance testing is still required to measure missed detections, false positives, latency, and reliability under actual camera placement and lighting.

A missing prediction is displayed as **Not visible**. Compliance requires observed evidence. The application provides monitoring and reporting support and does not implement a safety interlock or access-control gate.

## Data, backups and updates

Installed application files and private runtimes reside under `C:\Program Files\PPE Detection`. Factory settings, SQLite inspection records, evidence, logs and backups reside under `C:\ProgramData\PPE Detection`.

- Inspection records and associated violation images have a rolling 30-day retention period.
- Use **Software & Data** to create and download a backup. Restore a selected backup through the Windows tray controller.
- Use **Software & Data → Check for updates** to check application and model versions online. Release signatures, asset hashes and compatibility are checked before activation.
- Normal upgrades and uninstallation preserve the factory data directory. Secure backup copies and apply the factory's access and retention policies.

For installation, recovery, release signing and publication procedures, see the [industrial delivery guide](docs/industrial-delivery.md).

## Development setup

This section is for maintainers working with the source project. Use 64-bit Python 3.10.11, Node.js/npm, and Git if cloning the repository. For installer builds, install an approved Inno Setup compiler.

### 1. Create the Python environment

Run PowerShell from the repository root.

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install --upgrade pip
```

Install **one** of the following PyTorch variants.

**NVIDIA CUDA 12.8:**

```powershell
.\.venv\Scripts\python.exe -m pip install --no-deps torch==2.9.1+cu128 torchvision==0.24.1+cu128 --index-url https://download.pytorch.org/whl/cu128
```

**CPU-only:**

```powershell
.\.venv\Scripts\python.exe -m pip install --no-deps torch==2.9.1+cpu torchvision==0.24.1+cpu --index-url https://download.pytorch.org/whl/cpu
```

Install the remaining locked dependencies and retrieve the verified models.

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements.lock.txt
.\.venv\Scripts\python.exe -m pip check
.\.venv\Scripts\python.exe tools\download_models.py
```

The model downloader verifies release SHA-256 checksums. See [`models/README.md`](models/README.md) for model requirements.

### 2. Build and run

```powershell
npm --prefix frontend ci
npm --prefix frontend run build
.\.venv\Scripts\python.exe tools\launch.py
```

The development launcher opens `http://127.0.0.1:8876`. Exit any existing installed service before running the development server on the same port.

For a foreground service, run:

```powershell
.\.venv\Scripts\python.exe -m app.serve
```

Stop it with `Ctrl+C` or use the built-in **Exit application** action.

### 3. Run quality checks

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements-dev.txt
.\.venv\Scripts\python.exe -m pytest
.\.venv\Scripts\python.exe -m ruff check app tools tests installer
npm --prefix frontend run lint
.\.venv\Scripts\python.exe tests\browser_check.py
```

The browser check requires Microsoft Edge and uses simulated cameras and detector outputs. It tests the frontend, API and media pipeline independently of industrial detection accuracy.

### 4. Build the Windows installer

After building the frontend and running the quality checks:

```powershell
.\.venv\Scripts\python.exe tools\build_installer.py --iscc 'C:\Program Files (x86)\Inno Setup 6\ISCC.exe'
```

Adjust the compiler path to match the local installation. The build creates `dist/PPE_Detection_Setup.exe`. The workflow in `.github/workflows/` builds QA candidates. Production release signing and publication require the approved publisher configuration.

### Project structure

```text
app/          Python API, runtime, inference, camera capture and bundled frontend
frontend/     React source and frontend build configuration
models/       Model weights, release manifest and validation metadata
installer/    Inno Setup configuration and private runtime setup
config/       Example configuration for development
tools/        Launcher, model downloads, installer build and release signing
tests/        Regression and browser checks
docs/         Industrial delivery and maintenance documentation
dist/         Generated Windows installer
```

The system uses React/Vite, FastAPI/Uvicorn, PyTorch, Ultralytics YOLO, OpenCV, SQLite, ReportLab, Matplotlib and Inno Setup. UI conventions are documented in [DESIGN.md](DESIGN.md) and [UX-CONTRACT.md](UX-CONTRACT.md).

## Troubleshooting

| Issue | Action |
| --- | --- |
| Installation fails | Check internet connectivity, disk space and the setup log. Retry after resolving the reported error. |
| CUDA is unavailable | Check the NVIDIA driver and Settings > Inference & hardware. The installer supports CPU fallback. |
| Camera unavailable | Check the USB connection, Windows camera permissions, device assignment and other camera applications. |
| Model missing or incompatible | Use the approved installer or model release. Check model class mapping and integrity. |
| Inference is slow | Review model timings, image size, camera resolution and SAHI settings. Confirm the required throughput on the target PC. |
| Dashboard does not open | Open `http://127.0.0.1:8876`, confirm the local service is running and check `C:\ProgramData\PPE Detection\TEMPORARY\server.log`. |
| Update check unavailable | Confirm internet access and the approved release signing configuration. |
| Scheduled email not delivered | Check the schedule, provider settings, delivery status and connectivity at the scheduled time. |

## Deployment status

Application version **1.0.1** is an industrial QA candidate. Actual installation, CUDA inference, image and video testing, PDF generation, backup/restore and graceful relaunch have been verified on the development workstation with an RTX 2050. This release also fixes repeated desktop shortcut launches and includes the publisher key for signed online updates.

Final Bekaert deployment requires target-PC acceptance testing with both USB cameras, approved distribution rights and Windows code signing.

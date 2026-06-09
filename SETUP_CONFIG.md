# Configuration Setup Guide

This repository uses configurable paths instead of hardcoded local file paths. This allows the scripts to run on different computers without exposing private folders, usernames, or lab network locations.

The recommended setup method is to use **environment variables**. Optional local configuration files are also provided for users who prefer to keep their paths in one place.

## Main Idea

Most scripts use a pattern like this:

```python
Path(os.getenv("LA_RESULTS_PATH", "./data/la_results"))
```

This means:

1. The script first checks whether the environment variable is set.
2. If it is set, the script uses that path.
3. If it is not set, the script falls back to a safe local example path.

For example, if `LA_RESULTS_PATH` is set to:

```text
D:\Data\LA results
```

then the script will use that folder.

If it is not set, the script will use:

```text
./data/la_results
```

The fallback paths are safe examples. They do not contain private local paths.

## Recommended Setup: Environment Variables

Most scripts in this repository read paths directly from environment variables using `os.getenv`. This is the recommended and most reliable setup method.

### Windows PowerShell

For the current terminal session only:

```powershell
$env:LA_RESULTS_PATH = "D:\Data\LA results"
$env:RUNTIME_TABLE_DIR = "D:\Data\LA results\runtime_tables"
$env:RE_ANALYSIS_DATA_DIR = "D:\Data\RE_Analysis"
$env:RE_ANALYSIS_TABLE_DIR = "D:\Data\RE_Analysis\analysis_tables"
$env:BMI_PERFORMANCE_TABLE_DIR = "D:\Data\bmi_performance_tables"
$env:BMI_RANDOM_BASELINE_TABLE_DIR = "D:\Data\bmi_random_baseline_tables"
$env:BONSAI_RECORDINGS_PATH = "D:\Bonsai recordings\Results"
$env:OPEN_EPHYS_RECORDING_DIR = "D:\Data\OpenEphys\example_recording"
$env:ARDUINO_PORT = "COM3"
$env:ARDUINO_BAUDRATE = "115200"
```

These settings are only active in the current PowerShell window. If you close the terminal, you need to set them again.

### Persistent Windows Variables

To save variables permanently for your Windows user account, use `setx`:

```powershell
setx LA_RESULTS_PATH "D:\Data\LA results"
setx RUNTIME_TABLE_DIR "D:\Data\LA results\runtime_tables"
setx RE_ANALYSIS_DATA_DIR "D:\Data\RE_Analysis"
setx RE_ANALYSIS_TABLE_DIR "D:\Data\RE_Analysis\analysis_tables"
setx BMI_PERFORMANCE_TABLE_DIR "D:\Data\bmi_performance_tables"
setx BMI_RANDOM_BASELINE_TABLE_DIR "D:\Data\bmi_random_baseline_tables"
setx BONSAI_RECORDINGS_PATH "D:\Bonsai recordings\Results"
setx OPEN_EPHYS_RECORDING_DIR "D:\Data\OpenEphys\example_recording"
setx ARDUINO_PORT "COM3"
setx ARDUINO_BAUDRATE "115200"
```

After using `setx`, close and reopen PowerShell or VS Code before running the scripts.

### Linux or macOS

For the current terminal session only:

```bash
export LA_RESULTS_PATH="/home/username/data/la_results"
export RUNTIME_TABLE_DIR="/home/username/data/la_results/runtime_tables"
export RE_ANALYSIS_DATA_DIR="/home/username/data/re_analysis"
export RE_ANALYSIS_TABLE_DIR="/home/username/data/re_analysis/analysis_tables"
export BMI_PERFORMANCE_TABLE_DIR="/home/username/data/bmi_performance_tables"
export BMI_RANDOM_BASELINE_TABLE_DIR="/home/username/data/bmi_random_baseline_tables"
export BONSAI_RECORDINGS_PATH="/home/username/data/bonsai_recordings"
export OPEN_EPHYS_RECORDING_DIR="/home/username/data/open_ephys/example_recording"
export ARDUINO_PORT="/dev/ttyUSB0"
export ARDUINO_BAUDRATE="115200"
```

To make these persistent, add them to `~/.bashrc`, `~/.zshrc`, or another shell configuration file.

## Common Environment Variables

| Variable                        | Purpose                                                | Example                               |
| ------------------------------- | ------------------------------------------------------ | ------------------------------------- |
| `BONSAI_RECORDINGS_PATH`        | Folder where experiment scripts save new recordings    | `D:\Bonsai recordings\Results`        |
| `LA_RESULTS_PATH`               | Folder containing BMI or LA analysis data              | `D:\Data\LA results`                  |
| `RUNTIME_TABLE_DIR`             | Folder containing runtime, motor, and trial CSV tables | `D:\Data\LA results\runtime_tables`   |
| `RE_ANALYSIS_DATA_DIR`          | Folder containing rotary encoder HDF5 recordings       | `D:\Data\RE_Analysis`                 |
| `RE_ANALYSIS_TABLE_DIR`         | Folder containing rotary encoder analysis tables       | `D:\Data\RE_Analysis\analysis_tables` |
| `BMI_PERFORMANCE_TABLE_DIR`     | Folder containing BMI performance tables               | `D:\Data\bmi_performance_tables`      |
| `BMI_RANDOM_BASELINE_TABLE_DIR` | Folder containing BMI random-baseline tables           | `D:\Data\bmi_random_baseline_tables`  |
| `OPEN_EPHYS_RECORDING_DIR`      | Folder containing an Open Ephys recording              | `D:\Data\OpenEphys\example_recording` |
| `ARDUINO_PORT`                  | Arduino serial port                                    | `COM3`                                |
| `ARDUINO_BAUDRATE`              | Arduino serial baud rate                               | `115200`                              |

Some scripts also use more specific variables for one analysis or figure.

Examples:

```text
RUNTIME_OVERVIEW_RECORDING_BASENAME
TRIAL_EXECUTION_RECORDING_BASENAME
NEURAL_PROCESSING_RECORDING_BASENAME
MOVEMENT_PSTH_RECORDING_BASENAME
MOVEMENT_PSTH_EARLY_LATE_RECORDING_BASENAME
OFFLINE_REPLAY_RECORDING_BASENAME
WAVEFORM_INSPECTION_RECORDING_BASENAME
SPIKE_TRAIN_RECORDING_BASENAME
```

These variables allow users to select a specific recording without editing the public code.

## Example: Running a Plotting Script

Set the folder containing the BMI performance tables:

```powershell
$env:BMI_PERFORMANCE_TABLE_DIR = "D:\Data\bmi_performance_tables"
```

Then run the plotting script:

```powershell
python "Analysis and plotting codes\Plotting codes\your_script.py"
```

The script will read input tables from `BMI_PERFORMANCE_TABLE_DIR`.

## Example: Running a Runtime-Based Figure Script

Some scripts need runtime, motor, and trial tables. Set the runtime table folder and the recording basename:

```powershell
$env:RUNTIME_TABLE_DIR = "D:\Data\LA results\runtime_tables"
$env:RUNTIME_OVERVIEW_RECORDING_BASENAME = "example_recording"
```

The script will look for files such as:

```text
example_recording_runtime_table.csv
example_recording_motor_table.csv
example_recording_trial_table.csv
```

inside the folder defined by `RUNTIME_TABLE_DIR`.

## Example: Running an Experiment Script

Before running an experiment script, set the output folder and Arduino port:

```powershell
$env:BONSAI_RECORDINGS_PATH = "D:\Bonsai recordings\Results"
$env:ARDUINO_PORT = "COM3"
$env:ARDUINO_BAUDRATE = "115200"
```

Then run the experiment script:

```powershell
python "Experiment codes\LA_Experiment_2105_StopAtZero.py"
```

The script will save new recordings to `BONSAI_RECORDINGS_PATH`.

## Optional Method: `.env` File

The repository includes:

```text
.env.example
```

You can copy it to create a private local `.env` file:

```bash
cp .env.example .env
```

On Windows PowerShell:

```powershell
Copy-Item .env.example .env
```

Then edit `.env` with your own local paths.

Example:

```text
LA_RESULTS_PATH=D:\Data\LA results
RUNTIME_TABLE_DIR=D:\Data\LA results\runtime_tables
RE_ANALYSIS_DATA_DIR=D:\Data\RE_Analysis
RE_ANALYSIS_TABLE_DIR=D:\Data\RE_Analysis\analysis_tables
BMI_PERFORMANCE_TABLE_DIR=D:\Data\bmi_performance_tables
BMI_RANDOM_BASELINE_TABLE_DIR=D:\Data\bmi_random_baseline_tables
BONSAI_RECORDINGS_PATH=D:\Bonsai recordings\Results
OPEN_EPHYS_RECORDING_DIR=D:\Data\OpenEphys\example_recording
ARDUINO_PORT=COM3
ARDUINO_BAUDRATE=115200
```

Important: `.env` is ignored by Git and should not be committed.

A `.env` file is only used if your workflow or script loads it, for example with `python-dotenv`. If the script does not load `.env`, set the variables directly in the terminal instead.

## Optional Method: `config.py`

The repository also includes:

```text
config_template.py
```

Users can copy this file to create a private local configuration file:

```bash
cp config_template.py config.py
```

On Windows PowerShell:

```powershell
Copy-Item config_template.py config.py
```

Then edit `config.py` with local paths.

Example:

```python
from pathlib import Path

BONSAI_RECORDINGS_PATH = Path(r"D:\Bonsai recordings\Results")
LA_RESULTS_PATH = Path(r"D:\Data\LA results")
RUNTIME_TABLE_DIR = LA_RESULTS_PATH / "runtime_tables"

RE_ANALYSIS_DATA_DIR = Path(r"D:\Data\RE_Analysis")
RE_ANALYSIS_TABLE_DIR = RE_ANALYSIS_DATA_DIR / "analysis_tables"

BMI_PERFORMANCE_TABLE_DIR = Path(r"D:\Data\bmi_performance_tables")
BMI_RANDOM_BASELINE_TABLE_DIR = Path(r"D:\Data\bmi_random_baseline_tables")

OPEN_EPHYS_RECORDING_DIR = Path(r"D:\Data\OpenEphys\example_recording")

ARDUINO_PORT = "COM3"
ARDUINO_BAUDRATE = 115200
```

The local `config.py` file is ignored by Git and should not be committed.

Important: `config.py` is only used by scripts that explicitly import it.

For example:

```python
from config import LA_RESULTS_PATH, RUNTIME_TABLE_DIR
```

or:

```python
import config
```

If a script uses `os.getenv` directly, then it reads from environment variables, not from `config.py`.

Therefore:

```text
Recommended method: environment variables
Optional helper: config.py
Never commit: config.py or .env
```

## Checking Your Current Environment Variables

In PowerShell:

```powershell
echo $env:LA_RESULTS_PATH
echo $env:RUNTIME_TABLE_DIR
echo $env:ARDUINO_PORT
```

In Linux or macOS:

```bash
echo $LA_RESULTS_PATH
echo $RUNTIME_TABLE_DIR
echo $ARDUINO_PORT
```

If nothing is printed, the variable is not set in the current terminal.

## Checking Whether a Path Exists

You can test a path in Python:

```python
from pathlib import Path

path = Path(r"D:\Data\LA results")
print(path.exists())
```

If this prints `True`, Python can find the folder.

If it prints `False`, check the spelling of the path.

## Troubleshooting

### The script uses `./data/...`

This means the environment variable was not set.

Set the required variable before running the script.

Example:

```powershell
$env:LA_RESULTS_PATH = "D:\Data\LA results"
```

### File not found

Check that the correct folder is set and that the expected file exists.

Example:

```powershell
echo $env:RUNTIME_TABLE_DIR
```

Then check whether the expected CSV file is inside that folder.

### Arduino not found

Check the Arduino port.

On Windows, open Device Manager and look under **Ports (COM & LPT)**.

Then set:

```powershell
$env:ARDUINO_PORT = "COM3"
```

Replace `COM3` with the correct port.

### Persistent variables do not work immediately

If you used `setx`, close and reopen PowerShell or VS Code. Terminals that were already open may not see the new variable.

### `config.py` does not seem to work

Check whether the script actually imports `config.py`.

If the script uses:

```python
os.getenv(...)
```

then set environment variables instead.

## Git and Privacy Notes

Do not commit:

```text
config.py
.env
local data folders
recordings
large HDF5 files
generated figures
private lab paths
```

Before publishing or pushing a cleanup branch, it can be useful to scan the repository:

```powershell
git grep -n -E "C:\\Users|freenasc|WhiskerStore|password|secret|api_key"
```

This should not return private paths or secrets. Placeholder examples in documentation are acceptable if they do not include real private paths.

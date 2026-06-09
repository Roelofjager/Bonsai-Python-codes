# Configuration Setup Guide

This repository uses **configurable paths** instead of hardcoded file locations. This allows the code to work on different systems without changing the source code.

## Quick Setup

### Step 1: Create Your Local Config File

```bash
cp config_template.py config.py
```

### Step 2: Edit `config.py` with Your Paths

Open `config.py` and update the paths to match your local system.

**On Windows:**

```python
from pathlib import Path

BONSAI_RECORDINGS_PATH = Path(r"C:\Users\YOUR_USERNAME\Documents\Bonsai recordings\Results\YOUR_NAME")
MEP_DATA_PATH = Path(r"C:\Users\YOUR_USERNAME\Documents\MEP\Data\RE_Analysis")
NETWORK_STORAGE_PATH = Path(r"\\your_network_server\share\path")
ARDUINO_PORT = "COM3"
```

**On Linux/macOS:**

```python
from pathlib import Path

BONSAI_RECORDINGS_PATH = Path("/home/username/data/bonsai_recordings")
MEP_DATA_PATH = Path("/home/username/data/mep_analysis")
NETWORK_STORAGE_PATH = Path("/mnt/network_storage/path")
ARDUINO_PORT = "/dev/ttyUSB0"
```

### Step 3: Test the Configuration

Run:

```bash
python config_template.py
```

This prints the currently configured paths and hardware settings.

### Step 4: Done

Your local `config.py` is now ready. Scripts can use this file to load local paths and hardware settings.

---

## Advanced Setup Using Environment Variables

For advanced users or automated workflows, environment variables can be used instead of editing `config.py`.

### Windows Command Prompt

```cmd
setx BONSAI_RECORDINGS_PATH "C:\Users\YOUR_USERNAME\Documents\Bonsai recordings\Results\YOUR_NAME"
setx MEP_DATA_PATH "C:\Users\YOUR_USERNAME\Documents\MEP\Data\RE_Analysis"
setx ARDUINO_PORT "COM3"
```

### Windows PowerShell

```powershell
$env:BONSAI_RECORDINGS_PATH = "C:\Users\YOUR_USERNAME\Documents\Bonsai recordings\Results\YOUR_NAME"
$env:MEP_DATA_PATH = "C:\Users\YOUR_USERNAME\Documents\MEP\Data\RE_Analysis"
$env:ARDUINO_PORT = "COM3"
```

### Linux/macOS Bash

```bash
export BONSAI_RECORDINGS_PATH="/home/username/data/bonsai_recordings"
export MEP_DATA_PATH="/home/username/data/mep_analysis"
export ARDUINO_PORT="/dev/ttyUSB0"
```

To make these settings persistent, add them to `~/.bashrc` or `~/.zshrc`.

---

## Configuration Reference

### Data Paths

| Variable                 | Description                       | Example                                                                |
| ------------------------ | --------------------------------- | ---------------------------------------------------------------------- |
| `BONSAI_RECORDINGS_PATH` | Main Bonsai recordings directory  | `C:\Users\YOUR_USERNAME\Documents\Bonsai recordings\Results\YOUR_NAME` |
| `MEP_DATA_PATH`          | Analysis data directory           | `C:\Users\YOUR_USERNAME\Documents\MEP\Data\RE_Analysis`                |
| `NETWORK_STORAGE_PATH`   | Optional network storage location | `\\your_network_server\share\path`                                     |
| `OPEN_EPHYS_PATH`        | Open Ephys recording directory    | `C:\Users\YOUR_USERNAME\Data\OpenEphys\Record_Node_101`                |

### Hardware Configuration

| Variable            | Description                | Default  | Example                                |
| ------------------- | -------------------------- | -------- | -------------------------------------- |
| `ARDUINO_PORT`      | Serial port for Arduino    | `COM3`   | Windows: `COM3`, Linux: `/dev/ttyUSB0` |
| `ARDUINO_BAUD_RATE` | Serial communication speed | `115200` | `115200`                               |

### Experiment Parameters

| Variable                       | Description                            | Default       |
| ------------------------------ | -------------------------------------- | ------------- |
| `EXPERIMENT_SUBJECT_ID`        | Subject or experiment identifier       | `subject_001` |
| `NEURAL_SAMPLE_RATE`           | Neural recording sample rate in Hz     | `20000`       |
| `SPIKE_DETECTION_THRESHOLD_SD` | Spike threshold in standard deviations | `5.0`         |
| `SPIKE_REFRACTORY_PERIOD_MS`   | Spike refractory period in ms          | `1.0`         |

### Output Configuration

| Variable                 | Description                       | Default |
| ------------------------ | --------------------------------- | ------- |
| `FIGURE_DPI_WEB`         | Figure DPI for web viewing        | `150`   |
| `FIGURE_DPI_PUBLICATION` | Figure DPI for publication output | `600`   |
| `FIGURE_FORMAT`          | Figure output format              | `png`   |

---

## Security Note

Your local `config.py` file is listed in `.gitignore` and should not be uploaded to GitHub. This keeps local paths and system-specific settings private.

Only `config_template.py` should be committed to the repository. Each user should create their own local `config.py` based on the template.

---

## Troubleshooting

### "No such file or directory"

Your paths in `config.py` may be incorrect or the directories may not exist.

You can test a path with:

```python
from pathlib import Path

p = Path(r"C:\Users\YOUR_USERNAME\Documents\...")
print(p.exists())
```

This should print `True`.

### `ModuleNotFoundError: No module named 'config'`

Make sure `config.py` is located in the repository root, or in the same folder expected by the script.

Create it by running:

```bash
cp config_template.py config.py
```

On Windows PowerShell, you can also use:

```powershell
Copy-Item config_template.py config.py
```

### Serial port not found

The Arduino port may be incorrect or the device may not be connected.

On Windows, check the port in Device Manager under **Ports (COM & LPT)**.

On Linux/macOS, list available serial ports with:

```bash
ls /dev/tty*
```

Common examples are `/dev/ttyUSB0` and `/dev/ttyACM0`.

---

## Verification Checklist

* [ ] Copied `config_template.py` to `config.py`
* [ ] Updated all paths in `config.py` to match the local system
* [ ] Checked that the configured directories exist
* [ ] Tested the configuration with `python config_template.py`
* [ ] Checked that the Arduino is connected to the correct port, if used
* [ ] Confirmed that `config.py` is not committed to Git

---

## Need Help?

If something does not work:

1. Check that the paths in `config.py` match the actual directories.
2. Check that the directories exist.
3. Run `python config_template.py` to inspect the active configuration.
4. Check `.gitignore` to confirm that `config.py` is excluded from Git.

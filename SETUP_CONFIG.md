# Configuration Setup Guide

This repository uses **configurable paths** instead of hardcoded file locations. This allows the code to work on any system without modification.

## 🚀 Quick Setup (2 minutes)

### Step 1: Create Your Local Config File

```bash
# Copy the template to create your local config
cp config_template.py config.py
```

### Step 2: Edit `config.py` with Your Paths

Open `config.py` and update the paths to match your system:

**On Windows:**
```python
BONSAI_RECORDINGS_PATH = Path(r"C:\Users\YOUR_USERNAME\Documents\Bonsai recordings\Results\YOUR_NAME")
MEP_DATA_PATH = Path(r"C:\Users\YOUR_USERNAME\Documents\MEP\Data\RE_Analysis")
NETWORK_STORAGE_PATH = Path(r"\\your_network_server\share\path")
ARDUINO_PORT = "COM3"
```

**On Linux/macOS:**
```python
BONSAI_RECORDINGS_PATH = Path("/home/username/data/bonsai_recordings")
MEP_DATA_PATH = Path("/home/username/data/mep_analysis")
NETWORK_STORAGE_PATH = Path("/mnt/network_storage/path")
ARDUINO_PORT = "/dev/ttyUSB0"
```

### Step 3: Run a Test

```bash
python config_template.py
```

You should see:
```
✓ Configuration loaded successfully

Configuration Settings:
  Bonsai Recordings: C:\Users\...\Bonsai recordings\Results\YOUR_NAME
  MEP Data: C:\Users\...\MEP\Data\RE_Analysis
  Arduino Port: COM3
  Neural Sample Rate: 20000 Hz
```

### Step 4: Done! ✓

Your `config.py` is now ready. All scripts will automatically load your paths.

---

## 🔧 Advanced Setup (Using Environment Variables)

For advanced users or CI/CD pipelines, use **environment variables** instead of editing `config.py`:

### Windows (Command Prompt)
```cmd
setx BONSAI_RECORDINGS_PATH "C:\Users\YOUR_USERNAME\Documents\Bonsai recordings\Results\YOUR_NAME"
setx MEP_DATA_PATH "C:\Users\YOUR_USERNAME\Documents\MEP\Data\RE_Analysis"
setx ARDUINO_PORT "COM3"
```

### Windows (PowerShell)
```powershell
$env:BONSAI_RECORDINGS_PATH = "C:\Users\YOUR_USERNAME\Documents\Bonsai recordings\Results\YOUR_NAME"
$env:MEP_DATA_PATH = "C:\Users\YOUR_USERNAME\Documents\MEP\Data\RE_Analysis"
$env:ARDUINO_PORT = "COM3"
```

### Linux/macOS (Bash)
```bash
export BONSAI_RECORDINGS_PATH="/home/username/data/bonsai_recordings"
export MEP_DATA_PATH="/home/username/data/mep_analysis"
export ARDUINO_PORT="/dev/ttyUSB0"
```

Or add to `~/.bashrc` or `~/.zshrc` for persistence:
```bash
echo 'export BONSAI_RECORDINGS_PATH="/home/username/data/bonsai_recordings"' >> ~/.bashrc
source ~/.bashrc
```

---

## 📋 Configuration Reference

### Data Paths

| Variable | Description | Example |
|----------|---|---|
| `BONSAI_RECORDINGS_PATH` | Main Bonsai recordings directory | `C:\Users\rjager\Documents\Bonsai recordings\Results\Roelof` |
| `MEP_DATA_PATH` | MEP analysis data directory | `C:\Users\rjager\Documents\MEP\Data\RE_Analysis` |
| `NETWORK_STORAGE_PATH` | Network shared storage | `\\freenasc\WhiskerStore\Users\Roelof\WhiskerStore` |
| `OPEN_EPHYS_PATH` | Open Ephys recording directory | `C:\Users\rjager\Data\OpenEphys\Record_Node_101` |

### Hardware Configuration

| Variable | Description | Default | Example |
|----------|---|---|---|
| `ARDUINO_PORT` | Serial port for Arduino | `COM3` | Windows: `COM3`, Linux: `/dev/ttyUSB0` |
| `ARDUINO_BAUD_RATE` | Serial communication speed | `115200` | `115200` |

### Experiment Parameters

| Variable | Description | Default |
|----------|---|---|
| `EXPERIMENT_SUBJECT_ID` | Subject/experiment identifier | `subject_001` |
| `NEURAL_SAMPLE_RATE` | Neural recording sample rate (Hz) | `20000` |
| `SPIKE_DETECTION_THRESHOLD_SD` | Spike threshold (std deviations) | `5.0` |
| `SPIKE_REFRACTORY_PERIOD_MS` | Refractory period (ms) | `1.0` |

### Output Configuration

| Variable | Description | Default |
|----------|---|---|
| `FIGURE_DPI_WEB` | Figure DPI for web viewing | `150` |
| `FIGURE_DPI_PUBLICATION` | Figure DPI for journals | `600` |
| `FIGURE_FORMAT` | Figure output format | `png` |

---

## 🔐 Security Note: `config.py` is NOT in Git

✅ **Important:** Your local `config.py` file is listed in `.gitignore` and will **never be uploaded to GitHub**. This keeps your personal paths and settings secure.

Only `config_template.py` is in the repository. Users clone the repo and create their own `config.py` based on the template.

---

## 🚨 Troubleshooting

### "No such file or directory" Error
Your paths in `config.py` are incorrect or the directories don't exist.

**Fix:**
```python
# Check the path exists on your system
from pathlib import Path
p = Path(r"C:\Users\YOUR_USERNAME\Documents\...")
print(p.exists())  # Should be True
```

### Import Error: `ModuleNotFoundError: No module named 'config'`
Make sure `config.py` is in the same directory as your script.

**Fix:**
```bash
# Copy config_template.py to config.py
cp config_template.py config.py
```

### Serial Port Not Found
Arduino port is incorrect or device not connected.

**On Windows:**
```cmd
# List available COM ports
wmic logicaldisk get name
# Or use Device Manager to find the port
```

**On Linux/macOS:**
```bash
# List available serial ports
ls /dev/tty*
# Common: /dev/ttyUSB0, /dev/ttyACM0
```

---

## ✅ Verification Checklist

- [ ] Copied `config_template.py` to `config.py`
- [ ] Updated all paths in `config.py` to match your system
- [ ] Verified paths exist: `config.py` can find your directories
- [ ] Tested with: `python config_template.py`
- [ ] Arduino (if used) is connected to correct port
- [ ] Never committed `config.py` to Git (check `.gitignore`)

---

## 📞 Need Help?

If you encounter issues:
1. Check that paths in `config.py` match your actual directories
2. Verify the directories exist on your filesystem
3. Run `python config_template.py` to see current configuration
4. Check `.gitignore` to ensure `config.py` won't be committed

"""Load NASA battery files and build features that do not reveal capacity.

State of health (SoH) is capacity divided by first-cycle capacity. Capacity must not be
an input, and neither may anything measured over the whole discharge: at constant
current, the time to empty is proportional to capacity. Features therefore use only a
fixed window near the start of each discharge.
"""
import io
import urllib.request
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.io import loadmat

NASA_URL = "https://phm-datasets.s3.amazonaws.com/NASA/5.+Battery+Data+Set.zip"
WINDOW = (300.0, 1200.0)  # seconds after the start of the record
FEATURES = ["voltage_mean", "voltage_drop", "voltage_curvature", "temperature_rise"]


def download(data_dir, batteries=("B0005", "B0006")):
    """Download the NASA archive and extract the requested battery files."""
    data_dir = Path(data_dir)
    data_dir.mkdir(parents=True, exist_ok=True)
    with urllib.request.urlopen(NASA_URL) as response:
        _extract(io.BytesIO(response.read()), data_dir, set(batteries))
    missing = [b for b in batteries if not (data_dir / f"{b}.mat").exists()]
    if missing:
        raise FileNotFoundError(f"Not found in the archive: {missing}")


def _extract(buffer, data_dir, wanted):
    with zipfile.ZipFile(buffer) as archive:
        for name in archive.namelist():
            path = Path(name)
            if path.suffix == ".zip":
                _extract(io.BytesIO(archive.read(name)), data_dir, wanted)
            elif path.suffix == ".mat" and path.stem in wanted:
                (data_dir / path.name).write_bytes(archive.read(name))


def window_features(time, voltage, temperature, window=WINDOW):
    """Four features from the early part of one discharge."""
    start, end = window
    if time[-1] < end:
        raise ValueError(f"Discharge lasts {time[-1]:.0f} s, shorter than the {end:.0f} s window.")
    grid = np.linspace(start, end, 91)
    v = np.interp(grid, time, voltage)
    t = np.interp(grid, time, temperature)
    middle = v[len(v) // 2]
    return {
        "voltage_mean": v.mean(),
        "voltage_drop": v[0] - v[-1],
        "voltage_curvature": middle - (v[0] + v[-1]) / 2,
        "temperature_rise": t[-1] - t[0],
    }


def load_battery(path, window=WINDOW):
    """Return one row per discharge cycle: cycle, features, capacity and SoH."""
    path = Path(path)
    cycles = loadmat(path)[path.stem][0, 0]["cycle"][0]
    rows = []
    for record in cycles:
        if record["type"][0] != "discharge":
            continue
        data = record["data"][0, 0]
        time = data["Time"][0].astype(float)
        row = window_features(
            time, data["Voltage_measured"][0], data["Temperature_measured"][0], window
        )
        row["capacity"] = float(data["Capacity"][0, 0])
        under_load = data["Current_measured"][0] < -1.5  # constant 2 A discharge
        row["time_under_load"] = time[under_load][-1]
        rows.append(row)
    frame = pd.DataFrame(rows)
    frame.insert(0, "cycle", np.arange(1, len(frame) + 1))
    frame["soh"] = frame["capacity"] / frame["capacity"].iloc[0]
    return frame

"""Turns the raw downloads into small files that cuda/main.cu can load.

Run once per grid size, from the project folder with the venv on:
    python prepare_data.py        # 4 arc-minute grid (debugging)
    python prepare_data.py 1      # 1 arc-minute grid (comparing with buoys)

Writes data/pacific_<size>min.bin and data/buoys.txt.
"""
import glob
import sys
from datetime import datetime, timedelta
from pathlib import Path

import netCDF4
import numpy as np
from clawpack.geoclaw import dtopotools

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "data"

# The Pacific. Longitude runs 0-360 here, so 60W is 300 and nothing breaks at 180.
WEST, EAST, SOUTH, NORTH = 120, 300, -60, 60
MIN_DEPTH = 10.0  # ocean shallower than this is treated as this deep (see the plan)

QUAKE = datetime(2011, 3, 11, 5, 46, 23)  # UTC. This is t = 0.
HOURS = 24  # how much of each buoy recording to keep
BUOYS = {  # station: (latitude, longitude)
    21418: (38.718, 148.698),
    21413: (30.528, 152.123),
    21401: (42.617, 152.583),
    21419: (44.455, 155.735),
    51407: (19.620, -156.511),
    46404: (45.858, -128.797),
    32412: (-17.972, -86.392),
}


def load_depth(minutes):
    """Water depth in meters, 0 on land. Row 0 is the south, column 0 the west."""
    block = minutes * 4  # GEBCO has 4 cells per arc-minute
    ny, nx = (NORTH - SOUTH) * 60 // minutes, (EAST - WEST) * 60 // minutes
    elevation = np.empty((ny, nx), np.float32)
    with netCDF4.Dataset(ROOT / "GEBCO_2026/GEBCO_2026.nc") as f:
        grid = f["elevation"]
        grid.set_auto_mask(False)
        first_row = (SOUTH + 90) * 240
        step = max(1, 80 // minutes)  # a few rows at a time, to save memory
        for j in range(0, ny, step):
            n = min(step, ny - j)
            r0 = first_row + j * block
            rows = slice(r0, r0 + n * block)
            # Join the two halves of the Pacific: 120E to 180, then 180 to 60W.
            fine = np.hstack([grid[rows, (WEST + 180) * 240:],
                              grid[rows, :(EAST - 180) * 240]])
            # Average each block of small cells into one big cell.
            elevation[j:j + n] = fine.reshape(n, block, nx, block).mean(axis=(1, 3))
    return np.where(elevation < 0, np.maximum(-elevation, MIN_DEPTH), 0).astype(np.float32)


def starting_wave(depth, minutes):
    """Sea surface height just after the earthquake, in meters."""
    fault = dtopotools.Fault()
    names = ["length", "width", "depth", "strike", "dip", "rake", "slip",
             "latitude", "longitude"]
    fault.read(ROOT / "earthquake.txt", {name: i for i, name in enumerate(names)},
               coordinate_specification="top upstrike corner", skiprows=1,
               input_units={"length": "km", "width": "km", "depth": "km", "slip": "m"})

    # Only work out the area around Japan. The seafloor barely moved elsewhere.
    d = minutes / 60
    lon = WEST + (np.arange(depth.shape[1]) + 0.5) * d
    lat = SOUTH + (np.arange(depth.shape[0]) + 0.5) * d
    i = np.flatnonzero((lon > 132) & (lon < 156))
    j = np.flatnonzero((lat > 28) & (lat < 48))
    moved = fault.create_dtopography(lon[i], lat[j], times=[1.0]).dZ[-1]

    eta = np.zeros_like(depth)
    eta[j[0]:j[-1] + 1, i[0]:i[-1] + 1] = moved
    eta[depth == 0] = 0  # no water on land
    return eta


def write_buoys(path):
    """For each buoy: 'station lat lon count', then count lines of 'seconds height'."""
    with open(path, "w") as out:
        for station, (lat, lon) in BUOYS.items():
            rows = []
            for line in open(glob.glob(str(ROOT / f"DARTBuoyData/dart{station}_*"))[0]):
                p = line.split()
                if float(p[7]) == 0:  # missing reading
                    continue
                when = datetime(*map(int, p[1:6])) + timedelta(seconds=float(p[6]))
                t = (when - QUAKE).total_seconds()
                if 0 <= t <= HOURS * 3600:
                    rows.append(f"{t:.0f} {p[9]}\n")  # column 10: tides removed
            out.write(f"{station} {lat} {lon % 360:.3f} {len(rows)}\n")
            out.writelines(rows)


def main():
    minutes = int(sys.argv[1]) if len(sys.argv) > 1 else 4
    if minutes not in (1, 2, 4):
        sys.exit("Grid size must be 1, 2 or 4 arc-minutes")
    OUT.mkdir(exist_ok=True)

    depth = load_depth(minutes)
    eta = starting_wave(depth, minutes)
    path = OUT / f"pacific_{minutes}min.bin"
    with open(path, "wb") as f:
        np.array([depth.shape[1], depth.shape[0]], np.int32).tofile(f)      # nx, ny
        np.array([WEST, SOUTH, minutes / 60], np.float64).tofile(f)         # degrees
        depth.tofile(f)
        eta.tofile(f)
    write_buoys(OUT / "buoys.txt")
    print(f"{path.name}: {depth.shape[1]} x {depth.shape[0]} cells, deepest "
          f"{depth.max():.0f} m, starting wave {eta.min():.2f} to {eta.max():.2f} m")


if __name__ == "__main__":
    main()

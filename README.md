# wing-speed-estimation

Fits Betaflight's wing airspeed estimate (`tpa_speed_type` BASIC and ADVANCED) to GPS speed from a blackbox log,
and prints the CLI settings to paste into the flight controller.

## Logging

Set `debug_mode = TPA` on the board and fly with GPS logged. The scripts read:

| field | meaning |
|---|---|
| `debug[1]` | roll, 0.1 deg |
| `debug[2]` | pitch, 0.1 deg (+ = nose down) |
| `debug[3]` | wing throttle x1000 (battery-compensated by the firmware) |
| `debug[4]` | the firmware's own speed estimate, 0.1 m/s |

## Scripts

- `main_from_bbx.py`: the original fit, settings in `settings.py`.
- `wind1d.py`: the same BASIC and ADVANCED models, plus a fitted constant wind (below).

Install: `pip install -r requirements.txt`

## wind1d.py: 1D fit with wind compensation

The 1D models estimate **airspeed**, but GPS measures **ground speed**. In wind the ground speed swings up and down
each circle while the airspeed does not, so a fit to raw GPS speed is pulled off. `wind1d.py` fits a constant
horizontal wind together with the model: for every candidate parameter set it solves the best wind directly and
scores the model against |GPS velocity - wind|.

```
python wind1d.py LOG [--flight N] [--start S] [--stop S] [--no-wind] [--show]
                     [--mass KG] [--kv KV] [--cells N] [--decoder PATH] [--out DIR]
```

- `LOG` is a `.csv` (from `blackbox_decode` or Blackbox Explorer's CSV export) or a `.bbl`/`.bfl`, which is
  decoded with [blackbox-tools](https://github.com/betaflight/blackbox-tools)' `blackbox_decode --merge-gps`
  (`--decoder` gives its path; on Windows, if it isn't found there, it is run inside WSL).
  Pass the `.bbl`/`.bfl` rather than a decoded CSV to use the board's settings from the log header.
- `--start`/`--stop` (seconds) cut the flight, e.g. to drop the end of a crash.
- `--mass`, `--kv`, `--cells` describe the plane for ADVANCED. By default they come from the log's header
  (`tpa_speed_adv_mass`, `motor_kv`, `tpa_speed_max_voltage`), else from `settings.py`. Keep the max voltage the
  board had when logging: the firmware already scaled `debug[3]` with it.
- `--flight N` picks a flight in a `.bbl`/`.bfl` with several (default: the longest).
- Output in `out/<log name>/`: a plot (`_wind1d.png`), the fitted values (`_wind1d.json`) and the CLI lines
  (`_wind1d_cli.txt`). It prints the fit error with and without wind, the wind found, and how the firmware's own
  estimate in the log compares. Paste **one** of the two CLI blocks (BASIC or ADVANCED).

For a good wind fit, fly a few full circles or turns at steady throttle. With fewer than 6 of 8 headings flown at
speed, wind and speed can't be told apart and the wind is left at zero.

The scored speed is the GPS 3D speed from `GPS_velned` when the log has it, whatever `gps_use_3d_speed` is set to.
Older logs fall back to `GPS_speed`, which is 3D speed only if the board had `gps_use_3d_speed = ON`.
The pitch offset is searched over ±30°, wider than `settings.py`'s range, so its "without wind" result can
differ from `main_from_bbx.py`.

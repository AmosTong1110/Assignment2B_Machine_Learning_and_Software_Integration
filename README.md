# TBRGS – Traffic-Based Route Guidance System (Boroondara)

COS30019 Introduction to Artificial Intelligence – Assignment 2, Part B (Machine Learning and Software Integration)

**Team:** Chung Zhe TONG (105804977) · Esther Ee Qian LING (104381903) · Kim Teck YAP (104393681) · Elvin Ung Hao HII (105804197)
**Tutorial group:** Group 2 · **Tutor:** Dr Joel Chia Ming Than

TBRGS predicts traffic flow at the SCATS intersections of the City of Boroondara (VicRoads, October 2006), converts the predicted flow into road speeds and travel times, and uses the search algorithms from Assignment 2A together with Yen's algorithm to return **up to five fastest routes** between any two SCATS sites.

```
SCATS .xls ──► data_processing ──► clean 15-min flow per site
                                        │
                      Linear Regression / LSTM / GRU  (one model per site)
                                        │  predicted flow (veh/h)
                                        ▼
        flow ──► speed (parabola) ──► edge travel time (+30 s per intersection)
                                        │
                  Part A search (A*, IDA*, GBFS, BFS, DFS, IDDFS) + Yen's top-k
                                        ▼
                    up to 5 routes + travel times  ──► GUI / CLI / OpenStreetMap map
```

---

## 1. Features

| Area | What is implemented |
|---|---|
| Data processing | Reads the raw `.xls`, removes dead detectors, sums detectors per site, flags spikes and outages, repairs gaps (interpolation + weekday/time profile), runs 8 automated quality checks |
| ML models | **Linear Regression** (third technique), **LSTM**, **GRU** – one model per SCATS site, all scored on the same test rows with MAE, RMSE and NRMSE against a persistence baseline |
| Travel time | Flow → speed (parabola from *Traffic Flow to Travel Time Conversion v1.0*), 60 km/h limit, 30 s delay per intersection |
| Route search | A*, IDA* (CUS2), GBFS, BFS, DFS, IDDFS (CUS1) from Part A, extended to k routes with Yen's algorithm |
| GUI | Tkinter desktop GUI: trip input, model/search settings, ranked routes, route map, leg-by-leg breakdown; defaults from `config.yaml` |
| Research | OpenStreetMap traffic map (Leaflet): SCATS coordinate correction, real road geometry, speed-coloured links, hourly time slider |
| Testing | 26 automated unit tests (16 core + 10 map) and 4 manual CLI test cases |

---

## 2. Requirements and setup

* **Python 3.14** (the versions in `requirements.txt` are pinned to it) – Tkinter must be included (on Linux: `sudo apt install python3-tk`)
* TensorFlow 2.22.0rc0 and Keras 3.15.1 (only needed for GRU/LSTM; Linear Regression and *Measured flow* work without it)
* Pre-trained models for all 38 valid sites (Linear, LSTM, GRU) are already in `saved_models/`, so **no retraining is needed to run the application**
* Internet is only needed for the OpenStreetMap page (map tiles, Leaflet) and for the one-off `osm_geometry` step

### macOS / Linux

```bash
bash setup_env.sh                 # creates .venv, installs requirements, swaps keras-nightly for keras 3.15.1
source .venv/bin/activate
# another interpreter?  PYTHON=/path/to/python3.14 bash setup_env.sh
```

### Windows (PowerShell / cmd)

`setup_env.sh` is a bash script that uses `.venv/bin/…`, so on Windows run the same steps by hand:

```bat
python -m venv .venv
.venv\Scripts\activate
python -m pip install --upgrade pip
pip install -r requirements.txt
pip uninstall -y keras-nightly keras
pip install --no-deps keras==3.15.1
```

> **Why the extra keras step?** `tensorflow==2.22.0rc0` pulls in `keras-nightly`, but the saved `.keras` models need `keras 3.15.1`. Using other versions makes the models fail to load (and `scikit-learn` must be 1.9.1 for the `.joblib` files).

Run every command below **from the project root**.

---

## 3. Running the program

### 3.1 GUI

```bash
python main.py
```

1. Choose **From** and **To** (SCATS site numbers with road names; **Swap** exchanges them).
2. Choose the **Date** (1–31 Oct 2006) and **Leave at** time (15-minute steps). Departures before **03:00 on 1 Oct 2006** are rejected because the models need the previous 3 hours of flow.
3. Choose the **Traffic model** (GRU by default, LSTM, Linear regression, Measured flow), the **Search method** (A* by default) and **Routes to show** (1–5).
4. Press **Find routes** (or Enter). The routes appear fastest first with travel time, distance and number of intersections. Click a route to highlight it on the map and see its step-by-step legs (flow, speed, time per edge).
5. Press **Open traffic map (OpenStreetMap)** to open the browser map (see section 7). It predicts every hour of the selected day first (up to ~30 s).

The first search takes about 10 s (TensorFlow and the models load once); later searches take about 1 s. Changing only the search method or the number of routes reuses the cached edge costs. If TensorFlow is not installed, GRU and LSTM are hidden and the GUI still works with Linear regression and Measured flow.

### 3.2 Command line

```bash
python main.py --cli -o 2000 -d 3002 -t "2006-10-26 08:00" --model gru --method AS -k 5
# the same thing:
python -m src.Routing.route_finder -o 2000 -d 3002 -t "2006-10-26 08:00" --model gru --method AS -k 5
```

| Option | Meaning | Values (default) |
|---|---|---|
| `-o`, `--origin` | origin SCATS site (`970` is accepted as `0970`) | e.g. `2000` |
| `-d`, `--destination` | destination SCATS site | e.g. `3002` |
| `-t`, `--time` | departure time (rounded down to 15 min) | `"2006-10-26 08:00"` |
| `--model` | flow source | `gru`, `lstm`, `linear`, `actual` (default from `config.yaml`) |
| `--method` | search algorithm | `AS` (A*), `CUS2` (IDA*), `GBFS`, `BFS`, `DFS`, `CUS1` (IDDFS) (default `AS`) |
| `-k` | number of routes | 1–5 (default 5) |
| `--config` | alternative config file | path |

The output lists each route with travel time, distance, the number of intersections, the SCATS sites in order and the roads used. Invalid input (unknown site, identical sites, bad `-k`, time without history) prints a one-line `Error: …` message.

### 3.3 Other useful commands

```bash
python -m src.Routing.edge_costs --time "2006-10-26 08:00" --model gru [--save]   # travel time of every edge
python -m src.GUI.web_map -o 2000 -d 3002 -t "2006-10-26 08:00" --model gru --timeline   # OSM map without the GUI
python -m src.GUI.report_figures -o 2000 -d 3002 -t "2006-10-26 08:00" --model gru       # route picture + CSV for the report
```

---

## 4. Configuration – `config.yaml`

All defaults live in `config.yaml`; no source code needs to be edited.

| Section | Key | Default | Meaning |
|---|---|---|---|
| `paths` | `processed_dir`, `models_dir`, `results_dir` | `data/Processed_Data`, `saved_models`, `results` | locations (relative to the project root) |
| `data` | `lags` | 12 | past 15-min intervals used as input (12 = 3 h) |
| `training` | `seed`, `epochs`, `batch_size`, `learning_rate` | 42, 60, 32, 0.001 | LSTM/GRU training |
| `training` | `val_days`, `patience` | 3, 8 | last 3 training days used for early stopping; stop after 8 epochs without improvement |
| `model` | `units`, `dense_units`, `dropout` | 64, 32, 0.1 | LSTM/GRU size |
| `travel_time` | `speed_limit_kmh` | 60 | speed limit on every link |
| `travel_time` | `capacity_flow_vph`, `capacity_speed_kmh` | 1500, 32 | turning point of the flow–speed parabola |
| `travel_time` | `intersection_delay_s` | 30 | delay added per controlled intersection |
| `travel_time` | `flow_site` | `origin` | whose flow sets the speed of edge A→B (`origin` or `destination`) |
| `travel_time` | `flow_mode` | `per_detector` | `per_detector` = site total ÷ number of detectors; `total` = site total as is |
| `travel_time` | `default_model` | `gru` | `linear`, `lstm`, `gru` or `actual` |
| `plots` | `site`, `days` | `"2000"`, 3 | site and number of test days in the report plots |

---

## 5. How the system works

### 5.1 Data processing (`src/Models/data_processing.py`)

Input: `data/Raw_Data/Scats Data October 2006.xls` (15-min counts per detector, 1–31 Oct 2006).

1. **Load** – SCATS numbers are kept as 4-character strings (`0970`).
2. **Drop faulty detectors** – a detector that reads 0 for more than 30 % of the month (one found: WALMER_ST at site 4821).
3. **Build one series per site** – detector counts are summed per day; days with an unusual number of detectors are set to NaN.
4. **Flag bad values** – outages (≥ 2 h of zeros at the site) and spikes (compared with the same weekday and the same time slot).
5. **Fill gaps** – gaps up to 1 h are interpolated; longer gaps use the site's weekday + time-slot average. Every repaired value is marked `imputed = 1`.
6. **Validate** – 8 checks (no NaN, non-negative, no duplicates, rows per site, regular 15-min spacing, sites match metadata, plausible maximum, daily rhythm). All pass.

Result: 40 sites × 2,976 intervals, 4.56 % of values repaired. Sites **3685** and **4264** have more than 25 % repaired values, so they get no trained model and fall back to the historical average flow for the same weekday and time.

### 5.2 Machine-learning models (`src/Models/`)

* **One model per SCATS site**, predicting the flow of the **next 15 minutes**.
* **Input:** the previous 12 flow values (3 h) plus time-of-day (sin/cos) and a weekend flag of the target time.
* **Linear Regression** – 15 features → 1 output (scikit-learn).
* **LSTM / GRU** – `Input → LSTM|GRU(64) → Dropout(0.1) → concat(time features) → Dense(32, ReLU) → Dense(1)`; Adam (lr 0.001), MSE loss, batch 32, ≤ 60 epochs, early stopping on the last 3 training days (patience 8). LSTM and GRU share all code in `deep_common.py`; the recurrent layer is the only difference.
* **Fair evaluation** (`evaluate.py`): the test set is the **last 7 days (25–31 Oct, 672 rows per site)**; the scaler is fitted on training data only; scores are in vehicles per 15 min on real (non-imputed) measurements; a persistence baseline ("next = last value") is included.

Test results (mean over 38 sites):

| Model | MAE | RMSE | NRMSE | Total training time |
|---|---|---|---|---|
| GRU | 24.25 | 33.10 | 0.096 | 1,178 s |
| LSTM | 24.34 | 33.03 | 0.096 | 1,757 s |
| Linear Regression | 29.58 | 40.07 | 0.117 | 0.4 s |
| Persistence (baseline) | 33.93 | 47.62 | 0.138 | 0 s |

### 5.3 Travel time (`src/Routing/travel_time.py`, `edge_costs.py`)

* Predicted 15-min flow × 4 = flow in veh/h.
* With `flow_mode: per_detector` the site total is divided by the number of detectors to get a flow for one road link.
* Speed from the parabola `flow = A·v² + B·v` with `A = −1500/32² = −1.46484375`, `B = 93.75` (capacity 1500 veh/h at 32 km/h); the uncongested branch is used, capped at 60 km/h (flow ≤ ~351 veh/h) and clamped to 32 km/h at or above capacity.
  *(The PDF prints `A = −1.4648375`, a typo; the value above matches its graph.)*
* Edge travel time = `distance / speed × 3600 + 30 s`. Distance is the straight-line (haversine) distance between the two sites.

### 5.4 Road network (`src/Routing/graph_builder.py`)

Nodes are the 40 SCATS sites. Two sites are joined when they are neighbours on the same road (road names are parsed from the detector `Location` text, e.g. `WARRIGAL_RD N of TOORAK_RD`). 6 links where a road changes name were added by hand. Every road is two-way: **54 roads = 108 directed edges** (`edges.csv`).

### 5.5 Search and top-k (`src/Search/`)

All six Part A algorithms share one `Problem` class. The heuristic is the straight-line time at 60 km/h without delays, so it never overestimates and **A\* is optimal**. `top_k.py` applies **Yen's algorithm** on top of any method to return up to *k* loop-free routes, sorted by travel time. Only A\* guarantees the true *k* fastest routes; IDDFS and IDA\* (CUS1/CUS2) minimise the number of moves, and BFS/DFS/GBFS are not cost-optimal, so their routes are valid but may be slower.

---

## 6. Reproducing the results

| Step | Command | Writes |
|---|---|---|
| Clean the data | `python -m src.Models.data_processing` | `data/Processed_Data/scats_clean_15min.csv`, `site_metadata.csv`, `quality_report.json` |
| Build the road graph | `python -m src.Routing.graph_builder` | `edges.csv`, `site_roads.csv`, `results/plots/network_map.png` |
| Train + compare + plot everything | `python -m src.Models.train_all` | `saved_models/`, `results/*_metrics.csv`, `model_comparison.csv`, `per_site_mae.csv`, `results/plots/` |
| Train one model | `python -m src.Models.train_all --only gru` (or `train_lstm`, `train_gru`, `train_linear`) | |
| Only compare + plot | `python -m src.Models.train_all --skip-training` | |
| Quick smoke test | `python -m src.Models.train_all --sites 2000 3002 --epochs 5` | goes to `quick_test/` folders, real files untouched |
| Routing experiments | `python -m src.Routing.experiments` (`--only methods\|time\|flow_mode\|models`) | `results/experiments/*.csv` |
| Experiment figures | `python -m src.Routing.experiment_figures` | `results/experiments/fig*.png` |

`data_processing` and `graph_builder` read the raw `.xls`, so they need `xlrd` (included in `requirements.txt`). The GUI and CLI only need the processed files and do **not** read the `.xls`. Full LSTM + GRU training takes about 50 minutes on a laptop CPU.

The four experiments (all on Thursday 26 Oct 2006, inside the unseen test week): search methods, time of day, flow mode (`per_detector` vs `total`) and model choice (GRU/LSTM/Linear vs measured flow).

---

## 7. Research: OpenStreetMap traffic map

The brief warns that the SCATS latitude/longitude do not match the real intersections. We addressed this and built a Google-Maps-traffic-style view.

```bash
python -m src.Routing.osm_geometry            # once, needs internet, ~1–2 min
python -m src.Routing.osm_geometry --retry    # re-query only sites left "unchanged" after a timeout
python -m src.GUI.map_screenshots             # optional: report screenshots (needs headless Chrome; set CHROME=/path/to/chrome if needed)
```

* **Coordinate correction** – Overpass API roads within 400 m of each site are matched by name; the site moves to the real intersection (centre of crossing points within 60 m). 38 sites were moved to a true intersection (average 204 m), 2 (sites 2200 and 2825) onto the nearest matching road. The shift is a constant ~203 m north-east; after removing it the median remaining difference is 7 m.
* **Road geometry** – OSRM driving paths between the corrected sites for the 108 links (a path more than 1.6× the straight line is drawn straight instead). Used **only for drawing**; travel times still use the straight-line distance.
* **Web map** – opened from the GUI button or `python -m src.GUI.web_map`. Links are coloured by predicted speed (green → red), each direction is drawn on its own side, the five routes can be clicked, an hourly slider shows how traffic changes during the day, and a switch shows the original SCATS positions. Four background maps are selectable.

Results are saved to `results/maps/`. The map needs internet for tiles and Leaflet.

---

## 8. Testing

```bash
python -m unittest discover tests -v
```

26 automated tests, none of which needs TensorFlow:

| File | Tests | Covers |
|---|---|---|
| `tests/test_data_processing.py` | 8 (TC1–TC8) | cleaning, windows without look-ahead, test-set extraction, evaluation checks, models beat the baseline |
| `tests/test_travel_time.py` | 3 (TC9–TC11) | flow→speed, edge travel time, missing-model fallback |
| `tests/test_route_finder.py` | 5 (TC12–TC16) | Yen's algorithm, all six methods, A\* optimality vs brute force, route times, input validation |
| `tests/test_web_map.py` | 10 (MAP-01 – MAP-10) | road-name matching, coordinate correction, map data and page generation |

Four further test cases (TC17–TC20) are run manually through the CLI: a normal five-route query, a departure with insufficient history, an invalid destination, and the effect of the departure time on the chosen route. Details and results are in the report.

---

## 9. Project structure

```
main.py                 entry point (GUI, or CLI with --cli)
config.yaml             all default settings
requirements.txt        pinned library versions
setup_env.sh            environment setup (macOS/Linux)
data/
  Raw_Data/             original VicRoads files (.xls, .csv)
  Processed_Data/       cleaned flows, site metadata, edges, OSM corrections and road shapes
saved_models/           trained models: linear/ (.joblib), lstm/ and gru/ (.keras + scaler .json)
results/                metrics, predictions, plots, experiments, routes, maps
src/
  Models/               data_processing, evaluate, deep_common, lstm/gru/linear models, train_*, plot_results
  Routing/              graph_builder, travel_time, edge_costs, route_finder, experiments, osm_geometry
  Search/               astar, ida_star, gbfs, bfs, dfs, iddfs, top_k (Yen), problem, heuristic, node
  GUI/                  app (Tkinter), web_map + template (Leaflet), map_screenshots, report_figures
tests/                  automated unit tests
```

---

## 10. Known limitations

* Distances are straight lines between SCATS sites (about 2 % shorter than real road lengths); the OSM road shapes are used for display only.
* Only 1–31 Oct 2006 can be queried; departures before 03:00 on 1 Oct are rejected. Dates before 25 Oct fall inside the models' training period, so they are not true forecasts; only 25–31 Oct are unseen.
* Predictions are 15 minutes ahead and use the measured flow of the previous 3 hours; the flow at the departure slot is used for the whole trip.
* Sites 3685 and 4264 have no model and use the historical weekday/time average.
* The first search takes ~10 s while TensorFlow and the models load.
* The map needs internet and shows today's roads, not those of 2006.

---

## 11. Troubleshooting

| Problem | Fix |
|---|---|
| `Error: … need the 12 intervals right before …` | choose a departure at or after 03:00 on 1 Oct 2006 |
| Model fails to load / Keras error | install exactly `keras==3.15.1` (see section 2) |
| scikit-learn warning or `.joblib` error | install `scikit-learn==1.9.1` |
| GRU/LSTM missing from the GUI list | TensorFlow is not installed; use Linear regression or Measured flow |
| `ModuleNotFoundError: tkinter` | install Tk (`sudo apt install python3-tk` on Linux) |
| `ModuleNotFoundError: src` | run commands from the project root, using `python -m …` |
| Map page is blank | check the internet connection or pick another background map |
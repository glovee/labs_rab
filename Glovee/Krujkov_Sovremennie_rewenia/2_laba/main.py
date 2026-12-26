"""Навигационное решение GPS по кодовым наблюдениям станции ALIC."""
import argparse
import sys
import warnings
from itertools import combinations
from pathlib import Path
import numpy as np
import pandas as pd
import georinex as gr
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from gps_common import Orbit, geodetic, orbit_ecef, WE

ROOT = Path(__file__).resolve().parent
REF = np.array([-4052052.7249, 4212835.9727, -2545104.5766])
START = np.datetime64("2025-01-13T00:00:00")
C = 299792458.
# Маска угла места, способ выбора спутников, длительности в секундах
VAR = {
    1: (None, "all", [60, 600, 1200]),
    2: (5, "four", [30, 300, 600]),
    3: (10, "all", [600, 1800, 3600]),
    4: (15, "four", [300, 600, 1800]),
    5: (None, "four", [60, 300, 3600]),
    6: (10, "best", [60, 300, 600]),
    7: (15, "best", [300, 600, 1800]),
}


def ionosphere(p1, p2):
    """Ионосферная задержка первого порядка на L1, м."""
    return (p2 - p1) / ((1575.42 / 1227.60)**2 - 1)


def satellite(e, sow, dt, p):
    """Эфемериды GPS на момент передачи. dt отсчитывается от Toc."""
    orbit = Orbit.from_record(e)
    clk = 0.
    for _ in range(3):
        delay = p / C + clk
        tk = (sow - delay - e.Toe + 302400) % 604800 - 302400
        xyz, E = orbit_ecef(orbit, tk)
        t = dt - delay
        clk = (e.SVclockBias + t*(e.SVclockDrift + t*e.SVclockDriftRate)
               - 4.442807633e-10*e.Eccentricity*e.sqrtA*np.sin(E))
    return xyz, C*clk


def observations():
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", FutureWarning)
        obs = gr.load(str(next(ROOT.glob("ALIC*.crx"))), use="G",
                      meas=["C1W", "C2W"], tlim=("2025-01-13T00:00", "2025-01-13T01:00"))
        nav = pd.concat([gr.load(str(f), use="G").to_dataframe().reset_index()
                         for f in sorted(ROOT.glob("BRDC*.rnx"))])
    nav = nav.dropna(subset=["sqrtA"]).sort_values("time")
    records = {sv: list(g.itertuples()) for sv, g in nav.groupby("sv")}
    pif = obs.C1W - ionosphere(obs.C1W, obs.C2W)
    for epoch, values in zip(obs.time.values, pif.transpose("time", "sv").values):
        sec = int((epoch-START)/np.timedelta64(1, "s"))
        if not 0 <= sec < 3600:
            continue
        sow = (epoch-np.datetime64("1980-01-06"))/np.timedelta64(1, "s") % 604800
        rows = []
        for sv, p in zip(obs.sv.values, values):
            if not np.isfinite(p):
                continue
            e = next((v for v in reversed(records.get(sv, [])) if v.time <= pd.Timestamp(epoch)), None)
            if e is None or e.health != 0:
                continue
            dt = (pd.Timestamp(epoch)-e.time).total_seconds()
            if dt > 7200:
                continue
            xyz, clock = satellite(e, sow, dt, p)
            rows.append((sv, *xyz, p, clock))
        if len(rows) >= 4:
            yield sec, np.array([r[0] for r in rows]), np.array([r[1:] for r in rows])


def local(xyz):
    """Матрица ECEF → ENU, широта и эллипсоидальная высота."""
    lat, lon, h = geodetic(*xyz)
    s, c, S, L = np.sin(lat), np.cos(lat), np.sin(lon), np.cos(lon)
    return np.array([[-S,L,0], [-s*L,-s*S,c], [c*L,c*S,s]]), lat, h


def troposphere(lat, h, sin_el):
    """Саастамойнен, стандартная атмосфера и влажность 50%."""
    h = np.clip(h, -500, 10000)
    P = 1013.25*(1-2.2557e-5*h)**5.2568
    T = 288.15-0.0065*h
    vapor = 0.5*np.exp(-37.2465+0.213166*T-0.000256908*T**2)
    zenith = 0.0022768*(P/(1-0.00266*np.cos(2*lat)-0.00028*h/1000)
                       + (1255/T+0.05)*vapor)
    s = np.maximum(sin_el, 0.01)
    return zenith/(s+0.001185/(s+0.001157/(s+0.000442)))


def model(x, data):
    sat = data[:, :3].copy()
    angle = WE*np.linalg.norm(sat-x, axis=1)/C
    s, c = np.sin(angle), np.cos(angle)
    X, Y = sat[:, 0].copy(), sat[:, 1].copy()
    sat[:, 0], sat[:, 1] = c*X+s*Y, -s*X+c*Y
    rho = np.linalg.norm(sat-x, axis=1)
    unit = (sat-x)/rho[:, None]
    R, lat, h = local(x)
    up = unit @ R[2]
    pred = rho-data[:, 4]+troposphere(lat, h, up)
    return data[:, 3]-pred, -unit, up


def select(data, approx, mask, mode):
    _, A, up = model(approx, data)
    ids = np.arange(len(data)) if mask is None else np.flatnonzero(up >= np.sin(np.radians(mask)))
    if len(ids) < 4:
        return None
    if mode == "four":
        ids = ids[:4]
    groups = np.array(list(combinations(ids, 4))) if mode == "best" else ids[None, :]
    G = np.column_stack((A, np.ones(len(A))))[groups]
    good = np.linalg.matrix_rank(G) == 4
    if not good.any():
        return None
    Q = np.linalg.pinv(G[good])
    pdop = np.linalg.norm(Q[:, :3, :], axis=(1, 2))
    j = pdop.argmin()
    return groups[good][j], pdop[j]


def solve(data, groups, initial):
    """МНК. Центрирование каждой эпохи исключает неизвестную поправку часов."""
    x = initial.copy()
    counts = np.bincount(groups)

    def mean(v):
        return np.bincount(groups, weights=v)/counts

    for _ in range(15):
        v, A, _ = model(x, data)
        B = A - np.column_stack([mean(col) for col in A.T])[groups]
        dx, _, rank, _ = np.linalg.lstsq(B, v-mean(v)[groups], rcond=None)
        if rank < 3:
            raise ValueError("Недостаточный ранг системы")
        x += dx
        if np.linalg.norm(dx) < 1e-4:
            return x, mean(model(x, data)[0])
    raise ValueError("МНК не сошёлся")


def calculate(number, epochs, approx):
    mask, mode, durations = VAR[number]
    out = ROOT / "results" / f"variant_{number}"
    out.mkdir(parents=True, exist_ok=True)
    selected = []
    for sec, names, data in epochs:
        if sec >= max(durations):
            break
        choice = select(data, approx, mask, mode)
        if choice is not None:
            ids, pdop = choice
            selected.append((sec, names[ids], data[ids], pdop))

    summary = []
    for duration in durations:
        sample = [r for r in selected if r[0] < duration]
        times, names, arrays, pdops = zip(*sample)
        groups = np.repeat(np.arange(len(sample)), list(map(len, arrays)))
        data = np.vstack(arrays)
        x, biases = solve(data, groups, approx)
        east, north, up = local(REF)[0] @ (x-REF)
        raw = model(REF, data)[0]
        residual = raw-biases[groups]
        clocks = biases/C*1e9
        drift = np.polyfit(times, clocks, 1)[0] if len(times)>1 else np.nan
        summary.append(dict(seconds=duration, epochs=len(times), observations=len(data),
                            X_m=x[0], Y_m=x[1], Z_m=x[2], dX_m=x[0]-REF[0],
                            dY_m=x[1]-REF[1], dZ_m=x[2]-REF[2], E_m=east, N_m=north,
                            U_m=up, horizontal_m=np.hypot(east,north),
                            error_3D_m=np.linalg.norm(x-REF), clock_mean_ns=clocks.mean(),
                            drift_ns_s=drift, raw_mean_m=raw.mean(), raw_std_m=raw.std(),
                            mean_m=residual.mean(), std_m=residual.std()))
        frame = pd.DataFrame(dict(time_s=np.array(times)[groups], sv=np.concatenate(names),
                                  PDOP=np.array(pdops)[groups], P_IF_m=data[:,3],
                                  reference_m=data[:,3]-residual, clock_ns=clocks[groups],
                                  raw_m=raw, residual_m=residual))
        frame.to_csv(out/f"data_{duration}s.csv", index=False)
        stats = frame.groupby("sv").residual_m.agg(["size","mean",lambda a: a.std(ddof=0)])
        stats.columns = ["count","mean_m","std_m"]
        stats.to_csv(out/f"stats_{duration}s.csv")
        fig, ax = plt.subplots(2, 1, figsize=(10,6), sharex=True, layout="constrained")
        fig.suptitle(f"ALIC  •  13 января 2025  •  Вариант {number}  •  {duration} с")
        for sv, g in frame.groupby("sv"):
            ax[0].plot(g.time_s, g.residual_m, ".-", label=sv, lw=1)
        ax[0].legend(ncol=5, fontsize=8, loc="upper left", bbox_to_anchor=(0,1.35))
        ax[0].set_ylabel("Измерение − модель, м")
        ax[1].plot(times, clocks, ".-", color="teal")
        ax[1].set_ylabel("Смещение часов, нс")
        ax[1].set_xlabel("Секунды от 00:00 GPS")
        for a in ax:
            a.grid(alpha=.25)
            a.set_xlim(-duration*.02,duration)
        fig.savefig(out/f"plot_{duration}s.png", dpi=150)
        plt.close(fig)
    df = pd.DataFrame(summary)
    df.to_csv(out/"summary.csv", index=False)
    print(number, df[["seconds","epochs","horizontal_m","U_m","std_m"]].round(3).to_string(index=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--variant", type=int, choices=VAR)
    args = parser.parse_args()
    epochs = list(observations())
    first = epochs[0][2]
    approx, _ = solve(first, np.zeros(len(first), dtype=int),
                      np.array([-3052052.7249, 3212835.9727, -3545104.5766]))
    for number in ([args.variant] if args.variant else VAR):
        calculate(number, epochs, approx)

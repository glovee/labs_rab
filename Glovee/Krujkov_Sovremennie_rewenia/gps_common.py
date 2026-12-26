"""Общие вычисления для GPS. Время в секундах, углы в радианах."""
from dataclasses import dataclass
import numpy as np

MU = 3.986005e14
WE = 7.2921151467e-5


@dataclass(frozen=True)
class Orbit:
    sqrtA: float
    Eccentricity: float
    DeltaN: float
    M0: float
    Toe: float
    omega: float
    Io: float
    IDOT: float
    Omega0: float
    OmegaDot: float
    Cus: float
    Cuc: float
    Crs: float
    Crc: float
    Cis: float
    Cic: float

    @classmethod
    def from_record(cls, record):
        """Поля GeoRinex или словарь парсера первой работы."""
        if isinstance(record, dict):
            aliases = {"Eccentricity": "e", "DeltaN": "dn", "Io": "i0"}
            return cls(**{k: record[aliases.get(k, k)] for k in cls.__annotations__})
        return cls(**{k: getattr(record, k) for k in cls.__annotations__})


def orbit_ecef(e: Orbit, tk, rotation=WE):
    """Положение в ECEF (м) и эксцентрическая аномалия через tk секунд от Toe."""
    a = e.sqrtA**2
    ecc = e.Eccentricity
    m = e.M0 + (np.sqrt(MU/a**3) + e.DeltaN)*tk
    E = m
    for _ in range(6):
        E -= (E - ecc*np.sin(E) - m)/(1 - ecc*np.cos(E))
    phi = np.arctan2(np.sqrt(1-ecc**2)*np.sin(E), np.cos(E)-ecc) + e.omega
    s, c = np.sin(2*phi), np.cos(2*phi)
    u = phi + e.Cus*s + e.Cuc*c
    r = a*(1-ecc*np.cos(E)) + e.Crs*s + e.Crc*c
    i = e.Io + e.IDOT*tk + e.Cis*s + e.Cic*c
    om = e.Omega0 + (e.OmegaDot-rotation)*tk - rotation*e.Toe
    x, y = r*np.cos(u), r*np.sin(u)
    return np.array([x*np.cos(om)-y*np.cos(i)*np.sin(om),
            x*np.sin(om)+y*np.cos(i)*np.cos(om), y*np.sin(i)]), E


def geodetic(x, y, z):
    """ECEF → широта, долгота (рад), высота (м) на WGS-84. Допускает массивы."""
    lon, q, e2 = np.arctan2(y, x), np.hypot(x, y), 0.00669437999014
    lat = np.arctan2(z, q*(1-e2))
    for _ in range(7):
        N = 6378137/np.sqrt(1-e2*np.sin(lat)**2)
        lat = np.arctan2(z+N*e2*np.sin(lat), q)
    return lat, lon, q/np.cos(lat)-N

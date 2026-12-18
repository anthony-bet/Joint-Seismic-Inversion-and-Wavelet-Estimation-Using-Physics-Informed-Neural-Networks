"""Kinematics only: same depth cells, two velocities, TWT in milliseconds.

The baseline TWT edges are regular. Each cell has dz=Vp_base*dt/2000 m;
monitor duration is 2000*dz/Vp_monitor ms. No compaction or reference shifts.
Values live on cells (N), arrival times and cumulative shifts on edges (N+1).
"""
from dataclasses import asdict, dataclass
import json
from pathlib import Path
import numpy as np


@dataclass(frozen=True)
class Parameters:
    start_ms: float = 1000.
    duration_ms: float = 1200.
    dt_ms: float = 2.
    vp_top: float = 2400.
    vp_middle: float = 3000.
    vp_bottom: float = 3600.
    zone_a_top_ms: float = 1300.
    zone_a_width_ms: float = 200.
    zone_a_percent: float = 10.
    zone_b_top_ms: float = 1700.
    zone_b_width_ms: float = 200.
    zone_b_percent: float = 0.
    datum_ms: float = 0.


@dataclass
class SyntheticModel:
    parameters: Parameters
    time_base_ms: np.ndarray
    time_monitor_ms: np.ndarray
    depth_edges_m: np.ndarray
    vp_base: np.ndarray
    vp_monitor: np.ndarray
    delta_shift_ms: np.ndarray
    shift_ms: np.ndarray

    @property
    def cells(self):
        return len(self.vp_base)

    @property
    def dt_monitor_ms(self):
        return np.diff(self.time_monitor_ms)


def simulate(parameters=Parameters()):
    p = parameters
    values = np.array(list(asdict(p).values()), dtype=float)
    if not np.isfinite(values).all() or p.dt_ms <= 0 or p.duration_ms <= 0:
        raise ValueError('Parâmetros finitos, duração e amostragem positivas são necessários.')
    cells = int(round(p.duration_ms/p.dt_ms))
    if cells < 2 or cells > 10000 or not np.isclose(cells*p.dt_ms, p.duration_ms, rtol=0, atol=1e-8):
        raise ValueError('A duração deve conter de 2 a 10000 intervalos completos.')
    if min(p.vp_top, p.vp_middle, p.vp_bottom) <= 0 or min(p.zone_a_width_ms, p.zone_b_width_ms) <= 0:
        raise ValueError('Vp e espessuras temporais devem ser positivos.')
    edges = p.start_ms + np.arange(cells+1, dtype=float)*p.dt_ms
    centers = (edges[:-1]+edges[1:])/2
    first, second = p.start_ms+p.duration_ms/3, p.start_ms+2*p.duration_ms/3
    base = np.where(centers < first, p.vp_top, np.where(centers < second, p.vp_middle, p.vp_bottom))
    change = np.zeros(cells)
    for top, width, percent in ((p.zone_a_top_ms, p.zone_a_width_ms, p.zone_a_percent),
                                (p.zone_b_top_ms, p.zone_b_width_ms, p.zone_b_percent)):
        change[(centers >= top) & (centers < top+width)] += percent/100
    monitor = base*(1+change)
    if (monitor <= 0).any():
        raise ValueError('As mudanças somadas devem preservar Vp monitor positivo.')
    delta = p.dt_ms*(base/monitor-1)
    shift = np.r_[p.datum_ms, p.datum_ms+np.cumsum(delta)]
    monitor_edges = edges+shift
    if (np.diff(monitor_edges) <= 0).any():
        raise ValueError('Os tempos monitor devem permanecer estritamente crescentes.')
    depth = np.r_[0., np.cumsum(base*p.dt_ms/2000)]
    return SyntheticModel(p, edges, monitor_edges, depth, base, monitor, delta, shift)


def ricker_marker(time_ms, arrival_ms, frequency_hz=25.):
    """Unit-amplitude marker for one reflector, not an amplitude inversion model."""
    a = (np.pi*frequency_hz*(np.asarray(time_ms)-arrival_ms)/1000)**2
    return (1-2*a)*np.exp(-a)


def export_csv(model, path):
    """One row per interval, with both bounding event times; JSON records setup."""
    path = Path(path)
    sidecar = path.with_suffix('.json')
    if path.exists() or sidecar.exists():
        raise FileExistsError('Escolha um nome novo para preservar a exportação existente.')
    n = model.cells
    table = np.column_stack((np.arange(n), model.time_base_ms[:-1], model.time_base_ms[1:],
        model.time_monitor_ms[:-1], model.time_monitor_ms[1:], model.vp_base, model.vp_monitor,
        model.depth_edges_m[:-1], model.depth_edges_m[1:],
        np.full(n, model.parameters.dt_ms), model.dt_monitor_ms, model.delta_shift_ms,
        model.shift_ms[:-1], model.shift_ms[1:]))
    header = 'k,t_base_top_ms,t_base_bottom_ms,t_monitor_top_ms,t_monitor_bottom_ms,vp_base_m_s,vp_monitor_m_s,z_top_relative_m,z_bottom_relative_m,dt_base_ms,dt_monitor_ms,delta_shift_ms,S_top_ms,S_bottom_ms'
    np.savetxt(path, table, delimiter=',', header=header, comments='', fmt='%.12g')
    sidecar.write_text(json.dumps(dict(parameters=asdict(model.parameters),
        convention='TWT ms; same depth cells; no compaction; z relative to section top',
        sampling='Vp and delta: N intervals; S and arrival times: N+1 edges',
        zones='Cell-center membership on baseline TWT; changes add in overlapping zones',
        marker='One identical 25 Hz Ricker reflector marker; fixed amplitude, no reflectivity inversion'),
        indent=2, ensure_ascii=False), encoding='utf-8')
    return path

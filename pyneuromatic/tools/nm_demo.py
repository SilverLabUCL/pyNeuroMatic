"""Demo data (#598): simulated recordings to try pyNeuroMatic on.

``nm.folders.new_demo()`` makes a folder **Demo** with a data series
**Record** of two channels:

- **A**: the membrane potential (mV) of an integrate-and-fire granule cell
  (:class:`NMModelIAF`) driven by channel B's conductance through
  :class:`NMConductanceAMPA` (reversal 0 mV), with recording noise
  (:func:`simulated_iaf`): the recording, with spikes.
- **B**: its AMPA-receptor conductance (nS), events at random onsets
  (:func:`simulated_ampa`): the input, as a dynamic clamp's command.

As in a recording, the signal recorded comes first (ADC0) and the stimulus
after; channel A is also what opens first.

The input rate rises across the epochs (100 to 250 Hz), so the cell fires
more in later epochs: an input-output relation to find with Stats or Spike.
The same seed makes the same data, so tutorials and screenshots match.
"""
from __future__ import annotations

import math
from collections.abc import Sequence
from typing import TYPE_CHECKING, Optional, Union

import numpy as np

from pyneuromatic.tools.nm_conductance import NMConductanceAMPA
from pyneuromatic.tools.nm_model import NMModelIAF
from pyneuromatic.tools.nm_pulse_func import NMPulseFuncSynExp

if TYPE_CHECKING:
    from pyneuromatic.core.nm_folder import NMFolder

Seed = Optional[Union[int, Sequence[int]]]  # for numpy's default_rng (Python 3.9)

# The Demo folder's recordings
DEMO_PREFIX = "Record"
DEMO_EPOCHS = 10
DEMO_DURATION = 200.0  # ms
DEMO_XDELTA = 0.05  # ms
DEMO_RATES = (100.0, 250.0)  # Hz: the AMPA input rate, first and last epoch
DEMO_PEAK = 1.0  # nS: the AMPA events' typical peak (enough to fire the cell)
DEMO_V_NOISE = 0.3  # mV: channel A's recording noise


def simulated_ampa(
    seed: Seed = 7,
    duration: float = 200.0,
    xdelta: float = 0.05,
    rate: float = 60.0,
    peak: float = 0.5,
    noise: float = 0.015,
) -> tuple[np.ndarray, np.ndarray]:
    """A simulated recording of AMPA conductances.

    Events at random (Poisson, *rate* Hz) onsets over *duration* ms, each an
    AMPA waveform (:class:`NMPulseFuncSynExp`: fast rise, ~1.5 ms decay)
    with a random peak (lognormal, about *peak* nS), on Gaussian noise of
    stdv *noise* nS, smoothed a little as a recording's filter would.
    Returns ``(x, g)``: time (ms) and conductance (nS).
    """
    rng = np.random.default_rng(seed)
    n_points = int(round(duration / xdelta))
    x = np.arange(n_points) * xdelta
    g = np.zeros(n_points)
    ampa = NMPulseFuncSynExp(tau_rise=0.2, tau_decay=1.5, power=2.0)
    n_events = rng.poisson(rate * duration / 1000.0)
    onsets = np.sort(rng.uniform(5.0, duration - 10.0, n_events))
    for onset in onsets:
        amp = rng.lognormal(mean=np.log(peak), sigma=0.35)
        g += ampa.waveform(n_points, 0.0, xdelta, amp=amp, onset=onset,
                           duration=math.inf)
    return x, g + noise * _smoothed_noise(rng, n_points)


def simulated_iaf(
    g: np.ndarray,
    xdelta: float = 0.05,
    seed: Seed = 7,
    noise: float = DEMO_V_NOISE,
) -> np.ndarray:
    """The membrane potential (mV) of an integrate-and-fire granule cell
    (:class:`NMModelIAF`'s defaults) driven by AMPA conductance *g* (nS,
    one value per *xdelta* ms; below 0 taken as 0), with Gaussian
    recording noise of stdv *noise* mV, smoothed as :func:`simulated_ampa`'s."""
    g = np.clip(np.asarray(g, dtype=float), 0.0, None)  # a conductance isn't < 0
    model = NMModelIAF()
    model.conductances.add("AMPA", NMConductanceAMPA())
    n_points = len(g)
    v = model.simulate(n_points, 0.0, xdelta, np.zeros(n_points), g_ext={"AMPA": g})["V"]
    rng = np.random.default_rng(seed)
    return v + noise * _smoothed_noise(rng, n_points)


def demo_rates(n_epochs: int = DEMO_EPOCHS) -> np.ndarray:
    """The AMPA input rate (Hz) of each epoch: rising from first to last."""
    return np.linspace(DEMO_RATES[0], DEMO_RATES[1], n_epochs)


def fill_demo_folder(folder: NMFolder, n_epochs: int = DEMO_EPOCHS, seed: int = 0) -> None:
    """Add the Demo recordings to *folder*: data series Record, channels
    A (membrane potential, mV) and B (AMPA conductance, nS), *n_epochs*
    epochs (see the module's docstring)."""
    from pyneuromatic.io.base import make_data_name

    xscale = {"start": 0.0, "delta": DEMO_XDELTA, "label": "Time", "units": "ms"}
    yscales = ({"label": "Membrane potential", "units": "mV"},
               {"label": "AMPA conductance", "units": "nS"})
    matches = {}
    for epoch, rate in enumerate(demo_rates(n_epochs)):
        _x, g = simulated_ampa(seed=(seed, epoch, 0), duration=DEMO_DURATION,
                               xdelta=DEMO_XDELTA, rate=rate, peak=DEMO_PEAK)
        v = simulated_iaf(g, DEMO_XDELTA, seed=(seed, epoch, 1))
        for channel, (values, yscale) in enumerate(zip((v, g), yscales)):  # A: Vm
            data = folder.data.new(make_data_name(DEMO_PREFIX, channel, epoch),
                                   xscale=xscale, yscale=yscale)
            data.nparray = values
            data.notes.add("demo: AMPA input at %.0f Hz (seed %d)" % (rate, seed),
                           readonly=True)
            matches[("AB"[channel], epoch)] = data
    folder.build_dataseries(DEMO_PREFIX, matches)
    folder.notes.add(
        "Demo data: an integrate-and-fire granule cell (channel A, mV) driven by "
        "simulated AMPA conductances (channel B, nS); the input rate rises "
        "from %.0f to %.0f Hz across the epochs" % DEMO_RATES, readonly=True)


def _smoothed_noise(rng: np.random.Generator, n_points: int) -> np.ndarray:
    """Gaussian noise of stdv 1, smoothed over ~0.2 ms (at 0.05 ms steps)."""
    white = rng.normal(0.0, 1.0, n_points + 20)
    kernel = np.exp(-np.arange(20) / 4.0)
    smooth = np.convolve(white, kernel / np.sqrt(np.sum(kernel ** 2)), "valid")
    return smooth[:n_points]


__all__ = ["DEMO_EPOCHS", "DEMO_PREFIX", "demo_rates", "fill_demo_folder",
           "simulated_ampa", "simulated_iaf"]

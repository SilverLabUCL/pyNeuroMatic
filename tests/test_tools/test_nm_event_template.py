"""Template matching (#673, step 6a): a function's or a data array's
template, normalized to rise from 0 to +1 with its baseline part of it;
each event's onset where the criterion peaks + the baseline, as iNM."""
import math

import numpy as np
import pytest

import pyneuromatic.core.nm_command_history as nmch
from pyneuromatic.core import nm_math
from pyneuromatic.core.nm_data import NMData
from pyneuromatic.core.nm_manager import NMManager
from pyneuromatic.tools.nm_tool_event import NMToolEventConfig, data_from_path
from pyneuromatic.tools.nm_tool_utilities import find_events_nmdata, next_event_search_x

DX = 0.05  # ms


def _command():
    return nmch.get_command_history().buffer[-1]["command"]


def _trace(times, amplitude=-1.0, noise=0.05, n=4000, seed=3, tau1=0.3, tau2=3.0):
    """A trace (dx 0.05 ms) of 2-exp events starting at *times*."""
    x = np.arange(n) * DX
    y = np.random.default_rng(seed).normal(0.0, noise, n)
    shape = nm_math.template_function("2-exp", tau1, tau2, 0.0, 20.0, DX)
    for t0 in times:
        i = int(round(t0 / DX))
        m = min(len(shape), n - i)
        y[i:i + m] += amplitude * shape[:m]
    return NMData(name="trace", nparray=y, xscale={"start": 0.0, "delta": DX, "units": "ms"})


# --- Function templates, as iNM's MatchTemplateMake ----------------------------------

def test_template_function_2exp():
    tpl = nm_math.template_function("2-exp", 0.5, 3.0, 2.0, 8.0, 0.1)
    assert len(tpl) == 100  # (baseline + duration) / dx
    assert np.all(tpl[:21] == 0.0)  # the baseline, to its last point (x = 2)
    assert tpl.max() == pytest.approx(1.0) and tpl[21] > 0
    t = np.arange(100) * 0.1 - 2.0
    expected = (1 - np.exp(-t / 0.5)) * np.exp(-t / 3.0)
    expected[t <= 0] = 0
    np.testing.assert_allclose(tpl, expected / expected.max())


def test_template_function_alpha():
    tpl = nm_math.template_function("alpha", 1.0, 0.0, 0.0, 10.0, 0.1)
    assert tpl[0] == 0.0 and tpl.max() == pytest.approx(1.0)
    assert int(np.argmax(tpl)) == 10  # the alpha function peaks at tau


@pytest.mark.parametrize("args", [("boxcar", 1, 1, 0, 8, 0.1), ("2-exp", 0, 1, 0, 8, 0.1),
                                  ("2-exp", 1, 0, 0, 8, 0.1), ("2-exp", 1, 1, -1, 8, 0.1),
                                  ("2-exp", 1, 1, 0, 0, 0.1), ("2-exp", 1, 1, 0, 8, 0)])
def test_template_function_errors(args):
    with pytest.raises(ValueError):
        nm_math.template_function(*args)


# --- Normalization: from 0 (the baseline's mean) to +1 ------------------------------

def test_normalize_a_negative_going_average():
    # An average of EPSCs: an offset baseline, then downward
    avg = np.concatenate([np.full(20, -50.0), -50.0 - 30.0 * np.exp(-np.arange(60) / 10.0)])
    tpl = nm_math.normalize_template(avg, baseline_points=20)
    assert tpl[:20] == pytest.approx(np.zeros(20))
    assert tpl.max() == pytest.approx(1.0) and tpl.min() >= -1e-12  # rises to +1


def test_normalize_without_a_baseline():
    # Its 0 as it is (as iNM's templates); divided by its peak
    tpl = nm_math.normalize_template(np.array([0.0, 2.0, 4.0, 1.0]))
    np.testing.assert_allclose(tpl, [0.0, 0.5, 1.0, 0.25])
    tpl = nm_math.normalize_template(np.array([0.0, -2.0, -4.0, np.nan]))
    np.testing.assert_allclose(tpl, [0.0, 0.5, 1.0, 0.0])  # NaN: 0
    with pytest.raises(ValueError):
        nm_math.normalize_template(np.zeros(5))


def test_criterion_sign_is_the_events():
    # A negative-going template, normalized, gives negative events a negative criterion
    data = _trace([50.0], amplitude=-1.0)
    raw = -nm_math.template_function("2-exp", 0.3, 3.0, 1.0, 10.0, DX)  # downward
    crit = nm_math.match_template(data.nparray, nm_math.normalize_template(raw, 20))
    assert crit.min() < -4 and abs(crit.min()) > crit.max()


# --- Detection, as iNM ----------------------------------------------------------------

def _find(data, template, baseline, **kwargs):
    args = dict(algorithm="template", polarity="negative", template=template,
                criterion_threshold=4.0, template_baseline=baseline, peak_search=True,
                peak_avg=0.5, peak_nstdv=1.0, peak_limit=3.0, onset_limit=2.0)
    args.update(kwargs)
    return find_events_nmdata(data, **args)


def test_onsets_at_the_embedded_events():
    # 72: on 60's decay, past its template's window (12 ms; an event inside
    # it spoils the fit, as on Demo: a shorter template then)
    times = [20.0, 60.0, 72.0, 120.0, 150.0]
    data = _trace(times)
    tpl = nm_math.template_function("2-exp", 0.3, 3.0, 2.0, 10.0, DX)
    result = _find(data, tpl, 2.0)
    np.testing.assert_allclose(result["onset_times"], times, atol=DX + 1e-9)
    # Each crossing comes before its onset (the criterion rises into the baseline)
    assert all(x < onset for x, onset in zip(result["detect_times"], result["onset_times"]))
    # Each peak in the data, after its onset
    assert all(onset < peak <= onset + 3.0
               for onset, peak in zip(result["onset_times"], result["peak_times"]))


def test_positive_events():
    times = [30.0, 90.0]
    data = _trace(times, amplitude=+1.0)
    tpl = nm_math.template_function("2-exp", 0.3, 3.0, 1.0, 10.0, DX)
    result = _find(data, tpl, 1.0, polarity="positive")
    np.testing.assert_allclose(result["onset_times"], times, atol=DX + 1e-9)
    assert _find(data, tpl, 1.0)["detect_times"] == []  # negative: none


def test_next_search_one_point_past_the_peak():
    assert next_event_search_x(10.0, 12.0, 0.05, 1, t_onset=11.0) == pytest.approx(12.05)
    assert next_event_search_x(10.0, None, 0.05, 1, t_onset=11.0) == pytest.approx(11.05)
    assert next_event_search_x(10.0, None, 0.05, 1, 3.0, t_onset=11.0) == pytest.approx(13.0)


def test_a_peak_not_found_is_rejected():
    data = _trace([50.0])
    tpl = nm_math.template_function("2-exp", 0.3, 3.0, 2.0, 10.0, DX)
    result = _find(data, tpl, 2.0, peak_nstdv=100.0)  # never far enough
    assert result["detect_times"] == [] and len(result["reject_times"]) == 1
    assert result["reject_onset_times"][0] == pytest.approx(50.0, abs=DX + 1e-9)


# --- The tool: the template set by one replayable command ---------------------------

@pytest.fixture()
def nm():
    manager = NMManager(quiet=True, command_history=True)
    folder = manager.folders.new("T")
    series = folder.new_dataseries("Record", n_channels=1, n_epochs=2, n_points=4000,
                                   dx=DX, x_units="ms")
    for i, d in enumerate(series.channels["A"].data):
        d.nparray = _trace([20.0 + 5 * i, 80.0, 150.0], seed=i).nparray
    manager.event.algorithm = "template"
    manager.event.polarity = "negative"
    return manager


def test_set_template_function(nm):
    nm.event.set_template_function("alpha", tau1=0.5, tau2=0.0, baseline=1.0, duration=6.0)
    assert _command() == ("nm.event.set_template_function('alpha', tau1=0.5, tau2=0.0, "
                          "baseline=1.0, duration=6.0)")
    assert nm.event.template_source == "function"
    assert nm.event.template_function == {"function": "alpha", "tau1": 0.5, "tau2": 0.0,
                                          "baseline": 1.0, "duration": 6.0}
    assert nm.event.template_baseline == 1.0
    with pytest.raises(ValueError):
        nm.event.set_template_function("2-exp", tau1=0.5, tau2=0.0)


def test_the_default_template_is_inms_function(nm):
    assert nm.event.template_source == "function"
    assert nm.event.template_function == {"function": "2-exp", "tau1": 2.0, "tau2": 3.0,
                                          "baseline": 4.0, "duration": 8.0}


def test_template_data_by_reference(nm):
    folder = nm.folders["T"]
    shape = nm_math.template_function("2-exp", 0.3, 3.0, 2.0, 10.0, DX)
    avg = folder.data.new("Avg", nparray=-5.0 * shape - 1.0,
                          xscale={"start": -2.0, "delta": DX, "units": "ms"})
    nm.event.template_data = avg
    assert _command() == "nm.event.template_data = nm.folders['T'].data['Avg']"
    assert nm.event.template_source == "data" and nm.event.template is None
    nm.event.template_baseline = 2.0
    data = folder.dataseries["Record"].channels["A"].data[0]
    np.testing.assert_allclose(nm.event.template_for(data), shape, atol=1e-12)
    # The command, run again
    nm.event.template_data = None
    assert nm.event.template_source == "function"
    exec(_command_of_setting(avg), {"nm": nm})
    assert nm.event.template_data is avg
    # Another sample interval: an error
    avg.xscale.delta = 0.1
    with pytest.raises(ValueError):
        nm.event.template_for(data)


def _command_of_setting(avg):
    return "nm.event.template_data = nm.folders['T'].data['%s']" % avg.name


def test_data_from_path(nm):
    folder = nm.folders["T"]
    d = folder.dataseries["Record"].channels["A"].data[0]
    assert data_from_path(nm, d._nm_obj_path) is d
    assert data_from_path(nm, "folders['T'].data['Nope']") is None
    assert data_from_path(nm, "folders['Nope'].data['x']") is None
    assert data_from_path(nm, "") is None and data_from_path(None, d._nm_obj_path) is None


def test_kept_in_event_toml(nm, tmp_path):
    folder = nm.folders["T"]
    avg = folder.data.new("Avg", nparray=np.r_[np.zeros(10), -np.ones(30)],
                          xscale={"start": 0.0, "delta": DX, "units": "ms"})
    nm.event.template_data = avg
    nm.event.template_baseline = 0.5
    config = NMToolEventConfig()
    nm.event.keep_template(config)
    path = config.save(tmp_path / "event.toml")
    saved = NMToolEventConfig.load(path)
    assert saved.template_source == "data"
    assert saved.template_data == "folders['T'].data['Avg']"
    other = NMManager(quiet=True).event
    other.load_template(saved, nm)
    assert other.template_data is avg and other.template_baseline == 0.5
    # Not open: the function's
    other = NMManager(quiet=True).event
    other.load_template(saved, NMManager(quiet=True))
    assert other.template_source == "function" and other.template_data is None
    # A function's
    nm.event.set_template_function("2-exp", tau1=0.4, tau2=2.5, baseline=1.5, duration=9.0)
    nm.event.keep_template(config)
    other = NMManager(quiet=True).event
    other.load_template(NMToolEventConfig.load(config.save(tmp_path / "e2.toml")))
    assert other.template_function == nm.event.template_function
    # A script's array isn't kept: the function's
    nm.event.template = np.ones(5)
    nm.event.keep_template(config)
    assert config.template_source == "function"


def test_criterion_cache_follows_the_template(nm):
    data = nm.folders["T"].dataseries["Record"].channels["A"].data[0]
    nm.event.set_template_function("2-exp", tau1=0.3, tau2=3.0, baseline=2.0, duration=10.0)
    first = nm.event._get_match_criterion(data)
    assert nm.event._get_match_criterion(data) is first  # cached
    nm.event.set_template_function("2-exp", tau1=0.3, tau2=6.0, baseline=2.0, duration=10.0)
    second = nm.event._get_match_criterion(data)
    assert second is not first and not np.allclose(second, first)  # a new template
    data.nparray[100:110] += 10.0  # its values changed, in place
    assert not np.array_equal(nm.event._get_match_criterion(data), second)


def test_a_run_with_a_function_template(nm):
    nm.event.set_template_function("2-exp", tau1=0.3, tau2=3.0, baseline=2.0, duration=10.0)
    series = nm.folders["T"].dataseries["Record"]
    nm.event.run_selection(series, channel="A", epochs="all")
    tf = nm.event.toolfolder
    for epoch, first in ((0, 20.0), (1, 25.0)):
        onsets = [e["onset"] for e in nm.event.table(tf) if e["epoch"] == epoch]
        np.testing.assert_allclose(onsets, [first, 80.0, 150.0], atol=DX + 1e-9)
    tpl = tf.data["EV_template"]
    assert tpl.nparray.max() == pytest.approx(1.0) and tpl.xscale.delta == DX
    note = [n["note"] for n in tf.notes if n["note"].startswith("NMEvent:")][-1]
    assert "template 4, negative" in note
    assert "template 2-exp tau1 0.3, tau2 3, duration 10, baseline 2" in note
    # Find next finds the run's events, from one point past each peak
    data = series.channels["A"].data[0]
    found, start = [], -math.inf
    while (event := nm.event.find_next_event(data, start)) is not None:
        found.append(event["t_onset"])
        start = nm.event.next_search_x(data, event["t_event"], event["t_peak"],
                                       event["t_onset"])
    assert found == [e["onset"] for e in nm.event.table(tf) if e["epoch"] == 0]


def test_threshold_then_the_average_as_template():
    # The usual workflow: Threshold, the events' waveforms, their average.
    # Short (1 ms before, 3 after): Demo's events are close together, and a
    # longer template's window often holds a second event, so fits worse
    nm = NMManager(quiet=True)
    folder = nm.folders.new_demo()
    series = folder.dataseries["Record"]
    nm.event.threshold = 0.3
    nm.event.run_selection(series, channel="B", epochs="all")
    tf = nm.event.toolfolder
    waves = nm.event.waveforms(tf, before=1.0, after=3.0, align="onset", to="folder")
    avg = np.nanmean([w.nparray for w in waves], axis=0)
    template = folder.data.new("Avg_EVT", nparray=avg, xscale={
        "start": -1.0, "delta": waves[0].xscale.delta, "units": "ms"})
    nm.event.algorithm = "template"
    nm.event.template_data = template
    nm.event.template_baseline = 1.0  # the waveforms' Before
    nm.event.run_selection(series, channel="B", epochs="all")
    found = nm.event.table(nm.event.toolfolder)
    assert len(found) >= len(nm.event.table(tf)) * 0.8  # most of Threshold's, at least


def test_baseline_over_the_templates_baseline(nm):
    # Template (#673): EV_base is the data's mean over the template's
    # baseline just before each onset (Threshold's window isn't used)
    from pyneuromatic.tools.nm_tool_event import event_baseline
    nm.event.set_template_function("2-exp", tau1=0.3, tau2=3.0, baseline=2.0, duration=10.0)
    nm.event.baseline_avg, nm.event.baseline_dt = 0.5, 10.0  # (not used)
    series = nm.folders["T"].dataseries["Record"]
    nm.event.run_selection(series, channel="A", epochs=["E0"])
    data = series.channels["A"].data[0]
    for event in nm.event.table(nm.event.toolfolder):
        expected = event_baseline(data, event["onset"] - 1.0, 2.0, 0.0)
        assert event["base"] == pytest.approx(expected)
        x = np.arange(len(data.nparray)) * DX
        window = (x >= event["onset"] - 2.0 - 1e-9) & (x <= event["onset"] + 1e-9)
        assert event["base"] == pytest.approx(float(np.mean(data.nparray[window])))
    assert nm.event.baseline_window(10.0, 12.0) == (11.0, 2.0)
    assert nm.event.baseline_window(10.0) == (11.0, 2.0)  # no onset: crossing + baseline
    nm.event.algorithm = "threshold"
    assert nm.event.baseline_window(10.0, 12.0) == (0.0, 0.5)  # dt before, avg wide

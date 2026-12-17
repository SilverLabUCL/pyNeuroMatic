"""Home (#592): the tool rail's first panel, shown when pyNM starts.

The pyNeuroMatic logo (icons/logo.png, or logo-dark.png on a dark
background, #635), its version, how to get started (tied to the window's
layout: the File menu, the selection strip, the Plot's < >, the
tool rail), and buttons to open data or the demo data (#598) and to visit
the project's page. Not a tool: no Run, Progress or results tab; the Plot,
Table and Browser on the right are as they are, so data opened from here
shows there straight away.
With no data, the Plot shows a simulated recording of AMPA conductances
(:func:`~pyneuromatic.tools.nm_demo.simulated_ampa`), in the logo's red.
"""
from __future__ import annotations

from pathlib import Path

from PyQt6 import QtCore, QtGui, QtWidgets

from pyneuromatic.tools.nm_demo import simulated_ampa  # Home's Plot (and the Demo's)

ICONS = Path(__file__).resolve().parent / "icons"
GITHUB_URL = "https://github.com/SilverLabUCL/pyNeuroMatic"

GETTING_STARTED = (
    "<ol style='margin-left: 0px; -qt-list-indent: 1;'>"
    "<li><b>Open data</b>: File › Open / Import… (ABF, AxoGraph, Igor pxp), "
    "or the button below. Each file becomes a folder in local memory. "
    "No data yet? <b>Open Demo Data</b> makes a folder of simulated "
    "recordings to try the tools on.</li>"
    "<li><b>Choose what to analyse</b> in the strip above: Folder, Data "
    "Series, Channel, Epoch Set.</li>"
    "<li><b>Step through traces</b> with &lt; &gt; above the Plot.</li>"
    "<li><b>Pick a tool</b> on the left (Main, Stats, Fit, Spike), "
    "adjust tool parameters on the tool's tab #1, then "
    "<b>Run</b>.</li>"
    "</ol>"
    "<p>Results are saved in subfolders (Stats_, Spike_, Fit_…) that are "
    "listed in each tool's tab #2 and in the Browser; Main's outputs (e.g. "
    "Avg_Record_All_A0) are data series of the folder, listed in Main2.</p>"
    "<p>Every action is a command (bottom): History › Commands shows how to repeat actions "
    "in Python, and File › Export History… saves them as a script.</p>"
    "<p>Preferences › General › Start with: the tool selected on start-up.</p>"
)


LOGO_RED = "#CB0000"  # the logo's trace (R 203, G 0, B 0)


class HomePanel(QtWidgets.QWidget):
    """Home: the logo, version, getting started, Open / Import…, Open Demo
    Data and GitHub."""

    LOGO_HEIGHT = 100  # pixels (the logo is about 3.4 times as wide)

    # Open / Import…: the File menu's (the app connects it)
    open_requested = QtCore.pyqtSignal()
    # Open Demo Data: the File menu's (the app connects it, #598)
    demo_requested = QtCore.pyqtSignal()

    def __init__(self, parent: QtWidgets.QWidget | None = None) -> None:
        super().__init__(parent)
        import pyneuromatic

        layout = QtWidgets.QVBoxLayout(self)
        layout.setContentsMargins(12, 12, 12, 12)
        layout.setSpacing(10)

        # The logo (its trace's two spikes the M), with the version below
        self.logo_label = QtWidgets.QLabel(self)
        self._show_logo()
        self.logo_label.setAccessibleName("pyNeuroMatic")
        center = QtCore.Qt.AlignmentFlag.AlignHCenter
        layout.addWidget(self.logo_label, alignment=center)  # centred in the panel
        self.version_label = QtWidgets.QLabel(f"Version {pyneuromatic.__version__}", self)
        self.version_label.setEnabled(False)  # grey: a note
        layout.addWidget(self.version_label, alignment=center)  # under the logo

        title = QtWidgets.QLabel("Getting started", self)
        font = title.font()
        font.setBold(True)
        font.setPointSizeF(font.pointSizeF() * 1.15)
        title.setFont(font)
        layout.addWidget(title)
        self.steps_label = QtWidgets.QLabel(GETTING_STARTED, self)
        self.steps_label.setWordWrap(True)
        self.steps_label.setTextFormat(QtCore.Qt.TextFormat.RichText)
        layout.addWidget(self.steps_label)

        buttons = QtWidgets.QHBoxLayout()
        self.open_button = QtWidgets.QPushButton("Open / Import…", self)
        self.open_button.setToolTip(
            "Import ABF, AxoGraph or Igor files, one folder per file (as File › "
            "Open / Import…)")
        self.open_button.clicked.connect(lambda _checked=False: self.open_requested.emit())
        buttons.addWidget(self.open_button)
        self.demo_button = QtWidgets.QPushButton("Open Demo Data", self)
        self.demo_button.setToolTip(
            "A folder of simulated recordings to try the tools on: an "
            "integrate-and-fire cell (channel A) driven by AMPA conductances (channel B)")
        self.demo_button.clicked.connect(lambda _checked=False: self.demo_requested.emit())
        buttons.addWidget(self.demo_button)
        self.github_button = QtWidgets.QPushButton("GitHub", self)
        self.github_button.setToolTip(f"The project's page, in your browser: {GITHUB_URL}")
        self.github_button.clicked.connect(lambda _checked=False: self.open_github())
        buttons.addWidget(self.github_button)
        buttons.addStretch(1)
        layout.addLayout(buttons)
        layout.addStretch(1)

    def logo_name(self) -> str:
        """The logo for the panel's background: dark text on a light one,
        light text on a dark one (#635)."""
        dark = self.palette().color(QtGui.QPalette.ColorRole.Window).lightness() < 128
        return "logo-dark.png" if dark else "logo.png"

    def _show_logo(self) -> None:
        self.logo_label.setPixmap(self._pixmap(self.logo_name(), height=self.LOGO_HEIGHT))

    def changeEvent(self, event: QtCore.QEvent) -> None:
        """A light or dark appearance chosen while open: the logo to match."""
        super().changeEvent(event)
        if event.type() == QtCore.QEvent.Type.PaletteChange:
            self._show_logo()

    @staticmethod
    def _pixmap(name: str, height: int) -> QtGui.QPixmap:
        """Icon file *name*, *height* pixels high (sharp on Retina screens)."""
        pixmap = QtGui.QPixmap(str(ICONS / name))
        if pixmap.isNull():
            return pixmap
        screen = QtGui.QGuiApplication.primaryScreen()
        ratio = screen.devicePixelRatio() if screen is not None else 1.0
        scaled = pixmap.scaledToHeight(int(height * ratio),
                                       QtCore.Qt.TransformationMode.SmoothTransformation)
        scaled.setDevicePixelRatio(ratio)
        return scaled

    def open_github(self) -> bool:
        """The project's page, in the browser (replaced in tests)."""
        return QtGui.QDesktopServices.openUrl(QtCore.QUrl(GITHUB_URL))


__all__ = ["GITHUB_URL", "HomePanel", "LOGO_RED", "simulated_ampa"]

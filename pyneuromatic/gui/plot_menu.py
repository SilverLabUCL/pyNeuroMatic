"""A plot's ⋯ menu (#467), shared by the tool plots (ValuesPlot) and
Main2's (SelectionPlot): [Plot Settings... |] Rescale, Auto Range, Keep This Range, Set
Range... | Grid | Export..., in place of pyqtgraph's "A" button and axis
menu.

A plot has one or more rows (Main2: a plot per channel, one above another,
sharing x), each a :class:`RangeRow`: whose ranges they are, its view box,
and where its kept range lives (e.g. its channel's plot settings, or the
session). From the ⋯ button the range items act on every row; from a right-
click, on the row clicked."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

from PyQt6 import QtCore, QtWidgets

from pyneuromatic.gui.range_dialog import RangeDialog


@dataclass
class RangeRow:
    """A plot's row: *owner* (e.g. "Channel A Vm"), its pyqtgraph *view*
    box, and its kept ranges: *kept*() gives (x range, y range), each (min,
    max) or None; *keep*(x range, y range) sets them (None: auto)."""

    owner: str
    view: object
    kept: Callable[[], tuple]
    keep: Callable[[object, object], None]
    plot_item: object = None  # to export (its row alone)


def hide_pyqtgraph_controls(plot_item) -> None:
    """No "A" (auto-range) button: the ⋯ menu's ranges do that."""
    plot_item.hideButtons()


class PlotMenu(QtCore.QObject):
    """The ⋯ menu of a plot whose rows are *rows*() (top first; [] with
    nothing plotted). *export_item*() is what Export... saves with nothing
    right-clicked (e.g. the whole stack); *plot_items*() the pyqtgraph plot
    items, for Grid (plotted or not); *edit_settings*, if given: Plot
    Settings..., first (as the main Plot's)."""

    def __init__(self, parent: QtWidgets.QWidget, rows: Callable[[], list],
                 export_item: Callable[[], object] | None = None,
                 scene: Callable[[], object] | None = None,
                 plot_items: Callable[[], list] | None = None,
                 edit_settings: Callable[[], None] | None = None) -> None:
        super().__init__(parent)
        self._parent = parent
        self._rows = rows
        self._export_item = export_item
        self._scene = scene
        self._plot_items = plot_items or (
            lambda: [r.plot_item for r in self._rows() if r.plot_item is not None])
        self._clicked: list | None = None  # the row right-clicked, while its menu shows
        self.menu = QtWidgets.QMenu("Graph", parent)
        self.menu.setToolTipsVisible(True)
        self.settings_action = None  # Plot Settings..., if *edit_settings* given
        if edit_settings is not None:
            self.settings_action = self.menu.addAction("Plot Settings...")
            self.settings_action.setToolTip("Trace style and axes ranges in one place")
            self.settings_action.triggered.connect(lambda _checked=False: edit_settings())
            self.menu.addSeparator()
        self.rescale_action = self.menu.addAction("Rescale")
        self.rescale_action.setToolTip("Fit the axes to the data (a range kept: to it)")
        self.rescale_action.triggered.connect(lambda _checked=False: self.rescale())
        self.auto_range_action = self.menu.addAction("Auto Range")
        self.auto_range_action.setCheckable(True)
        self.auto_range_action.setChecked(True)
        # Ticked: the kept ranges forgotten; unticked: the range shown kept
        self.auto_range_action.triggered.connect(
            lambda checked: self.auto_range() if checked else self.keep_range())
        self.keep_range_action = self.menu.addAction("Keep This Range")
        self.keep_range_action.triggered.connect(lambda _checked=False: self.keep_range())
        self.set_range_action = self.menu.addAction("Set Range...")
        self.set_range_action.triggered.connect(lambda _checked=False: self.set_range())
        self.menu.addSeparator()
        self.grid_action = self.menu.addAction("Grid")
        self.grid_action.setCheckable(True)
        self.grid_action.toggled.connect(lambda _on: self.show_grid())
        self.menu.addSeparator()
        self.export_action = self.menu.addAction("Export...")
        self.export_action.setToolTip(
            "Save the plot as an image (PNG, SVG...) or its data (CSV)")
        self.export_action.triggered.connect(lambda _checked=False: self.export())
        self.menu.aboutToShow.connect(self.update_actions)
        self.menu.aboutToHide.connect(self._forget_click)

    # --- the ⋯ button and right-click --------------------------------------------

    def button(self, parent: QtWidgets.QWidget) -> QtWidgets.QToolButton:
        """A ⋯ button for the menu, as the main Plot's."""
        button = QtWidgets.QToolButton(parent)
        button.setText("⋯")
        button.setToolTip("Graph functions")
        button.setAutoRaise(True)
        button.setStyleSheet("QToolButton::menu-indicator { image: none; width: 0px; }")
        button.setMenu(self.menu)
        button.setPopupMode(QtWidgets.QToolButton.ToolButtonPopupMode.InstantPopup)
        return button

    def attach(self, plot_item, row: int | None = None) -> None:
        """*plot_item* without pyqtgraph's controls; right-clicking it (or
        its axes) gives the menu, for row *row* (None: every row)."""
        hide_pyqtgraph_controls(plot_item)
        if self.grid_action.isChecked():
            plot_item.showGrid(x=True, y=True, alpha=0.3)
        plot_item.getViewBox().raiseContextMenu = (
            lambda event, r=row: self._on_right_click(event, r))

    def _on_right_click(self, event, row: int | None) -> None:
        self._clicked = None if row is None else [row]
        self.popup(self.menu, event.screenPos().toPoint())

    def popup(self, menu: QtWidgets.QMenu, pos: QtCore.QPoint) -> None:
        """Show *menu* at *pos* (replaced in tests)."""
        menu.popup(pos)

    def _forget_click(self) -> None:
        # after the action it chose (triggered before aboutToHide's queued end)
        QtCore.QTimer.singleShot(0, self._reset_click)

    def _reset_click(self) -> None:
        if not self.menu.isVisible():
            self._clicked = None

    def acting_rows(self) -> list:
        """The rows the range items act on: the one right-clicked, or all."""
        rows = self._rows()
        return [rows[i] for i in self.acting_indices(len(rows))]

    def acting_indices(self, n: int | None = None) -> list[int]:
        """The numbers (top first) of the rows acted on, of *n* rows (None:
        as many as there are): the one right-clicked, or all."""
        if n is None:
            n = len(self._rows())
        if self._clicked is not None:
            return [i for i in self._clicked if i < n]
        return list(range(n))

    # --- ranges -----------------------------------------------------------------

    def apply_ranges(self) -> None:
        """Every row's kept ranges on its axes, auto-range where none. X is
        shared by the rows (Main2's): the first row's kept X, if any."""
        rows = self._rows()
        if not rows:
            self.update_actions()
            return
        x_kept = next((r.kept()[0] for r in rows if r.kept()[0] is not None), None)
        for i, row in enumerate(rows):
            view = row.view
            if x_kept is None:
                view.enableAutoRange(axis=view.XAxis)
            elif i == 0:  # the others linked to it (set there too, the link
                view.setXRange(*x_kept, padding=0)  # would move it back)
            else:
                view.disableAutoRange(axis=view.XAxis)
            y_kept = row.kept()[1]
            if y_kept is not None:
                view.setYRange(*y_kept, padding=0)
            else:
                view.enableAutoRange(axis=view.YAxis)
        self.update_actions()

    def rescale(self) -> None:
        """Fit the axes to the data again; an axis with a range kept: back to it."""
        self.apply_ranges()

    def keep_range(self) -> None:
        """Keep This Range: the ranges shown, for each row acted on."""
        for row in self.acting_rows():
            (x0, x1), (y0, y1) = row.view.viewRange()
            row.keep((x0, x1), (y0, y1))
        self.apply_ranges()

    def set_range(self) -> None:
        """Set Range...: each row's X and Y ranges typed (or auto), a
        dialog each; Cancel stops."""
        for row in self.acting_rows():
            answer = self.ask_ranges(row.kept(), row.view.viewRange(), row.owner)
            if answer is None:
                break
            row.keep(*answer)
        self.apply_ranges()

    def ask_ranges(self, kept, shown, owner) -> tuple | None:
        """The Set Range dialog (replaced in tests): (x range, y range), each
        (min, max) or None for auto; None if cancelled."""
        dialog = RangeDialog(kept, shown, owner, self._parent)
        if dialog.exec() != QtWidgets.QDialog.DialogCode.Accepted:
            return None
        return dialog.ranges()

    def auto_range(self) -> None:
        """Auto Range: the kept ranges of each row acted on forgotten."""
        for row in self.acting_rows():
            if row.kept() != (None, None):
                row.keep(None, None)
        self.apply_ranges()

    def update_actions(self) -> None:
        """Auto Range ticked while no row acted on has a range kept; the
        range items off with nothing plotted; the tooltips say whose."""
        rows = self.acting_rows()
        for action in (self.settings_action, self.rescale_action, self.auto_range_action,
                       self.keep_range_action, self.set_range_action):
            if action is not None:
                action.setEnabled(bool(rows))
        kept = [(row, row.kept()) for row in rows]
        self.auto_range_action.setChecked(all(k == (None, None) for _r, k in kept))
        if not rows:
            self.auto_range_action.setToolTip("Nothing plotted")
            return
        owner = rows[0].owner if len(rows) == 1 else ", ".join(r.owner for r in rows)
        said = [f"{row.owner}: {axis} kept: {r[0]:.6g} to {r[1]:.6g}"
                for row, k in kept for axis, r in zip("XY", k) if r is not None]
        self.auto_range_action.setToolTip(
            "; ".join(said) + ". Tick to fit the data again" if said
            else f"{owner}: the axes fit the data. Untick to keep the range shown")
        self.keep_range_action.setToolTip(
            f"{owner}: keep the X and Y ranges shown, whenever this is plotted")
        self.set_range_action.setToolTip(f"{owner}: type the X and Y ranges (or auto)")

    # --- grid and export --------------------------------------------------------

    def show_grid(self) -> None:
        show = self.grid_action.isChecked()
        for plot_item in self._plot_items():
            plot_item.showGrid(x=show, y=show, alpha=0.3)

    def export(self) -> None:
        """pyqtgraph's export dialog: the row right-clicked, or the whole plot."""
        rows = self.acting_rows()
        item = (rows[0].plot_item if self._clicked is not None and rows
                else self._export_item() if self._export_item is not None else None)
        if item is None or self._scene is None:
            return
        scene = self._scene()
        scene.contextMenuItem = item
        scene.showExportDialog()


__all__ = ["PlotMenu", "RangeRow", "hide_pyqtgraph_controls"]

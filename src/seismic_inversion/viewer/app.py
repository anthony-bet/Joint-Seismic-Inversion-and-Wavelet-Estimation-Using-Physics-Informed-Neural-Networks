"""Run with: python -m seismic_inversion.viewer."""
import sys
from pathlib import Path
from datetime import datetime
import numpy as np
import lasio
from matplotlib import colormaps
from PyQt5 import QtCore, QtWidgets as Q
from superqt import QRangeSlider
from matplotlib.figure import Figure
from matplotlib.backends.backend_qt5agg import FigureCanvasQTAgg, NavigationToolbar2QT
from .core import Survey, export_bundle, well_xy, curve_key, read_well_positions, position_for_well
from .core import interval_mask, select_export_samples, resample_log, automatic_well_split
from .core import SurveyPair, export_pair
from .console import PythonConsole, LazyCube


class EnterCommitSpinBox(Q.QDoubleSpinBox):
    """Keep numeric edits local until the user explicitly presses Enter."""
    committed = QtCore.pyqtSignal(float)

    def __init__(self):
        super().__init__()
        self.setKeyboardTracking(False)
        self.setToolTip('Pressione Enter para aplicar o valor.')

    def keyPressEvent(self, event):
        super().keyPressEvent(event)
        if event.key() in (QtCore.Qt.Key_Return, QtCore.Qt.Key_Enter):
            self.committed.emit(self.value())


class Worker(QtCore.QThread):
    done = QtCore.pyqtSignal(object)
    failed = QtCore.pyqtSignal(str)
    progress = QtCore.pyqtSignal(int, int)

    def __init__(self, operation):
        super().__init__()
        self.operation = operation

    def run(self):
        try:
            self.done.emit(self.operation(self.progress.emit))
        except Exception as exc:
            self.failed.emit(f'{type(exc).__name__}: {exc}')


class Viewer(Q.QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle('Sísmica 4D • base e monitor • horizontes • poços')
        self.resize(1400, 900)
        self.survey = None
        self.pair = None
        self.worker = None
        self.well_positions = {}
        self.console_arrays = {}
        self._well_logs = {}
        self._resampling_key = None
        self._resampled_logs = {}
        self._resampling_errors = []
        self._split_plan = None
        container = Q.QSplitter()
        self.setCentralWidget(container)
        scroll = Q.QScrollArea()
        scroll.setWidgetResizable(True)
        controls = Q.QWidget()
        form = Q.QFormLayout(controls)
        scroll.setWidget(controls)
        container.addWidget(scroll)
        self.paths = {}
        defaults = dict(seismic='data/Unisim26/SGYs/2013/seismic2013_stack_NoiseFree', monitor='',
                        top='data/Unisim26/horizons/top', base='data/Unisim26/horizons/base')
        for key, label in [('seismic', 'SEG-Y base'), ('monitor', 'SEG-Y monitor (opcional)'), ('top', 'Topo CPS-3'), ('base', 'Base CPS-3')]:
            line = Q.QLineEdit(defaults[key])
            self.paths[key] = line
            row = Q.QWidget()
            layout = Q.QHBoxLayout(row)
            layout.setContentsMargins(0, 0, 0, 0)
            layout.addWidget(line)
            button = Q.QPushButton('…')
            button.clicked.connect(lambda checked=False, entry=line: self.browse(entry))
            layout.addWidget(button)
            form.addRow(label, row)
        self.xbyte = Q.QSpinBox(); self.xbyte.setRange(1, 237); self.xbyte.setValue(73)
        self.ybyte = Q.QSpinBox(); self.ybyte.setRange(1, 237); self.ybyte.setValue(77)
        form.addRow('Byte X (1-based)', self.xbyte)
        form.addRow('Byte Y (1-based)', self.ybyte)
        self.load_button = Q.QPushButton('Abrir base / monitor e horizontes')
        self.load_button.clicked.connect(self.load)
        form.addRow(self.load_button)
        self.info = Q.QLabel('Coordenadas dos horizontes e poços devem usar o mesmo sistema do SEG-Y.')
        self.info.setWordWrap(True)
        form.addRow(self.info)
        self.seismic_view = Q.QComboBox()
        self.seismic_view.addItems(['Base', 'Monitor', 'Monitor − base'])
        self.seismic_view.setEnabled(False)
        self.seismic_view.currentIndexChanged.connect(self.change_seismic_view)
        form.addRow('Sísmica exibida', self.seismic_view)
        pair_note = Q.QLabel('Base/monitor: mesmo passo temporal e XY. Faixas diferentes são recortadas a partir do primeiro tempo absoluto comum. O registro de eventos deve estar pronto.')
        pair_note.setWordWrap(True); form.addRow(pair_note)
        self.time_band = QRangeSlider(QtCore.Qt.Horizontal)
        self.time_band.setEnabled(False)
        self.time_band.valueChanged.connect(self.time_band_changed)
        form.addRow('Faixa de tempo (janela dos dados)', self.time_band)
        self.time_band.setToolTip('Limita os tempos visualizados e exportados. A máscara da ROI continua seguindo os horizontes topo/base.')
        band_fields = Q.QWidget()
        band_layout = Q.QHBoxLayout(band_fields)
        band_layout.setContentsMargins(0, 0, 0, 0)
        self.time_min = EnterCommitSpinBox(); self.time_max = EnterCommitSpinBox()
        for widget in (self.time_min, self.time_max):
            widget.setDecimals(3); widget.setSuffix(' ms'); widget.setEnabled(False)
            band_layout.addWidget(widget)
        self.time_min.committed.connect(lambda value: self.edit_time_bound(0, value))
        self.time_max.committed.connect(lambda value: self.edit_time_bound(1, value))
        form.addRow('Início / fim', band_fields)
        self.band_info = Q.QLabel('A faixa limita a janela dos dados; a máscara da ROI segue os horizontes topo/base.')
        self.band_info.setWordWrap(True)
        form.addRow(self.band_info)
        self.sliders = {}
        for key, label in [('x', 'Seção X'), ('y', 'Seção Y'), ('time', 'Fatia temporal')]:
            slider = Q.QSlider(QtCore.Qt.Horizontal)
            slider.setEnabled(False)
            slider.valueChanged.connect(self.schedule_draw)
            self.sliders[key] = slider
            form.addRow(label, slider)
        self.map_mode = Q.QComboBox(); self.map_mode.addItems(['Amplitude', 'Topo (ms)', 'Base (ms)', 'Espessura temporal (ms)'])
        self.map_mode.currentIndexChanged.connect(self.schedule_draw)
        form.addRow('Mapa', self.map_mode)
        self.clip = Q.QDoubleSpinBox(); self.clip.setRange(80, 100); self.clip.setValue(99)
        self.clip.valueChanged.connect(self.schedule_draw)
        form.addRow('Percentil de contraste', self.clip)
        self.wells = Q.QTableWidget(0, 4)
        self.wells.setHorizontalHeaderLabels(['LAS', 'X', 'Y', 'Split'])
        self.wells.setSelectionBehavior(Q.QAbstractItemView.SelectRows)
        self.wells.setMaximumHeight(190)
        self.wells.itemSelectionChanged.connect(self.select_well)
        self.wells.itemChanged.connect(self.schedule_draw)
        self.wells.model().rowsRemoved.connect(self.schedule_draw)
        form.addRow(self.wells)
        add = Q.QPushButton('Adicionar LAS (seleção múltipla)')
        add.clicked.connect(self.add_wells)
        form.addRow(add)
        positions_button = Q.QPushButton('Carregar posições de poços (Petrel)…')
        positions_button.clicked.connect(self.load_positions)
        form.addRow(positions_button)
        self.positions_info = Q.QLabel('Opcional: arquivo de posições para preencher X/Y ausentes no LAS.')
        self.positions_info.setWordWrap(True)
        form.addRow(self.positions_info)
        remove = Q.QPushButton('Remover poço selecionado')
        remove.clicked.connect(lambda: self.wells.removeRow(self.wells.currentRow()) if self.wells.currentRow() >= 0 else None)
        form.addRow(remove)
        split_group = Q.QGroupBox('Split automático por poço')
        split_form = Q.QFormLayout(split_group)
        self.split_mode = Q.QComboBox()
        self.split_mode.addItems(['Porcentagem', 'Quantidade'])
        split_form.addRow('Definir por', self.split_mode)
        self.split_amounts = []
        for label, value in [('Treino', 70), ('Validação', 15), ('Teste', 15)]:
            field = Q.QSpinBox(); field.setRange(0, 100); field.setValue(value); field.setSuffix(' %')
            self.split_amounts.append(field)
            split_form.addRow(label, field)
        self.split_seed = Q.QSpinBox(); self.split_seed.setRange(0, 2147483647); self.split_seed.setValue(42)
        split_form.addRow('Semente', self.split_seed)
        self.split_mode.currentIndexChanged.connect(self.change_split_mode)
        self.split_apply = Q.QPushButton('Aplicar split à tabela')
        self.split_apply.clicked.connect(self.apply_automatic_split)
        split_form.addRow(self.split_apply)
        self.split_summary = Q.QLabel('Treino: 0 | Validação: 0 | Teste: 0 | Ignorados: 0')
        self.split_summary.setWordWrap(True)
        split_form.addRow(self.split_summary)
        split_note = Q.QLabel('Revise a coluna Split antes de exportar. Use “ignorar” para excluir um poço; o checkbox do nome controla apenas o gráfico.')
        split_note.setWordWrap(True); split_form.addRow(split_note)
        form.addRow(split_group)
        self.curve = Q.QComboBox(); self.curve.setEditable(True); self.curve.addItem('Ip2013')
        self.curve.currentTextChanged.connect(self.schedule_draw)
        form.addRow('Curva Vp base / alvo único', self.curve)
        self.monitor_curve = Q.QComboBox(); self.monitor_curve.setEditable(True); self.monitor_curve.addItem('Vp2024')
        self.monitor_curve.currentTextChanged.connect(self.schedule_draw)
        form.addRow('Curva Vp monitor (mesmo LAS)', self.monitor_curve)
        self.time_curve = Q.QLineEdit('Time'); form.addRow('Curva de tempo LAS', self.time_curve)
        self.time_curve.editingFinished.connect(self.schedule_draw)
        self.scale = Q.QDoubleSpinBox(); self.scale.setRange(0.000001, 1000); self.scale.setDecimals(6); self.scale.setValue(1)
        self.scale.setToolTip('Use 2 somente após conferir a hipótese de tempo de ida. Padrão: sem transformação.')
        self.shift = Q.QDoubleSpinBox(); self.shift.setRange(-100000, 100000); self.shift.setDecimals(3)
        self.value_scale = Q.QDoubleSpinBox(); self.value_scale.setRange(0.000001, 1e6); self.value_scale.setDecimals(6); self.value_scale.setValue(1)
        form.addRow('Tempo: multiplicador', self.scale); form.addRow('Tempo: deslocamento (ms)', self.shift)
        form.addRow('Propriedade: multiplicador', self.value_scale)
        self.distance = Q.QDoubleSpinBox(); self.distance.setRange(0, 1e6); self.distance.setValue(25)
        self.distance.valueChanged.connect(self.schedule_draw)
        form.addRow('Distância XY máxima ao traço', self.distance)
        for widget in (self.scale, self.shift, self.value_scale):
            widget.valueChanged.connect(self.schedule_draw)
        self.spatial = Q.QCheckBox('Filtrar X/Y: topo e base válidos'); self.spatial.setChecked(True)
        self.temporal = Q.QCheckBox('Mostrar apenas zona entre horizontes (prévia)'); self.temporal.setChecked(False)
        self.temporal.setToolTip('Oculta amplitudes fora da zona somente nos gráficos. A exportação sempre preserva as amplitudes originais em toda a faixa escolhida; a máscara da ROI segue os horizontes.')
        self.preview_info = Q.QLabel('Filtrar X/Y aplica o recorte diretamente aos gráficos e à exportação.')
        self.preview_info.setWordWrap(True)
        for widget in (self.spatial, self.temporal):
            widget.toggled.connect(self.schedule_draw)
        self.segy = Q.QCheckBox('Também exportar SEG-Y')
        self.training = Q.QCheckBox('Gerar rótulos e splits por poço')
        self.training.toggled.connect(self.schedule_draw)
        for widget in (self.spatial, self.temporal, self.segy, self.training):
            form.addRow(widget)
        form.addRow(self.preview_info)
        self.resample_enabled = Q.QCheckBox('Reamostrar poços na grade sísmica')
        self.resample_enabled.toggled.connect(self.schedule_draw)
        form.addRow(self.resample_enabled)
        self.antialias = Q.QCheckBox('Passa-baixo antes de interpolar (Nyquist da sísmica)')
        self.antialias.setEnabled(False)
        self.antialias.toggled.connect(self.schedule_draw)
        form.addRow(self.antialias)
        self.lowpass_info = Q.QLabel('Corte automático: fc = 1 / (2 × Δt da sísmica).')
        self.lowpass_info.setWordWrap(True)
        form.addRow(self.lowpass_info)
        self.resample_info = Q.QLabel('Desmarcado: amostragem original do LAS, sem interpolação.')
        self.resample_info.setWordWrap(True)
        form.addRow(self.resample_info)
        resample_note = Q.QLabel('Interpolação linear nos tempos da sísmica exportada. Sem extrapolação nem preenchimento de lacunas. Passa-baixo opcional, Butterworth de ordem 4 nos dois sentidos.')
        resample_note.setWordWrap(True)
        form.addRow(resample_note)
        note = Q.QLabel('Exportação: amplitudes originais em toda a faixa escolhida, com máscara separada entre os horizontes. A prévia da zona não altera os arquivos. Revise a coluna Split antes de exportar.')
        note.setWordWrap(True); form.addRow(note)
        self.export_button = Q.QPushButton('Exportar para nova pasta…')
        self.export_button.setEnabled(False)
        self.export_button.clicked.connect(self.export)
        form.addRow(self.export_button)
        self.progress = Q.QProgressBar(); form.addRow(self.progress)
        panel = Q.QWidget(); layout = Q.QVBoxLayout(panel)
        self.figure = Figure(layout='constrained')
        self.canvas = FigureCanvasQTAgg(self.figure)
        layout.addWidget(NavigationToolbar2QT(self.canvas, self))
        plot_split = Q.QSplitter(QtCore.Qt.Vertical)
        plot_split.addWidget(self.canvas)
        self.console = PythonConsole(self.console_namespace)
        plot_split.addWidget(self.console)
        plot_split.setStretchFactor(0, 3)
        plot_split.setStretchFactor(1, 1)
        plot_split.setSizes([620, 210])
        layout.addWidget(plot_split)
        container.addWidget(panel)
        container.setSizes([420, 980])
        self.timer = QtCore.QTimer(self)
        self.timer.setSingleShot(True)
        self.timer.timeout.connect(self.draw)
        self.canvas.mpl_connect('button_press_event', self.map_click)
        self.canvas.mpl_connect('resize_event', self.schedule_draw)

    def browse(self, entry):
        path, _ = Q.QFileDialog.getOpenFileName(self, 'Selecionar arquivo', str(Path(entry.text()).parent), 'Todos os arquivos (*)')
        if path:
            entry.setText(path)

    def start(self, operation, callback):
        self.load_button.setEnabled(False); self.export_button.setEnabled(False)
        self.seismic_view.setEnabled(False)
        self.resample_enabled.setEnabled(False)
        self.progress.setRange(0, 0)
        self.worker = Worker(operation)
        self.worker.done.connect(callback)
        self.worker.failed.connect(lambda error: Q.QMessageBox.critical(self, 'Operação interrompida', error))
        self.worker.progress.connect(lambda current, total: (self.progress.setRange(0, total), self.progress.setValue(current)))
        self.worker.finished.connect(self.finished)
        self.worker.start()

    def finished(self):
        self.load_button.setEnabled(True); self.export_button.setEnabled(self.survey is not None)
        self.seismic_view.setEnabled(self.pair is not None)
        self.refresh_resampling_status()
        self.progress.setRange(0, 100); self.progress.setValue(100)

    def load(self):
        paths = [self.paths[k].text() for k in ('seismic', 'top', 'base')]
        monitor = self.paths['monitor'].text().strip()
        xb, yb = self.xbyte.value(), self.ybyte.value()
        def operation(progress):
            baseline = Survey(*paths, xbyte=xb, ybyte=yb)
            return SurveyPair(baseline, Survey(monitor, *paths[1:], xbyte=xb, ybyte=yb)) if monitor else baseline
        self.start(operation, self.loaded)

    def loaded(self, survey):
        self.pair = survey if isinstance(survey, SurveyPair) else None
        if self.pair and self.curve.currentText() == 'Ip2013':
            self.curve.setCurrentText('Vp2013')
        self.seismic_view.blockSignals(True)
        self.seismic_view.setCurrentIndex(0)
        self.seismic_view.setEnabled(self.pair is not None)
        self.seismic_view.blockSignals(False)
        survey = self.pair.views['baseline'] if self.pair else survey
        self.survey = survey
        self.console_arrays = {'cube': LazyCube(survey)}
        if self.pair:
            self.console_arrays.update({f'cube_{name}': LazyCube(view) for name, view in self.pair.views.items()})
        for name, value in [('time_ms', survey.time), ('xy', survey.xy), ('top_ms', survey.top), ('base_ms', survey.base)]:
            snapshot = value.copy()
            snapshot.flags.writeable = False
            self.console_arrays[name] = snapshot
        self.x = np.unique(survey.xy[:, 0]); self.y = np.unique(survey.xy[:, 1])
        for key, values in [('x', self.x), ('y', self.y), ('time', survey.time)]:
            slider = self.sliders[key]
            slider.setRange(0, len(values) - 1); slider.setValue(len(values) // 2); slider.setEnabled(True)
        for widget in (self.time_min, self.time_max):
            widget.blockSignals(True)
            widget.setRange(float(survey.time[0]), float(survey.time[-1]))
            widget.setSingleStep(float(np.diff(survey.time)[0]))
            widget.setEnabled(True)
            widget.blockSignals(False)
        self.time_band.blockSignals(True)
        self.time_band.setRange(0, len(survey.time) - 1)
        self.time_band.setValue((0, len(survey.time) - 1))
        self.time_band.setEnabled(True)
        self.time_band.blockSignals(False)
        self.time_band_changed(self.time_band.value())
        self.info.setText(f'{survey.n:,} traços × {len(survey.time)} amostras | {survey.time[0]:g}–{survey.time[-1]:g} ms | Δt={np.diff(survey.time)[0]:g} ms\n{survey.covered.sum():,} traços com topo/base válidos. Códigos de unidade XY SEG-Y: {survey.coordinate_units}')
        if self.pair:
            alignment = self.pair.time_alignment
            self.info.setText(self.info.text() + f'\nPar pareado por XY. Base original: {alignment["baseline_original_range_ms"]} ms; monitor original: {alignment["monitor_original_range_ms"]} ms. Faixa comum: {self.pair.time[0]:g}–{self.pair.time[-1]:g} ms. Sem deslocar eventos ou reamostrar sísmicas.')
        self.draw()

    def change_seismic_view(self, index):
        if self.pair is None:
            return
        role = ('baseline', 'monitor', 'difference')[index]
        self.survey = self.pair.views[role]
        self.console_arrays['cube'] = LazyCube(self.survey)
        self.schedule_draw()

    def display_curve(self):
        return self.monitor_curve.currentText() if self.pair and self.seismic_view.currentIndex() == 1 else self.curve.currentText()

    def time_band_changed(self, values):
        if self.survey is None:
            return
        low, high = map(int, values)
        # Keep at least two samples for meaningful sections and slider navigation.
        if low == high:
            low = max(0, low - 1) if high == len(self.survey.time) - 1 else low
            high = max(high, low + 1)
            self.time_band.blockSignals(True)
            self.time_band.setValue((low, high))
            self.time_band.blockSignals(False)
        for widget, index in ((self.time_min, low), (self.time_max, high)):
            widget.blockSignals(True)
            widget.setValue(float(self.survey.time[index]))
            widget.blockSignals(False)
        self.sliders['time'].setRange(low, high)
        self.band_info.setText(f'{self.survey.time[low]:g}–{self.survey.time[high]:g} ms • {high - low + 1} amostras.\nToda a faixa será exportada com amplitudes originais; máscara da ROI entre horizontes.')
        self.schedule_draw()

    def edit_time_bound(self, which, value):
        if self.survey is None:
            return
        index = int(np.argmin(abs(self.survey.time - value)))
        low, high = self.time_band.value()
        if which == 0:
            low = min(index, len(self.survey.time) - 2)
            high = max(high, low + 1)
        else:
            high = max(index, 1)
            low = min(low, high - 1)
        self.time_band.setValue((low, high))
        self.time_band_changed((low, high))

    def schedule_draw(self, *args):
        if hasattr(self, 'split_summary'):
            self.update_split_summary()
        if hasattr(self, 'export_button'):
            self.refresh_resampling_status()
        if hasattr(self, 'timer'):
            self.timer.start(160)

    def export_well_rows(self):
        return [row for row in range(self.wells.rowCount())
                if self.wells.cellWidget(row, 3) is not None and self.wells.cellWidget(row, 3).currentText() != 'ignorar']

    def update_split_summary(self):
        counts = dict.fromkeys(('train', 'val', 'test', 'ignorar'), 0)
        for row in range(self.wells.rowCount()):
            combo = self.wells.cellWidget(row, 3)
            if combo is not None:
                counts[combo.currentText()] += 1
        self.split_summary.setText(f'Treino: {counts["train"]} | Validação: {counts["val"]} | Teste: {counts["test"]} | Ignorados: {counts["ignorar"]}')

    def change_split_mode(self, index):
        n = len(self.export_well_rows())
        defaults = (70, 15, 15) if index == 0 else (max(n - 2, 0), int(n >= 2), int(n >= 3))
        for field, value in zip(self.split_amounts, defaults):
            field.setRange(0, 100 if index == 0 else 1000000)
            field.setSuffix(' %' if index == 0 else ' poços')
            field.setValue(value)

    def split_assignments(self):
        return {str(Path(self.wells.item(row, 0).data(QtCore.Qt.UserRole)).resolve()):
                self.wells.cellWidget(row, 3).currentText() for row in range(self.wells.rowCount())
                if self.wells.cellWidget(row, 3) is not None}

    def apply_automatic_split(self):
        rows = self.export_well_rows()
        keys = [str(Path(self.wells.item(row, 0).data(QtCore.Qt.UserRole)).resolve()) for row in rows]
        mode = 'percent' if self.split_mode.currentIndex() == 0 else 'count'
        amounts = [field.value() for field in self.split_amounts]
        seed = self.split_seed.value()
        try:
            assignments = automatic_well_split(keys, amounts, mode, seed)
        except ValueError as exc:
            Q.QMessageBox.warning(self, 'Split dos poços', str(exc))
            return
        for row, split in zip(rows, assignments):
            self.wells.cellWidget(row, 3).blockSignals(True)
            self.wells.cellWidget(row, 3).setCurrentText(split)
            self.wells.cellWidget(row, 3).blockSignals(False)
        self._split_plan = dict(strategy='random_whole_well', mode=mode, requested=amounts, seed=seed,
                                assignments=self.split_assignments(), rounding='largest_remainders_then_minimum_one_per_group' if mode == 'percent' else 'exact')
        self.schedule_draw()

    def resampling_signature(self):
        """Invalidate computed logs when data, the export grid or transforms change."""
        if self.survey is None or not self.wells.rowCount():
            return None
        low, high = self.time_band.value()
        files = []
        for row in range(self.wells.rowCount()):
            path = self.wells.item(row, 0).data(QtCore.Qt.UserRole)
            stat = Path(path).stat()
            files.append((path, stat.st_mtime_ns, stat.st_size))
        return (id(self.survey), low, high, self.spatial.isChecked(),
                self.display_curve().casefold(), self.time_curve.text().casefold(),
                self.scale.value(), self.shift.value(), self.value_scale.value(), self.antialias.isChecked(), tuple(files))

    def resampling_current(self):
        try:
            return self.resample_enabled.isChecked() and self._resampling_key is not None and self._resampling_key == self.resampling_signature()
        except OSError:
            return False

    def refresh_resampling_status(self):
        busy = self.worker is not None and self.worker.isRunning()
        self.resample_enabled.setEnabled(not busy)
        self.antialias.setEnabled(self.resample_enabled.isChecked() and not busy)
        if self.survey is not None:
            dt_ms = float(self.survey.time[1] - self.survey.time[0])
            self.lowpass_info.setText(f'Corte automático: {500 / dt_ms:g} Hz (Nyquist; Δt sísmica = {dt_ms:g} ms).\nTempos LAS irregulares: grade auxiliar uniforme por trecho, sem cruzar lacunas.')
        if self.resample_enabled.isChecked() and not busy and not self.resampling_current():
            self.resample_wells()
        current = self.resampling_current()
        complete = current and all(self.wells.item(row, 0).data(QtCore.Qt.UserRole) in self._resampled_logs for row in self.export_well_rows())
        self.export_button.setEnabled(self.survey is not None and not busy and
                                      (not self.training.isChecked() or not self.resample_enabled.isChecked() or complete))
        if current:
            time = next(iter(self._resampled_logs.values()))[0] if self._resampled_logs else []
            dt = f'{time[1] - time[0]:g} ms' if len(time) > 1 else 'uma amostra'
            text = f'Reamostrados: {len(self._resampled_logs)}/{self.wells.rowCount()} poços; {len(time)} amostras; Δt = {dt}. Gráficos mostram os dados reamostrados.'
            if self._resampling_errors:
                text += '\n' + '\n'.join(self._resampling_errors)
        elif self.resample_enabled.isChecked():
            text = 'Reamostragem ativada; aguardando cubo e poços válidos.'
            if self._resampling_errors:
                text += '\n' + '\n'.join(self._resampling_errors)
        else:
            text = 'Amostragem original do LAS, sem interpolação. Exportação dos perfis em native_wells/; arrays alinhados para treino exigem reamostragem.'
        self.resample_info.setText(text)

    def resample_wells(self):
        if not self.resample_enabled.isChecked() or self.survey is None or not self.wells.rowCount():
            return
        try:
            signature = self.resampling_signature()
            low, high = self.time_band.value()
            _, indices = select_export_samples(self.survey, self.spatial.isChecked(), False,
                                               (self.survey.time[low], self.survey.time[high]))
            time = self.survey.time[indices].copy()
            result, errors = {}, []
            for row in range(self.wells.rowCount()):
                item = self.wells.item(row, 0)
                path = item.data(QtCore.Qt.UserRole)
                try:
                    las = lasio.read(path)
                    t = np.asarray(las[curve_key(las, self.time_curve.text())]) * self.scale.value() + self.shift.value()
                    values = np.asarray(las[curve_key(las, self.display_curve())]) * self.value_scale.value()
                    values, filtering = resample_log(t, values, time, antialias=self.antialias.isChecked(),
                                                    target_dt_ms=float(self.survey.time[1] - self.survey.time[0]), return_info=True)
                    if filtering['no_downsampling_segments']:
                        errors.append(f'{item.text()}: {filtering["no_downsampling_segments"]} trecho(s) sem redução de amostragem; passa-baixo não necessário nesses trechos.')
                    if not np.isfinite(values).any():
                        raise ValueError('Sem sobreposição temporal válida com a sísmica.')
                    result[path] = (time, values)
                except (OSError, ValueError, KeyError) as exc:
                    errors.append(f'{item.text()}: {exc}')
            self._resampling_key, self._resampled_logs, self._resampling_errors = signature, result, errors
        except (OSError, ValueError) as exc:
            self._resampling_key = None
            self._resampled_logs = {}
            self._resampling_errors = [str(exc)]

    def console_namespace(self):
        """Provide live selection snapshots; never expose mutable UI geometry."""
        wells = []
        for row in range(self.wells.rowCount()):
            def coordinate(column):
                try:
                    value = float(self.wells.item(row, column).text())
                    return value if np.isfinite(value) else None
                except (ValueError, AttributeError):
                    return None
            wells.append(dict(name=self.wells.item(row, 0).text(), path=self.wells.item(row, 0).data(QtCore.Qt.UserRole),
                              x=coordinate(1), y=coordinate(2), split=self.wells.cellWidget(row, 3).currentText(),
                              visible=self.wells.item(row, 0).checkState() == QtCore.Qt.Checked))
        row = self.wells.currentRow()
        well = lasio.read(wells[row]['path']) if 0 <= row < len(wells) else None
        result = dict(np=np, cube=None, time_ms=None, xy=None, top_ms=None, base_ms=None,
                      band=None, band_time_ms=None, trace_index=None, selection=None,
                      trace=self.console_trace, zone_mask=self.console_mask, wells=wells, well=well)
        if self.survey is None:
            return result
        low, high = self.time_band.value()
        x = float(self.x[self.sliders['x'].value()])
        y = float(self.y[self.sliders['y'].value()])
        _, index = self.survey.tree.query([x, y])
        result.update(self.console_arrays)
        result.update(band=slice(low, high + 1), band_time_ms=self.console_arrays['time_ms'][low:high + 1], trace_index=int(index),
                      selection=dict(x=x, y=y, trace_index=int(index), time_ms=float(self.survey.time[self.sliders['time'].value()]),
                                     time_range_ms=(float(self.survey.time[low]), float(self.survey.time[high]))))
        return result

    def console_trace(self, i=None, band=False):
        if self.survey is None:
            raise ValueError('Abra um cubo primeiro.')
        if i is None:
            _, i = self.survey.tree.query([self.x[self.sliders['x'].value()], self.y[self.sliders['y'].value()]])
        if not isinstance(i, (int, np.integer)):
            raise TypeError('O índice do traço deve ser inteiro.')
        values = self.console_arrays['cube'][i]
        low, high = self.time_band.value()
        return values[low:high + 1] if band else values

    def console_mask(self, i=None, band=False):
        if self.survey is None:
            raise ValueError('Abra um cubo primeiro.')
        if i is None:
            _, i = self.survey.tree.query([self.x[self.sliders['x'].value()], self.y[self.sliders['y'].value()]])
        if not isinstance(i, (int, np.integer)):
            raise TypeError('O índice do traço deve ser inteiro.')
        mask = interval_mask(self.survey.time, self.survey.top[i], self.survey.base[i])
        low, high = self.time_band.value()
        return mask[low:high + 1] if band else mask

    def map_click(self, event):
        if self.survey is None or event.inaxes is not getattr(self, 'map_ax', None) or event.xdata is None:
            return
        if self.canvas.toolbar.mode:
            return
        self.sliders['x'].setValue(int(np.argmin(abs(self.x - event.xdata))))
        self.sliders['y'].setValue(int(np.argmin(abs(self.y - event.ydata))))

    def add_wells(self):
        paths, _ = Q.QFileDialog.getOpenFileNames(self, 'Selecionar poços', 'data/Unisim26/wells', 'LAS (*.las);;Todos (*)')
        self.add_well_paths(paths)

    def add_well_paths(self, paths):
        for path in paths:
            row = self.wells.rowCount(); self.wells.insertRow(row)
            item = Q.QTableWidgetItem(Path(path).stem); item.setData(QtCore.Qt.UserRole, path); item.setFlags(item.flags() & ~QtCore.Qt.ItemIsEditable)
            item.setFlags(item.flags() | QtCore.Qt.ItemIsUserCheckable)
            item.setCheckState(QtCore.Qt.Checked if row == 0 else QtCore.Qt.Unchecked)
            item.setToolTip('Marque para mostrar a propriedade deste poço no gráfico. Não altera o split ou a exportação.')
            self.wells.setItem(row, 0, item)
            for col in (1, 2):
                self.wells.setItem(row, col, Q.QTableWidgetItem(''))
            try:
                las = lasio.read(path)
                xy = well_xy(las)
                if xy is None:
                    xy = position_for_well(self.well_positions, las, path)
                if xy is not None:
                    for col, value in enumerate(xy, 1):
                        self.wells.item(row, col).setText(str(value))
            except Exception as exc:
                Q.QMessageBox.warning(self, 'LAS', f'{path}: {exc}')
            combo = Q.QComboBox(); combo.addItems(['train', 'val', 'test', 'ignorar']); self.wells.setCellWidget(row, 3, combo)
            combo.currentTextChanged.connect(self.schedule_draw)
        if paths:
            self.wells.selectRow(self.wells.rowCount() - 1)
        self.schedule_draw()

    def load_positions(self):
        path, _ = Q.QFileDialog.getOpenFileName(self, 'Selecionar posições de poços (Petrel well head)', 'data/Unisim26/wells', 'Todos os arquivos (*)')
        if not path:
            return
        try:
            filled, missing = self.apply_positions_file(path)
        except (OSError, ValueError) as exc:
            Q.QMessageBox.warning(self, 'Posições dos poços', str(exc))
            return
        message = f'{len(self.well_positions)} posições carregadas; {filled} poços preenchidos.'
        if missing:
            message += '\nSem correspondência: ' + ', '.join(missing)
        self.positions_info.setText(f'{Path(path).name}\n{message}\nX/Y existentes foram preservados. Confira as unidades e o sistema de coordenadas.')

    def apply_positions_file(self, path):
        positions = read_well_positions(path)
        # Resolve all matches before editing the table, so a read error leaves it intact.
        updates, missing = [], []
        for row in range(self.wells.rowCount()):
            if all(self.wells.item(row, col).text().strip() for col in (1, 2)):
                continue
            item = self.wells.item(row, 0)
            las_path = item.data(QtCore.Qt.UserRole)
            xy = position_for_well(positions, lasio.read(las_path), las_path)
            if xy is None:
                missing.append(item.text())
            else:
                updates.append((row, xy))
        self.well_positions = positions
        for row, xy in updates:
            for col, value in enumerate(xy, 1):
                item = self.wells.item(row, col)
                if not item.text().strip():
                    item.setText(str(value))
        self.schedule_draw()
        return len(updates), missing

    def select_well(self):
        row = self.wells.currentRow()
        if row < 0 or self.wells.item(row, 0) is None:
            return
        try:
            las = lasio.read(self.wells.item(row, 0).data(QtCore.Qt.UserRole))
            current = self.curve.currentText()
            self.curve.blockSignals(True); self.curve.clear(); self.curve.addItems(list(las.keys())); self.curve.setCurrentText(current); self.curve.blockSignals(False)
            current_monitor = self.monitor_curve.currentText()
            self.monitor_curve.blockSignals(True); self.monitor_curve.clear(); self.monitor_curve.addItems(list(las.keys())); self.monitor_curve.setCurrentText(current_monitor); self.monitor_curve.blockSignals(False)
            self.schedule_draw()
        except Exception as exc:
            Q.QMessageBox.warning(self, 'LAS', str(exc))

    def draw(self):
        if self.survey is None:
            return
        try:
            self._draw()
        except Exception as exc:
            self.statusBar().showMessage(str(exc))

    def plot_wells(self, slot, band_time):
        """Pack all checked wells in the same panel, sharing absolute time."""
        rows = [row for row in range(self.wells.rowCount()) if self.wells.item(row, 0).checkState() == QtCore.Qt.Checked]
        self.well_plot_errors = []
        self.log_axes = []
        count = len(rows)
        frame = self.figure.add_subplot(slot)
        self.well_frame = frame
        frame.set_xticks([]); frame.set_yticks([])
        for spine in frame.spines.values():
            spine.set_visible(False)
        frame.set_ylabel('Tempo transformado (ms)', labelpad=30)
        if not rows:
            self.log_ax = frame
            self.log_ax.set(ylabel='Tempo transformado (ms)', ylim=(band_time[-1], band_time[0]))
            self.log_ax.text(.5, .5, 'Marque os poços na tabela à esquerda.', ha='center', va='center', transform=self.log_ax.transAxes, wrap=True, fontsize=8)
            return
        # Inset tracks share a fixed panel: automatic layout must not reserve a
        # full xlabel/unit width for every well and push tracks outside the cell.
        compact = count > 6
        resampled = self.resample_enabled.isChecked()
        pitch = 1 / count
        for column, row in enumerate(rows):
            logax = frame.inset_axes([column * pitch, 0, pitch * .97, 1],
                                    sharey=self.log_axes[0] if self.log_axes else None)
            logax.set_in_layout(False)
            self.log_axes.append(logax)
            if column:
                logax.tick_params(axis='y', labelleft=False)
            logax.set_ylim(band_time[-1], band_time[0])
            logax.tick_params(axis='both', labelsize=5 if compact else 7, pad=1)
            logax.tick_params(axis='x', labelrotation=90 if count > 3 else 0)
            logax.locator_params(axis='x', nbins=2)
            logax.ticklabel_format(axis='x', useOffset=False, style='plain')
            item = self.wells.item(row, 0)
            available_width = frame.get_window_extent().width * pitch * .9
            title_size = max(2, min(8, available_width * 72 / (self.figure.dpi * .65 * max(1, len(item.text())))))
            logax.set_title(item.text(), fontsize=title_size, rotation=0, pad=3)
            path = item.data(QtCore.Qt.UserRole)
            try:
                stat = Path(path).stat()
                signature = (stat.st_mtime_ns, stat.st_size)
                cached = self._well_logs.get(path)
                if cached is None or cached[0] != signature:
                    cached = (signature, lasio.read(path))
                    self._well_logs[path] = cached
                las = cached[1]
                key, tkey = curve_key(las, self.display_curve()), curve_key(las, self.time_curve.text())
                current_unit = las.curves[key].unit.strip()
                logax.format_coord = lambda x, y, name=item.text(), unit=current_unit: f'{name}: {x:g} {unit}, {y:g} ms'
                time = np.asarray(las[tkey]) * self.scale.value() + self.shift.value()
                values = np.asarray(las[key]) * self.value_scale.value()
                if resampled:
                    if path not in self._resampled_logs:
                        raise ValueError('Reamostragem indisponível; veja o status na barra esquerda.')
                    time, values = self._resampled_logs[path]
                inside = np.isfinite(time) & np.isfinite(values) & (time >= band_time[0]) & (time <= band_time[-1])
                if self.temporal.isChecked():
                    try:
                        x, y = [float(self.wells.item(row, col).text()) for col in (1, 2)]
                        if not np.isfinite([x, y]).all():
                            raise ValueError('Coordenadas não finitas.')
                    except (ValueError, AttributeError) as exc:
                        raise ValueError('Informe X/Y para conferir o recorte do poço.') from exc
                    distance, trace = self.survey.tree.query([x, y])
                    if distance > self.distance.value():
                        raise ValueError('Poço fora da tolerância XY.')
                    if self.spatial.isChecked() and not self.survey.covered[trace]:
                        raise ValueError('Poço fora do recorte X/Y.')
                    if self.temporal.isChecked():
                        inside &= interval_mask(time, self.survey.top[trace], self.survey.base[trace])
                if not inside.any():
                    raise ValueError('Sem amostras válidas na faixa de tempo selecionada.')
                color = colormaps['tab20'](row % 20)
                logax.plot(np.where(inside, values, np.nan), time, color=color, label=item.text(),
                           linewidth=.7 if compact else 1.1, marker='.' if resampled else None, markersize=2)
                try:
                    x, y = [float(self.wells.item(row, col).text()) for col in (1, 2)]
                    if np.isfinite([x, y]).all():
                        distance, trace = self.survey.tree.query([x, y])
                        if distance <= self.distance.value():
                            logax.axhline(self.survey.top[trace], color=color, linestyle='--', linewidth=.7)
                            logax.axhline(self.survey.base[trace], color=color, linestyle=':', linewidth=.7)
                except (ValueError, AttributeError):
                    pass
            except (OSError, ValueError, KeyError) as exc:
                self.well_plot_errors.append(f'{item.text()}: {exc}')
                logax.text(.5, .5, 'Sem dados válidos\n(ver barra de status)', ha='center', va='center', transform=logax.transAxes, fontsize=7)
        self.log_ax = self.log_axes[0]

    def _draw(self):
        s = self.survey
        self.refresh_resampling_status()
        self.figure.clear()
        low, high = self.time_band.value()
        preview = self.temporal.isChecked()
        try:
            export_ids, ti = select_export_samples(s, self.spatial.isChecked(), False,
                                                   (s.time[low], s.time[high]))
        except ValueError as exc:
            self.preview_info.setText(f'Prévia vazia: {exc}')
            self.figure.add_subplot(111).text(.5, .5, str(exc), ha='center', va='center', transform=self.figure.transFigure)
            self.canvas.draw_idle()
            self.statusBar().showMessage(f'Filtros sem dados: {exc}')
            return
        band_time = s.time[ti]
        slice_slider = self.sliders['time']
        slice_slider.blockSignals(True)
        slice_slider.setRange(int(ti[0]), int(ti[-1]))
        slice_slider.blockSignals(False)
        self.preview_info.setText(f'Exportação: {len(export_ids):,} traços × {len(ti)} amostras; {band_time[0]:g}–{band_time[-1]:g} ms.\n'
                                 f'Prévia: {"somente zona; sinal fora dela oculto" if preview else "amplitudes completas"}; exportação sempre preserva o sinal.')
        grid = self.figure.add_gridspec(2, 2)
        ax = self.figure.add_subplot(grid[0, 0])
        axx = self.figure.add_subplot(grid[0, 1])
        axy = self.figure.add_subplot(grid[1, 0])
        self.section_axes = (axx, axy)
        self.map_ax = ax
        xi, yi, it = [self.sliders[k].value() for k in ('x', 'y', 'time')]
        # At most ~20k map points, and 600 traces per section for responsiveness.
        ids = export_ids[::max(1, int(np.ceil(len(export_ids) / 20000)))]
        mode = self.map_mode.currentIndex()
        if mode == 0:
            z = s.time_slice(ids, it)
            if preview and self.temporal.isChecked():
                z = np.where(interval_mask(np.array([s.time[it]]), s.top[ids], s.base[ids])[:, 0], z, 0)
            vmax = max(float(np.percentile(abs(z), self.clip.value())), 1e-12)
            artist = ax.scatter(s.xy[ids, 0], s.xy[ids, 1], c=z, s=3, cmap='gray', vmin=-vmax, vmax=vmax)
            title = f'{self.seismic_view.currentText()} • {s.time[it]:g} ms'
        else:
            z = [s.top, s.base, s.base - s.top][mode - 1][ids]
            artist = ax.scatter(s.xy[ids, 0], s.xy[ids, 1], c=z, s=3, cmap='viridis')
            title = self.map_mode.currentText()
        self.figure.colorbar(artist, ax=ax, shrink=.65)
        ax.axvline(self.x[xi], color='tab:orange'); ax.axhline(self.y[yi], color='tab:blue')
        ax.set(title=title + '\nClique para navegar', xlabel='X (unidade de origem)', ylabel='Y (unidade de origem)')
        ax.ticklabel_format(useOffset=False, style='plain'); ax.set_aspect('equal')
        # Prevent cursor lines or well markers from expanding the cropped map.
        if preview or self.spatial.isChecked():
            bounds = s.xy[export_ids]
            for setter, coordinates in ((ax.set_xlim, bounds[:, 0]), (ax.set_ylim, bounds[:, 1])):
                a, b = coordinates.min(), coordinates.max()
                pad = max((b - a) * .02, 1)
                setter(a - pad, b + pad)
        for section, fixed_axis, fixed, other in [(axx, 0, self.x[xi], 1), (axy, 1, self.y[yi], 0)]:
            selected = np.flatnonzero(s.xy[:, fixed_axis] == fixed)
            selected = selected[np.argsort(s.xy[selected, other])]
            retained = np.isin(selected, export_ids)
            if retained.any():
                # Keep holes masked instead of interpolating across removed traces.
                edges = np.flatnonzero(retained)
                selected = selected[edges[0]:edges[-1] + 1]
            else:
                selected = selected[:0]
            selected = selected[::max(1, int(np.ceil(len(selected) / 600)))]
            if len(selected):
                traces = s.traces(selected)[:, ti]
                if preview and self.temporal.isChecked():
                    traces = np.where(interval_mask(band_time, s.top[selected], s.base[selected]), traces, 0)
                traces = np.where(np.isin(selected, export_ids)[:, None], traces, np.nan)
                stride = max(1, int(np.ceil(len(band_time) / 1200)))
                limit = max(float(np.nanpercentile(abs(traces), self.clip.value())), 1e-12)
                section.pcolormesh(s.xy[selected, other], band_time[::stride], traces[:, ::stride].T, cmap='gray', vmin=-limit, vmax=limit, shading='auto', rasterized=True)
                section.plot(s.xy[selected, other], s.top[selected], 'r-', label='Topo')
                section.plot(s.xy[selected, other], s.base[selected], 'b-', label='Base')
                section.legend(loc='upper right', fontsize=8)
            else:
                section.text(.5, .5, 'Seção fora da seleção', ha='center', transform=section.transAxes)
            padding = float(np.diff(s.time)[0]) / 2 if len(band_time) == 1 else 0
            section.set_ylim(band_time[-1] + padding, band_time[0] - padding)
            section.set(title=f'{"X" if fixed_axis == 0 else "Y"} = {fixed:g}', xlabel='Y' if other else 'X', ylabel='Tempo (ms)')
        self.plot_wells(grid[1, 1], band_time)
        if self.pair:
            self.well_frame.set_title(f'Perfis: {self.display_curve()}', fontsize=9)
        for row in range(self.wells.rowCount()):
            try:
                x, y = [float(self.wells.item(row, col).text()) for col in (1, 2)]
                ax.plot(x, y, 'r^'); ax.annotate(self.wells.item(row, 0).text(), (x, y), fontsize=7)
            except (ValueError, AttributeError):
                pass
        self.canvas.draw_idle()
        message = 'Prévia com redução de resolução; exportação usa todas as amostras selecionadas.'
        if self.well_plot_errors:
            message += ' | Não exibidos: ' + '; '.join(self.well_plot_errors)
        self.statusBar().showMessage(message)

    def export(self):
        self.refresh_resampling_status()
        records = []
        if self.training.isChecked():
            if self.resample_enabled.isChecked() and (not self.resampling_current() or any(self.wells.item(row, 0).data(QtCore.Qt.UserRole) not in self._resampled_logs for row in self.export_well_rows())):
                Q.QMessageBox.warning(self, 'Reamostragem indisponível', 'Confira as mensagens de reamostragem dos poços antes de exportar.')
                return
            try:
                for row in self.export_well_rows():
                    records.append(dict(path=self.wells.item(row, 0).data(QtCore.Qt.UserRole),
                                        x=float(self.wells.item(row, 1).text()), y=float(self.wells.item(row, 2).text()),
                                        split=self.wells.cellWidget(row, 3).currentText(), curve=self.curve.currentText(), time_curve=self.time_curve.text(),
                                        time_scale=self.scale.value(), time_shift_ms=self.shift.value(), value_scale=self.value_scale.value(), max_distance=self.distance.value()))
                if not records:
                    raise ValueError('Adicione pelo menos três poços e atribua train/val/test.')
            except (ValueError, AttributeError) as exc:
                Q.QMessageBox.warning(self, 'Poços', str(exc)); return
        parent = Q.QFileDialog.getExistingDirectory(self, 'Pasta onde criar uma nova exportação', 'data/Unisim26/processed')
        if not parent:
            return
        output = Path(parent) / datetime.now().strftime('viewer_4d_%Y%m%d_%H%M%S_%f' if self.pair else 'viewer_%Y%m%d_%H%M%S_%f')
        survey = self.survey
        # The horizon toggle affects the preview only. Always retain seismic
        # context throughout the selected window; export ROI as a separate mask.
        spatial, temporal, segy = self.spatial.isChecked(), False, self.segy.isChecked()
        time_range = tuple(float(survey.time[i]) for i in self.time_band.value())
        resample = self.resample_enabled.isChecked()
        antialias = resample and self.antialias.isChecked()
        split_details = dict(self._split_plan) if self._split_plan else dict(strategy='manual')
        if self._split_plan:
            split_details['modified_after_assignment'] = self._split_plan['assignments'] != self.split_assignments()
        seed = split_details.get('seed', self.split_seed.value())
        if self.pair:
            if records and not resample:
                Q.QMessageBox.warning(self, 'Labels 4D', 'Ative “Reamostrar poços na grade sísmica” para exportar os labels Vp do par.')
                return
            pair, monitor_curve = self.pair, self.monitor_curve.currentText()
            self.start(lambda progress: export_pair(pair, output, spatial=spatial, temporal=temporal,
                wells=records, monitor_curve=monitor_curve, seed=seed, write_segy=segy, progress=progress,
                time_range_ms=time_range, resample_wells=resample, antialias=antialias, split_metadata=split_details),
                lambda metadata: Q.QMessageBox.information(self, 'Par exportado',
                    f'{output}\nPar em pasta única; geometria, poços e splits compartilhados.\nShape de cada sísmica: {metadata["shape"]}\n'
                    'Configuração dos dados: training_data.yaml\nConclusão do par: pair.json'))
            return
        sampling_message = ('Perfis na amostragem original em native_wells/. Não foram gerados arrays de propriedade alinhados à sísmica.'
                            if records and not resample else 'Leitor de treino: viewer.dataset.PreparedBundle. Consulte docs/viewer.md; o entrypoint histórico exige integração com esse leitor.')
        self.start(lambda progress: export_bundle(survey, output, spatial=spatial, temporal=temporal, wells=records, seed=seed, write_segy=segy, progress=progress, time_range_ms=time_range, resample_wells=resample, antialias=antialias, split_metadata=split_details),
                   lambda metadata: Q.QMessageBox.information(self, 'Exportação concluída', f'{output}\nShape: {metadata["shape"]}\nArquivos completos: metadata.json.\n\n{sampling_message}'))

    def closeEvent(self, event):
        if self.worker is not None and self.worker.isRunning():
            Q.QMessageBox.information(self, 'Operação em andamento', 'Aguarde a leitura/exportação terminar antes de fechar.')
            event.ignore()
        else:
            event.accept()


def main():
    app = Q.QApplication(sys.argv)
    viewer = Viewer(); viewer.show()
    sys.exit(app.exec_())

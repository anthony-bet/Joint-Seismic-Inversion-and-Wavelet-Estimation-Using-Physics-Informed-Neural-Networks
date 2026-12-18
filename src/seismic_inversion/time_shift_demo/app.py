"""Small Qt/Matplotlib teaching app; no datasets, network or training required."""
from dataclasses import replace
from pathlib import Path
import sys
import numpy as np
from PyQt5 import QtCore, QtGui, QtWidgets as Q
from matplotlib import get_data_path
from matplotlib.figure import Figure
from matplotlib.backends.backend_qt5agg import FigureCanvasQTAgg, NavigationToolbar2QT
from .core import Parameters, simulate, ricker_marker, export_csv


BASE, MONITOR, DELTA, SHIFT = '#2563eb', '#e76f51', '#089186', '#7c3aed'
PRESETS = {
    'Aumento de Vp': Parameters(),
    'Redução de Vp': replace(Parameters(), zone_a_percent=-10.),
    'Duas zonas com sinais opostos': replace(Parameters(), zone_b_percent=-10.),
    'Somente shift no topo (datum)': replace(Parameters(), zone_a_percent=0., datum_ms=8.),
    'Sem mudanças': replace(Parameters(), zone_a_percent=0.),
}


class ShiftDemo(Q.QMainWindow):
    def __init__(self):
        super().__init__()
        # Qt offscreen on Windows may expose no system fonts. Use the font that
        # ships with our existing Matplotlib dependency in interactive mode too.
        for name in ('DejaVuSans.ttf', 'DejaVuSans-Bold.ttf'):
            QtGui.QFontDatabase.addApplicationFont(str(Path(get_data_path())/'fonts'/'ttf'/name))
        self.setFont(QtGui.QFont('DejaVu Sans', 9))
        self.setWindowTitle('Laboratório sintético · time shift e delta do time shift')
        self.resize(1480, 1000)
        self.setMinimumSize(1100, 760)
        self.model = simulate()
        self.index = 200
        self.values = {}
        self.redraw = QtCore.QTimer(self)
        self.redraw.setSingleShot(True)
        self.redraw.timeout.connect(self.draw)
        root = Q.QWidget()
        layout = Q.QVBoxLayout(root)
        layout.setContentsMargins(18, 12, 18, 12)
        header = Q.QHBoxLayout()
        title = Q.QLabel('<b style="font-size:20px">Time shift e delta do time shift</b><br>'
            '<span style="color:#526174">Um mesmo ponto em profundidade, dois tempos de chegada.</span>')
        header.addWidget(title, 1)
        for text, action in (('Como ler', self.help), ('Exportar CSV + parâmetros', self.save_csv),
                             ('Salvar gráficos', self.save_figure)):
            button = Q.QPushButton(text)
            button.clicked.connect(action)
            header.addWidget(button)
        layout.addLayout(header)
        split = Q.QSplitter()
        layout.addWidget(split, 1)
        scroll = Q.QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setMinimumWidth(300)
        scroll.setMaximumWidth(365)
        controls = Q.QWidget()
        form = Q.QVBoxLayout(controls)
        form.setContentsMargins(8, 4, 12, 4)
        self.preset = Q.QComboBox()
        self.preset.addItems(PRESETS)
        self.preset.currentTextChanged.connect(self.apply_preset)
        form.addWidget(Q.QLabel('EXEMPLO SINTÉTICO'))
        form.addWidget(self.preset)
        basic = Q.QGroupBox('Grade da base e condição no topo')
        basic_form = Q.QFormLayout(basic)
        self.dt = Q.QComboBox()
        for dt in (.5, 1., 2., 4., 5., 10.):
            self.dt.addItem(f'{dt:g} ms', dt)
        self.dt.setCurrentIndex(2)
        self.dt.currentIndexChanged.connect(self.parameters_changed)
        basic_form.addRow('Amostragem dt', self.dt)
        self.add_spin(basic_form, 'datum_ms', 'S no topo (ms)', -30, 30, 1, 2)
        basic_form.addRow(Q.QLabel('Trecho TWT base: 1000–2200 ms'))
        form.addWidget(basic)
        velocities = Q.QGroupBox('Vp base (m/s)')
        velocities_form = Q.QFormLayout(velocities)
        for key, label in (('vp_top', '1000–1400 ms'), ('vp_middle', '1400–1800 ms'),
                            ('vp_bottom', '1800–2200 ms')):
            self.add_spin(velocities_form, key, label, 1500, 6000, 100, 0)
        form.addWidget(velocities)
        for letter in ('a', 'b'):
            group = Q.QGroupBox(f'Zona {letter.upper()} · mudança no monitor')
            fields = Q.QFormLayout(group)
            self.add_spin(fields, f'zone_{letter}_top_ms', 'Início TWT base (ms)', 1000, 2180, 20, 0)
            self.add_spin(fields, f'zone_{letter}_width_ms', 'Duração na base (ms)', 20, 1200, 20, 0)
            self.add_spin(fields, f'zone_{letter}_percent', 'Mudança de Vp (%)', -30, 30, 1, 1)
            form.addWidget(group)
        note = Q.QLabel('Nas zonas sobrepostas, as porcentagens são somadas. '
            'As mesmas células em profundidade são mantidas nos dois levantamentos.')
        note.setWordWrap(True)
        note.setStyleSheet('color:#526174;font-size:11px;')
        form.addWidget(note)
        form.addStretch()
        scroll.setWidget(controls)
        split.addWidget(scroll)
        right = Q.QWidget()
        right_layout = Q.QVBoxLayout(right)
        right_layout.setContentsMargins(12, 0, 0, 0)
        formula = Q.QLabel('<b>δt[k] = dt × (Vp_base[k] / Vp_monitor[k] − 1)</b>'
            '&nbsp;&nbsp;&nbsp; | &nbsp;&nbsp;&nbsp; <b>S[k+1] = S[k] + δt[k]</b>')
        formula.setWordWrap(True)
        formula.setStyleSheet('background:#edf3fb;padding:10px;border-radius:6px;color:#172b4d;')
        right_layout.addWidget(formula)
        self.figure = Figure(figsize=(11, 7), constrained_layout=True)
        self.canvas = FigureCanvasQTAgg(self.figure)
        right_layout.addWidget(NavigationToolbar2QT(self.canvas, self))
        right_layout.addWidget(self.canvas, 1)
        selection = Q.QHBoxLayout()
        selection.addWidget(Q.QLabel('Intervalo k → k+1'))
        self.k_spin = Q.QSpinBox()
        self.k_spin.setRange(0, self.model.cells-1)
        self.k_spin.setValue(self.index)
        self.k_spin.valueChanged.connect(self.select_index)
        selection.addWidget(self.k_spin)
        self.k_slider = Q.QSlider(QtCore.Qt.Horizontal)
        self.k_slider.setRange(0, self.model.cells-1)
        self.k_slider.setValue(self.index)
        self.k_slider.valueChanged.connect(self.select_index)
        selection.addWidget(self.k_slider, 1)
        right_layout.addLayout(selection)
        self.inspector = Q.QLabel()
        self.inspector.setWordWrap(True)
        self.inspector.setStyleSheet('background:#f3f5f8;padding:9px;border-radius:6px;font-size:12px;')
        right_layout.addWidget(self.inspector)
        self.explanation = Q.QLabel()
        self.explanation.setWordWrap(True)
        self.explanation.setStyleSheet('color:#334155;font-size:12px;padding:3px;')
        right_layout.addWidget(self.explanation)
        split.addWidget(right)
        split.setSizes([310, 1170])
        self.setCentralWidget(root)
        self.setStyleSheet('QMainWindow,QScrollArea,QWidget{background:#ffffff;color:#172b4d;}'
            'QGroupBox{font-weight:600;border:1px solid #dce3ec;border-radius:6px;margin-top:12px;padding-top:10px;}'
            'QGroupBox::title{subcontrol-origin:margin;left:8px;padding:0 4px;}'
            'QPushButton{background:#edf3fb;border:1px solid #d5dfed;padding:7px;border-radius:5px;}'
            'QPushButton:hover{background:#dfeafa;}'
            'QDoubleSpinBox,QSpinBox,QComboBox{padding:3px;border:1px solid #d5dfed;border-radius:3px;}')
        self.canvas.mpl_connect('button_press_event', self.plot_clicked)
        self.parameters_changed()

    def add_spin(self, form, key, label, low, high, step, decimals):
        box = Q.QDoubleSpinBox()
        box.setRange(low, high)
        box.setDecimals(decimals)
        box.setSingleStep(step)
        box.setKeyboardTracking(False)
        box.setValue(getattr(self.model.parameters, key))
        box.valueChanged.connect(self.parameters_changed)
        self.values[key] = box
        form.addRow(label, box)

    def parameters_changed(self, *_):
        old_time = self.model.time_base_ms[self.index]
        for letter in ('a', 'b'):
            width = self.values[f'zone_{letter}_width_ms']
            width.blockSignals(True)
            width.setMaximum(2200-self.values[f'zone_{letter}_top_ms'].value())
            width.blockSignals(False)
        parameters = Parameters(dt_ms=float(self.dt.currentData()),
            **{key: box.value() for key, box in self.values.items()})
        self.model = simulate(parameters)
        for control in (self.k_slider, self.k_spin):
            control.blockSignals(True)
            control.setRange(0, self.model.cells-1)
            control.blockSignals(False)
        self.select_index(int(round((old_time-parameters.start_ms)/parameters.dt_ms)))

    def apply_preset(self, name):
        p = PRESETS[name]
        for key, box in self.values.items():
            box.blockSignals(True)
            # Reset any dynamic width cap before changing zone top/width together.
            if key.endswith('_width_ms'):
                box.setMaximum(1200)
            box.setValue(getattr(p, key))
            box.blockSignals(False)
        self.dt.blockSignals(True)
        self.dt.setCurrentIndex(self.dt.findData(p.dt_ms))
        self.dt.blockSignals(False)
        self.parameters_changed()

    def select_index(self, index):
        self.index = int(np.clip(index, 0, self.model.cells-1))
        for control in (self.k_slider, self.k_spin):
            control.blockSignals(True)
            control.setValue(self.index)
            control.blockSignals(False)
        self.redraw.start(35)

    def plot_clicked(self, event):
        if event.button == 1 and event.inaxes in getattr(self, 'time_axes', ()) and event.xdata is not None:
            p = self.model.parameters
            self.select_index(int(np.floor((event.xdata-p.start_ms)/p.dt_ms)))

    def draw(self):
        m, k = self.model, self.index
        p = m.parameters
        self.figure.clear()
        axes = self.figure.subplots(2, 2)
        vp, delta, shift, marker = axes.ravel()
        self.time_axes = (vp, delta, shift)
        edges = m.time_base_ms
        vp.step(edges, np.r_[m.vp_base, m.vp_base[-1]], where='post', color=BASE, label='Base', lw=1.9)
        vp.step(edges, np.r_[m.vp_monitor, m.vp_monitor[-1]], where='post', color=MONITOR, label='Monitor', lw=1.8)
        vp.set(title='1 · Vp nas mesmas células em profundidade', ylabel='Vp (m/s)')
        vp.legend(loc='best', fontsize=8)
        delta.step(edges, np.r_[m.delta_shift_ms, m.delta_shift_ms[-1]], where='post', color=DELTA, lw=1.8)
        delta.axhline(0, color='#94a3b8', lw=.8)
        delta.set(title='2 · δt: delta do time shift por intervalo', ylabel='δt (ms)')
        delta.set_ylim(*self.limits(m.delta_shift_ms, .02))
        shift.plot(edges, m.shift_ms, color=SHIFT, lw=2)
        shift.axhline(0, color='#94a3b8', lw=.8)
        shift.scatter([edges[k], edges[k+1]], [m.shift_ms[k], m.shift_ms[k+1]], c=SHIFT, s=25, zorder=5)
        shift.set(title='3 · S(t): time shift nos eventos', ylabel='S (ms)')
        shift.set_ylim(*self.limits(m.shift_ms, 1.))
        for ax in self.time_axes:
            ax.set(xlabel='TWT da base (ms)', xlim=(edges[0], edges[-1]))
            ax.axvline(edges[k], color='#475569', ls='--', lw=1)
            ax.axvspan(edges[k], edges[k+1], color=SHIFT, alpha=.12)
            for top, width, percent, name, color in (
                (p.zone_a_top_ms,p.zone_a_width_ms,p.zone_a_percent,'A','#06b6d4'),
                (p.zone_b_top_ms,p.zone_b_width_ms,p.zone_b_percent,'B','#f59e0b')):
                if percent:
                    ax.axvspan(top, top+width, color=color, alpha=.07)
                    if ax is vp:
                        ax.text(top+width/2, .94, f'{name}: {percent:+g}%', transform=ax.get_xaxis_transform(),
                                ha='center', va='top', fontsize=8, color='#526174')
        tb, tm = float(edges[k]), float(m.time_monitor_ms[k])
        t = np.linspace(min(tb, tm)-65, max(tb, tm)+65, 900)
        marker.plot(t, ricker_marker(t, tb)+1.2, color=BASE, lw=1.8)
        marker.plot(t, ricker_marker(t, tm)-1.2, color=MONITOR, lw=1.8)
        marker.axvline(tb, color=BASE, ls=':', lw=1)
        marker.axvline(tm, color=MONITOR, ls=':', lw=1)
        if abs(tm-tb) > 1e-8:
            marker.annotate('', xy=(tb, 2.45), xytext=(tm, 2.45), arrowprops=dict(arrowstyle='<->', color=SHIFT))
        marker.text(.5, .97, f'S[k] = {m.shift_ms[k]:+.3f} ms', transform=marker.transAxes,
                    ha='center', va='top', color=SHIFT, fontsize=9)
        marker.set(title='4 · Um refletor no topo do intervalo k', xlabel='Tempo de chegada TWT (ms)',
                   yticks=[-1.2,1.2], yticklabels=['Monitor','Base'], ylim=(-2.5,3.15))
        marker.text(.5, .02, 'Mesma wavelet de 25 Hz e amplitude; só o tempo muda.',
                    transform=marker.transAxes, ha='center', fontsize=8, color='#526174')
        for ax in axes.ravel():
            ax.grid(alpha=.18)
            ax.tick_params(labelsize=8)
            ax.title.set_fontsize(10)
            ax.xaxis.label.set_size(9)
            ax.yaxis.label.set_size(9)
            ax.spines[['top','right']].set_visible(False)
        d = float(m.delta_shift_ms[k])
        q = float(np.log(m.vp_monitor[k]/m.vp_base[k]))
        self.inspector.setText(f'<b>Intervalo {k} → {k+1}</b> · z relativo: {m.depth_edges_m[k]:.2f} → '
            f'{m.depth_edges_m[k+1]:.2f} m · Vp base / monitor: {m.vp_base[k]:.0f} / {m.vp_monitor[k]:.0f} m/s<br>'
            f'<b>Base:</b> {tb:.3f} → {edges[k+1]:.3f} ms &nbsp; '
            f'<b>Monitor:</b> {tm:.3f} → {m.time_monitor_ms[k+1]:.3f} ms<br>'
            f'dt base = {p.dt_ms:.4f} ms · dt monitor = {m.dt_monitor_ms[k]:.4f} ms · '
            f'<b>δt = {d:+.5f} ms</b> · S[k] = {m.shift_ms[k]:+.4f} ms · '
            f'<b>S[k+1] = {m.shift_ms[k+1]:+.4f} ms</b> · q = {q:+.5f}')
        trend = ('diminui' if d < -1e-10 else 'aumenta' if d > 1e-10 else 'permanece constante')
        self.explanation.setText(f'<b>Neste intervalo, S {trend}.</b> '
            'Fora de uma zona alterada, δt volta a zero e S mantém o valor já acumulado. '
            'Clique nos três primeiros gráficos ou mova o seletor. '
            f'<b>S no fim do trecho: {m.shift_ms[-1]:+.3f} ms.</b>')
        self.canvas.draw_idle()

    @staticmethod
    def limits(values, minimum_span):
        lo, hi = min(float(np.min(values)), 0), max(float(np.max(values)), 0)
        margin = max(hi-lo, minimum_span)*.15
        return lo-margin, hi+margin

    def help(self):
        Q.QMessageBox.information(self, 'Como ler os gráficos',
            'S[k] = t_monitor[k] − t_base[k]: deslocamento do mesmo ponto em profundidade.\n\n'
            'δt[k] = (dt_monitor[k] − dt_base[k]) = S[k+1] − S[k].\n'
            'Somar δt reconstrói S, desde que S no topo seja conhecido.\n\n'
            'Experimente +10% de Vp com dt=2 ms: δt≈−0,1818 ms. '
            'Em uma zona de 200 ms (100 intervalos), S muda cerca de −18,18 ms. '
            'Troque dt para 4 ms: δt dobra, mas o shift final da mesma zona fica igual.\n\n'
            'O datum desloca S inteiro, sem alterar δt. Zonas com sinais opostos podem '
            'fazer S diminuir e depois aumentar.\n\n'
            'Hipóteses: mesmas espessuras em profundidade, velocidades positivas, '
            'TWT e nenhuma compactação. As zonas são discretizadas pelos centros das células. '
            'O quarto quadro é um único marcador Ricker de amplitude fixa; '
            'não é a reconstrução sísmica do modelo de inversão.')

    def save_csv(self):
        path, _ = Q.QFileDialog.getSaveFileName(self, 'Exportar modelo sintético', 'time_shift_sintetico.csv', 'CSV (*.csv)')
        if path:
            try:
                export_csv(self.model, Path(path).with_suffix('.csv'))
            except (ValueError, OSError) as exc:
                Q.QMessageBox.warning(self, 'Exportação', str(exc))

    def save_figure(self):
        path, _ = Q.QFileDialog.getSaveFileName(self, 'Salvar gráficos', 'time_shift_sintetico.png', 'PNG (*.png)')
        if path:
            self.figure.savefig(path, dpi=180)


def run(snapshot=None):
    app = Q.QApplication.instance() or Q.QApplication(sys.argv[:1])
    app.setStyle('Fusion')
    window = ShiftDemo()
    window.show()
    if snapshot:
        app.processEvents()
        window.redraw.stop()
        window.draw()
        window.canvas.draw()
        app.processEvents()
        path = Path(snapshot)
        if path.exists():
            raise FileExistsError(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        if not window.grab().save(str(path)):
            raise OSError(f'Não foi possível salvar {path}')
        window.close()
        return 0
    return app.exec_()

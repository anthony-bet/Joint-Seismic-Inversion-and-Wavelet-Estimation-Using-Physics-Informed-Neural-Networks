"""Small local Python console and lazy access to source SEG-Y amplitudes."""
import ast
import codeop
import contextlib
import io
import traceback
import numpy as np
from PyQt5 import QtCore, QtGui, QtWidgets as Q


HELP = """Console Python local — Enter executa; Shift+Enter insere uma linha.
Comandos: /help (ajuda), /vars (variáveis), /clear (limpar saída).
As variáveis abaixo são atualizadas antes de cada comando:
  np                  NumPy
  cube                Sísmica exibida [traço, tempo], sem normalização; ordem base no modo 4D
  cube_baseline, cube_monitor, cube_difference   No modo 4D: views na ordem XY da base
  time_ms             Tempos absolutos do cubo completo (ms)
  xy                  Coordenadas [traço, X/Y], unidades de origem
  top_ms, base_ms      Horizontes por traço (ms; NaN onde indefinidos)
  band                Slice temporal confirmado na interface (fim exclusivo)
  band_time_ms        Tempos da faixa confirmada (ms)
  trace_index         Índice do traço mais próximo da interseção X/Y dos sliders
  selection           Faixa, fatia temporal e coordenadas atuais
  trace(i=None, band=False)      Lê um traço; sem i, usa trace_index
  zone_mask(i=None, band=False)  Máscara entre topo/base para esse traço
  wells               Lista de poços, arquivos, XY e splits da tabela
  well                LAS selecionado (lasio), ou None
  _                   Resultado da última expressão
Exemplos:
  cube.shape
  cube[0, :10]
  trace(band=True)
  np.column_stack((band_time_ms, trace(band=True)))
  xy[trace_index], top_ms[trace_index], base_ms[trace_index]
  well.keys()
cube não é um array 3D: os traços seguem a ordem do arquivo; use xy para localizá-los.
Nenhuma amplitude é carregada até uma leitura. Arrays consultados são cópias;
editar esses arrays não altera o SEG-Y. Variáveis próprias persistem entre comandos.
"""


class LazyCube:
    """NumPy-like indexing without materializing the full seismic volume."""
    def __init__(self, survey):
        self._survey = survey
        self.shape = (survey.n, len(survey.time))
        self.dtype = np.dtype('float32')

    def __repr__(self):
        return f'LazyCube(shape={self.shape}, dtype={self.dtype}, axes=(trace, time))'

    def __getitem__(self, key):
        if isinstance(key, tuple):
            if len(key) != 2:
                raise IndexError('Use cube[traço, tempo].')
            traces, samples = key
        else:
            traces, samples = key, slice(None)
        indices = np.arange(self.shape[0])[traces]
        if np.ndim(indices) == 0:
            return self._survey.traces([int(indices)])[0, samples]
        if np.ndim(indices) != 1:
            raise IndexError('Seleção de traços deve ser unidimensional.')
        if not len(indices):
            return np.empty((0, self.shape[1]), dtype=self.dtype)[:, samples]
        return self._survey.traces(indices)[:, samples]


class CommandInput(Q.QPlainTextEdit):
    submitted = QtCore.pyqtSignal()

    def __init__(self):
        super().__init__()
        self.history = []
        self.history_index = 0
        self.draft = ''
        self.setMaximumHeight(85)
        self.setPlaceholderText('Python ou /help • Enter executa • Shift+Enter nova linha')

    def keyPressEvent(self, event):
        if event.key() in (QtCore.Qt.Key_Return, QtCore.Qt.Key_Enter) and not event.modifiers() & QtCore.Qt.ShiftModifier:
            self.submitted.emit()
            return
        if event.key() in (QtCore.Qt.Key_Up, QtCore.Qt.Key_Down) and self.document().blockCount() == 1:
            if self.history_index == len(self.history):
                self.draft = self.toPlainText()
            step = -1 if event.key() == QtCore.Qt.Key_Up else 1
            self.history_index = min(len(self.history), max(0, self.history_index + step))
            self.setPlainText(self.history[self.history_index] if self.history_index < len(self.history) else self.draft)
            self.moveCursor(QtGui.QTextCursor.End)
            return
        super().keyPressEvent(event)


class PythonConsole(Q.QWidget):
    def __init__(self, namespace_provider):
        super().__init__()
        self.namespace_provider = namespace_provider
        self.namespace = {'__name__': '__console__', '_': None}
        self.buffer = ''
        self.compiler = codeop.CommandCompiler()
        layout = Q.QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        title = Q.QLabel('Console Python • /help • /vars')
        layout.addWidget(title)
        self.output = Q.QPlainTextEdit()
        self.output.setReadOnly(True)
        self.output.setMaximumBlockCount(5000)
        self.input = CommandInput()
        font = QtGui.QFontDatabase.systemFont(QtGui.QFontDatabase.FixedFont)
        self.output.setFont(font); self.input.setFont(font)
        layout.addWidget(self.output, 1)
        layout.addWidget(self.input)
        self.input.submitted.connect(self.submit)
        self.output.appendPlainText('Console pronto. Digite /help para consultar os dados e exemplos.')

    def submit(self):
        source = self.input.toPlainText()
        self.input.clear()
        if source.strip():
            self.input.history.append(source)
        self.input.history_index = len(self.input.history)
        self.execute(source)

    def execute(self, source):
        """Execute in the UI process; reserved names are refreshed each time."""
        self.output.appendPlainText(('... ' if self.buffer else '>>> ') + source)
        stream = io.StringIO()
        try:
            self.namespace.update(self.namespace_provider())
            if source.strip() in ('/help', '/vars', '/clear'):
                self.buffer = ''
                if source.strip() == '/clear':
                    self.output.clear()
                elif source.strip() == '/help':
                    self.output.appendPlainText(HELP)
                else:
                    lines = []
                    for name, value in sorted(self.namespace.items()):
                        if not name.startswith('__'):
                            shape = f' shape={value.shape}' if isinstance(value, (np.ndarray, LazyCube)) else ''
                            lines.append(f'{name}: {type(value).__name__}{shape}')
                    self.output.appendPlainText('\n'.join(lines))
                return
            text = self.buffer + source + '\n'
            if self.compiler(text, '<viewer-console>', 'exec') is None:
                self.buffer = text
                return
            self.buffer = ''
            tree = ast.parse(text, '<viewer-console>', 'exec')
            expression = tree.body.pop().value if tree.body and isinstance(tree.body[-1], ast.Expr) else None
            with contextlib.redirect_stdout(stream), contextlib.redirect_stderr(stream):
                exec(compile(tree, '<viewer-console>', 'exec'), self.namespace)
                if expression is not None:
                    value = eval(compile(ast.Expression(expression), '<viewer-console>', 'eval'), self.namespace)
                    if value is not None:
                        self.namespace['_'] = value
                        print(repr(value))
        except BaseException:
            # User code (including exit()) must not terminate the viewer.
            self.buffer = ''
            stream.write(traceback.format_exc())
        finally:
            output = stream.getvalue().rstrip()
            if output:
                self.output.appendPlainText(output)
            self.output.moveCursor(QtGui.QTextCursor.End)

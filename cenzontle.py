"""Interfaz grafica moderna en modo oscuro para Cenzontle (conversion de voz hablada a canto)."""

import shutil
import sys
from pathlib import Path

import librosa.display
import numpy as np
import soundfile as sf
from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg
from matplotlib.figure import Figure
from PyQt6.QtCore import Qt, QThread, QTimer, QUrl, pyqtSignal
from PyQt6.QtGui import QColor, QFont
from PyQt6.QtMultimedia import QAudioInput, QAudioOutput, QMediaCaptureSession, QMediaDevices, QMediaFormat, QMediaPlayer, QMediaRecorder
from PyQt6.QtWidgets import (
    QAbstractItemView, QApplication, QButtonGroup, QComboBox, QFileDialog, QFrame,
    QGraphicsDropShadowEffect, QHBoxLayout, QHeaderView, QLabel, QMainWindow,
    QMessageBox, QProgressBar, QPushButton, QRadioButton, QScrollArea, QSizePolicy,
    QSlider, QTableWidget, QTableWidgetItem, QVBoxLayout, QWidget,
)

from flujoProyecto import ejecutarFlujoProyecto, obtenerRutasProyecto
from modulo1 import convertirSenalAMono
from modulo2 import extraerCaracteristicasEspectrales

FONDO_EJES = "#0D131F"
FONDO_TARJETA = "#131A27"
BORDE_SUTIL = "#222E44"
TEXTO_PRIMARIO = "#E6EDF7"
TEXTO_SECUNDARIO = "#8B9BB4"
ACENTO_CIAN = "#38BDF8"
ACENTO_INDIGO = "#818CF8"
ACENTO_VERDE = "#34D399"
ACENTO_VIOLETA = "#A78BFA"
ACENTO_CORAL = "#FB7185"
ACENTO_AMBAR = "#FBBF24"

ESTILO_CENZONTLE = f"""
QWidget {{ background-color: #090D14; color: {TEXTO_PRIMARIO}; font-family: "Segoe UI", "Arial", sans-serif; font-size: 12px; }}
QScrollArea, QLabel {{ border: none; background: transparent; }}
QScrollBar:vertical {{ background: transparent; width: 7px; margin: 6px 2px; }}
QScrollBar::handle:vertical {{ background: #26334B; border-radius: 3px; min-height: 40px; }}
QScrollBar::handle:vertical:hover {{ background: #3B5075; }}
QScrollBar::add-line:vertical, QScrollBar::sub-line:vertical {{ height: 0px; }}
QWidget#areaPrincipal {{ background: qlineargradient(x1:0, y1:0, x2:1, y2:1, stop:0 #090D14, stop:1 #0D1422); }}
QFrame#barraLateral {{ background: qlineargradient(x1:0, y1:0, x2:0, y2:1, stop:0 #0F1522, stop:1 #0B101A); border-right: 1px solid #1C2638; }}
QFrame#separador {{ background-color: #1B2538; max-height: 1px; min-height: 1px; }}
QFrame#tarjeta {{ background: qlineargradient(x1:0, y1:0, x2:0, y2:1, stop:0 #161F30, stop:1 #111826); border: 1px solid {BORDE_SUTIL}; border-radius: 14px; }}
QFrame#tarjetaHero {{ background: qlineargradient(x1:0, y1:0, x2:1, y2:1, stop:0 #15253B, stop:0.55 #131D2E, stop:1 #161B2E); border: 1px solid #28466B; border-radius: 14px; }}
QFrame#tarjetaKpi {{ background: qlineargradient(x1:0, y1:0, x2:0, y2:1, stop:0 #161F31, stop:1 #111724); border: 1px solid #212D44; border-top: 2px solid #2C486E; border-radius: 12px; }}
QFrame#filaAudio {{ background-color: #101623; border: 1px solid #1E293D; border-radius: 10px; }}
QFrame#barraSegmentada {{ background-color: #0B101A; border: 1px solid #1D283D; border-radius: 10px; padding: 3px; }}
QStackedWidget#panelModos, QWidget#paginaModo, QWidget#bloqueTransparente {{ background: transparent; }}
QLabel#logoMarca {{ background: qlineargradient(x1:0, y1:0, x2:1, y2:1, stop:0 {ACENTO_CIAN}, stop:1 {ACENTO_INDIGO}); color: #06101B; border-radius: 11px; font-size: 16px; font-weight: 800; }}
QLabel#tituloApp {{ font-size: 19px; font-weight: 700; color: #F8FAFC; letter-spacing: 0.3px; }}
QLabel#etiquetaGrupo {{ font-size: 10px; font-weight: 700; color: #647999; letter-spacing: 1.1px; }}
QLabel#tituloSeccion {{ font-size: 14px; font-weight: 600; color: #F1F5F9; }}
QLabel#subtitulo {{ font-size: 11px; color: {TEXTO_SECUNDARIO}; }}
QLabel#valorKpi {{ font-size: 24px; font-weight: 700; color: #F8FAFC; }}
QLabel#pillPositiva {{ background-color: #0F2B24; color: {ACENTO_VERDE}; border: 1px solid #1B4D3E; border-radius: 8px; padding: 2px 8px; font-size: 11px; font-weight: 600; }}
QLabel#pillNeutra {{ background-color: #162235; color: {ACENTO_CIAN}; border: 1px solid #233C5E; border-radius: 8px; padding: 2px 8px; font-size: 11px; font-weight: 600; }}
QLabel#rutaArchivo {{ background-color: #0A0F18; border: 1px solid #1E283B; border-radius: 8px; padding: 7px 10px; color: {TEXTO_SECUNDARIO}; font-size: 11px; }}
QLabel#estadoPie {{ background-color: #111826; border: 1px solid #1F2B40; border-radius: 9px; padding: 7px 10px; color: #CBD5E1; font-size: 11px; }}
QRadioButton {{ background: transparent; spacing: 8px; font-size: 12px; font-weight: 500; padding: 5px 4px; color: #DCE5F2; }}
QRadioButton::indicator {{ width: 15px; height: 15px; border-radius: 8px; border: 2px solid #475A77; background: #0A0F18; }}
QRadioButton::indicator:checked {{ border: 2px solid {ACENTO_CIAN}; background: {ACENTO_CIAN}; }}
QPushButton {{ background-color: #182235; border: 1px solid #283652; border-radius: 8px; padding: 7px 12px; font-weight: 600; color: {TEXTO_PRIMARIO}; }}
QPushButton:hover {{ background-color: #212F47; border-color: #3B527A; }}
QPushButton:disabled {{ background-color: #111724; color: #475569; border-color: #1A2334; }}
QPushButton#botonPrimario {{ background: qlineargradient(x1:0, y1:0, x2:1, y2:0, stop:0 {ACENTO_CIAN}, stop:1 {ACENTO_INDIGO}); border: none; color: #050C17; padding: 10px 16px; border-radius: 10px; font-size: 13px; font-weight: 700; }}
QPushButton#botonPrimario:hover {{ background: qlineargradient(x1:0, y1:0, x2:1, y2:0, stop:0 #7DD3FC, stop:1 #A5B4FC); }}
QPushButton#botonPrimario:disabled {{ background: #1B2940; color: #64748B; }}
QPushButton#botonGrabar {{ background-color: #271521; border: 1px solid #59253B; color: {ACENTO_CORAL}; }}
QPushButton#botonGrabar:hover {{ background-color: #361A2C; }}
QPushButton#botonGrabar:checked {{ background-color: {ACENTO_CORAL}; border: 1px solid {ACENTO_CORAL}; color: #16060B; }}
QPushButton#botonPlayHero {{ background: qlineargradient(x1:0, y1:0, x2:1, y2:1, stop:0 {ACENTO_CIAN}, stop:1 {ACENTO_INDIGO}); border: none; color: #050C17; min-width: 42px; max-width: 42px; min-height: 42px; max-height: 42px; padding: 0px; border-radius: 21px; font-size: 15px; font-weight: 700; }}
QPushButton#botonPlayHero:hover {{ background: qlineargradient(x1:0, y1:0, x2:1, y2:1, stop:0 #7DD3FC, stop:1 #A5B4FC); }}
QPushButton#botonPlayHero:disabled {{ background: #1A2538; color: #475569; }}
QPushButton#botonPlayMini {{ background-color: #152236; border: 1px solid #243E61; color: {ACENTO_CIAN}; min-width: 32px; max-width: 32px; min-height: 30px; max-height: 30px; padding: 0px; border-radius: 15px; font-size: 12px; }}
QPushButton#botonPlayMini:hover {{ background-color: #1E314D; }}
QPushButton#botonTab {{ background: transparent; border: 1px solid transparent; border-radius: 7px; padding: 6px 12px; color: {TEXTO_SECUNDARIO}; font-weight: 600; font-size: 11.5px; }}
QPushButton#botonTab:hover {{ color: #E2E8F0; background-color: #141C2B; }}
QPushButton#botonTab:checked {{ background-color: #1A2840; border: 1px solid #2E4B75; color: {ACENTO_CIAN}; }}
QPushButton#botonAcordeon {{ background: transparent; border: none; color: {TEXTO_SECUNDARIO}; text-align: left; padding: 4px 2px; font-size: 11.5px; font-weight: 600; }}
QPushButton#botonAcordeon:hover {{ color: {ACENTO_CIAN}; }}
QComboBox {{ background-color: #0D131F; border: 1px solid #25344E; border-radius: 8px; padding: 7px 10px; color: {TEXTO_PRIMARIO}; }}
QComboBox::drop-down {{ border: none; width: 22px; }}
QComboBox QAbstractItemView {{ background-color: #111827; border: 1px solid #2A3B58; selection-background-color: #1D3352; padding: 4px; }}
QSlider::groove:horizontal {{ height: 5px; background: #1E293D; border-radius: 2px; }}
QSlider::sub-page:horizontal {{ background: qlineargradient(x1:0, y1:0, x2:1, y2:0, stop:0 {ACENTO_CIAN}, stop:1 {ACENTO_INDIGO}); border-radius: 2px; }}
QSlider::handle:horizontal {{ width: 13px; height: 13px; margin: -4px 0; border-radius: 6px; background: #F8FAFC; }}
QProgressBar {{ background-color: #121A28; border: none; border-radius: 2px; max-height: 4px; }}
QProgressBar::chunk {{ background: qlineargradient(x1:0, y1:0, x2:1, y2:0, stop:0 {ACENTO_CIAN}, stop:1 {ACENTO_INDIGO}); border-radius: 2px; }}
QTableWidget {{ background-color: {FONDO_EJES}; alternate-background-color: #111826; border: 1px solid #1E2A3F; border-radius: 10px; gridline-color: #1B2537; }}
QHeaderView::section {{ background-color: #141D2E; color: {TEXTO_SECUNDARIO}; border: none; border-bottom: 1px solid #223049; padding: 8px 6px; font-weight: 600; font-size: 11px; }}
"""


def formatearTiempo(segundos):
    """Convierte segundos a formato mm:ss."""
    entero = max(0, int(segundos))
    return f"{entero // 60:02d}:{entero % 60:02d}"


def aplicarSombra(widget, difuminado=24, desplazamientoY=6, opacidad=95):
    """Agrega sombra suave a una tarjeta para generar sensacion de profundidad."""
    sombra = QGraphicsDropShadowEffect(widget)
    sombra.setBlurRadius(difuminado)
    sombra.setOffset(0, desplazamientoY)
    sombra.setColor(QColor(0, 0, 0, opacidad))
    widget.setGraphicsEffect(sombra)


def crearBoton(texto, accion, nombreObjeto="", verificable=False):
    """Construye un boton estilizado conectado a una accion."""
    boton = QPushButton(texto)
    if nombreObjeto:
        boton.setObjectName(nombreObjeto)
    boton.setCheckable(verificable)
    boton.setCursor(Qt.CursorShape.PointingHandCursor)
    boton.clicked.connect(accion)
    return boton


def leerOndaGrafica(rutaAudio, maximoPuntos=120000):
    """Lee un archivo de audio y reduce muestras para trazar su onda rapidamente."""
    senal, freq = sf.read(str(rutaAudio), dtype="float32", always_2d=True)
    mono = convertirSenalAMono(senal)
    paso = max(1, len(mono) // maximoPuntos)
    reducida = mono[::paso]
    return (np.arange(len(reducida)) * paso) / freq, reducida, int(freq), float(len(mono) / freq)


def aplicarEstiloEje(eje, titulo, etiquetaX="", etiquetaY=""):
    """Aplica estilo oscuro limpio y de bajo ruido visual a un eje Matplotlib."""
    eje.set_facecolor(FONDO_EJES)
    eje.set_title(titulo, color="#F1F5F9", fontsize=10, fontweight="semibold", pad=9, loc="left")
    eje.set_xlabel(etiquetaX, color=TEXTO_SECUNDARIO, fontsize=8.5)
    eje.set_ylabel(etiquetaY, color=TEXTO_SECUNDARIO, fontsize=8.5)
    eje.tick_params(colors=TEXTO_SECUNDARIO, labelsize=8)
    eje.grid(color="#26344B", alpha=0.28, linewidth=0.6)
    for borde in ("top", "right"):
        eje.spines[borde].set_visible(False)
    for borde in ("bottom", "left"):
        eje.spines[borde].set_color("#24334C")


def estilizarCajas(cajas, coloresRelleno, coloresBorde, opacidad=1.0):
    """Uniforma estilo oscuro en diagramas de cajas."""
    for parche, fondo, borde in zip(cajas["boxes"], coloresRelleno, coloresBorde):
        parche.set(facecolor=fondo, alpha=opacidad, edgecolor=borde)
    for clave in ("whiskers", "caps", "medians"):
        for linea in cajas[clave]:
            linea.set(color="#CBD5E1", linewidth=1.1)


class HiloFlujo(QThread):
    """Ejecuta el flujo completo en segundo plano sin bloquear la interfaz."""

    progreso = pyqtSignal(str)
    terminado = pyqtSignal(dict)
    fallo = pyqtSignal(str)

    def __init__(self, modoPrueba, rutaHablante, rutaCancion):
        super().__init__()
        self.modoPrueba, self.rutaHablante, self.rutaCancion = modoPrueba, rutaHablante, rutaCancion

    def run(self):
        try:
            self.terminado.emit(ejecutarFlujoProyecto(self.modoPrueba, self.rutaHablante, self.rutaCancion, funcionProgreso=self.progreso.emit))
        except Exception as error:
            self.fallo.emit(str(error))


class LienzoGrafica(FigureCanvasQTAgg):
    """Lienzo Matplotlib oscuro que cede el scroll vertical al contenedor."""

    def __init__(self, ancho=9.2, alto=3.7):
        self.figura = Figure(figsize=(ancho, alto), dpi=100, facecolor=FONDO_TARJETA, layout="constrained")
        super().__init__(self.figura)
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)
        self.setMinimumWidth(100)
        self.setFixedHeight(int(alto * 94))
        self.mostrarVacio()

    def mostrarVacio(self, texto="Ejecuta Cenzontle desde el panel izquierdo para ver las gráficas"):
        self.figura.clear()
        eje = self.figura.add_subplot(111)
        eje.set_facecolor(FONDO_EJES)
        eje.text(0.5, 0.5, texto, color=TEXTO_SECUNDARIO, ha="center", va="center", fontsize=10)
        eje.set_xticks([])
        eje.set_yticks([])
        for borde in eje.spines.values():
            borde.set_color("#1C273B")
        self.draw()

    def wheelEvent(self, evento):
        #Cede el desplazamiento de rueda al QScrollArea principal
        evento.ignore()


class TarjetaKpi(QFrame):
    """Tarjeta compacta de metrica clave con valor destacado y etiqueta de contexto."""

    def __init__(self, titulo, detalleInicial):
        super().__init__()
        self.setObjectName("tarjetaKpi")
        aplicarSombra(self, difuminado=18, desplazamientoY=4, opacidad=80)
        dis = QVBoxLayout(self)
        dis.setContentsMargins(16, 13, 16, 13)
        dis.setSpacing(6)

        lblTitulo = QLabel(titulo.upper())
        lblTitulo.setObjectName("etiquetaGrupo")
        filaValor = QHBoxLayout()
        filaValor.setSpacing(8)
        self.lblValor = QLabel("—")
        self.lblValor.setObjectName("valorKpi")
        self.lblPill = QLabel(detalleInicial)
        self.lblPill.setObjectName("pillNeutra")
        filaValor.addWidget(self.lblValor)
        filaValor.addStretch()
        filaValor.addWidget(self.lblPill, alignment=Qt.AlignmentFlag.AlignVCenter)
        dis.addWidget(lblTitulo)
        dis.addLayout(filaValor)

    def actualizar(self, valor, detalle, positiva=True):
        self.lblValor.setText(valor)
        self.lblPill.setText(detalle)
        self.lblPill.setObjectName("pillPositiva" if positiva else "pillNeutra")
        self.lblPill.style().unpolish(self.lblPill)
        self.lblPill.style().polish(self.lblPill)


class FilaAudio(QFrame):
    """Reproductor real de archivo WAV con barra de progreso y descarga directa."""

    solicitarReproduccion = pyqtSignal(object)
    solicitarMovimiento = pyqtSignal(object, int)
    solicitarDescarga = pyqtSignal(object)

    def __init__(self, clave, titulo, detalle, archivoSugerido, destacado=False):
        super().__init__()
        self.setObjectName("bloqueTransparente" if destacado else "filaAudio")
        self.clave, self.titulo, self.archivoSugerido = clave, titulo, archivoSugerido
        self.rutaArchivo, self.duracionMs = None, 0

        fila = QHBoxLayout(self)
        fila.setContentsMargins(0 if destacado else 12, 4 if destacado else 8, 0 if destacado else 12, 4 if destacado else 8)
        fila.setSpacing(12)

        self.botonReproducir = crearBoton("▶", lambda: self.solicitarReproduccion.emit(self), "botonPlayHero" if destacado else "botonPlayMini")
        info = QWidget()
        info.setObjectName("bloqueTransparente")
        info.setFixedWidth(240)
        bloqueInfo = QVBoxLayout(info)
        bloqueInfo.setContentsMargins(0, 0, 4, 0)
        bloqueInfo.setSpacing(1)
        lblNombre = QLabel(titulo)
        lblNombre.setStyleSheet(f"font-weight: 700; font-size: {'13px' if destacado else '12px'}; color: #F8FAFC;")
        lblDetalle = QLabel(detalle)
        lblDetalle.setObjectName("subtitulo")
        bloqueInfo.addWidget(lblNombre)
        bloqueInfo.addWidget(lblDetalle)

        self.deslizador = QSlider(Qt.Orientation.Horizontal)
        self.deslizador.setRange(0, 0)
        self.deslizador.setCursor(Qt.CursorShape.PointingHandCursor)
        self.deslizador.sliderMoved.connect(lambda ms: self.solicitarMovimiento.emit(self, ms))

        self.etiquetaTiempo = QLabel("00:00 / 00:00")
        self.etiquetaTiempo.setObjectName("subtitulo")
        self.etiquetaTiempo.setMinimumWidth(82)
        self.etiquetaTiempo.setAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)

        self.botonDescargar = crearBoton("Descargar WAV" if destacado else "Descargar", lambda: self.solicitarDescarga.emit(self))
        for elemento in (self.botonReproducir, info, self.deslizador, self.etiquetaTiempo, self.botonDescargar):
            fila.addWidget(elemento, 1 if elemento is self.deslizador else 0)
        self.asignarRuta(None)

    def asignarRuta(self, ruta):
        self.rutaArchivo = Path(ruta) if ruta and Path(ruta).is_file() else None
        habilitado = self.rutaArchivo is not None
        self.duracionMs = int(sf.info(str(self.rutaArchivo)).duration * 1000) if habilitado else 0
        self.deslizador.setRange(0, self.duracionMs)
        self.deslizador.setValue(0)
        self.etiquetaTiempo.setText(f"00:00 / {formatearTiempo(self.duracionMs / 1000)}")
        self.botonReproducir.setText("▶")
        for control in (self.botonReproducir, self.deslizador, self.botonDescargar):
            control.setEnabled(habilitado)

    def actualizarTiempo(self, posMs, durMs=None):
        if durMs and durMs != self.duracionMs:
            self.duracionMs = int(durMs)
            self.deslizador.setRange(0, self.duracionMs)
        if not self.deslizador.isSliderDown():
            self.deslizador.setValue(int(posMs))
        self.etiquetaTiempo.setText(f"{formatearTiempo(posMs / 1000)} / {formatearTiempo(self.duracionMs / 1000)}")


class VentanaCenzontle(QMainWindow):
    """Ventana principal de Cenzontle con barra lateral, resumen ejecutivo y vistas segmentadas."""

    def __init__(self):
        super().__init__()
        self.setWindowTitle("Cenzontle — Conversión de Voz Hablada a Canto")
        self.resize(1320, 840)
        self.setMinimumSize(1020, 680)

        self.resultadoProyecto, self.hiloActivo, self.filaActiva = None, None, None
        self.rutaVozPropia, self.rutaCancionPropia, self.segundosGrabacion = "", "", 0
        self.rutasBase = obtenerRutasProyecto()

        self.reproductor = QMediaPlayer(self)
        self.salidaAudio = QAudioOutput(self)
        self.reproductor.setAudioOutput(self.salidaAudio)
        self.reproductor.positionChanged.connect(self.alCambiarPosicion)
        self.reproductor.durationChanged.connect(self.alCambiarDuracion)
        self.reproductor.playbackStateChanged.connect(self.alCambiarEstadoAudio)

        self.sesionCaptura = QMediaCaptureSession(self)
        self.grabador = QMediaRecorder(self)
        formatoWav = QMediaFormat(QMediaFormat.FileFormat.Wave)
        formatoWav.setAudioCodec(QMediaFormat.AudioCodec.Wave)
        self.grabador.setMediaFormat(formatoWav)
        self.grabador.setAudioSampleRate(16000)
        self.grabador.setAudioChannelCount(1)
        self.sesionCaptura.setRecorder(self.grabador)
        self.entradaMicrofono = None

        self.temporizadorGrabacion = QTimer(self)
        self.temporizadorGrabacion.setInterval(1000)
        self.temporizadorGrabacion.timeout.connect(self.tickGrabacion)

        self.construirInterfaz()

    def construirInterfaz(self):
        raiz = QWidget()
        self.setCentralWidget(raiz)
        disRaiz = QHBoxLayout(raiz)
        disRaiz.setContentsMargins(0, 0, 0, 0)
        disRaiz.setSpacing(0)

        disRaiz.addWidget(self.crearBarraLateral())

        area = QScrollArea()
        area.setWidgetResizable(True)
        area.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        contenido = QWidget()
        contenido.setObjectName("areaPrincipal")
        self.layoutContenido = QVBoxLayout(contenido)
        self.layoutContenido.setContentsMargins(26, 22, 26, 28)
        self.layoutContenido.setSpacing(18)
        area.setWidget(contenido)
        disRaiz.addWidget(area, 1)

        self.layoutContenido.addLayout(self.crearFilaKpis())
        self.layoutContenido.addWidget(self.crearTarjetaAudios())
        self.layoutContenido.addWidget(self.crearPanelGraficas())
        self.layoutContenido.addStretch()

    def crearBarraLateral(self):
        barra = QFrame()
        barra.setObjectName("barraLateral")
        barra.setFixedWidth(300)
        dis = QVBoxLayout(barra)
        dis.setContentsMargins(20, 22, 20, 20)
        dis.setSpacing(14)

        cabecera = QHBoxLayout()
        cabecera.setSpacing(11)
        logo = QLabel("C")
        logo.setObjectName("logoMarca")
        logo.setFixedSize(36, 36)
        logo.setAlignment(Qt.AlignmentFlag.AlignCenter)
        textos = QVBoxLayout()
        textos.setSpacing(1)
        lblApp = QLabel("Cenzontle")
        lblApp.setObjectName("tituloApp")
        lblSub = QLabel("Voz hablada a canto · CD-SVC")
        lblSub.setObjectName("subtitulo")
        textos.addWidget(lblApp)
        textos.addWidget(lblSub)
        cabecera.addWidget(logo)
        cabecera.addLayout(textos)
        cabecera.addStretch()
        dis.addLayout(cabecera)

        sep1 = QFrame()
        sep1.setObjectName("separador")
        dis.addWidget(sep1)

        lblModo = QLabel("MODO DE PRUEBA")
        lblModo.setObjectName("etiquetaGrupo")
        dis.addWidget(lblModo)

        self.radioCorpus = QRadioButton("Corpus GTSinger (10 pruebas)")
        self.radioPropio = QRadioButton("Audio propio (archivo o mic)")
        self.radioCorpus.setChecked(True)
        grupo = QButtonGroup(self)
        grupo.addButton(self.radioCorpus)
        grupo.addButton(self.radioPropio)
        self.radioCorpus.toggled.connect(self.cambiarModoEntrada)
        dis.addWidget(self.radioCorpus)
        dis.addWidget(self.radioPropio)

        #Panel corpus: selector dinamico y etiqueta completa de la cancion activa
        self.paginaCorpus = QWidget()
        self.paginaCorpus.setObjectName("paginaModo")
        disC = QVBoxLayout(self.paginaCorpus)
        disC.setContentsMargins(0, 4, 0, 0)
        disC.setSpacing(6)
        lblCaso = QLabel("Caso inspeccionado")
        lblCaso.setObjectName("subtitulo")
        self.selectorCaso = QComboBox()
        self.selectorCaso.addItem("Ejecuta para cargar los casos")
        self.selectorCaso.setEnabled(False)
        self.selectorCaso.view().setMinimumWidth(420)
        self.selectorCaso.currentIndexChanged.connect(self.refrescarCasoActivo)
        self.lblDetalleCaso = QLabel("Semilla configurable desde flujoProyecto.py.")
        self.lblDetalleCaso.setObjectName("rutaArchivo")
        self.lblDetalleCaso.setWordWrap(True)
        disC.addWidget(lblCaso)
        disC.addWidget(self.selectorCaso)
        disC.addWidget(self.lblDetalleCaso)

        #Panel audio propio: archivos locales y grabacion directa de voz
        self.paginaPropio = QWidget()
        self.paginaPropio.setObjectName("paginaModo")
        self.paginaPropio.setVisible(False)
        disP = QVBoxLayout(self.paginaPropio)
        disP.setContentsMargins(0, 4, 0, 0)
        disP.setSpacing(8)
        lblVoz = QLabel("Voz del hablante")
        lblVoz.setObjectName("subtitulo")
        self.lblVozPropia = QLabel("Sin voz seleccionada")
        self.lblVozPropia.setObjectName("rutaArchivo")
        filaVoz = QHBoxLayout()
        filaVoz.setSpacing(8)
        self.btnGrabarVoz = crearBoton("● Grabar", self.alternarGrabacionVoz, "botonGrabar", verificable=True)
        filaVoz.addWidget(crearBoton("Archivo WAV", self.seleccionarVozPropia), 1)
        filaVoz.addWidget(self.btnGrabarVoz, 1)

        lblCancion = QLabel("Canción objetivo")
        lblCancion.setObjectName("subtitulo")
        self.lblCancionPropia = QLabel("Sin canción seleccionada")
        self.lblCancionPropia.setObjectName("rutaArchivo")
        btnCancion = crearBoton("Seleccionar canción", self.seleccionarCancionPropia)

        for elemento in (lblVoz, self.lblVozPropia):
            disP.addWidget(elemento)
        disP.addLayout(filaVoz)
        for elemento in (lblCancion, self.lblCancionPropia, btnCancion):
            disP.addWidget(elemento)

        dis.addWidget(self.paginaCorpus)
        dis.addWidget(self.paginaPropio)

        self.btnEjecutar = crearBoton("Ejecutar Cenzontle", self.iniciarEjecucion, "botonPrimario")
        self.barraProgreso = QProgressBar()
        self.barraProgreso.setRange(0, 0)
        self.barraProgreso.setVisible(False)
        dis.addWidget(self.btnEjecutar)
        dis.addWidget(self.barraProgreso)
        dis.addStretch()

        sep2 = QFrame()
        sep2.setObjectName("separador")
        dis.addWidget(sep2)
        self.etiquetaEstado = QLabel("● Listo · Modo corpus (10 pruebas)")
        self.etiquetaEstado.setObjectName("estadoPie")
        self.etiquetaEstado.setWordWrap(True)
        dis.addWidget(self.etiquetaEstado)
        return barra

    def crearFilaKpis(self):
        fila = QHBoxLayout()
        fila.setSpacing(14)
        self.kpiCnn = TarjetaKpi("CNN Siamesa · SECS", "Sin ejecutar")
        self.kpiWavlm = TarjetaKpi("WavLM-SV · SECS", "Sin ejecutar")
        self.kpiTono = TarjetaKpi("Ajuste tonal · Caso activo", "Δs pendiente")
        for kpi in (self.kpiCnn, self.kpiWavlm, self.kpiTono):
            fila.addWidget(kpi, 1)
        return fila

    def crearTarjetaAudios(self):
        tarjeta = QFrame()
        tarjeta.setObjectName("tarjetaHero")
        aplicarSombra(tarjeta, difuminado=26, desplazamientoY=6, opacidad=105)
        dis = QVBoxLayout(tarjeta)
        dis.setContentsMargins(20, 16, 20, 16)
        dis.setSpacing(10)

        lblKicker = QLabel("RESULTADO PRINCIPAL")
        lblKicker.setObjectName("etiquetaGrupo")
        lblKicker.setStyleSheet(f"color: {ACENTO_CIAN};")
        dis.addWidget(lblKicker)

        self.filasAudio = []
        filaPrincipal = FilaAudio("rutaCancionHablanteCantando", "Canción final mezclada", "Hablante cantando · 48 kHz · PCM 24-bit", "cancionHablanteCantando.wav", destacado=True)
        self.registrarFilaAudio(filaPrincipal)
        dis.addWidget(filaPrincipal)

        self.btnPistasExtra = crearBoton("▸ Ver pistas intermedias (Seed-VC, Cantante, Instrumental, VAD)", self.alternarPistasExtra, "botonAcordeon", verificable=True)
        dis.addWidget(self.btnPistasExtra)

        self.contenedorPistasExtra = QWidget()
        self.contenedorPistasExtra.setObjectName("bloqueTransparente")
        self.contenedorPistasExtra.setVisible(False)
        disExtra = QVBoxLayout(self.contenedorPistasExtra)
        disExtra.setContentsMargins(0, 4, 0, 0)
        disExtra.setSpacing(8)
        for spec in (
            ("rutaHablanteCantando", "Hablante cantando (Seed-VC)", "Voz convertida aislada · 48 kHz", "hablanteCantando.wav"),
            ("rutaCantanteAlta", "Cantante original separado", "BS-RoFormer · pista vocal · 48 kHz", "cantante_48k.wav"),
            ("rutaInstrumentalAlta", "Pista instrumental separada", "BS-RoFormer · acompañamiento · 48 kHz", "instrumental_48k.wav"),
            ("rutaHablante16kVad", "Hablante limpio tras VAD", "Silero VAD · referencia 16 kHz", "hablante_16k_vad.wav"),
        ):
            fila = FilaAudio(*spec)
            self.registrarFilaAudio(fila)
            disExtra.addWidget(fila)
        dis.addWidget(self.contenedorPistasExtra)
        return tarjeta

    def registrarFilaAudio(self, fila):
        fila.solicitarReproduccion.connect(self.alternarReproduccion)
        fila.solicitarMovimiento.connect(self.moverPosicionAudio)
        fila.solicitarDescarga.connect(self.descargarAudio)
        self.filasAudio.append(fila)

    def crearPanelGraficas(self):
        tarjeta = QFrame()
        tarjeta.setObjectName("tarjeta")
        aplicarSombra(tarjeta, difuminado=24, desplazamientoY=6, opacidad=95)
        dis = QVBoxLayout(tarjeta)
        dis.setContentsMargins(20, 18, 20, 18)
        dis.setSpacing(14)

        encabezado = QHBoxLayout()
        bloqueTitulo = QVBoxLayout()
        bloqueTitulo.setSpacing(2)
        lblGrupo = QLabel("ANÁLISIS TÉCNICO")
        lblGrupo.setObjectName("etiquetaGrupo")
        lblTitulo = QLabel("Visualización por módulo")
        lblTitulo.setObjectName("tituloSeccion")
        bloqueTitulo.addWidget(lblGrupo)
        bloqueTitulo.addWidget(lblTitulo)

        barraTabs = QFrame()
        barraTabs.setObjectName("barraSegmentada")
        disTabs = QHBoxLayout(barraTabs)
        disTabs.setContentsMargins(3, 3, 3, 3)
        disTabs.setSpacing(3)
        self.grupoTabs = QButtonGroup(self)
        self.grupoTabs.setExclusive(True)
        for clave, texto in (
            ("m4", "Evaluación SECS"),
            ("m1", "Separación y VAD"),
            ("m2", "Perfil y F0"),
            ("m3", "Conversión"),
            ("todas", "Todas"),
        ):
            btn = crearBoton(texto, lambda _checked, c=clave: self.cambiarVistaGraficas(c), "botonTab", verificable=True)
            if clave == "m4":
                btn.setChecked(True)
            self.grupoTabs.addButton(btn)
            disTabs.addWidget(btn)

        encabezado.addLayout(bloqueTitulo)
        encabezado.addStretch()
        encabezado.addWidget(barraTabs)
        dis.addLayout(encabezado)

        #Bloque M4: comparativa SECS y tabla resumen
        self.bloqueM4 = QWidget()
        self.bloqueM4.setObjectName("bloqueTransparente")
        disM4 = QVBoxLayout(self.bloqueM4)
        disM4.setContentsMargins(0, 0, 0, 0)
        disM4.setSpacing(12)
        self.lienzoSecs = LienzoGrafica(9.2, 3.8)
        self.tablaSecs = QTableWidget(3, 6)
        self.tablaSecs.setHorizontalHeaderLabels(["Modelo", "SECS Convertido", "SECS Control", "Δ SECS", "SECS Mezcla", "Mismo locutor @ τ"])
        self.tablaSecs.verticalHeader().setVisible(False)
        self.tablaSecs.verticalHeader().setDefaultSectionSize(34)
        self.tablaSecs.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeMode.Stretch)
        self.tablaSecs.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        self.tablaSecs.setSelectionMode(QAbstractItemView.SelectionMode.NoSelection)
        self.tablaSecs.setVerticalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self.tablaSecs.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self.tablaSecs.setAlternatingRowColors(True)
        self.tablaSecs.setFixedHeight(140)
        disM4.addWidget(self.lienzoSecs)
        disM4.addWidget(self.tablaSecs)

        #Bloque M1: separacion de fuentes y VAD lado a lado
        self.bloqueM1 = QWidget()
        self.bloqueM1.setObjectName("bloqueTransparente")
        disM1 = QHBoxLayout(self.bloqueM1)
        disM1.setContentsMargins(0, 0, 0, 0)
        disM1.setSpacing(12)
        self.lienzoSeparacion, self.lienzoVad = LienzoGrafica(4.6, 4.3), LienzoGrafica(4.6, 4.3)
        disM1.addWidget(self.lienzoSeparacion)
        disM1.addWidget(self.lienzoVad)

        #Bloque M2: espectrogramas, envolvente LPC y contorno F0
        self.bloqueM2 = QWidget()
        self.bloqueM2.setObjectName("bloqueTransparente")
        disM2 = QVBoxLayout(self.bloqueM2)
        disM2.setContentsMargins(0, 0, 0, 0)
        disM2.setSpacing(12)
        self.lienzoEspectral, self.lienzoLpc, self.lienzoTesitura = LienzoGrafica(9.2, 3.6), LienzoGrafica(9.2, 3.1), LienzoGrafica(9.2, 3.4)
        for lienzo in (self.lienzoEspectral, self.lienzoLpc, self.lienzoTesitura):
            disM2.addWidget(lienzo)

        #Bloque M3: conversion Seed-VC y onda mezclada
        self.bloqueM3 = QWidget()
        self.bloqueM3.setObjectName("bloqueTransparente")
        disM3 = QVBoxLayout(self.bloqueM3)
        disM3.setContentsMargins(0, 0, 0, 0)
        self.lienzoConversion = LienzoGrafica(9.2, 4.5)
        disM3.addWidget(self.lienzoConversion)

        self.bloquesModulos = {"m1": self.bloqueM1, "m2": self.bloqueM2, "m3": self.bloqueM3, "m4": self.bloqueM4}
        for bloque in (self.bloqueM4, self.bloqueM1, self.bloqueM2, self.bloqueM3):
            dis.addWidget(bloque)
        self.cambiarVistaGraficas("m4")
        return tarjeta

    def cambiarVistaGraficas(self, vista):
        for clave, bloque in self.bloquesModulos.items():
            bloque.setVisible(vista == "todas" or vista == clave)

    def alternarPistasExtra(self):
        visible = self.btnPistasExtra.isChecked()
        self.contenedorPistasExtra.setVisible(visible)
        self.btnPistasExtra.setText(
            "▾ Ocultar pistas intermedias (4)" if visible else "▸ Ver pistas intermedias (Seed-VC, Cantante, Instrumental, VAD)"
        )

    def cambiarModoEntrada(self):
        esCorpus = self.radioCorpus.isChecked()
        self.paginaCorpus.setVisible(esCorpus)
        self.paginaPropio.setVisible(not esCorpus)
        if esCorpus and self.grabador.recorderState() == QMediaRecorder.RecorderState.RecordingState:
            self.alternarGrabacionVoz()
        self.etiquetaEstado.setText("● Listo · Modo corpus (10 pruebas)" if esCorpus else "● Listo · Modo audio propio")

    def seleccionarVozPropia(self):
        ruta, _ = QFileDialog.getOpenFileName(self, "Seleccionar audio de voz", "", "Audios (*.wav *.flac *.mp3);;Todos (*.*)")
        if ruta:
            self.rutaVozPropia = ruta
            self.lblVozPropia.setText(Path(ruta).name)

    def seleccionarCancionPropia(self):
        ruta, _ = QFileDialog.getOpenFileName(self, "Seleccionar canción", "", "Audios (*.wav *.flac *.mp3);;Todos (*.*)")
        if ruta:
            self.rutaCancionPropia = ruta
            self.lblCancionPropia.setText(Path(ruta).name)

    def alternarGrabacionVoz(self):
        if self.grabador.recorderState() != QMediaRecorder.RecorderState.RecordingState:
            mic = QMediaDevices.defaultAudioInput()
            if mic.isNull():
                self.btnGrabarVoz.setChecked(False)
                QMessageBox.warning(self, "Micrófono no disponible", "No se detectó ningún dispositivo de entrada de audio.")
                return
            self.entradaMicrofono = QAudioInput(mic, self)
            self.sesionCaptura.setAudioInput(self.entradaMicrofono)
            rutaGrab = self.rutasBase["modulo1"] / "grabacion_microfono.wav"
            self.grabador.setOutputLocation(QUrl.fromLocalFile(str(rutaGrab)))
            self.grabador.record()
            self.segundosGrabacion = 0
            self.btnGrabarVoz.setChecked(True)
            self.btnGrabarVoz.setText("■ 00:00")
            self.etiquetaEstado.setText("● Grabando voz desde micrófono...")
            self.temporizadorGrabacion.start()
        else:
            self.temporizadorGrabacion.stop()
            self.grabador.stop()
            rutaGrab = self.rutasBase["modulo1"] / "grabacion_microfono.wav"
            self.rutaVozPropia = str(rutaGrab)
            dur = formatearTiempo(self.segundosGrabacion)
            self.btnGrabarVoz.setChecked(False)
            self.btnGrabarVoz.setText("● Grabar")
            self.lblVozPropia.setText(f"{rutaGrab.name} ({dur})")
            self.etiquetaEstado.setText(f"● Grabación guardada ({dur})")

    def tickGrabacion(self):
        self.segundosGrabacion += 1
        self.btnGrabarVoz.setText(f"■ {formatearTiempo(self.segundosGrabacion)}")

    def iniciarEjecucion(self):
        self.reproductor.stop()
        esCorpus = self.radioCorpus.isChecked()
        if not esCorpus and (not self.rutaVozPropia or not self.rutaCancionPropia):
            QMessageBox.warning(self, "Entradas incompletas", "Selecciona o graba una voz y elige una canción antes de ejecutar.")
            return
        self.btnEjecutar.setEnabled(False)
        self.barraProgreso.setVisible(True)
        modo = "sinteticos" if esCorpus else "personalizado"
        self.hiloActivo = HiloFlujo(modo, self.rutaVozPropia or None, self.rutaCancionPropia or None)
        self.hiloActivo.progreso.connect(lambda msg: self.etiquetaEstado.setText(f"● {msg}"))
        self.hiloActivo.terminado.connect(self.alTerminarEjecucion)
        self.hiloActivo.fallo.connect(self.alFallarEjecucion)
        self.hiloActivo.start()

    def alTerminarEjecucion(self, resultado):
        self.resultadoProyecto = resultado
        self.btnEjecutar.setEnabled(True)
        self.barraProgreso.setVisible(False)
        self.etiquetaEstado.setText(f"● Completado · {len(resultado['casos'])} caso(s)")

        if resultado["modoPrueba"] == "sinteticos":
            self.selectorCaso.blockSignals(True)
            self.selectorCaso.clear()
            for caso in resultado["casos"]:
                etiqueta = f"{caso['idCaso'].replace('_', ' ').capitalize()} · {caso['hablanteElegido']} ← {caso['cantanteElegido']} · {caso['cancion']} ({caso['archivoCanto']})"
                self.selectorCaso.addItem(etiqueta)
            self.selectorCaso.setCurrentIndex(0)
            self.selectorCaso.setEnabled(True)
            self.selectorCaso.blockSignals(False)

        self.actualizarKpis(resultado)
        self.refrescarCasoActivo()
        self.dibujarEvaluacionSecs(resultado["evaluacion"], resultado["modoPrueba"] == "sinteticos")

    def alFallarEjecucion(self, mensaje):
        self.btnEjecutar.setEnabled(True)
        self.barraProgreso.setVisible(False)
        self.etiquetaEstado.setText("● Error durante la ejecución")
        QMessageBox.critical(self, "Error en el flujo", mensaje)

    def actualizarKpis(self, resultado):
        porModelo = {r["Modelo"]: r for r in resultado["evaluacion"]["resumen"]}
        cnn = porModelo.get("CNN Siamesa (Afinada)")
        wavlm = porModelo.get("WavLM-SV (Seed-VC)")
        if cnn:
            self.kpiCnn.actualizar(f"{cnn['secsConvertido']:.3f}", f"{cnn['deltaSecs']:+.3f} vs control", cnn["deltaSecs"] > 0)
        if wavlm:
            self.kpiWavlm.actualizar(f"{wavlm['secsConvertido']:.3f}", f"{wavlm['deltaSecs']:+.3f} vs control", wavlm["deltaSecs"] > 0)

    def refrescarCasoActivo(self):
        if not self.resultadoProyecto:
            return
        if self.resultadoProyecto["modoPrueba"] == "sinteticos" and self.selectorCaso.currentIndex() < 0:
            return
        self.reproductor.stop()
        casos = self.resultadoProyecto["casos"]
        indice = min(self.selectorCaso.currentIndex(), len(casos) - 1) if self.resultadoProyecto["modoPrueba"] == "sinteticos" else 0
        caso = casos[indice]

        delta = caso["modulo3"]["deltaSemitonosAplicado"]
        self.kpiTono.actualizar(f"{delta:+d} st", f"{caso['hablanteElegido']} ← {caso['cantanteElegido']}", positiva=False)
        if self.resultadoProyecto["modoPrueba"] == "sinteticos":
            self.selectorCaso.setToolTip(self.selectorCaso.currentText())
            self.lblDetalleCaso.setText(f"{caso['cancion']} · {caso['archivoCanto']}\n{caso['hablanteElegido']} ← {caso['cantanteElegido']}")

        rutasCaso = {**caso["modulo1"], **caso["modulo3"]}
        for fila in self.filasAudio:
            fila.asignarRuta(rutasCaso.get(fila.clave))

        self.dibujarSeparacion(caso)
        self.dibujarVad(caso)
        self.dibujarPerfilEspectral(caso)
        self.dibujarEnvolventeLpc(caso)
        self.dibujarTesitura(caso)
        self.dibujarConversionYMezcla(caso)

    def alternarReproduccion(self, fila):
        if not fila.rutaArchivo:
            return
        if self.filaActiva is fila and self.reproductor.playbackState() == QMediaPlayer.PlaybackState.PlayingState:
            self.reproductor.pause()
            return
        if self.filaActiva is not fila:
            if self.filaActiva is not None:
                self.filaActiva.botonReproducir.setText("▶")
            self.filaActiva = fila
            self.reproductor.setSource(QUrl.fromLocalFile(str(fila.rutaArchivo)))
        self.reproductor.play()

    def moverPosicionAudio(self, fila, posMs):
        if self.filaActiva is fila:
            self.reproductor.setPosition(int(posMs))

    def alCambiarPosicion(self, posMs):
        if self.filaActiva is not None:
            self.filaActiva.actualizarTiempo(posMs)

    def alCambiarDuracion(self, durMs):
        if self.filaActiva is not None and durMs > 0:
            self.filaActiva.actualizarTiempo(self.reproductor.position(), durMs)

    def alCambiarEstadoAudio(self, estado):
        if self.filaActiva is not None:
            self.filaActiva.botonReproducir.setText("❚❚" if estado == QMediaPlayer.PlaybackState.PlayingState else "▶")

    def descargarAudio(self, fila):
        if not fila.rutaArchivo:
            return
        destino, _ = QFileDialog.getSaveFileName(self, f"Descargar {fila.titulo}", fila.archivoSugerido, "Audio WAV (*.wav)")
        if destino:
            shutil.copy2(fila.rutaArchivo, destino)
            self.etiquetaEstado.setText(f"● Guardado: {Path(destino).name}")

    def dibujarSeparacion(self, caso):
        m1 = caso["modulo1"]
        self.lienzoSeparacion.figura.clear()
        ejes = self.lienzoSeparacion.figura.subplots(3, 1, sharex=True)
        for eje, ruta, titulo, color in (
            (ejes[0], caso["rutaCancionWav"], "Canción original", "#94A3B8"),
            (ejes[1], m1["rutaCantanteAlta"], "Cantante separado (BS-RoFormer)", ACENTO_VIOLETA),
            (ejes[2], m1["rutaInstrumentalAlta"], "Instrumental separado", ACENTO_VERDE),
        ):
            t, onda, freq, _ = leerOndaGrafica(ruta)
            eje.plot(t, onda, color=color, linewidth=0.65)
            aplicarEstiloEje(eje, f"{titulo} ({freq} Hz)", etiquetaX="Tiempo (s)" if eje is ejes[2] else "")
        for ini, fin in m1.get("intervalosCantoSegundos") or []:
            ejes[1].axvspan(ini, fin, color=ACENTO_VIOLETA, alpha=0.18)
        self.lienzoSeparacion.draw()

    def dibujarVad(self, caso):
        m1 = caso["modulo1"]
        self.lienzoVad.figura.clear()
        ejes = self.lienzoVad.figura.subplots(3, 1)
        tOrig, ondaOrig, _, durOrig = leerOndaGrafica(caso["rutaHablanteWav"])
        tVad, ondaVad, _, durVad = leerOndaGrafica(m1["rutaHablante16kVad"])

        ejes[0].plot(tOrig, ondaOrig, color=ACENTO_CIAN, linewidth=0.65)
        aplicarEstiloEje(ejes[0], f"Hablante original ({durOrig:.2f} s)")
        ejes[1].plot(tOrig, ondaOrig, color=ACENTO_VERDE, linewidth=0.65)
        for ini, fin in m1.get("intervalosVadSegundos") or []:
            ejes[1].axvspan(ini, fin, color=ACENTO_AMBAR, alpha=0.22)
        aplicarEstiloEje(ejes[1], f"Actividad vocal ({m1['metodoVadUsado']})")
        ejes[2].plot(tVad, ondaVad, color=ACENTO_CORAL, linewidth=0.65)
        aplicarEstiloEje(ejes[2], f"Hablante tras VAD ({durVad:.2f} s)", etiquetaX="Tiempo (s)")
        self.lienzoVad.draw()

    def dibujarPerfilEspectral(self, caso):
        caract = caso["modulo2"]["caracteristicasHablante"]
        freq, salto = caract["frecuencia"], caract["longitudSalto"]
        self.lienzoEspectral.figura.clear()
        ejes = self.lienzoEspectral.figura.subplots(1, 3)

        librosa.display.specshow(caract["stftDb"], sr=freq, hop_length=salto, x_axis="time", y_axis="log", ax=ejes[0], cmap="magma")
        aplicarEstiloEje(ejes[0], "STFT (Hamming)", etiquetaX="Tiempo (s)", etiquetaY="Hz")
        librosa.display.specshow(caract["logMelDb"], sr=freq, hop_length=salto, x_axis="time", y_axis="mel", fmin=20, fmax=freq / 2, ax=ejes[1], cmap="inferno")
        aplicarEstiloEje(ejes[1], "Log-Mel (40 bandas)", etiquetaX="Tiempo (s)", etiquetaY="Mel")
        librosa.display.specshow(caract["mfcc"], sr=freq, hop_length=salto, x_axis="time", ax=ejes[2], cmap="coolwarm")
        aplicarEstiloEje(ejes[2], "MFCC (20 · DCT-II)", etiquetaX="Tiempo (s)", etiquetaY="Coef.")
        self.lienzoEspectral.draw()

    def dibujarEnvolventeLpc(self, caso):
        m2 = caso["modulo2"]
        self.lienzoLpc.figura.clear()
        ejes = self.lienzoLpc.figura.subplots(1, 2, sharey=True)
        for eje, titulo, datos, color in (
            (ejes[0], "Hablante — Envolvente LPC", m2["lpcHablante"], ACENTO_CIAN),
            (ejes[1], "Cantante — Envolvente LPC", m2["lpcCantante"], ACENTO_VIOLETA),
        ):
            eje.plot(datos["frecuenciasHz"], datos["fftDb"], color="#475569", linewidth=0.8, label="FFT")
            eje.plot(datos["frecuenciasHz"], datos["lpcDb"], color=color, linewidth=1.8, label=f"LPC (p={datos['ordenLpc']})")
            eje.set_xlim(0, 5500)
            techo = eje.get_ylim()[1]
            for nombreF, valorF in datos["formantesMedianaHz"].items():
                if valorF is not None and valorF <= 5500.0:
                    eje.axvline(valorF, color=ACENTO_CORAL, linestyle="--", linewidth=0.9, alpha=0.8)
                    eje.text(valorF + 40, techo - 2.0, f"{nombreF}\n{valorF:.0f}", color=ACENTO_CORAL, fontsize=7.5, va="top")
            aplicarEstiloEje(eje, titulo, etiquetaX="Frecuencia (Hz)", etiquetaY="Magnitud (dB)")
            eje.legend(frameon=False, labelcolor=TEXTO_SECUNDARIO, fontsize=8, loc="lower left")
        self.lienzoLpc.draw()

    def dibujarTesitura(self, caso):
        m2 = caso["modulo2"]
        f0H, f0C = m2["f0Hablante"], m2["f0Cantante"]
        delta = caso["modulo3"]["deltaSemitonosAplicado"]
        factor = 2.0 ** (delta / 12.0)

        self.lienzoTesitura.figura.clear()
        ejes = self.lienzoTesitura.figura.subplots(1, 2, gridspec_kw={"width_ratios": [2.2, 1.0]})
        ejes[0].axhspan(f0H["f0Percentil10Hz"], f0H["f0Percentil90Hz"], color=ACENTO_VERDE, alpha=0.14, label=f"Tesitura ({f0H['rangoNotas']})")
        ejes[0].axhline(f0H["f0MedianaHz"], color=ACENTO_VERDE, linestyle="--", linewidth=1.1, label=f"Hablante ({f0H['f0MedianaHz']:.0f} Hz)")
        ejes[0].plot(f0C["tiemposSegundos"], f0C["f0Hz"], color=ACENTO_VIOLETA, linewidth=1.3, alpha=0.8, label=f"Cantante ({f0C['f0MedianaHz']:.0f} Hz)")
        ejes[0].plot(f0C["tiemposSegundos"], f0C["f0Hz"] * factor, color=ACENTO_AMBAR, linewidth=1.4, label=f"Transpuesta ({delta:+d} st)")
        aplicarEstiloEje(ejes[0], f"Contorno F0 (pYIN) · Δs = {delta:+d} st", etiquetaX="Tiempo (s)", etiquetaY="F0 (Hz)")
        ejes[0].legend(frameon=False, labelcolor=TEXTO_SECUNDARIO, fontsize=8, loc="upper right")

        cajas = ejes[1].boxplot([f0H["f0ValidasHz"], f0C["f0ValidasHz"], f0C["f0ValidasHz"] * factor], tick_labels=["Hablante", "Cantante", f"Transp.\n({delta:+d} st)"], patch_artist=True)
        colores = (ACENTO_VERDE, ACENTO_VIOLETA, ACENTO_AMBAR)
        estilizarCajas(cajas, colores, colores, opacidad=0.35)
        aplicarEstiloEje(ejes[1], "Distribución F0", etiquetaY="F0 (Hz)")
        self.lienzoTesitura.draw()

    def dibujarConversionYMezcla(self, caso):
        m3 = caso["modulo3"]
        caractCantante = caso["modulo2"]["caracteristicasCantante"]
        if "caracteristicasConvertida" not in m3:
            m3["caracteristicasConvertida"] = extraerCaracteristicasEspectrales(m3["rutaHablanteCantando16k"], frecuenciaEsperada=caractCantante["frecuencia"])
        caractConv = m3["caracteristicasConvertida"]
        tMezcla, ondaMezcla, freqMezcla, _ = leerOndaGrafica(m3["rutaCancionHablanteCantando"])

        self.lienzoConversion.figura.clear()
        ejes = self.lienzoConversion.figura.subplots(3, 1)
        librosa.display.specshow(caractCantante["logMelDb"], sr=caractCantante["frecuencia"], hop_length=caractCantante["longitudSalto"], x_axis="time", y_axis="mel", ax=ejes[0], cmap="magma")
        aplicarEstiloEje(ejes[0], "Cantante original — Log-Mel", etiquetaY="Mel")
        librosa.display.specshow(caractConv["logMelDb"], sr=caractConv["frecuencia"], hop_length=caractConv["longitudSalto"], x_axis="time", y_axis="mel", ax=ejes[1], cmap="magma")
        aplicarEstiloEje(ejes[1], f"Hablante cantando (Seed-VC, Δs = {m3['deltaSemitonosAplicado']:+d} st) — Log-Mel", etiquetaY="Mel")
        ejes[2].plot(tMezcla, ondaMezcla, color=ACENTO_CIAN, linewidth=0.65)
        aplicarEstiloEje(ejes[2], f"Canción mezclada final ({freqMezcla} Hz)", etiquetaX="Tiempo (s)", etiquetaY="Amplitud")
        self.lienzoConversion.draw()

    def dibujarEvaluacionSecs(self, evaluacion, esCorpus):
        resumen = evaluacion["resumen"]
        modelos = [r["Modelo"] for r in resumen]
        etiquetas = [m.replace(" (", "\n(") for m in modelos]
        conv = np.array([r["secsConvertido"] for r in resumen])
        ctrl = np.array([r["secsControl"] for r in resumen])
        mezcla = np.array([r["secsMezcla"] for r in resumen])
        ganancias = np.array([r["deltaSecs"] for r in resumen])

        self.lienzoSecs.figura.clear()
        ejes = self.lienzoSecs.figura.subplots(1, 2, gridspec_kw={"width_ratios": [1.35, 1.0]})
        pos, ancho, estiloError = np.arange(len(modelos)), 0.25, {"ecolor": "#CBD5E1", "elinewidth": 1.0}
        for desp, vals, desvClave, color, label in (
            (-ancho, conv, "desvConvertido", ACENTO_VERDE, "Hablante vs. Convertido"),
            (0.0, ctrl, "desvControl", ACENTO_CORAL, "Hablante vs. Cantante (control)"),
            (ancho, mezcla, "desvMezcla", ACENTO_CIAN, "Hablante vs. Mezcla"),
        ):
            yerr = np.array([r[desvClave] for r in resumen]) if esCorpus else None
            ejes[0].bar(pos + desp, vals, yerr=yerr, error_kw=estiloError, width=ancho, capsize=3, color=color, label=label)
        ejes[0].axhline(0.0, color="#475569", linewidth=0.9)
        ejes[0].set_xticks(pos)
        ejes[0].set_xticklabels(etiquetas)
        ejes[0].set_ylim(-0.3, 1.15)
        aplicarEstiloEje(ejes[0], "Comparativa SECS por modelo", etiquetaY="SECS (coseno)")
        ejes[0].legend(frameon=False, labelcolor=TEXTO_SECUNDARIO, fontsize=8, loc="upper left")

        if esCorpus:
            datosCajas = [evaluacion["gananciasPorModelo"][m] for m in modelos]
            cajas = ejes[1].boxplot(datosCajas, tick_labels=etiquetas, patch_artist=True)
            estilizarCajas(cajas, ["#1B2940"] * len(modelos), [ACENTO_CIAN] * len(modelos))
            for idx, vals in enumerate(datosCajas, start=1):
                ejes[1].scatter(np.full_like(vals, idx, dtype=float), vals, color=ACENTO_VERDE, s=18, zorder=4)
            aplicarEstiloEje(ejes[1], "Distribución de ganancia Δ SECS", etiquetaY="Δ SECS")
        else:
            ejes[1].bar(etiquetas, ganancias, color=[ACENTO_VERDE if g > 0 else ACENTO_CORAL for g in ganancias], width=0.45)
            aplicarEstiloEje(ejes[1], "Ganancia de identidad Δ SECS", etiquetaY="Δ SECS")
        ejes[1].axhline(0.0, color=ACENTO_CORAL, linestyle="--", linewidth=1.0)
        self.lienzoSecs.draw()

        for filaIdx, reg in enumerate(resumen):
            celdas = (reg["Modelo"], f"{reg['secsConvertido']:.4f}", f"{reg['secsControl']:.4f}", f"{reg['deltaSecs']:+.4f}", f"{reg['secsMezcla']:.4f}", reg["mismoLocutor"])
            for colIdx, texto in enumerate(celdas):
                item = QTableWidgetItem(texto)
                if colIdx > 0:
                    item.setTextAlignment(Qt.AlignmentFlag.AlignCenter)
                self.tablaSecs.setItem(filaIdx, colIdx, item)


def main():
    aplicacion = QApplication(sys.argv)
    aplicacion.setFont(QFont("Segoe UI", 10))
    aplicacion.setStyleSheet(ESTILO_CENZONTLE)
    ventana = VentanaCenzontle()
    ventana.show()
    sys.exit(aplicacion.exec())


if __name__ == "__main__":
    main()

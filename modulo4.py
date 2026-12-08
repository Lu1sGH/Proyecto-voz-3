"""Modulo 4: evaluacion comparativa SECS (GMM-UBM vs. CNN Siamesa afinada vs. WavLM-SV)."""

import math
from pathlib import Path

import joblib
import librosa
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from modulo1 import cargarAudioMono16k


class RedSiamesaVoz(nn.Module):
    """CNN Siamesa 2D con agrupamiento estadistico y vectores L2-normalizados."""

    def __init__(self, dimensionVector=128):
        super().__init__()
        self.extractorConvolucional = nn.Sequential(self.crearBloque(1, 32), self.crearBloque(32, 64), self.crearBloque(64, 128), self.crearBloque(128, 256))
        self.capaProyeccion = nn.Sequential(nn.Dropout(0.2), nn.Linear(256 * 2, dimensionVector))

    @staticmethod
    def crearBloque(canalesEntrada, canalesSalida):
        return nn.Sequential(
            nn.Conv2d(canalesEntrada, canalesSalida, kernel_size=5, padding=1, bias=True),
            nn.BatchNorm2d(canalesSalida),
            nn.LeakyReLU(0.1, inplace=True),
            nn.MaxPool2d(kernel_size=2),
        )

    def codificar(self, espectrograma):
        activaciones = self.extractorConvolucional(espectrograma)
        estadisticos = torch.cat([activaciones.mean(dim=(2, 3)), activaciones.std(dim=(2, 3), unbiased=False)], dim=1)
        return F.normalize(self.capaProyeccion(estadisticos), p=2, dim=1)


def codificarAudioGmm(rutaAudio, paqueteGmm):
    """Extrae el supervector L2-normalizado de un audio con el GMM-UBM calibrado."""
    hp, ubm = paqueteGmm["hiperparametros"], paqueteGmm["modeloUbm"]
    freq, nFft = int(hp["frecuenciaAnalisis"]), int(hp["tamanoFft"])
    senal = cargarAudioMono16k(rutaAudio, freq)
    if len(senal) < nFft:
        senal = np.pad(senal, (0, nFft - len(senal)))

    mel = librosa.feature.melspectrogram(
        y=senal, sr=freq, n_fft=nFft, hop_length=int(hp["longitudSalto"]), win_length=int(hp["longitudVentana"]),
        window="hann", center=False, power=2.0, n_mels=int(hp["numeroBandasMel"]),
        fmin=float(hp["frecuenciaMinima"]), fmax=float(hp["frecuenciaMaxima"]),
    )
    mfcc = librosa.feature.mfcc(S=librosa.power_to_db(mel, ref=1.0, amin=1e-10, top_db=None), n_mfcc=int(hp["cantidadMfcc"]), dct_type=2, norm="ortho", lifter=0)
    if hp.get("usarDerivadas", False):
        ancho = min(9, mfcc.shape[1] if mfcc.shape[1] % 2 == 1 else mfcc.shape[1] - 1)
        mfcc = np.vstack([mfcc, librosa.feature.delta(mfcc, width=ancho) if ancho >= 3 else np.zeros_like(mfcc)])

    tramas = mfcc.T.astype(np.float32, copy=True)
    if hp.get("aplicarCmvn", True):
        tramas = (tramas - tramas.mean(axis=0, keepdims=True)) / (tramas.std(axis=0, keepdims=True) + 1e-6)

    posteriores = ubm.predict_proba(tramas)
    conteo = posteriores.sum(axis=0)
    pesoAdaptacion = (conteo / (conteo + float(hp["factorRelevancia"])))[:, None]
    mediasEmpiricas = (posteriores.T @ tramas) / (conteo[:, None] + 1e-8)
    mediasAdaptadas = pesoAdaptacion * mediasEmpiricas + (1.0 - pesoAdaptacion) * ubm.means_
    supervector = (np.sqrt(ubm.weights_[:, None]) * ((mediasAdaptadas - ubm.means_) / np.sqrt(ubm.covariances_ + 1e-8))).reshape(-1).astype(np.float32)
    return supervector / (float(np.linalg.norm(supervector)) + 1e-8)


def extraerVentanaLogMel(senal, frecuencia, duracion, nMels, desplazamiento):
    """Extrae una ventana Log-Mel (1, bandas, tramas) con CMVN para la CNN Siamesa."""
    muestras = int(round(duracion * frecuencia))
    if len(senal) < muestras:
        ventana = np.tile(senal, int(math.ceil(muestras / max(len(senal), 1))))[:muestras]
    else:
        inicio = int(round((len(senal) - muestras) * np.clip(desplazamiento, 0.0, 1.0)))
        ventana = senal[inicio : inicio + muestras]
    mel = librosa.feature.melspectrogram(y=ventana.astype(np.float32), sr=frecuencia, n_fft=512, win_length=400, hop_length=160, n_mels=nMels, fmin=20.0, fmax=frecuencia / 2.0)
    logMel = librosa.power_to_db(mel, ref=1.0, amin=1e-10).astype(np.float32)
    logMel = (logMel - float(logMel.mean())) / (float(logMel.std()) + 1e-6)
    return torch.from_numpy(logMel).unsqueeze(0)


@torch.no_grad()
def codificarAudioCnn(rutaAudio, modeloCnn, metadatosCnn, dispositivo, cantidadVentanas=5):
    """Codifica un audio promediando N ventanas Log-Mel en un vector unitario con la CNN Siamesa."""
    freq = int(metadatosCnn.get("frecuenciaAnalisis", 16000))
    dur = float(metadatosCnn.get("duracionVentanaSegundos", 3.0))
    bandas = int(metadatosCnn.get("numeroBandasMel", 64))
    senal = cargarAudioMono16k(rutaAudio, freq)
    lote = torch.stack([extraerVentanaLogMel(senal, freq, dur, bandas, d) for d in np.linspace(0.0, 1.0, max(1, int(cantidadVentanas)))]).to(dispositivo)
    vector = F.normalize(modeloCnn.codificar(lote).mean(dim=0, keepdim=True), p=2, dim=1)
    return vector.squeeze(0).cpu().numpy()


def cargarModeloWavlm(nombreModelo, carpetaLocal, dispositivo):
    """Carga el extractor SECS WavLM-base-plus-sv desde disco local o Hugging Face."""
    from transformers import Wav2Vec2FeatureExtractor, WavLMForXVector

    carpeta = Path(carpetaLocal)
    origen = str(carpeta) if (carpeta / "config.json").is_file() else nombreModelo
    extractor = Wav2Vec2FeatureExtractor.from_pretrained(origen)
    modelo = WavLMForXVector.from_pretrained(origen).to(dispositivo)
    if origen == nombreModelo:
        carpeta.mkdir(parents=True, exist_ok=True)
        extractor.save_pretrained(str(carpeta))
        modelo.save_pretrained(str(carpeta))
    modelo.eval()
    print(f"WavLM-SV cargado desde {origen}")
    return extractor, modelo


@torch.no_grad()
def codificarAudioWavlm(rutaAudio, extractorWavlm, modeloWavlm, dispositivo, frecuencia=16000):
    """Codifica un audio en un vector unitario usando WavLM-base-plus-sv por lote."""
    senal = cargarAudioMono16k(rutaAudio, frecuencia)
    ventana = int(round(6.0 * frecuencia))
    if len(senal) <= int(round(10.0 * frecuencia)):
        segmentos = [senal]
    else:
        inicios = [int(round((len(senal) - ventana) * d)) for d in np.linspace(0.0, 1.0, 5)]
        segmentos = [senal[ini : ini + ventana] for ini in inicios]
    entradas = extractorWavlm(segmentos, sampling_rate=frecuencia, return_tensors="pt", padding=True).to(dispositivo)
    vectores = F.normalize(modeloWavlm(**entradas).embeddings, p=2, dim=-1)
    return F.normalize(vectores.mean(dim=0, keepdim=True), p=2, dim=-1).squeeze(0).cpu().numpy()


def formatearConteoCasos(exitos, total):
    """Formatea un conteo como fraccion k/N en lotes o Si/No en caso unico."""
    return f"{int(exitos)}/{int(total)}" if total > 1 else ("Sí" if int(exitos) == 1 else "No")


def ejecutarModulo4(casos, rutas, configuracion, dispositivo):
    """Evalua GMM-UBM, CNN Siamesa afinada y WavLM-SV sobre todos los casos en memoria."""
    rutaGmm = rutas["gmm"] / configuracion["archivoModeloGmm"]
    paqueteGmm = joblib.load(rutaGmm)
    tauGmm = float(paqueteGmm["umbralTau"])
    print(f"GMM-UBM cargado: {rutaGmm.name} | τ={tauGmm:.4f} | K={paqueteGmm['hiperparametros']['cantidadComponentes']}")

    rutaCnn = rutas["cnn"] / configuracion["archivoPesosCnn"]
    paqueteCnn = torch.load(rutaCnn, map_location=dispositivo, weights_only=False)
    metaCnn, tauCnn = paqueteCnn.get("metadatos", {}), float(paqueteCnn["umbralTau"])
    modeloCnn = RedSiamesaVoz(dimensionVector=int(metaCnn.get("dimensionVector", 128))).to(dispositivo)
    modeloCnn.load_state_dict(paqueteCnn["estadoModelo"])
    modeloCnn.eval()
    print(f"CNN Siamesa cargada: {rutaCnn.name} | τ={tauCnn:.4f}")

    extractorWavlm, modeloWavlm = cargarModeloWavlm(configuracion["modeloWavlm"], rutas["wavlm"], dispositivo)
    codificadores = {
        "GMM-UBM (propio)": (lambda r: codificarAudioGmm(r, paqueteGmm), tauGmm),
        "CNN Siamesa (Afinada)": (lambda r: codificarAudioCnn(r, modeloCnn, metaCnn, dispositivo), tauCnn),
        "WavLM-SV (Seed-VC)": (lambda r: codificarAudioWavlm(r, extractorWavlm, modeloWavlm, dispositivo), None),
    }

    print(f"Módulo 4 evaluando en modo={configuracion['modoPrueba']}")
    puntajes = {nombre: {"conv": [], "ctrl": [], "mezcla": []} for nombre in codificadores}
    for caso in casos:
        m1, m3 = caso["modulo1"], caso["modulo3"]
        for nombre, (codificar, _) in codificadores.items():
            vecHab = codificar(m1["rutaHablante16kVad"])
            puntajes[nombre]["conv"].append(round(float(np.dot(vecHab, codificar(m3["rutaHablanteCantando16k"]))), 4))
            puntajes[nombre]["ctrl"].append(round(float(np.dot(vecHab, codificar(m1["rutaCantante16k"]))), 4))
            puntajes[nombre]["mezcla"].append(round(float(np.dot(vecHab, codificar(m3["rutaCancionHablanteCantando16k"]))), 4))
        print(f"Módulo 4: {caso['idCaso']} evaluado OK")

    resumen, gananciasPorModelo = [], {}
    for nombre, (_, umbral) in codificadores.items():
        conv = np.asarray(puntajes[nombre]["conv"], dtype=float)
        ctrl = np.asarray(puntajes[nombre]["ctrl"], dtype=float)
        mezcla = np.asarray(puntajes[nombre]["mezcla"], dtype=float)
        ganancias = conv - ctrl
        gananciasPorModelo[nombre] = ganancias
        resumen.append({
            "Modelo": nombre,
            "secsConvertido": round(float(conv.mean()), 4), "desvConvertido": round(float(conv.std()), 4),
            "secsControl": round(float(ctrl.mean()), 4), "desvControl": round(float(ctrl.std()), 4),
            "deltaSecs": round(float(ganancias.mean()), 4),
            "secsMezcla": round(float(mezcla.mean()), 4), "desvMezcla": round(float(mezcla.std()), 4),
            "superaControl": formatearConteoCasos((ganancias > 0).sum(), len(ganancias)),
            "mismoLocutor": formatearConteoCasos((conv >= round(umbral, 4)).sum(), len(conv)) if umbral is not None else "—",
        })

    return {"resumen": resumen, "gananciasPorModelo": gananciasPorModelo}

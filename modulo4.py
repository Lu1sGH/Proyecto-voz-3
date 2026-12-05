"""Modulo 4: evaluacion comparativa SECS (GMM-UBM vs. CNN Siamesa afinada vs. WavLM-SV)."""

import math
from pathlib import Path

import joblib
import librosa
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F

from modulo1 import cargarAudioMono16k

ETIQUETA_CONVERTIDO = "Hablante vs. Hablante cantando (previo a mezcla)"
ETIQUETA_CONTROL = "Hablante vs. Cantante original (control negativo)"
ETIQUETA_MEZCLA = "Hablante vs. Canción con hablante cantando"


class RedSiamesaVoz(nn.Module):
    """CNN Siamesa 2D con agrupamiento estadistico y vectores L2-normalizados."""

    def __init__(self, dimensionVector=128):
        super().__init__()
        self.extractorConvolucional = nn.Sequential(
            self.crearBloque(1, 32), self.crearBloque(32, 64), self.crearBloque(64, 128), self.crearBloque(128, 256)
        )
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
        media = activaciones.mean(dim=(2, 3))
        desviacion = activaciones.std(dim=(2, 3), unbiased=False)
        return F.normalize(self.capaProyeccion(torch.cat([media, desviacion], dim=1)), p=2, dim=1)


def calcularSupervectorGmm(rutaAudio, paqueteGmm):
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

    post = ubm.predict_proba(tramas)
    conteo = post.sum(axis=0)
    peso = conteo / (conteo + float(hp["factorRelevancia"]))
    medias = peso[:, None] * ((post.T @ tramas) / (conteo[:, None] + 1e-8)) + (1.0 - peso[:, None]) * ubm.means_
    supervector = (np.sqrt(ubm.weights_[:, None]) * ((medias - ubm.means_) / np.sqrt(ubm.covariances_ + 1e-8))).reshape(-1).astype(np.float32)
    return supervector / (float(np.linalg.norm(supervector)) + 1e-8)


def evaluarSimilitudSecsGmm(paqueteGmm, rutaA, rutaB):
    """Calcula SECS y veredicto binario entre dos audios usando GMM-UBM."""
    similitud = float(np.dot(calcularSupervectorGmm(rutaA, paqueteGmm), calcularSupervectorGmm(rutaB, paqueteGmm)))
    tau = float(paqueteGmm["umbralTau"])
    return {"secs": round(similitud, 4), "umbralTau": round(tau, 4), "veredicto": "Mismo locutor" if similitud >= tau else "Distinto locutor"}


def extraerVentanaLogMel(rutaAudio, frecuencia=16000, duracion=3.0, nMels=64, desplazamiento=0.5):
    """Extrae una ventana Log-Mel (1, bandas, tramas) con CMVN para la CNN Siamesa."""
    senal = cargarAudioMono16k(rutaAudio, frecuencia)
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
def evaluarSimilitudSecsCnn(modeloCnn, rutaA, rutaB, umbralTau, metadatosCnn, dispositivo, cantidadVentanas=5):
    """Calcula SECS y veredicto entre dos audios promediando ventanas en la CNN Siamesa."""
    modeloCnn.eval()
    desplazamientos = np.linspace(0.0, 1.0, max(1, int(cantidadVentanas)))
    freq = int(metadatosCnn.get("frecuenciaAnalisis", 16000))
    dur = float(metadatosCnn.get("duracionVentanaSegundos", 3.0))
    bandas = int(metadatosCnn.get("numeroBandasMel", 64))

    def codificarAudio(ruta):
        lote = torch.stack([extraerVentanaLogMel(ruta, freq, dur, bandas, d) for d in desplazamientos]).to(dispositivo)
        return F.normalize(modeloCnn.codificar(lote).mean(dim=0, keepdim=True), p=2, dim=1)

    similitud = float(F.cosine_similarity(codificarAudio(rutaA), codificarAudio(rutaB)).item())
    return {"secs": round(similitud, 4), "umbralTau": round(float(umbralTau), 4), "veredicto": "Mismo locutor" if similitud >= float(umbralTau) else "Distinto locutor"}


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
def evaluarSimilitudSecsWavlm(extractorWavlm, modeloWavlm, rutaA, rutaB, dispositivo, frecuencia=16000):
    """Calcula SECS entre dos audios usando WavLM-base-plus-sv."""
    def codificarWavlm(ruta):
        senal = cargarAudioMono16k(ruta, frecuencia)
        ventana = int(round(6.0 * frecuencia))
        segmentos = [senal] if len(senal) <= int(round(10.0 * frecuencia)) else [
            senal[int(round((len(senal) - ventana) * d)) : int(round((len(senal) - ventana) * d)) + ventana]
            for d in np.linspace(0.0, 1.0, 5)
        ]
        vectores = [
            F.normalize(modeloWavlm(**extractorWavlm(seg, sampling_rate=frecuencia, return_tensors="pt", padding=True).to(dispositivo)).embeddings, p=2, dim=-1)
            for seg in segmentos
        ]
        return F.normalize(torch.cat(vectores, dim=0).mean(dim=0, keepdim=True), p=2, dim=-1)

    similitud = float(F.cosine_similarity(codificarWavlm(rutaA), codificarWavlm(rutaB), dim=-1).item())
    return {"secs": round(similitud, 4), "umbralTau": None, "veredicto": "Referencia SECS"}


def ejecutarModulo4(casos, rutas, configuracion, dispositivo):
    """Evalua GMM-UBM, CNN Siamesa afinada y WavLM-SV sobre todos los casos en memoria."""
    rutaGmm = rutas["gmm"] / configuracion["archivoModeloGmm"]
    paqueteGmm = joblib.load(rutaGmm)
    print(f"GMM-UBM cargado: {rutaGmm.name} | τ={paqueteGmm['umbralTau']:.4f} | K={paqueteGmm['hiperparametros']['cantidadComponentes']}")

    rutaCnn = rutas["cnn"] / configuracion["archivoPesosCnn"]
    paqueteCnn = torch.load(rutaCnn, map_location=dispositivo, weights_only=False)
    metaCnn, tauCnn = paqueteCnn.get("metadatos", {}), float(paqueteCnn["umbralTau"])
    modeloCnn = RedSiamesaVoz(dimensionVector=int(metaCnn.get("dimensionVector", 128))).to(dispositivo)
    modeloCnn.load_state_dict(paqueteCnn["estadoModelo"])
    modeloCnn.eval()
    print(f"CNN Siamesa cargada: {rutaCnn.name} | τ={tauCnn:.4f}")

    extractorWavlm, modeloWavlm = cargarModeloWavlm(configuracion["modeloWavlm"], rutas["wavlm"], dispositivo)
    evaluadores = {
        "GMM-UBM (propio)": lambda a, b: evaluarSimilitudSecsGmm(paqueteGmm, a, b),
        "CNN Siamesa (Afinada)": lambda a, b: evaluarSimilitudSecsCnn(modeloCnn, a, b, tauCnn, metaCnn, dispositivo),
        "WavLM-SV (Seed-VC)": lambda a, b: evaluarSimilitudSecsWavlm(extractorWavlm, modeloWavlm, a, b, dispositivo),
    }

    print(f"Módulo 4 evaluando en modo={configuracion['modoPrueba']}")
    registros = []
    for caso in casos:
        m1, m3 = caso["modulo1"], caso["modulo3"]
        pares = [
            (ETIQUETA_CONVERTIDO, m1["rutaHablante16kVad"], m3["rutaHablanteCantando16k"]),
            (ETIQUETA_CONTROL, m1["rutaHablante16kVad"], m1["rutaCantante16k"]),
            (ETIQUETA_MEZCLA, m1["rutaHablante16kVad"], m3["rutaCancionHablanteCantando16k"]),
        ]
        for nombreModelo, funcion in evaluadores.items():
            for nombrePar, rutaA, rutaB in pares:
                registros.append({"Caso": caso["idCaso"], "Modelo": nombreModelo, "Comparación": nombrePar, **funcion(rutaA, rutaB)})
        print(f"Módulo 4: {caso['idCaso']} evaluado OK")

    tabla = pd.DataFrame(registros)
    resumen, gananciasPorModelo = [], {}
    for nombreModelo in evaluadores:
        sub = tabla[tabla["Modelo"] == nombreModelo]
        conv = sub[sub["Comparación"] == ETIQUETA_CONVERTIDO]["secs"].to_numpy(dtype=float)
        ctrl = sub[sub["Comparación"] == ETIQUETA_CONTROL]["secs"].to_numpy(dtype=float)
        mezcla = sub[sub["Comparación"] == ETIQUETA_MEZCLA]["secs"].to_numpy(dtype=float)
        ganancias = conv - ctrl
        gananciasPorModelo[nombreModelo] = ganancias
        umbral = sub["umbralTau"].iloc[0]
        aceptados = int((conv >= float(umbral)).sum()) if pd.notna(umbral) else None
        esMultiple = len(conv) > 1
        resumen.append({
            "Modelo": nombreModelo,
            "secsConvertido": round(float(conv.mean()), 4),
            "desvConvertido": round(float(conv.std()), 4),
            "secsControl": round(float(ctrl.mean()), 4),
            "desvControl": round(float(ctrl.std()), 4),
            "deltaSecs": round(float(ganancias.mean()), 4),
            "secsMezcla": round(float(mezcla.mean()), 4),
            "desvMezcla": round(float(mezcla.std()), 4),
            "superaControl": f"{int((ganancias > 0).sum())}/{len(ganancias)}" if esMultiple else ("Sí" if ganancias[0] > 0 else "No"),
            "mismoLocutor": (f"{aceptados}/{len(conv)}" if esMultiple else ("Sí" if aceptados == 1 else "No")) if aceptados is not None else "—",
        })

    return {"resumen": resumen, "gananciasPorModelo": gananciasPorModelo, "detalle": registros}

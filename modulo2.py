"""Modulo 2: perfilado espectral, ZCR, formantes LPC (F1-F4), contorno F0 (pYIN) y desplazamiento tonal."""

import math
from pathlib import Path

import librosa
import numpy as np
import soundfile as sf
from scipy.signal import freqz

UMBRAL_ZCR_SONORO = 0.20


def extraerCaracteristicasEspectrales(rutaAudio, frecuenciaEsperada=16000, alfaPreenfasis=0.97, tamanoFft=512, numeroBandasMel=40, cantidadMfcc=20):
    """Extrae STFT (Hamming), Log-Mel, MFCC (DCT-II), centroide espectral y ZCR alineado por trama a 16 kHz."""
    senalAudio, frecuencia = sf.read(str(rutaAudio), dtype="float32")
    if int(frecuencia) != int(frecuenciaEsperada) or senalAudio.ndim != 1:
        raise ValueError(f"Se esperaba audio mono a {frecuenciaEsperada} Hz; se recibió {frecuencia} Hz, dim={senalAudio.ndim}.")

    longitudVentana, longitudSalto = int(frecuencia * 0.025), int(frecuencia * 0.010)
    senalPreenfasis = np.append(senalAudio[0], senalAudio[1:] - alfaPreenfasis * senalAudio[:-1]).astype(np.float32)

    espectroStft = librosa.stft(senalPreenfasis, n_fft=tamanoFft, hop_length=longitudSalto, win_length=longitudVentana, window="hamming", center=False)
    stftDb = librosa.amplitude_to_db(np.abs(espectroStft), ref=np.max)
    melPotencia = librosa.feature.melspectrogram(y=senalPreenfasis, sr=frecuencia, n_fft=tamanoFft, hop_length=longitudSalto, win_length=longitudVentana, window="hamming", center=False, power=2.0, n_mels=numeroBandasMel, fmin=20.0, fmax=frecuencia / 2.0)
    logMelDb = librosa.power_to_db(melPotencia, ref=1.0, amin=1e-10, top_db=None)
    matrizMfcc = librosa.feature.mfcc(S=logMelDb, n_mfcc=cantidadMfcc, dct_type=2, norm="ortho", lifter=0)
    centroide = librosa.feature.spectral_centroid(y=senalAudio, sr=frecuencia, n_fft=tamanoFft, hop_length=longitudSalto)[0]
    tasaCrucesCero = librosa.feature.zero_crossing_rate(y=senalAudio, frame_length=longitudVentana, hop_length=longitudSalto, center=False)[0].astype(np.float32)

    zcrMedia = float(np.mean(tasaCrucesCero))
    print(f"Perfil espectral: {Path(rutaAudio).name} | FormaMFCC={matrizMfcc.shape} | Centroide={float(np.mean(centroide)):.1f} Hz | ZCR={zcrMedia:.4f}")
    return {"frecuencia": int(frecuencia), "longitudSalto": longitudSalto, "senal": senalAudio, "senalPreenfasis": senalPreenfasis, "stftDb": stftDb, "logMelDb": logMelDb, "mfcc": matrizMfcc, "zcr": tasaCrucesCero, "zcrMedia": zcrMedia, "umbralZcrSonoro": UMBRAL_ZCR_SONORO}


def aplicarMascaraTramas(tramasValidas, criterio):
    """Interseca tramasValidas con una mascara booleana alineada si conserva al menos una trama."""
    if criterio is None:
        return tramasValidas, 0
    mascara = np.ones(len(tramasValidas), dtype=bool)
    comun = min(len(criterio), len(tramasValidas))
    mascara[:comun] = np.asarray(criterio[:comun], dtype=bool)
    candidatas = tramasValidas & mascara
    if not np.any(candidatas):
        return tramasValidas, 0
    return candidatas, int(np.sum(tramasValidas) - np.sum(candidatas))


def analizarFormantesLpc(senalPreenfasis, frecuenciaMuestreo, ordenLpc=18, mascaraSonora=None, tasaCrucesCero=None, tamanoFft=1024):
    """Estima medianas de formantes F1-F4 descartando tramas silenciosas o fricativas (ZCR alto)."""
    longitudVentana, longitudSalto = int(frecuenciaMuestreo * 0.025), int(frecuenciaMuestreo * 0.010)
    tramas = librosa.util.frame(senalPreenfasis, frame_length=longitudVentana, hop_length=longitudSalto).T
    ventanaHamming = np.hamming(longitudVentana).astype(np.float32)

    rmsPorTrama = np.sqrt(np.mean(tramas ** 2, axis=1))
    tramasValidas = rmsPorTrama >= max(0.2 * float(np.percentile(rmsPorTrama, 90)), 1e-5)
    tramasValidas, _ = aplicarMascaraTramas(tramasValidas, mascaraSonora)
    #Descarta consonantes fricativas/sordas (ZCR > umbral) para no sesgar los polos LPC vocalicos
    criterioZcr = None if tasaCrucesCero is None else (np.asarray(tasaCrucesCero) <= UMBRAL_ZCR_SONORO)
    tramasValidas, descartadasZcr = aplicarMascaraTramas(tramasValidas, criterioZcr)

    formantesPorOrden = {orden: [] for orden in range(1, 5)}
    indiceMejorTrama, mejorEnergia = int(np.argmax(rmsPorTrama)), -1.0
    for indice in np.flatnonzero(tramasValidas):
        trama = tramas[indice] * ventanaHamming
        if float(np.max(np.abs(trama))) < 1e-6:
            continue
        try:
            coeficientes = librosa.lpc(trama, order=ordenLpc)
        except Exception:
            continue
        raices = np.roots(coeficientes)
        raices = raices[(np.imag(raices) > 0.0) & (np.abs(raices) < 1.0)]
        frecuencias = np.arctan2(np.imag(raices), np.real(raices)) * (frecuenciaMuestreo / (2.0 * np.pi))
        anchos = -(frecuenciaMuestreo / np.pi) * np.log(np.maximum(np.abs(raices), 1e-12))
        formantes = sorted(float(f) for f, bw in zip(frecuencias, anchos) if 90.0 <= f <= 5500.0 and bw <= 500.0)
        for orden in range(min(4, len(formantes))):
            formantesPorOrden[orden + 1].append(formantes[orden])
        if len(formantes) >= 4 and rmsPorTrama[indice] > mejorEnergia:
            mejorEnergia, indiceMejorTrama = float(rmsPorTrama[indice]), int(indice)

    formantesMediana = {f"F{orden}": (float(np.median(vals)) if vals else None) for orden, vals in formantesPorOrden.items()}
    tramaRep = tramas[indiceMejorTrama] * ventanaHamming
    coeficientesRep = librosa.lpc(tramaRep, order=ordenLpc)
    frecuenciasHz = np.fft.rfftfreq(tamanoFft, d=1.0 / frecuenciaMuestreo)
    espectroFftDb = 20.0 * np.log10(np.maximum(np.abs(np.fft.rfft(tramaRep, n=tamanoFft)), 1e-10))
    _, respuesta = freqz(1.0, coeficientesRep, worN=len(frecuenciasHz), fs=frecuenciaMuestreo)
    envolventeLpcDb = 20.0 * np.log10(np.maximum(np.abs(respuesta), 1e-10))
    envolventeLpcDb += float(np.mean(espectroFftDb)) - float(np.mean(envolventeLpcDb))

    f1 = f"{formantesMediana['F1']:.1f} Hz" if formantesMediana["F1"] is not None else "N/D"
    f2 = f"{formantesMediana['F2']:.1f} Hz" if formantesMediana["F2"] is not None else "N/D"
    print(f"Formantes LPC: F1={f1} | F2={f2} | Tramas={int(np.sum(tramasValidas))} | FricativasDescartadasZCR={descartadasZcr}")
    return {"ordenLpc": ordenLpc, "formantesMedianaHz": formantesMediana, "frecuenciasHz": frecuenciasHz, "fftDb": espectroFftDb, "lpcDb": envolventeLpcDb}


def estimarFrecuenciaFundamentalPyin(senalAudio, frecuenciaMuestreo, frecuenciaMinima=50.0, frecuenciaMaxima=500.0):
    """Estima el contorno F0 y la tesitura vocal mediante pYIN."""
    contornoF0, banderaSonora, _ = librosa.pyin(senalAudio, fmin=frecuenciaMinima, fmax=frecuenciaMaxima, sr=frecuenciaMuestreo, frame_length=2048, hop_length=160)
    tiempos = librosa.times_like(contornoF0, sr=frecuenciaMuestreo, hop_length=160)
    valida = np.isfinite(contornoF0) & (contornoF0 > 0.0)
    sonora = (banderaSonora & valida) if np.any(banderaSonora & valida) else valida
    f0Validas = contornoF0[sonora]
    if f0Validas.size == 0:
        raise ValueError("pYIN no detectó tramas sonoras válidas.")

    mediana, p10, p90 = float(np.median(f0Validas)), float(np.percentile(f0Validas, 10)), float(np.percentile(f0Validas, 90))
    print(f"Contorno F0 (pYIN): Mediana={mediana:.1f} Hz ({librosa.hz_to_note(mediana)}) | Rango P10-P90={p10:.1f}-{p90:.1f} Hz")
    return {"tiemposSegundos": tiempos, "f0Hz": contornoF0, "banderaSonora": sonora, "f0ValidasHz": f0Validas, "f0MedianaHz": mediana, "f0Percentil10Hz": p10, "f0Percentil90Hz": p90, "rangoNotas": f"{librosa.hz_to_note(p10)} - {librosa.hz_to_note(p90)}"}


def calcularDesplazamientoTonal(f0MedianaHablante, f0MedianaCantante, limiteSemitonos=12):
    """Calcula el desplazamiento tonal en semitonos entre hablante y cantante."""
    deltaCrudo = float(12.0 * math.log2(float(f0MedianaHablante) / float(f0MedianaCantante)))
    deltaAcotado = int(np.clip(int(round(deltaCrudo)), -limiteSemitonos, limiteSemitonos))
    print(f"Desplazamiento tonal: Hablante={f0MedianaHablante:.1f} Hz | Cantante={f0MedianaCantante:.1f} Hz -> Δs={deltaAcotado:+d} st (crudo={deltaCrudo:+.2f})")
    return {"deltaSemitonos": deltaAcotado}


def ejecutarModulo2(casos, configuracion):
    """Perfila acusticamente cada caso en memoria y adjunta sus resultados en modulo2."""
    frecuencia = int(configuracion["frecuenciaAnalisis"])
    for caso in casos:
        m1 = caso["modulo1"]
        caractH = extraerCaracteristicasEspectrales(m1["rutaHablante16kVad"], frecuenciaEsperada=frecuencia)
        caractC = extraerCaracteristicasEspectrales(m1["rutaCantante16k"], frecuenciaEsperada=frecuencia)
        f0H = estimarFrecuenciaFundamentalPyin(caractH["senal"], frecuencia, 50.0, 500.0)
        f0C = estimarFrecuenciaFundamentalPyin(caractC["senal"], frecuencia, 50.0, 1100.0)
        tono = calcularDesplazamientoTonal(f0H["f0MedianaHz"], f0C["f0MedianaHz"], limiteSemitonos=12)
        lpcH = analizarFormantesLpc(caractH.pop("senalPreenfasis"), frecuencia, mascaraSonora=f0H["banderaSonora"], tasaCrucesCero=caractH["zcr"])
        lpcC = analizarFormantesLpc(caractC.pop("senalPreenfasis"), frecuencia, mascaraSonora=f0C["banderaSonora"], tasaCrucesCero=caractC["zcr"])
        caso["modulo2"] = {"caracteristicasHablante": caractH, "caracteristicasCantante": caractC, "f0Hablante": f0H, "f0Cantante": f0C, "desplazamientoTonal": tono, "lpcHablante": lpcH, "lpcCantante": lpcC}
    print(f"Módulo 2: perfilados {len(casos)} casos.")
    return casos

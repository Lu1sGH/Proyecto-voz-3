"""Modulo 3: conversion vocal directa con Seed-VC y mezcla maestra a 48 kHz."""

import os
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
import soundfile as sf
import torch

from modulo1 import convertirSenalAMono, normalizarAmplitudPico, remuestrearAudioPolifasico


def prepararRepositorioSeedVc(carpetaSeedVc, urlRepositorio="https://github.com/Plachtaa/seed-vc.git"):
    """Clona Seed-VC si falta y asegura compatibilidad con huggingface_hub >= 2.0 sin dac."""
    carpetaRaiz = Path(carpetaSeedVc).resolve()
    programaInferencia = carpetaRaiz / "inference.py"
    if not programaInferencia.is_file():
        carpetaRaiz.parent.mkdir(parents=True, exist_ok=True)
        print(f"Clonando repositorio Seed-VC en {carpetaRaiz}...")
        subprocess.check_call(["git", "clone", "--depth", "1", urlRepositorio, str(carpetaRaiz)])

    rutaRegulador = carpetaRaiz / "modules" / "length_regulator.py"
    if rutaRegulador.is_file():
        texto = rutaRegulador.read_text(encoding="utf-8")
        linea = "from dac.nn.quantize import VectorQuantize"
        if linea in texto and "except ImportError:" not in texto:
            rutaRegulador.write_text(texto.replace(linea, "try:\n    from dac.nn.quantize import VectorQuantize\nexcept ImportError:\n    VectorQuantize = None", 1), encoding="utf-8")

    rutaBigvgan = carpetaRaiz / "modules" / "bigvgan" / "bigvgan.py"
    if rutaBigvgan.is_file():
        texto = rutaBigvgan.read_text(encoding="utf-8")
        actualizado = texto.replace("proxies: Optional[Dict],", "proxies: Optional[Dict] = None,").replace("resume_download: bool,", "resume_download: bool = False,")
        actualizado = "".join(l for l in actualizado.splitlines(keepends=True) if l.strip() not in {"proxies=proxies,", "resume_download=resume_download,"})
        if actualizado != texto:
            rutaBigvgan.write_text(actualizado, encoding="utf-8")

    print(f"Repositorio Seed-VC listo en {carpetaRaiz}")
    return programaInferencia


def prepararReferenciaTimbreHablante(rutaHablanteVad, rutaDestino, duracionMaximaSegundos=15.0):
    """Extrae la ventana continua mas energetica de habla limpia (<= 25 s) como referencia."""
    senalAudio, frecuencia = sf.read(str(rutaHablanteVad), dtype="float32", always_2d=True)
    senalMono = convertirSenalAMono(senalAudio)
    senalMono = senalMono - float(np.mean(senalMono))

    muestrasMaximas = int(round(min(float(duracionMaximaSegundos), 25.0) * frecuencia))
    indiceInicio = 0
    if len(senalMono) > muestrasMaximas > 0:
        energia = np.concatenate(([0.0], np.cumsum(np.square(senalMono, dtype=np.float64))))
        indiceInicio = int(np.argmax(energia[muestrasMaximas:] - energia[:-muestrasMaximas]))
        recorte = senalMono[indiceInicio : indiceInicio + muestrasMaximas]
    else:
        recorte = senalMono

    rutaDestino = Path(rutaDestino).resolve()
    rutaDestino.parent.mkdir(parents=True, exist_ok=True)
    sf.write(str(rutaDestino), normalizarAmplitudPico(recorte, picoObjetivoDb=-1.0), int(frecuencia), subtype="PCM_24")
    print(f"Referencia timbre: {rutaDestino.name} | Duración={len(recorte) / frecuencia:.2f}s desde t={indiceInicio / frecuencia:.2f}s")
    return rutaDestino


def calcularSemitonosEfectivos(deltaModulo2, cuantizarOctava=True):
    """Cuantiza el desplazamiento tonal a octavas (-12, 0, +12) para respetar la armonia."""
    acotado = int(np.clip(int(round(deltaModulo2)), -12, 12))
    return int(np.clip(int(round(acotado / 12.0)) * 12, -12, 12)) if cuantizarOctava else acotado


def convertirVozConSeedVc(carpetaSeedVc, rutaCantante, rutaReferencia, rutaSalida, deltaSemitonos=0, pasosDifusion=30, escalaGuiado=0.7, semilla=42):
    """Ejecuta Seed-VC en un subproceso aislado y guarda la voz convertida."""
    carpetaRaiz = Path(carpetaSeedVc).resolve()
    rutaDestino = Path(rutaSalida).resolve()
    rutaDestino.parent.mkdir(parents=True, exist_ok=True)
    carpetaTmp = rutaDestino.parent / "_seed_vc_tmp"
    shutil.rmtree(carpetaTmp, ignore_errors=True)
    carpetaTmp.mkdir(parents=True, exist_ok=True)

    comando = [
        sys.executable, "inference.py",
        "--source", str(Path(rutaCantante).resolve()),
        "--target", str(Path(rutaReferencia).resolve()),
        "--output", str(carpetaTmp.resolve()),
        "--diffusion-steps", str(int(pasosDifusion)),
        "--length-adjust", "1.0",
        "--inference-cfg-rate", f"{float(escalaGuiado):.2f}",
        "--f0-condition", "True",
        "--auto-f0-adjust", "False",
        "--semi-tone-shift", str(int(deltaSemitonos)),
        "--fp16", "True" if torch.cuda.is_available() else "False",
    ]
    entorno = {**os.environ, "PYTHONIOENCODING": "utf-8", "PYTHONUTF8": "1", "PYTHONHASHSEED": str(int(semilla)), "TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD": "1"}
    print(f"Seed-VC convirtiendo {Path(rutaCantante).name} | Δs={int(deltaSemitonos):+d} st | Pasos={pasosDifusion}")
    res = subprocess.run(comando, cwd=str(carpetaRaiz), capture_output=True, text=True, encoding="utf-8", errors="replace", env=entorno)
    if res.returncode != 0:
        raise RuntimeError(f"Error ejecutando Seed-VC:\n{(res.stderr or res.stdout)[-1500:]}")

    generados = sorted(carpetaTmp.glob("*.wav"))
    if not generados:
        raise RuntimeError(f"Seed-VC no escribió ningún WAV en {carpetaTmp}.")
    shutil.copy2(generados[-1], rutaDestino)
    shutil.rmtree(carpetaTmp, ignore_errors=True)
    return rutaDestino


def medirRmsActivoDb(senalAudio, frecuenciaMuestreo):
    """Calcula el nivel RMS activo en dBFS ignorando bloques silenciosos."""
    mono = convertirSenalAMono(senalAudio)
    tamBloque = max(1, int(frecuenciaMuestreo * 0.050))
    nBloques = len(mono) // tamBloque
    if nBloques == 0:
        return float(20.0 * np.log10(max(float(np.sqrt(np.mean(mono ** 2))), 1e-6)))
    potencias = np.mean(np.square(mono[: nBloques * tamBloque].reshape(nBloques, tamBloque), dtype=np.float64), axis=1)
    pico = float(np.max(potencias))
    if pico <= 1e-12:
        return -120.0
    activos = potencias[potencias >= pico * 1e-4]
    rms = float(np.sqrt(np.mean(activos))) if activos.size > 0 else float(np.sqrt(pico))
    return float(20.0 * np.log10(max(rms, 1e-6)))


def mezclarVozConInstrumental(rutaVoz, rutaInstrumental, rutaCancionFinal, frecuenciaSalida=48000, rutaCantanteRef=None, picoTechoDb=-1.0):
    """Alinea voz convertida e instrumental con balance RMS activo y limitador de pico."""
    vozBruta, freqV = sf.read(str(rutaVoz), dtype="float32", always_2d=True)
    vozMono = remuestrearAudioPolifasico(convertirSenalAMono(vozBruta), freqV, frecuenciaSalida)
    instBruto, freqI = sf.read(str(rutaInstrumental), dtype="float32", always_2d=True)
    instrumental = remuestrearAudioPolifasico(instBruto, freqI, frecuenciaSalida)
    muestras, canales = instrumental.shape
    vozAlineada = np.pad(vozMono, (0, muestras - len(vozMono))) if len(vozMono) < muestras else vozMono[:muestras]

    rmsVoz = medirRmsActivoDb(vozAlineada, frecuenciaSalida)
    if rutaCantanteRef is not None and Path(rutaCantanteRef).is_file():
        refAudio, freqRef = sf.read(str(rutaCantanteRef), dtype="float32", always_2d=True)
        rmsObjetivo = medirRmsActivoDb(refAudio, freqRef)
    else:
        rmsObjetivo = medirRmsActivoDb(instrumental, frecuenciaSalida) + 1.5

    gananciaDb = float(np.clip(rmsObjetivo - rmsVoz, -18.0, 18.0))
    mezcla = (instrumental + np.repeat((vozAlineada * float(10.0 ** (gananciaDb / 20.0)))[:, None], canales, axis=1)).astype(np.float32)
    picoMax, techo = float(np.max(np.abs(mezcla))), float(10.0 ** (picoTechoDb / 20.0))
    cancionFinal = (mezcla * (techo / picoMax)).astype(np.float32) if picoMax > techo else mezcla

    rutaCancionFinal = Path(rutaCancionFinal)
    rutaCancionFinal.parent.mkdir(parents=True, exist_ok=True)
    sf.write(str(rutaCancionFinal), cancionFinal, frecuenciaSalida, subtype="PCM_24")
    picoFinalDb = float(20.0 * np.log10(max(float(np.max(np.abs(cancionFinal))), 1e-6)))
    print(f"Mezcla: {rutaCancionFinal.name} | GananciaVoz={gananciaDb:+.2f} dB | PicoFinal={picoFinalDb:.2f} dBFS | Duración={cancionFinal.shape[0] / frecuenciaSalida:.2f}s")
    return rutaCancionFinal


def ejecutarModulo3(casos, rutas, configuracion):
    """Ejecuta conversion vocal y mezcla maestra para cada caso adjuntando salidas en modulo3."""
    prepararRepositorioSeedVc(rutas["seedVc"])
    esSintetico = str(configuracion["modoPrueba"]).strip().lower() == "sinteticos"
    reutilizar = esSintetico and not bool(configuracion["reconvertirSinteticos"])
    freqAnalisis, freqSalida = int(configuracion["frecuenciaAnalisis"]), int(configuracion["frecuenciaSalida"])

    for idx, caso in enumerate(casos, start=1):
        m1, m2 = caso["modulo1"], caso["modulo2"]
        carpeta = (rutas["modulo3"] / "sinteticos" / caso["idCaso"]) if esSintetico else rutas["modulo3"]
        carpeta.mkdir(parents=True, exist_ok=True)
        deltaAplicado = calcularSemitonosEfectivos(m2["desplazamientoTonal"]["deltaSemitonos"], configuracion["cuantizarOctava"])

        rutaRef = prepararReferenciaTimbreHablante(m1["rutaHablanteAltaVad"], carpeta / "hablante_referencia.wav", configuracion["duracionMaximaReferenciaSegundos"])
        rutaConv, rutaConv16k = carpeta / "hablanteCantando.wav", carpeta / "hablanteCantando_16k.wav"
        rutaFinal, rutaFinal16k = carpeta / "cancionHablanteCantando.wav", carpeta / "cancionHablanteCantando_16k.wav"
        rutaFirmaConv = carpeta / "origen_conversion.txt"
        firmaConv = f"{Path(caso['rutaCancionWav']).resolve()}|{caso['hablanteElegido']}|{Path(caso['rutaHablanteWav']).stat().st_size}|{deltaAplicado}"
        firmaConvCoincide = (
            rutaFirmaConv.read_text(encoding="utf-8").strip() == firmaConv
            if rutaFirmaConv.is_file()
            else m1["motorSeparacion"] == "archivo_en_disco"
        )

        if reutilizar and firmaConvCoincide and all(r.is_file() for r in (rutaConv, rutaConv16k, rutaFinal, rutaFinal16k)):
            if not rutaFirmaConv.is_file():
                rutaFirmaConv.write_text(firmaConv, encoding="utf-8")
            print(f"Módulo 3: reutilizando conversión existente en {carpeta.name}")
        else:
            convertirVozConSeedVc(rutas["seedVc"], m1["rutaCantanteAlta"], rutaRef, rutaConv, deltaAplicado, configuracion["pasosDifusionSeedVc"], configuracion["escalaGuiadoSeedVc"], configuracion["semilla"])
            voz, freqConv = sf.read(str(rutaConv), dtype="float32", always_2d=True)
            vozMono = convertirSenalAMono(voz)
            if int(freqConv) != freqSalida:
                vozMono = remuestrearAudioPolifasico(vozMono, freqConv, freqSalida)
                sf.write(str(rutaConv), vozMono, freqSalida, subtype="PCM_24")
            sf.write(str(rutaConv16k), normalizarAmplitudPico(remuestrearAudioPolifasico(vozMono, freqSalida, freqAnalisis)), freqAnalisis, subtype="PCM_16")
            mezclarVozConInstrumental(rutaConv, m1["rutaInstrumentalAlta"], rutaFinal, freqSalida, m1["rutaCantanteAlta"])
            mezcla, freqM = sf.read(str(rutaFinal), dtype="float32", always_2d=True)
            sf.write(str(rutaFinal16k), normalizarAmplitudPico(remuestrearAudioPolifasico(convertirSenalAMono(mezcla), freqM, freqAnalisis)), freqAnalisis, subtype="PCM_16")
            rutaFirmaConv.write_text(firmaConv, encoding="utf-8")

        caso["modulo3"] = {
            "deltaSemitonosAplicado": deltaAplicado,
            "rutaHablanteReferencia": rutaRef,
            "rutaHablanteCantando": rutaConv,
            "rutaHablanteCantando16k": rutaConv16k,
            "rutaCancionHablanteCantando": rutaFinal,
            "rutaCancionHablanteCantando16k": rutaFinal16k,
        }
        print(f"Módulo 3 [{idx:02d}/{len(casos)}] {caso['idCaso']} listo (Δs={deltaAplicado:+d} st)")

    return casos

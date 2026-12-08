import os
import random
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from modulo1 import ejecutarModulo1
from modulo2 import ejecutarModulo2
from modulo3 import ejecutarModulo3
from modulo4 import ejecutarModulo4


def fijarSemillaGlobal(semilla):
    """Fija la semilla en Python, NumPy y PyTorch para resultados reproducibles."""
    entero = int(semilla)
    os.environ["PYTHONHASHSEED"] = str(entero)
    random.seed(entero)
    np.random.seed(entero)
    torch.manual_seed(entero)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(entero)


def obtenerRutasProyecto(directorioBase=None):
    """Construye y crea las carpetas de trabajo necesarias para los cuatro modulos."""
    base = Path(directorioBase) if directorioBase is not None else Path(__file__).resolve().parent
    rutas = {
        "base": base,
        "gtsinger": base / "datos" / "gtsinger",
        "modulo1": base / "salidas" / "modulo1",
        "modulo3": base / "salidas" / "modulo3",
        "modelosSeparacion": base / "modelos" / "separacion",
        "seedVc": base / "modelos" / "seed_vc",
        "cnn": base / "modelos" / "cnn_siamesa",
        "gmm": base / "modelos" / "gmm_ubm",
        "wavlm": base / "modelos" / "wavlm_sv",
    }
    for carpeta in rutas.values():
        carpeta.mkdir(parents=True, exist_ok=True)
    return rutas


def crearConfiguracionProyecto(modoPrueba="sinteticos", rutaHablante=None, rutaCancion=None, reconvertirSinteticos=False, directorioBase=None):
    """Devuelve la configuracion activa del proyecto para modo sinteticos o personalizado."""
    base = Path(directorioBase) if directorioBase is not None else Path(__file__).resolve().parent
    return {
        "semilla": 42,
        "modoPrueba": modoPrueba,
        "cantidadAudiosSinteticos": 10,
        "reconvertirSinteticos": bool(reconvertirSinteticos),
        "rutaHablantePersonalizado": str(rutaHablante or (base / "audiosPruebas" / "Axel.wav")),
        "rutaCancionPersonalizada": str(rutaCancion or (base / "audiosPruebas" / "Cancion.wav")),
        "frecuenciaAnalisis": 16000,
        "frecuenciaSalida": 48000,
        "modeloSeparacionBsRoformer": "model_bs_roformer_ep_317_sdr_12.9755.ckpt",
        "pasosDifusionSeedVc": 30,
        "escalaGuiadoSeedVc": 0.7,
        #Seed-VC recorta internamente la referencia a un maximo de 25 s
        "duracionMaximaReferenciaSegundos": 25.0,
        "cuantizarOctava": True,
        "archivoPesosCnn": "cnn_ajuste.pt",
        "archivoModeloGmm": "gmm_ubm_locutor.joblib",
        "modeloWavlm": "microsoft/wavlm-base-plus-sv",
    }


def ejecutarFlujoProyecto(modoPrueba="sinteticos", rutaHablante=None, rutaCancion=None, reconvertirSinteticos=False, funcionProgreso=None):
    """Ejecuta en secuencia directa los Modulos 1, 2, 3 y 4 y devuelve el estado completo en memoria."""
    notificar = funcionProgreso if callable(funcionProgreso) else (lambda _msg: None)
    dispositivo = "cuda" if torch.cuda.is_available() else "cpu"
    rutas = obtenerRutasProyecto()
    configuracion = crearConfiguracionProyecto(modoPrueba, rutaHablante, rutaCancion, reconvertirSinteticos, rutas["base"])

    fijarSemillaGlobal(configuracion["semilla"])
    inicio = time.time()
    print(f"Dispositivo={torch.cuda.get_device_name(0) if dispositivo == 'cuda' else 'CPU'}")
    print(f"ModoPrueba={configuracion['modoPrueba']} | Semilla={configuracion['semilla']} | Reconvertir={configuracion['reconvertirSinteticos']}")
    print(f"DirectorioBase={rutas['base']}")

    notificar("Ejecutando Módulo 1: separación vocal y Silero VAD...")
    casos = ejecutarModulo1(rutas, configuracion)
    notificar("Ejecutando Módulo 2: perfilado acústico, ZCR, LPC y F0...")
    casos = ejecutarModulo2(casos, configuracion)
    notificar("Ejecutando Módulo 3: conversión vocal (Seed-VC) y mezcla...")
    casos = ejecutarModulo3(casos, rutas, configuracion)
    notificar("Ejecutando Módulo 4: evaluación comparativa SECS...")
    evaluacion = ejecutarModulo4(casos, rutas, configuracion, dispositivo)

    print("\nResumen Módulo 4 (SECS):")
    print(pd.DataFrame(evaluacion["resumen"]).to_string(index=False))
    print(f"\nTiempo total de ejecución: {time.time() - inicio:.2f} segundos")
    return {"modoPrueba": configuracion["modoPrueba"], "configuracion": configuracion, "rutas": rutas, "casos": casos, "evaluacion": evaluacion}


if __name__ == "__main__":
    ejecutarFlujoProyecto()

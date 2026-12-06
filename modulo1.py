"""Modulo 1: adquisicion de entradas, separacion vocal (BS-RoFormer) y preprocesamiento + VAD."""

import math
import os
import shutil
import subprocess
import sys
from pathlib import Path

import librosa
import numpy as np
import pandas as pd
import soundfile as sf
import torch
from scipy.signal import resample_poly

CARPETA_ESPANOL = "Spanish"
MARCA_HABLA = "Paired_Speech_Group"
MARCA_CONTROL = "Control_Group"
_modeloSileroCache = None


def convertirSenalAMono(senalAudio):
    """Convierte una senal 1D o estereo a arreglo monofonico float32."""
    arreglo = np.asarray(senalAudio, dtype=np.float32)
    return np.mean(arreglo, axis=1, dtype=np.float32) if arreglo.ndim == 2 else arreglo


def normalizarAmplitudPico(senalAudio, picoObjetivoDb=-1.0):
    """Escala la amplitud para que el pico maximo alcance picoObjetivoDb."""
    arreglo = np.asarray(senalAudio, dtype=np.float32)
    picoActual = float(np.max(np.abs(arreglo)))
    if picoActual == 0.0:
        return arreglo.copy()
    return (arreglo * float(10.0 ** (picoObjetivoDb / 20.0)) / picoActual).astype(np.float32)


def remuestrearAudioPolifasico(senalAudio, frecuenciaOrigen, frecuenciaDestino):
    """Remuestrea una senal 1D o 2D mediante filtrado polifasico."""
    arreglo = np.asarray(senalAudio, dtype=np.float32)
    if int(frecuenciaOrigen) == int(frecuenciaDestino):
        return arreglo.copy()
    divisor = math.gcd(int(frecuenciaDestino), int(frecuenciaOrigen))
    remuestreada = resample_poly(arreglo, up=int(frecuenciaDestino) // divisor, down=int(frecuenciaOrigen) // divisor, axis=0)
    return np.clip(remuestreada, -1.0, 1.0).astype(np.float32)


def cargarAudioMono16k(rutaAudio, frecuenciaAnalisis=16000):
    """Lee un archivo de audio en mono a 16 kHz recortando silencios extremos."""
    senalAudio, frecuenciaOriginal = sf.read(str(rutaAudio), dtype="float32", always_2d=True)
    senalMono = remuestrearAudioPolifasico(convertirSenalAMono(senalAudio), frecuenciaOriginal, frecuenciaAnalisis)
    senalRecortada, _ = librosa.effects.trim(senalMono, top_db=25)
    return senalRecortada if len(senalRecortada) >= int(0.4 * frecuenciaAnalisis) else senalMono


def descargarGtsingerEspanol(carpetaDestino, listaCantantes=("ES-Bass-1", "ES-Soprano-1"), maximoPorGrupo=15):
    """Descarga grabaciones en espanol de GTSinger solo si faltan en disco."""
    from huggingface_hub import HfApi, hf_hub_download

    carpetaRaiz = Path(carpetaDestino)
    carpetaRaiz.mkdir(parents=True, exist_ok=True)
    disponibles = all(
        (carpetaRaiz / CARPETA_ESPANOL / c).is_dir()
        and sum(1 for r in (carpetaRaiz / CARPETA_ESPANOL / c).rglob("*.wav") if f"/{MARCA_HABLA}/" in r.as_posix()) >= maximoPorGrupo
        and sum(1 for r in (carpetaRaiz / CARPETA_ESPANOL / c).rglob("*.wav") if f"/{MARCA_CONTROL}/" in r.as_posix()) >= maximoPorGrupo
        for c in listaCantantes
    )
    if disponibles:
        print(f"GTSinger en español ya disponible en disco para {list(listaCantantes)}.")
        return carpetaRaiz

    archivosRemotos = HfApi().list_repo_files(repo_id="GTSinger/GTSinger", repo_type="dataset")
    descargar = []
    for cantante in listaCantantes:
        prefijo = f"{CARPETA_ESPANOL}/{cantante}/"
        rutas = sorted(r for r in archivosRemotos if r.startswith(prefijo) and r.lower().endswith(".wav"))
        descargar.extend([r for r in rutas if f"/{MARCA_HABLA}/" in r][:maximoPorGrupo])
        descargar.extend([r for r in rutas if f"/{MARCA_CONTROL}/" in r][:maximoPorGrupo])

    print(f"Descargando {len(descargar)} archivos WAV de GTSinger...")
    for rutaRemota in descargar:
        if not (carpetaRaiz / rutaRemota).is_file():
            hf_hub_download(repo_id="GTSinger/GTSinger", repo_type="dataset", filename=rutaRemota, local_dir=str(carpetaRaiz))
    return carpetaRaiz


def construirInventarioGtsinger(carpetaGtsinger):
    """Indexa los WAV locales de GTSinger en espanol y guarda inventario_gtsinger.csv."""
    carpetaEspanol = Path(carpetaGtsinger) / CARPETA_ESPANOL
    if not carpetaEspanol.is_dir():
        raise FileNotFoundError(f"No existe la carpeta de GTSinger en español: {carpetaEspanol}")

    registros = []
    for archivoWav in sorted(carpetaEspanol.rglob("*.wav")):
        partes = archivoWav.relative_to(carpetaEspanol).parts
        grupo = partes[3] if len(partes) > 3 else "desconocido"
        info = sf.info(str(archivoWav))
        registros.append({
            "cantante": partes[0],
            "cancion": partes[2] if len(partes) > 2 else "desconocida",
            "modalidad": "habla" if MARCA_HABLA.lower() in grupo.lower() else "canto",
            "archivo": archivoWav.name,
            "ruta": str(archivoWav),
            "duracion_s": float(info.duration),
        })
    tabla = pd.DataFrame(registros)
    rutaCsv = Path(carpetaGtsinger) / "inventario_gtsinger.csv"
    tabla.to_csv(rutaCsv, index=False)
    print(f"Inventario GTSinger: Total WAV={len(tabla)} | CSV={rutaCsv}")
    return tabla


def seleccionarCasosSinteticos(tablaInventario, carpetaSalida, cantidadAudios=10, semilla=42):
    """Construye N casos reproducibles cruzando hablante y cantante distintos de GTSinger."""
    personas = sorted(tablaInventario["cantante"].unique().tolist())
    paresPosibles = [(h, c) for h in personas for c in personas if h != c]
    generador = np.random.default_rng(int(semilla))

    hablaPorPersona, cantoPorPersona = {}, {}
    for persona in personas:
        dfH = tablaInventario[(tablaInventario["cantante"] == persona) & (tablaInventario["modalidad"] == "habla")].sort_values(["cancion", "archivo"]).reset_index(drop=True)
        dfC = tablaInventario[(tablaInventario["cantante"] == persona) & (tablaInventario["modalidad"] == "canto")].sort_values(["cancion", "archivo"]).reset_index(drop=True)
        hablaPorPersona[persona] = dfH.iloc[generador.permutation(len(dfH))].reset_index(drop=True)
        cantoPorPersona[persona] = dfC.iloc[generador.permutation(len(dfC))].reset_index(drop=True)

    indiceH = {p: 0 for p in personas}
    indiceC = {p: 0 for p in personas}
    carpetaLote = Path(carpetaSalida) / "sinteticos"
    carpetaLote.mkdir(parents=True, exist_ok=True)
    casos = []

    for idx in range(int(cantidadAudios)):
        hablante, cantante = paresPosibles[idx % len(paresPosibles)]
        idCaso = f"caso_{idx + 1:02d}"
        carpetaCaso = carpetaLote / idCaso
        carpetaCaso.mkdir(parents=True, exist_ok=True)

        filaCanto = cantoPorPersona[cantante].iloc[indiceC[cantante] % len(cantoPorPersona[cantante])]
        indiceC[cantante] += 1
        rutaCancion = Path(filaCanto["ruta"])

        #Concatena dos grabaciones de habla para ofrecer suficiente contexto timbrico
        segmentos, frecuenciaBase = [], None
        for _ in range(2):
            filaHabla = hablaPorPersona[hablante].iloc[indiceH[hablante] % len(hablaPorPersona[hablante])]
            indiceH[hablante] += 1
            audio, freq = sf.read(str(filaHabla["ruta"]), dtype="float32", always_2d=True)
            mono = convertirSenalAMono(audio)
            frecuenciaBase = int(freq) if frecuenciaBase is None else frecuenciaBase
            mono = remuestrearAudioPolifasico(mono, freq, frecuenciaBase)
            if segmentos:
                segmentos.append(np.zeros(int(0.20 * frecuenciaBase), dtype=np.float32))
            segmentos.append(mono)

        rutaHablante = carpetaCaso / f"hablante_{hablante}.wav"
        sf.write(str(rutaHablante), np.clip(np.concatenate(segmentos), -1.0, 1.0), frecuenciaBase, subtype="PCM_24")
        casos.append({
            "idCaso": idCaso,
            "hablanteElegido": hablante,
            "cantanteElegido": cantante,
            "cancion": str(filaCanto["cancion"]),
            "archivoCanto": str(filaCanto["archivo"]),
            "rutaHablanteWav": rutaHablante,
            "rutaCancionWav": rutaCancion,
        })

    print(f"Lote sintéticos: preparados {len(casos)} casos en {carpetaLote}")
    print(f"Entradas: Modo=sinteticos | Casos={len(casos)} | PrimerCaso={casos[0]['hablanteElegido']} <- {casos[0]['cantanteElegido']}")
    return casos


def asegurarFfmpegEnEntorno(carpetaModelos):
    """Prepara un entorno con ffmpeg en PATH usando el sistema o imageio-ffmpeg."""
    entorno = {**os.environ, "PYTHONIOENCODING": "utf-8", "PYTHONUTF8": "1"}
    if shutil.which("ffmpeg"):
        return entorno
    import imageio_ffmpeg

    rutaOrigen = Path(imageio_ffmpeg.get_ffmpeg_exe())
    carpetaBin = Path(carpetaModelos).resolve() / "_ffmpeg"
    carpetaBin.mkdir(parents=True, exist_ok=True)
    rutaBin = carpetaBin / ("ffmpeg.exe" if os.name == "nt" else "ffmpeg")
    if not rutaBin.is_file():
        shutil.copy2(rutaOrigen, rutaBin)
    entorno["PATH"] = f"{carpetaBin}{os.pathsep}{entorno.get('PATH', '')}"
    print(f"FFmpeg portable preparado desde imageio-ffmpeg: {rutaBin}")
    return entorno


def separarCantanteConBsRoformer(rutaCancion, carpetaSalida, carpetaModelos, nombreModelo):
    """Separa voz del cantante e instrumental mediante BS-RoFormer alineando su duracion."""
    carpetaSalida = Path(carpetaSalida)
    carpetaSalida.mkdir(parents=True, exist_ok=True)
    rutaCantante = carpetaSalida / "cantante.wav"
    rutaInstrumental = carpetaSalida / "instrumental.wav"
    rutaFirma = carpetaSalida / "origen_separacion.txt"
    firmaActual = f"{Path(rutaCancion).resolve()}|{Path(rutaCancion).stat().st_size}"

    if rutaCantante.is_file() and rutaInstrumental.is_file() and rutaFirma.is_file() and rutaFirma.read_text(encoding="utf-8").strip() == firmaActual:
        frecuenciaDisco = int(sf.info(str(rutaCantante)).samplerate)
        print(f"Separación: pistas reutilizadas desde disco ({frecuenciaDisco} Hz): {carpetaSalida.name}")
        return {"motorUsado": "pistas_en_disco", "rutaCantante": rutaCantante, "rutaInstrumental": rutaInstrumental}

    carpetaTemporal = carpetaSalida / "_tmp_bs_roformer"
    shutil.rmtree(carpetaTemporal, ignore_errors=True)
    carpetaTemporal.mkdir(parents=True, exist_ok=True)
    Path(carpetaModelos).mkdir(parents=True, exist_ok=True)

    comando = [
        sys.executable, "-c", "from audio_separator.utils.cli import main; main()",
        "--model_filename", str(nombreModelo),
        "--model_file_dir", str(Path(carpetaModelos).resolve()),
        "--output_dir", str(carpetaTemporal.resolve()),
        "--output_format", "WAV",
        "--use_soundfile",
        str(Path(rutaCancion).resolve()),
    ]
    print(f"Ejecutando BS-RoFormer sobre {Path(rutaCancion).name}...")
    res = subprocess.run(comando, capture_output=True, text=True, encoding="utf-8", errors="replace", env=asegurarFfmpegEnEntorno(carpetaModelos))
    if res.returncode != 0:
        raise RuntimeError(f"audio-separator falló ({res.returncode}):\n{(res.stderr or res.stdout)[-1200:]}")

    rutaVocalBruta = rutaInstBruta = None
    for archivo in sorted(carpetaTemporal.glob("*.wav")):
        nombre = archivo.name.lower()
        if any(k in nombre for k in ("instrumental", "no_vocal", "accompaniment")):
            rutaInstBruta = archivo
        elif "vocal" in nombre:
            rutaVocalBruta = archivo
    if rutaVocalBruta is None or rutaInstBruta is None:
        raise RuntimeError(f"BS-RoFormer no generó ambas pistas en {carpetaTemporal}.")

    cantanteAudio, freqC = sf.read(str(rutaVocalBruta), dtype="float32", always_2d=True)
    instAudio, freqI = sf.read(str(rutaInstBruta), dtype="float32", always_2d=True)
    instAudio = remuestrearAudioPolifasico(instAudio, freqI, freqC)
    longitud = min(cantanteAudio.shape[0], instAudio.shape[0])

    sf.write(str(rutaCantante), np.clip(cantanteAudio[:longitud], -1.0, 1.0), freqC, subtype="PCM_24")
    sf.write(str(rutaInstrumental), np.clip(instAudio[:longitud], -1.0, 1.0), freqC, subtype="PCM_24")
    rutaFirma.write_text(firmaActual, encoding="utf-8")
    shutil.rmtree(carpetaTemporal, ignore_errors=True)
    print(f"BS-RoFormer completado | Duración={longitud / freqC:.2f}s | Frecuencia={freqC} Hz")
    return {"motorUsado": f"bs_roformer ({nombreModelo})", "rutaCantante": rutaCantante, "rutaInstrumental": rutaInstrumental}


def detectarActividadVocalSilero(senal16k, frecuenciaAnalisis=16000, umbral=0.5):
    """Detecta intervalos activos de voz en segundos usando Silero VAD con respaldo librosa."""
    global _modeloSileroCache

#    umbral = float(0) #NO BORRAR. Es para pruebas.

    try:
        from silero_vad import get_speech_timestamps, load_silero_vad

        if _modeloSileroCache is None:
            _modeloSileroCache = load_silero_vad()
        marcas = get_speech_timestamps(
            torch.from_numpy(np.asarray(senal16k, dtype=np.float32)),
            _modeloSileroCache,
            sampling_rate=int(frecuenciaAnalisis),
            threshold=umbral,
            min_silence_duration_ms=250,
            speech_pad_ms=80,
            return_seconds=True,
        )
        return [(float(m["start"]), float(m["end"])) for m in marcas], "silero-vad"
    except Exception as errorVad:
        print(f"Silero VAD falló ({errorVad}); usando respaldo librosa.")
        intervalos = librosa.effects.split(senal16k, top_db=30)
        return [(float(ini / frecuenciaAnalisis), float(fin / frecuenciaAnalisis)) for ini, fin in intervalos], "librosa_respaldo"


def recortarAudioConIntervalos(senalAudio, frecuenciaMuestreo, intervalosSegundos):
    """Concatena los fragmentos activos definidos por intervalos (inicio, fin) en segundos."""
    fragmentos = [
        senalAudio[max(0, int(round(ini * frecuenciaMuestreo))) : min(len(senalAudio), int(round(fin * frecuenciaMuestreo)))]
        for ini, fin in intervalosSegundos
        if int(round(fin * frecuenciaMuestreo)) > int(round(ini * frecuenciaMuestreo))
    ]
    return np.concatenate(fragmentos).astype(np.float32) if fragmentos else np.asarray(senalAudio, dtype=np.float32).copy()


def preprocesarAudioHablante(rutaHablante, carpetaSalida, frecuenciaAnalisis=16000, frecuenciaSalida=48000):
    """Normaliza la voz del hablante, aplica Silero VAD y exporta versiones a 16 kHz y 48 kHz."""
    carpetaSalida = Path(carpetaSalida)
    carpetaSalida.mkdir(parents=True, exist_ok=True)
    senalBruta, freqOrig = sf.read(str(rutaHablante), dtype="float32", always_2d=True)
    senalMono = convertirSenalAMono(senalBruta)
    normalizada = normalizarAmplitudPico(senalMono - float(np.mean(senalMono)), picoObjetivoDb=-1.0)

    #Detectar clipping
    if np.max(np.abs(normalizada)) >= 0.99:
        print("!"*80)
        print(f"El audio del hablante {Path(rutaHablante).name} tiene clipping (pico >= 0 dBFS) en {len(normalizada) / freqOrig:.2f}s. Se recomienda grabar con menor ganancia.")
        print("!"*80)

    senal16kPre = remuestrearAudioPolifasico(normalizada, freqOrig, frecuenciaAnalisis)
    senalAltaPre = remuestrearAudioPolifasico(normalizada, freqOrig, frecuenciaSalida)
    intervalos, metodoVad = detectarActividadVocalSilero(senal16kPre, frecuenciaAnalisis)

    senal16kVad = normalizarAmplitudPico(recortarAudioConIntervalos(senal16kPre, frecuenciaAnalisis, intervalos))
    senalAltaVad = normalizarAmplitudPico(recortarAudioConIntervalos(senalAltaPre, frecuenciaSalida, intervalos))

    ruta16k = carpetaSalida / f"hablante_{frecuenciaAnalisis // 1000}k_vad.wav"
    rutaAlta = carpetaSalida / f"hablante_{frecuenciaSalida // 1000}k_vad.wav"
    sf.write(str(ruta16k), senal16kVad, frecuenciaAnalisis, subtype="PCM_16")
    sf.write(str(rutaAlta), senalAltaVad, frecuenciaSalida, subtype="PCM_24")

    print(f"Hablante {Path(rutaHablante).name} | Original={len(senalMono) / freqOrig:.2f}s -> VAD={len(senal16kVad) / frecuenciaAnalisis:.2f}s ({len(intervalos)} segmentos, {metodoVad})")
    return {
        "rutaHablante16kVad": ruta16k,
        "rutaHablanteAltaVad": rutaAlta,
        "intervalosVadSegundos": intervalos,
        "metodoVadUsado": metodoVad,
        "duracionOriginalSegundos": float(len(senalMono) / freqOrig),
        "duracionVadSegundos": float(len(senal16kVad) / frecuenciaAnalisis),
    }


def acondicionarPistasCancion(rutaCantante, rutaInstrumental, carpetaSalida, frecuenciaAnalisis=16000, frecuenciaSalida=48000):
    """Sincroniza y exporta cantante (16 kHz y 48 kHz) e instrumental (48 kHz)."""
    carpetaSalida = Path(carpetaSalida)
    carpetaSalida.mkdir(parents=True, exist_ok=True)
    cantBruto, freqC = sf.read(str(rutaCantante), dtype="float32", always_2d=True)
    cantMono = convertirSenalAMono(cantBruto)
    cantNorm = normalizarAmplitudPico(cantMono - float(np.mean(cantMono)))
    cant16k = remuestrearAudioPolifasico(cantNorm, freqC, frecuenciaAnalisis)
    cantAlta = remuestrearAudioPolifasico(cantNorm, freqC, frecuenciaSalida)

    instBruto, freqI = sf.read(str(rutaInstrumental), dtype="float32", always_2d=True)
    instAlta = remuestrearAudioPolifasico(instBruto, freqI, frecuenciaSalida)
    longitud = min(len(cantAlta), instAlta.shape[0])
    cantAlta, instAlta = cantAlta[:longitud], instAlta[:longitud]
    intervalosCanto, _ = detectarActividadVocalSilero(cant16k, frecuenciaAnalisis)

    rutaCant16k = carpetaSalida / f"cantante_{frecuenciaAnalisis // 1000}k.wav"
    rutaCantAlta = carpetaSalida / f"cantante_{frecuenciaSalida // 1000}k.wav"
    rutaInstAlta = carpetaSalida / f"instrumental_{frecuenciaSalida // 1000}k.wav"
    sf.write(str(rutaCant16k), cant16k, frecuenciaAnalisis, subtype="PCM_16")
    sf.write(str(rutaCantAlta), cantAlta, frecuenciaSalida, subtype="PCM_24")
    sf.write(str(rutaInstAlta), instAlta, frecuenciaSalida, subtype="PCM_24")

    print(f"Pistas sincronizadas: duración={longitud / frecuenciaSalida:.2f}s | Canales instrumental={instAlta.shape[1]}")
    return {
        "rutaCantante16k": rutaCant16k,
        "rutaCantanteAlta": rutaCantAlta,
        "rutaInstrumentalAlta": rutaInstAlta,
        "intervalosCantoSegundos": intervalosCanto,
        "duracionSincronizadaSegundos": float(longitud / frecuenciaSalida),
    }


def ejecutarModulo1(rutas, configuracion):
    """Resuelve entradas, separa pistas con BS-RoFormer y preprocesa todos los casos en memoria."""
    modo = str(configuracion["modoPrueba"]).strip().lower()
    freqAnalisis, freqSalida = int(configuracion["frecuenciaAnalisis"]), int(configuracion["frecuenciaSalida"])
    khzSalida = freqSalida // 1000

    if modo == "sinteticos":
        descargarGtsingerEspanol(rutas["gtsinger"])
        inventario = construirInventarioGtsinger(rutas["gtsinger"])
        casosBase = seleccionarCasosSinteticos(inventario, rutas["modulo1"] / "preprocesado", configuracion["cantidadAudiosSinteticos"], configuracion["semilla"])
        reutilizar = not bool(configuracion["reconvertirSinteticos"])
    else:
        rutaHablante = Path(configuracion["rutaHablantePersonalizado"])
        rutaCancion = Path(configuracion["rutaCancionPersonalizada"])
        for ruta in (rutaHablante, rutaCancion):
            if not ruta.is_file():
                raise FileNotFoundError(f"No se encontró el archivo de audio: {ruta}")
            sf.info(str(ruta))
        print(f"Entradas: Modo=personalizado | Hablante={rutaHablante.name} | Canción={rutaCancion.name}")
        casosBase = [{
            "idCaso": "personalizado",
            "hablanteElegido": rutaHablante.stem,
            "cantanteElegido": rutaCancion.stem,
            "cancion": rutaCancion.stem,
            "archivoCanto": rutaCancion.name,
            "rutaHablanteWav": rutaHablante,
            "rutaCancionWav": rutaCancion,
        }]
        reutilizar = False

    casosProcesados = []
    for idx, caso in enumerate(casosBase, start=1):
        carpetaBase = (rutas["modulo1"] / "sinteticos" / caso["idCaso"]) if modo == "sinteticos" else rutas["modulo1"]
        carpetaSep, carpetaPre = carpetaBase / "separacion", carpetaBase / "preprocesado"
        rutasEsperadas = (
            carpetaPre / "cantante_16k.wav",
            carpetaPre / f"cantante_{khzSalida}k.wav",
            carpetaPre / f"instrumental_{khzSalida}k.wav",
        )
        firmaCancion = f"{Path(caso['rutaCancionWav']).resolve()}|{Path(caso['rutaCancionWav']).stat().st_size}"
        rutaFirmaSep = carpetaSep / "origen_separacion.txt"
        firmaSepCoincide = rutaFirmaSep.is_file() and rutaFirmaSep.read_text(encoding="utf-8").strip() == firmaCancion
        if reutilizar and firmaSepCoincide and all(r.is_file() for r in rutasEsperadas):
            cant16k, _ = sf.read(str(rutasEsperadas[0]), dtype="float32")
            intervalosCanto, _ = detectarActividadVocalSilero(convertirSenalAMono(cant16k), freqAnalisis)
            resPistas = {
                "rutaCantante16k": rutasEsperadas[0],
                "rutaCantanteAlta": rutasEsperadas[1],
                "rutaInstrumentalAlta": rutasEsperadas[2],
                "intervalosCantoSegundos": intervalosCanto,
                "duracionSincronizadaSegundos": float(sf.info(str(rutasEsperadas[1])).duration),
            }
            motor = "archivo_en_disco"
        else:
            resSep = separarCantanteConBsRoformer(caso["rutaCancionWav"], carpetaSep, rutas["modelosSeparacion"], configuracion["modeloSeparacionBsRoformer"])
            resPistas = acondicionarPistasCancion(resSep["rutaCantante"], resSep["rutaInstrumental"], carpetaPre, freqAnalisis, freqSalida)
            motor = resSep["motorUsado"]

        resHab = preprocesarAudioHablante(caso["rutaHablanteWav"], carpetaPre, freqAnalisis, freqSalida)
        caso["modulo1"] = {"motorSeparacion": motor, **resPistas, **resHab}
        casosProcesados.append(caso)
        print(f"Módulo 1 [{idx:02d}/{len(casosBase)}] {caso['idCaso']}: {caso['hablanteElegido']} <- {caso['cantanteElegido']} OK")

    return casosProcesados

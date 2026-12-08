import math
import os
import shutil
import subprocess
import sys
from pathlib import Path

import joblib
import librosa
import numpy as np
import pandas as pd
import soundfile as sf
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy.signal import freqz, resample_poly

########################################################################################
"""

                                        MODULO 1

"""
########################################################################################


class Modulo1:

    CARPETA_ESPANOL = "Spanish"
    MARCA_HABLA = "Paired_Speech_Group"
    MARCA_CONTROL = "Control_Group"

    def __init__(self):
        self.modeloSilero = None

    @staticmethod
    def convertirSenalAMono(senalAudio):
        arreglo = np.asarray(senalAudio, dtype=np.float32)
        return np.mean(arreglo, axis=1, dtype=np.float32) if arreglo.ndim == 2 else arreglo

    @staticmethod
    def construirFirmaArchivo(rutaArchivo):
        ruta = Path(rutaArchivo).resolve()
        return f"{ruta}|{ruta.stat().st_size}"

    @staticmethod
    def normalizarAmplitudPico(senalAudio, picoObjetivoDb=-1.0):
        arreglo = np.asarray(senalAudio, dtype=np.float32)
        picoActual = float(np.max(np.abs(arreglo)))
        if picoActual == 0.0:
            return arreglo.copy()
        return (arreglo * float(10.0 ** (picoObjetivoDb / 20.0)) / picoActual).astype(np.float32)

    @staticmethod
    def remuestrearAudioPolifasico(senalAudio, frecuenciaOrigen, frecuenciaDestino):
        arreglo = np.asarray(senalAudio, dtype=np.float32)
        if int(frecuenciaOrigen) == int(frecuenciaDestino):
            return arreglo.copy()
        divisor = math.gcd(int(frecuenciaDestino), int(frecuenciaOrigen))
        remuestreada = resample_poly(arreglo, up=int(frecuenciaDestino) // divisor, down=int(frecuenciaOrigen) // divisor, axis=0)
        return np.clip(remuestreada, -1.0, 1.0).astype(np.float32)

    @staticmethod
    def cargarAudioMono16k(rutaAudio, frecuenciaAnalisis=16000):
        senalAudio, frecuenciaOriginal = sf.read(str(rutaAudio), dtype="float32", always_2d=True)
        senalMono = Modulo1.remuestrearAudioPolifasico(Modulo1.convertirSenalAMono(senalAudio), frecuenciaOriginal, frecuenciaAnalisis)
        senalRecortada, _ = librosa.effects.trim(senalMono, top_db=25)
        return senalRecortada if len(senalRecortada) >= int(0.4 * frecuenciaAnalisis) else senalMono

    def descargarGtsingerEspanol(self, carpetaDestino, listaCantantes=("ES-Bass-1", "ES-Soprano-1"), maximoPorGrupo=15):
        from huggingface_hub import HfApi, hf_hub_download

        carpetaRaiz = Path(carpetaDestino)
        carpetaRaiz.mkdir(parents=True, exist_ok=True)
        disponibles = True
        for cantante in listaCantantes:
            carpetaCantante = carpetaRaiz / self.CARPETA_ESPANOL / cantante
            rutasLocales = [r.as_posix() for r in carpetaCantante.rglob("*.wav")] if carpetaCantante.is_dir() else []
            habla = sum(1 for r in rutasLocales if f"/{self.MARCA_HABLA}/" in r)
            control = sum(1 for r in rutasLocales if f"/{self.MARCA_CONTROL}/" in r)
            if habla < maximoPorGrupo or control < maximoPorGrupo:
                disponibles = False
                break
        if disponibles:
            print(f"GTSinger en español ya disponible en disco para {list(listaCantantes)}.")
            return carpetaRaiz

        archivosRemotos = HfApi().list_repo_files(repo_id="GTSinger/GTSinger", repo_type="dataset")
        descargar = []
        for cantante in listaCantantes:
            prefijo = f"{self.CARPETA_ESPANOL}/{cantante}/"
            rutas = sorted(r for r in archivosRemotos if r.startswith(prefijo) and r.lower().endswith(".wav"))
            descargar.extend([r for r in rutas if f"/{self.MARCA_HABLA}/" in r][:maximoPorGrupo])
            descargar.extend([r for r in rutas if f"/{self.MARCA_CONTROL}/" in r][:maximoPorGrupo])

        print(f"Descargando {len(descargar)} archivos WAV de GTSinger...")
        for rutaRemota in descargar:
            if not (carpetaRaiz / rutaRemota).is_file():
                hf_hub_download(repo_id="GTSinger/GTSinger", repo_type="dataset", filename=rutaRemota, local_dir=str(carpetaRaiz))
        return carpetaRaiz

    def construirInventarioGtsinger(self, carpetaGtsinger):
        carpetaEspanol = Path(carpetaGtsinger) / self.CARPETA_ESPANOL
        if not carpetaEspanol.is_dir():
            raise FileNotFoundError(f"No existe la carpeta de GTSinger en español: {carpetaEspanol}")

        registros = []
        for archivoWav in sorted(carpetaEspanol.rglob("*.wav")):
            partes = archivoWav.relative_to(carpetaEspanol).parts
            grupo = partes[3] if len(partes) > 3 else "desconocido"
            modalidad = "habla" if self.MARCA_HABLA.lower() in grupo.lower() else "canto"
            registros.append({"cantante": partes[0], "cancion": partes[2] if len(partes) > 2 else "desconocida", "modalidad": modalidad, "archivo": archivoWav.name, "ruta": str(archivoWav)})
        tabla = pd.DataFrame(registros)
        rutaCsv = Path(carpetaGtsinger) / "inventario_gtsinger.csv"
        tabla.to_csv(rutaCsv, index=False)
        print(f"Inventario GTSinger: Total WAV={len(tabla)} | CSV={rutaCsv}")
        return tabla

    def seleccionarCasosSinteticos(self, tablaInventario, carpetaSalida, cantidadAudios=10, semilla=42):
        personas = sorted(tablaInventario["cantante"].unique().tolist())
        if len(personas) < 2:
            raise ValueError("Se requieren al menos 2 cantantes en GTSinger para cruzar hablante y cantante.")
        paresPosibles = [(h, c) for h in personas for c in personas if h != c]
        generador = np.random.default_rng(int(semilla))

        hablaPorPersona, cantoPorPersona = {}, {}
        for persona in personas:
            dePersona = tablaInventario[tablaInventario["cantante"] == persona]
            dfH = dePersona[dePersona["modalidad"] == "habla"].sort_values(["cancion", "archivo"]).reset_index(drop=True)
            dfC = dePersona[dePersona["modalidad"] == "canto"].sort_values(["cancion", "archivo"]).reset_index(drop=True)
            if dfH.empty or dfC.empty:
                raise ValueError(f"Faltan grabaciones de habla o canto en GTSinger para {persona}.")
            hablaPorPersona[persona] = dfH.iloc[generador.permutation(len(dfH))].reset_index(drop=True)
            cantoPorPersona[persona] = dfC.iloc[generador.permutation(len(dfC))].reset_index(drop=True)

        indiceH, indiceC = {p: 0 for p in personas}, {p: 0 for p in personas}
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

            segmentos, frecuenciaBase = [], None
            for _ in range(2):
                filaHabla = hablaPorPersona[hablante].iloc[indiceH[hablante] % len(hablaPorPersona[hablante])]
                indiceH[hablante] += 1
                audio, freq = sf.read(str(filaHabla["ruta"]), dtype="float32", always_2d=True)
                frecuenciaBase = int(freq) if frecuenciaBase is None else frecuenciaBase
                mono = self.remuestrearAudioPolifasico(self.convertirSenalAMono(audio), freq, frecuenciaBase)
                if segmentos:
                    segmentos.append(np.zeros(int(0.20 * frecuenciaBase), dtype=np.float32))
                segmentos.append(mono)

            rutaHablante = carpetaCaso / f"hablante_{hablante}.wav"
            sf.write(str(rutaHablante), np.clip(np.concatenate(segmentos), -1.0, 1.0), frecuenciaBase, subtype="PCM_24")
            casos.append({
                "idCaso": idCaso, "hablanteElegido": hablante, "cantanteElegido": cantante,
                "cancion": str(filaCanto["cancion"]), "archivoCanto": str(filaCanto["archivo"]),
                "rutaHablanteWav": rutaHablante, "rutaCancionWav": Path(filaCanto["ruta"]),
            })

        print(f"Lote sintéticos: preparados {len(casos)} casos en {carpetaLote}")
        print(f"Entradas: Modo=sinteticos | Casos={len(casos)} | PrimerCaso={casos[0]['hablanteElegido']} <- {casos[0]['cantanteElegido']}")
        return casos

    def asegurarFfmpegEnEntorno(self, carpetaModelos):
        entorno = {**os.environ, "PYTHONIOENCODING": "utf-8", "PYTHONUTF8": "1"}
        if shutil.which("ffmpeg"):
            return entorno
        import imageio_ffmpeg

        carpetaBin = Path(carpetaModelos).resolve() / "_ffmpeg"
        carpetaBin.mkdir(parents=True, exist_ok=True)
        rutaBin = carpetaBin / ("ffmpeg.exe" if os.name == "nt" else "ffmpeg")
        if not rutaBin.is_file():
            shutil.copy2(imageio_ffmpeg.get_ffmpeg_exe(), rutaBin)
        entorno["PATH"] = f"{carpetaBin}{os.pathsep}{entorno.get('PATH', '')}"
        print(f"FFmpeg portable preparado desde imageio-ffmpeg: {rutaBin}")
        return entorno

    def detectarActividadVocalSilero(self, senal16k, frecuenciaAnalisis=16000, umbral=0.5):

#        umbral = float(0) #NO BORRAR. Es para pruebas.

        try:
            from silero_vad import get_speech_timestamps, load_silero_vad

            if self.modeloSilero is None:
                self.modeloSilero = load_silero_vad()
            tensor = torch.from_numpy(np.asarray(senal16k, dtype=np.float32))
            marcas = get_speech_timestamps(tensor, self.modeloSilero, sampling_rate=int(frecuenciaAnalisis), threshold=umbral, min_silence_duration_ms=250, speech_pad_ms=80, return_seconds=True)
            return [(float(m["start"]), float(m["end"])) for m in marcas], "silero-vad"
        except Exception as errorVad:
            print(f"Silero VAD falló ({errorVad}); usando respaldo librosa.")
            intervalos = librosa.effects.split(senal16k, top_db=30)
            return [(float(ini / frecuenciaAnalisis), float(fin / frecuenciaAnalisis)) for ini, fin in intervalos], "librosa_respaldo"

    def recortarAudioConIntervalos(self, senalAudio, frecuenciaMuestreo, intervalosSegundos):
        totalMuestras, fragmentos = len(senalAudio), []
        for ini, fin in intervalosSegundos:
            inicio = max(0, int(round(ini * frecuenciaMuestreo)))
            limite = min(totalMuestras, int(round(fin * frecuenciaMuestreo)))
            if limite > inicio:
                fragmentos.append(senalAudio[inicio:limite])
        return np.concatenate(fragmentos).astype(np.float32) if fragmentos else np.asarray(senalAudio, dtype=np.float32).copy()

    def separarYAcondicionarCancion(self, rutaCancion, carpetaSep, carpetaPre, carpetaModelos, nombreModelo, frecuenciaAnalisis=16000, frecuenciaSalida=48000, reutilizar=True):
        carpetaSep, carpetaPre = Path(carpetaSep), Path(carpetaPre)
        carpetaSep.mkdir(parents=True, exist_ok=True)
        carpetaPre.mkdir(parents=True, exist_ok=True)
        rutaCant16k = carpetaPre / f"cantante_{frecuenciaAnalisis // 1000}k.wav"
        rutaCantAlta = carpetaPre / f"cantante_{frecuenciaSalida // 1000}k.wav"
        rutaInstAlta = carpetaPre / f"instrumental_{frecuenciaSalida // 1000}k.wav"
        rutaFirma = carpetaSep / "origen_separacion.txt"
        firmaActual = self.construirFirmaArchivo(rutaCancion)

        if reutilizar and rutaFirma.is_file() and rutaFirma.read_text(encoding="utf-8").strip() == firmaActual and all(r.is_file() for r in (rutaCant16k, rutaCantAlta, rutaInstAlta)):
            cant16k, _ = sf.read(str(rutaCant16k), dtype="float32")
            intervalosCanto, _ = self.detectarActividadVocalSilero(self.convertirSenalAMono(cant16k), frecuenciaAnalisis)
            print(f"Separación: pistas reutilizadas desde disco ({frecuenciaSalida} Hz): {carpetaSep.parent.name}")
            return {"motorSeparacion": "archivo_en_disco", "rutaCantante16k": rutaCant16k, "rutaCantanteAlta": rutaCantAlta, "rutaInstrumentalAlta": rutaInstAlta, "intervalosCantoSegundos": intervalosCanto}

        carpetaTemporal = carpetaSep / "_tmp_bs_roformer"
        shutil.rmtree(carpetaTemporal, ignore_errors=True)
        carpetaTemporal.mkdir(parents=True, exist_ok=True)
        Path(carpetaModelos).mkdir(parents=True, exist_ok=True)

        comando = [
            sys.executable, "-c", "from audio_separator.utils.cli import main; main()",
            "--model_filename", str(nombreModelo), "--model_file_dir", str(Path(carpetaModelos).resolve()),
            "--output_dir", str(carpetaTemporal.resolve()), "--output_format", "WAV", "--use_soundfile", str(Path(rutaCancion).resolve()),
        ]
        print(f"Ejecutando BS-RoFormer sobre {Path(rutaCancion).name}...")
        res = subprocess.run(comando, capture_output=True, text=True, encoding="utf-8", errors="replace", env=self.asegurarFfmpegEnEntorno(carpetaModelos))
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

        cantBruto, freqC = sf.read(str(rutaVocalBruta), dtype="float32", always_2d=True)
        instBruto, freqI = sf.read(str(rutaInstBruta), dtype="float32", always_2d=True)
        shutil.rmtree(carpetaTemporal, ignore_errors=True)

        cantMono = self.convertirSenalAMono(cantBruto)
        cantNorm = self.normalizarAmplitudPico(cantMono - float(np.mean(cantMono)))
        cant16k = self.remuestrearAudioPolifasico(cantNorm, freqC, frecuenciaAnalisis)
        cantAlta = self.remuestrearAudioPolifasico(cantNorm, freqC, frecuenciaSalida)
        instAlta = self.remuestrearAudioPolifasico(instBruto, freqI, frecuenciaSalida)

        longitud = min(len(cantAlta), instAlta.shape[0])
        if longitud < int(0.25 * frecuenciaSalida):
            raise ValueError("La canción separada es demasiado corta (< 0.25 s) para perfilar y convertir.")
        cantAlta, instAlta = cantAlta[:longitud], instAlta[:longitud]
        intervalosCanto, _ = self.detectarActividadVocalSilero(cant16k, frecuenciaAnalisis)

        sf.write(str(rutaCant16k), cant16k, frecuenciaAnalisis, subtype="PCM_16")
        sf.write(str(rutaCantAlta), cantAlta, frecuenciaSalida, subtype="PCM_24")
        sf.write(str(rutaInstAlta), instAlta, frecuenciaSalida, subtype="PCM_24")
        rutaFirma.write_text(firmaActual, encoding="utf-8")

        print(f"BS-RoFormer completado | Duración={longitud / frecuenciaSalida:.2f}s | Frecuencia={freqC} Hz")
        print(f"Pistas sincronizadas: duración={longitud / frecuenciaSalida:.2f}s | Canales instrumental={instAlta.shape[1]}")
        return {"motorSeparacion": f"bs_roformer ({nombreModelo})", "rutaCantante16k": rutaCant16k, "rutaCantanteAlta": rutaCantAlta, "rutaInstrumentalAlta": rutaInstAlta, "intervalosCantoSegundos": intervalosCanto}

    def preprocesarAudioHablante(self, rutaHablante, carpetaSalida, frecuenciaAnalisis=16000, frecuenciaSalida=48000):
        carpetaSalida = Path(carpetaSalida)
        carpetaSalida.mkdir(parents=True, exist_ok=True)
        senalBruta, freqOrig = sf.read(str(rutaHablante), dtype="float32", always_2d=True)

        if float(np.max(np.abs(senalBruta))) >= 0.99:
            print("!" * 80)
            print(f"El audio del hablante {Path(rutaHablante).name} tiene clipping (pico >= 0 dBFS) en {len(senalBruta) / freqOrig:.2f}s.")
            print("!" * 80)

        senalMono = self.convertirSenalAMono(senalBruta)
        normalizada = self.normalizarAmplitudPico(senalMono - float(np.mean(senalMono)), picoObjetivoDb=-1.0)
        senal16kPre = self.remuestrearAudioPolifasico(normalizada, freqOrig, frecuenciaAnalisis)
        senalAltaPre = self.remuestrearAudioPolifasico(normalizada, freqOrig, frecuenciaSalida)
        intervalos, metodoVad = self.detectarActividadVocalSilero(senal16kPre, frecuenciaAnalisis)

        senal16kVad = self.normalizarAmplitudPico(self.recortarAudioConIntervalos(senal16kPre, frecuenciaAnalisis, intervalos))
        if len(senal16kVad) < int(0.25 * frecuenciaAnalisis):
            raise ValueError(f"El audio de voz '{Path(rutaHablante).name}' es demasiado corto tras VAD (< 0.25 s).")
        senalAltaVad = self.normalizarAmplitudPico(self.recortarAudioConIntervalos(senalAltaPre, frecuenciaSalida, intervalos))

        ruta16k = carpetaSalida / f"hablante_{frecuenciaAnalisis // 1000}k_vad.wav"
        rutaAlta = carpetaSalida / f"hablante_{frecuenciaSalida // 1000}k_vad.wav"
        sf.write(str(ruta16k), senal16kVad, frecuenciaAnalisis, subtype="PCM_16")
        sf.write(str(rutaAlta), senalAltaVad, frecuenciaSalida, subtype="PCM_24")

        print(f"Hablante {Path(rutaHablante).name} | Original={len(senalMono) / freqOrig:.2f}s -> VAD={len(senal16kVad) / frecuenciaAnalisis:.2f}s ({len(intervalos)} segmentos, {metodoVad})")
        return {"rutaHablante16kVad": ruta16k, "rutaHablanteAltaVad": rutaAlta, "intervalosVadSegundos": intervalos, "metodoVadUsado": metodoVad}

    def ejecutar(self, rutas, configuracion):
        modo = str(configuracion["modoPrueba"]).strip().lower()
        freqAnalisis, freqSalida = int(configuracion["frecuenciaAnalisis"]), int(configuracion["frecuenciaSalida"])

        if modo == "sinteticos":
            self.descargarGtsingerEspanol(rutas["gtsinger"])
            inventario = self.construirInventarioGtsinger(rutas["gtsinger"])
            casosBase = self.seleccionarCasosSinteticos(inventario, rutas["modulo1"] / "preprocesado", configuracion["cantidadAudiosSinteticos"], configuracion["semilla"])
            reutilizar = not bool(configuracion["reconvertirSinteticos"])
        else:
            rutaHablante, rutaCancion = Path(configuracion["rutaHablantePersonalizado"]), Path(configuracion["rutaCancionPersonalizada"])
            for ruta in (rutaHablante, rutaCancion):
                if not ruta.is_file():
                    raise FileNotFoundError(f"No se encontró el archivo de audio: {ruta}")
                sf.info(str(ruta))
            print(f"Entradas: Modo=personalizado | Hablante={rutaHablante.name} | Canción={rutaCancion.name}")
            casosBase = [{"idCaso": "personalizado", "hablanteElegido": rutaHablante.stem, "cantanteElegido": rutaCancion.stem, "cancion": rutaCancion.stem, "archivoCanto": rutaCancion.name, "rutaHablanteWav": rutaHablante, "rutaCancionWav": rutaCancion}]
            reutilizar = True

        for idx, caso in enumerate(casosBase, start=1):
            carpetaBase = (rutas["modulo1"] / "sinteticos" / caso["idCaso"]) if modo == "sinteticos" else rutas["modulo1"]
            resPistas = self.separarYAcondicionarCancion(caso["rutaCancionWav"], carpetaBase / "separacion", carpetaBase / "preprocesado", rutas["modelosSeparacion"], configuracion["modeloSeparacionBsRoformer"], freqAnalisis, freqSalida, reutilizar)
            resHab = self.preprocesarAudioHablante(caso["rutaHablanteWav"], carpetaBase / "preprocesado", freqAnalisis, freqSalida)
            caso["modulo1"] = {**resPistas, **resHab}
            print(f"Módulo 1 [{idx:02d}/{len(casosBase)}] {caso['idCaso']}: {caso['hablanteElegido']} <- {caso['cantanteElegido']} OK")

        return casosBase


########################################################################################
"""

                                        MODULO 2

"""
########################################################################################


class Modulo2:

    UMBRAL_ZCR_SONORO = 0.20

    @staticmethod
    def extraerCaracteristicasEspectrales(rutaAudio, frecuenciaEsperada=16000, alfaPreenfasis=0.97, tamanoFft=512, numeroBandasMel=40, cantidadMfcc=20):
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
        return {"frecuencia": int(frecuencia), "longitudSalto": longitudSalto, "senal": senalAudio, "senalPreenfasis": senalPreenfasis, "stftDb": stftDb, "logMelDb": logMelDb, "mfcc": matrizMfcc, "zcr": tasaCrucesCero, "zcrMedia": zcrMedia, "umbralZcrSonoro": Modulo2.UMBRAL_ZCR_SONORO}

    def aplicarMascaraTramas(self, tramasValidas, criterio):
        if criterio is None:
            return tramasValidas, 0
        mascara = np.ones(len(tramasValidas), dtype=bool)
        comun = min(len(criterio), len(tramasValidas))
        mascara[:comun] = np.asarray(criterio[:comun], dtype=bool)
        candidatas = tramasValidas & mascara
        if not np.any(candidatas):
            return tramasValidas, 0
        return candidatas, int(np.sum(tramasValidas) - np.sum(candidatas))

    def analizarFormantesLpc(self, senalPreenfasis, frecuenciaMuestreo, ordenLpc=18, mascaraSonora=None, tasaCrucesCero=None, tamanoFft=1024):
        longitudVentana, longitudSalto = int(frecuenciaMuestreo * 0.025), int(frecuenciaMuestreo * 0.010)
        tramas = librosa.util.frame(senalPreenfasis, frame_length=longitudVentana, hop_length=longitudSalto).T
        ventanaHamming = np.hamming(longitudVentana).astype(np.float32)

        rmsPorTrama = np.sqrt(np.mean(tramas ** 2, axis=1))
        tramasValidas = rmsPorTrama >= max(0.2 * float(np.percentile(rmsPorTrama, 90)), 1e-5)
        tramasValidas, _ = self.aplicarMascaraTramas(tramasValidas, mascaraSonora)
        criterioZcr = None if tasaCrucesCero is None else (np.asarray(tasaCrucesCero) <= self.UMBRAL_ZCR_SONORO)
        tramasValidas, descartadasZcr = self.aplicarMascaraTramas(tramasValidas, criterioZcr)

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

    def estimarFrecuenciaFundamentalPyin(self, senalAudio, frecuenciaMuestreo, frecuenciaMinima=50.0, frecuenciaMaxima=500.0):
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

    def calcularDesplazamientoTonal(self, f0MedianaHablante, f0MedianaCantante, limiteSemitonos=12):
        deltaCrudo = float(12.0 * math.log2(float(f0MedianaHablante) / float(f0MedianaCantante)))
        deltaAcotado = int(np.clip(int(round(deltaCrudo)), -limiteSemitonos, limiteSemitonos))
        print(f"Desplazamiento tonal: Hablante={f0MedianaHablante:.1f} Hz | Cantante={f0MedianaCantante:.1f} Hz -> Δs={deltaAcotado:+d} st (crudo={deltaCrudo:+.2f})")
        return {"deltaSemitonos": deltaAcotado}

    def ejecutar(self, casos, configuracion):
        frecuencia = int(configuracion["frecuenciaAnalisis"])
        for caso in casos:
            m1 = caso["modulo1"]
            caractH = self.extraerCaracteristicasEspectrales(m1["rutaHablante16kVad"], frecuenciaEsperada=frecuencia)
            caractC = self.extraerCaracteristicasEspectrales(m1["rutaCantante16k"], frecuenciaEsperada=frecuencia)
            f0H = self.estimarFrecuenciaFundamentalPyin(caractH["senal"], frecuencia, 50.0, 500.0)
            f0C = self.estimarFrecuenciaFundamentalPyin(caractC["senal"], frecuencia, 50.0, 1100.0)
            tono = self.calcularDesplazamientoTonal(f0H["f0MedianaHz"], f0C["f0MedianaHz"], limiteSemitonos=12)
            lpcH = self.analizarFormantesLpc(caractH.pop("senalPreenfasis"), frecuencia, mascaraSonora=f0H["banderaSonora"], tasaCrucesCero=caractH["zcr"])
            lpcC = self.analizarFormantesLpc(caractC.pop("senalPreenfasis"), frecuencia, mascaraSonora=f0C["banderaSonora"], tasaCrucesCero=caractC["zcr"])
            caso["modulo2"] = {"caracteristicasHablante": caractH, "caracteristicasCantante": caractC, "f0Hablante": f0H, "f0Cantante": f0C, "desplazamientoTonal": tono, "lpcHablante": lpcH, "lpcCantante": lpcC}
        print(f"Módulo 2: perfilados {len(casos)} casos.")
        return casos


########################################################################################
"""

                                        MODULO 3

"""
########################################################################################


class Modulo3:

    def prepararRepositorioSeedVc(self, carpetaSeedVc, urlRepositorio="https://github.com/Plachtaa/seed-vc.git"):
        carpetaRaiz = Path(carpetaSeedVc).resolve()
        if not (carpetaRaiz / "inference.py").is_file():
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
        return carpetaRaiz / "inference.py"

    def prepararReferenciaTimbreHablante(self, rutaHablanteVad, rutaDestino, duracionMaximaSegundos=25.0):
        senalAudio, frecuencia = sf.read(str(rutaHablanteVad), dtype="float32", always_2d=True)
        senalMono = Modulo1.convertirSenalAMono(senalAudio)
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
        sf.write(str(rutaDestino), Modulo1.normalizarAmplitudPico(recorte, picoObjetivoDb=-1.0), int(frecuencia), subtype="PCM_24")
        print(f"Referencia timbre: {rutaDestino.name} | Duración={len(recorte) / frecuencia:.2f}s desde t={indiceInicio / frecuencia:.2f}s")
        return rutaDestino

    def calcularSemitonosEfectivos(self, deltaModulo2, cuantizarOctava=True):
        acotado = int(np.clip(int(round(deltaModulo2)), -12, 12))
        return int(np.clip(int(round(acotado / 12.0)) * 12, -12, 12)) if cuantizarOctava else acotado

    def convertirVozConSeedVc(self, carpetaSeedVc, rutaCantante, rutaReferencia, rutaSalida, deltaSemitonos=0, pasosDifusion=30, escalaGuiado=0.7, semilla=42):
        carpetaRaiz, rutaDestino = Path(carpetaSeedVc).resolve(), Path(rutaSalida).resolve()
        rutaDestino.parent.mkdir(parents=True, exist_ok=True)
        carpetaTmp = rutaDestino.parent / "_seed_vc_tmp"
        shutil.rmtree(carpetaTmp, ignore_errors=True)
        carpetaTmp.mkdir(parents=True, exist_ok=True)

        comando = [
            sys.executable, "inference.py",
            "--source", str(Path(rutaCantante).resolve()), "--target", str(Path(rutaReferencia).resolve()),
            "--output", str(carpetaTmp.resolve()), "--diffusion-steps", str(int(pasosDifusion)),
            "--length-adjust", "1.0", "--inference-cfg-rate", f"{float(escalaGuiado):.2f}",
            "--f0-condition", "True", "--auto-f0-adjust", "False",
            "--semi-tone-shift", str(int(deltaSemitonos)), "--fp16", "True" if torch.cuda.is_available() else "False",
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

    def medirRmsActivoDb(self, senalAudio, frecuenciaMuestreo):
        mono = Modulo1.convertirSenalAMono(senalAudio)
        tamBloque = min(len(mono), max(1, int(frecuenciaMuestreo * 0.050)))
        nBloques = max(1, len(mono) // tamBloque)
        potencias = np.mean(np.square(mono[: nBloques * tamBloque].reshape(nBloques, tamBloque), dtype=np.float64), axis=1)
        pico = float(np.max(potencias))
        if pico <= 1e-12:
            return -120.0
        activos = potencias[potencias >= pico * 1e-4]
        rms = float(np.sqrt(np.mean(activos))) if activos.size > 0 else float(np.sqrt(pico))
        return float(20.0 * np.log10(max(rms, 1e-6)))

    def guardarCopiaMono16k(self, senalAudio, frecuenciaOrigen, rutaDestino, frecuenciaAnalisis=16000):
        mono16k = Modulo1.remuestrearAudioPolifasico(Modulo1.convertirSenalAMono(senalAudio), frecuenciaOrigen, frecuenciaAnalisis)
        sf.write(str(rutaDestino), Modulo1.normalizarAmplitudPico(mono16k), int(frecuenciaAnalisis), subtype="PCM_16")

    def mezclarVozConInstrumental(self, rutaVoz, rutaInstrumental, rutaCancionFinal, frecuenciaSalida=48000, rutaCantanteRef=None, picoTechoDb=-1.0):
        vozBruta, freqV = sf.read(str(rutaVoz), dtype="float32", always_2d=True)
        vozMono = Modulo1.remuestrearAudioPolifasico(Modulo1.convertirSenalAMono(vozBruta), freqV, frecuenciaSalida)
        instBruto, freqI = sf.read(str(rutaInstrumental), dtype="float32", always_2d=True)
        instrumental = Modulo1.remuestrearAudioPolifasico(instBruto, freqI, frecuenciaSalida)
        muestras = instrumental.shape[0]
        vozAlineada = np.pad(vozMono, (0, muestras - len(vozMono))) if len(vozMono) < muestras else vozMono[:muestras]

        rmsVoz = self.medirRmsActivoDb(vozAlineada, frecuenciaSalida)
        if rutaCantanteRef is not None and Path(rutaCantanteRef).is_file():
            refAudio, freqRef = sf.read(str(rutaCantanteRef), dtype="float32", always_2d=True)
            rmsObjetivo = self.medirRmsActivoDb(refAudio, freqRef)
        else:
            rmsObjetivo = self.medirRmsActivoDb(instrumental, frecuenciaSalida) + 1.5

        gananciaDb = float(np.clip(rmsObjetivo - rmsVoz, -18.0, 18.0))
        mezcla = (instrumental + (vozAlineada * float(10.0 ** (gananciaDb / 20.0)))[:, None]).astype(np.float32)
        picoMax, techo = float(np.max(np.abs(mezcla))), float(10.0 ** (picoTechoDb / 20.0))
        cancionFinal = (mezcla * (techo / picoMax)).astype(np.float32) if picoMax > techo else mezcla

        rutaCancionFinal = Path(rutaCancionFinal)
        rutaCancionFinal.parent.mkdir(parents=True, exist_ok=True)
        sf.write(str(rutaCancionFinal), cancionFinal, frecuenciaSalida, subtype="PCM_24")
        picoFinalDb = float(20.0 * np.log10(max(float(np.max(np.abs(cancionFinal))), 1e-6)))
        print(f"Mezcla: {rutaCancionFinal.name} | GananciaVoz={gananciaDb:+.2f} dB | PicoFinal={picoFinalDb:.2f} dBFS | Duración={cancionFinal.shape[0] / frecuenciaSalida:.2f}s")
        return cancionFinal

    def ejecutar(self, casos, rutas, configuracion):
        self.prepararRepositorioSeedVc(rutas["seedVc"])
        esSintetico = str(configuracion["modoPrueba"]).strip().lower() == "sinteticos"
        reutilizar = esSintetico and not bool(configuracion["reconvertirSinteticos"])
        freqAnalisis, freqSalida = int(configuracion["frecuenciaAnalisis"]), int(configuracion["frecuenciaSalida"])

        for idx, caso in enumerate(casos, start=1):
            m1, m2 = caso["modulo1"], caso["modulo2"]
            carpeta = (rutas["modulo3"] / "sinteticos" / caso["idCaso"]) if esSintetico else rutas["modulo3"]
            carpeta.mkdir(parents=True, exist_ok=True)
            deltaAplicado = self.calcularSemitonosEfectivos(m2["desplazamientoTonal"]["deltaSemitonos"], configuracion["cuantizarOctava"])

            rutaRef = self.prepararReferenciaTimbreHablante(m1["rutaHablanteAltaVad"], carpeta / "hablante_referencia.wav", configuracion["duracionMaximaReferenciaSegundos"])
            rutaConv, rutaConv16k = carpeta / "hablanteCantando.wav", carpeta / "hablanteCantando_16k.wav"
            rutaFinal, rutaFinal16k = carpeta / "cancionHablanteCantando.wav", carpeta / "cancionHablanteCantando_16k.wav"
            rutaFirmaConv = carpeta / "origen_conversion.txt"
            firmaConv = f"{Modulo1.construirFirmaArchivo(caso['rutaCancionWav'])}|{caso['hablanteElegido']}|{Path(rutaRef).stat().st_size}|{deltaAplicado}"

            if reutilizar and rutaFirmaConv.is_file() and rutaFirmaConv.read_text(encoding="utf-8").strip() == firmaConv and all(r.is_file() for r in (rutaConv, rutaConv16k, rutaFinal, rutaFinal16k)):
                print(f"Módulo 3: reutilizando conversión existente en {carpeta.name}")
            else:
                self.convertirVozConSeedVc(rutas["seedVc"], m1["rutaCantanteAlta"], rutaRef, rutaConv, deltaAplicado, configuracion["pasosDifusionSeedVc"], configuracion["escalaGuiadoSeedVc"], configuracion["semilla"])
                voz, freqConv = sf.read(str(rutaConv), dtype="float32", always_2d=True)
                vozMono = Modulo1.remuestrearAudioPolifasico(Modulo1.convertirSenalAMono(voz), freqConv, freqSalida)
                if int(freqConv) != freqSalida:
                    sf.write(str(rutaConv), vozMono, freqSalida, subtype="PCM_24")
                self.guardarCopiaMono16k(vozMono, freqSalida, rutaConv16k, freqAnalisis)
                cancionFinal = self.mezclarVozConInstrumental(rutaConv, m1["rutaInstrumentalAlta"], rutaFinal, freqSalida, m1["rutaCantanteAlta"])
                self.guardarCopiaMono16k(cancionFinal, freqSalida, rutaFinal16k, freqAnalisis)
                rutaFirmaConv.write_text(firmaConv, encoding="utf-8")

            caso["modulo3"] = {"deltaSemitonosAplicado": deltaAplicado, "rutaHablanteCantando": rutaConv, "rutaHablanteCantando16k": rutaConv16k, "rutaCancionHablanteCantando": rutaFinal, "rutaCancionHablanteCantando16k": rutaFinal16k}
            print(f"Módulo 3 [{idx:02d}/{len(casos)}] {caso['idCaso']} listo (Δs={deltaAplicado:+d} st)")

        return casos


########################################################################################
"""

                                        MODULO 4

"""
########################################################################################


class RedSiamesaVoz(nn.Module):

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


class Modulo4:

    def codificarAudioGmm(self, rutaAudio, paqueteGmm):
        hp, ubm = paqueteGmm["hiperparametros"], paqueteGmm["modeloUbm"]
        freq, nFft = int(hp["frecuenciaAnalisis"]), int(hp["tamanoFft"])
        senal = Modulo1.cargarAudioMono16k(rutaAudio, freq)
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

    def extraerVentanaLogMel(self, senal, frecuencia, duracion, nMels, desplazamiento):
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
    def codificarAudioCnn(self, rutaAudio, modeloCnn, metadatosCnn, dispositivo, cantidadVentanas=5):
        freq = int(metadatosCnn.get("frecuenciaAnalisis", 16000))
        dur = float(metadatosCnn.get("duracionVentanaSegundos", 3.0))
        bandas = int(metadatosCnn.get("numeroBandasMel", 64))
        senal = Modulo1.cargarAudioMono16k(rutaAudio, freq)
        lote = torch.stack([self.extraerVentanaLogMel(senal, freq, dur, bandas, d) for d in np.linspace(0.0, 1.0, max(1, int(cantidadVentanas)))]).to(dispositivo)
        vector = F.normalize(modeloCnn.codificar(lote).mean(dim=0, keepdim=True), p=2, dim=1)
        return vector.squeeze(0).cpu().numpy()

    def cargarModeloWavlm(self, nombreModelo, carpetaLocal, dispositivo):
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
    def codificarAudioWavlm(self, rutaAudio, extractorWavlm, modeloWavlm, dispositivo, frecuencia=16000):
        senal = Modulo1.cargarAudioMono16k(rutaAudio, frecuencia)
        ventana = int(round(6.0 * frecuencia))
        if len(senal) <= int(round(10.0 * frecuencia)):
            segmentos = [senal]
        else:
            inicios = [int(round((len(senal) - ventana) * d)) for d in np.linspace(0.0, 1.0, 5)]
            segmentos = [senal[ini : ini + ventana] for ini in inicios]
        entradas = extractorWavlm(segmentos, sampling_rate=frecuencia, return_tensors="pt", padding=True).to(dispositivo)
        vectores = F.normalize(modeloWavlm(**entradas).embeddings, p=2, dim=-1)
        return F.normalize(vectores.mean(dim=0, keepdim=True), p=2, dim=-1).squeeze(0).cpu().numpy()

    def formatearConteoCasos(self, exitos, total):
        return f"{int(exitos)}/{int(total)}" if total > 1 else ("Sí" if int(exitos) == 1 else "No")

    def ejecutar(self, casos, rutas, configuracion, dispositivo):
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

        extractorWavlm, modeloWavlm = self.cargarModeloWavlm(configuracion["modeloWavlm"], rutas["wavlm"], dispositivo)
        codificadores = {
            "GMM-UBM (propio)": (lambda r: self.codificarAudioGmm(r, paqueteGmm), tauGmm),
            "CNN Siamesa (Afinada)": (lambda r: self.codificarAudioCnn(r, modeloCnn, metaCnn, dispositivo), tauCnn),
            "WavLM-SV (Seed-VC)": (lambda r: self.codificarAudioWavlm(r, extractorWavlm, modeloWavlm, dispositivo), None),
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
                "superaControl": self.formatearConteoCasos((ganancias > 0).sum(), len(ganancias)),
                "mismoLocutor": self.formatearConteoCasos((conv >= round(umbral, 4)).sum(), len(conv)) if umbral is not None else "—",
            })

        return {"resumen": resumen, "gananciasPorModelo": gananciasPorModelo}

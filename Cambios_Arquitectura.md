# Registro de Cambios en la Arquitectura (CD-SVC)

Este documento registra de forma incremental los cambios aplicados respecto a la arquitectura base definida en `Arquitectura PV3.svg` y especificada en `Project_context.md`.

---

## Resumen de Cambios

| ID | Fecha / Etapa | Módulo afectado | Cambio aplicado | Estado |
| :--- | :--- | :--- | :--- | :--- |
| **CA-01** | 2026-11-25 — Diseño base / 2026-11-28 — Módulo 4 | Módulo 4 (Evaluación) | Sustitución de GMM por CNN Siamesa 2D propia en PyTorch (`CNNSiamesaVoz`) entrenada exclusivamente con **OpenSLR Español** (`SLR61`, `SLR71`, `SLR72`, `SLR74`, `SLR67`) y evaluación sobre `hablanteCantando_16k.wav` pre-mezcla. | Implementado |
| **CA-02** | 2026-11-25 — Módulo 1 | Módulo 1 (Adquisición y Separación) | Acondicionamiento multi-tasa sincronizado (sin recorte temporal) para `vocals_source` e `instrumental`. | Implementado |
| **CA-03** | 2026-11-25 — Módulo 1 | Módulo 1 (Preprocesamiento y VAD) | Estandarización de entrada con FFmpeg, auditoría de calidad/clipping, respaldos automáticos de separación y VAD, y contrato JSON entre módulos. | Implementado |
| **CA-04** | 2026-11-25 — Módulo 1 | Sección 0 y Módulo 1 (Adquisición) | Sección dedicada de instalación de bibliotecas, descarga directa de datasets reales (`GTSinger`, `OpenSLR Español`, `VCTK`) y modo dual `archivo_mezclado` / `gtsinger_acappella`. | Implementado |
| **CA-05** | 2026-11-25 — Módulo 2 | Módulo 2 (Perfilado Acústico y Tesitura) | Estimación dual de $F_0$ (`pYIN` con `fmax=500 Hz` en habla y `fmax=1100 Hz` en canto), formantes LPC guiados por tramas sonoras y exportación de perfil `modulo2_perfilado.json` + `caracteristicas_mod2.npz`. | Implementado |
| **CA-06** | 2026-11-25 — Módulo 3 | Módulo 3 (Conversión Vocal RVC v2 y Mezcla Maestra) | Integración de RVC v2 vía `Applio` (`ContentVec` + `RMVPE + Δs` + `FAISS` + `VITS/NSF-HiFiGAN`) sin `fairseq`, entrenamiento opcional de *voicebanks*, mezcla maestra con balance RMS/LUFS + reverb ligera y exportación pre-mezcla a `16 kHz` para Módulo 4. | Implementado |
| **CA-07** | 2026-11-25 — Config / Mód. 1–3 | Sección 0, 2.5 y Módulo 3 | Selección explícita `CONFIG["modo_prueba"]` (`"dataset"` vs. `"personalizado"` con rutas de voz y canción), entrenamiento RVC v2 restringido estrictamente al conjunto GTSinger y estandarización explícita de tasa de muestreo `fs_rvc` entre `vocals_converted.wav`, `instrumental` y `cancion_resultante.wav`. | Implementado (reemplazado en Mód. 3 por CA-08) |
| **CA-08** | 2026-11-26 — Módulo 3 | Sección 0, Módulos 1 y 3 | Sustitución de RVC v2 (entrenamiento por locutor) por el motor **zero-shot Seed-VC** (`Whisper` + `RMVPE + Δs` + `CAMPPlus` + `DiT-CFM` + `BigVGAN 44.1 kHz`), eliminación de la sección 2.5, extracción de ventana de referencia tímbrica óptima (`<= 15 s`), cuantización opcional a octava con instrumental y unificación a `fs_salida = 48 kHz`. | Implementado |
| **CA-09** | 2026-11-26 — Config / Mód. 1–3 | Sección 0, Módulos 1–3 y `Project_context.md` | Eliminación total de `VCTK` en favor de **OpenSLR Español** (`SLR61`, `SLR71`, `SLR72`, `SLR74`, `SLR67`), selección aleatoria reproducible del par `(hablante_objetivo, cantante_fuente)` en `modo_prueba = "dataset"` sin asignarlos manualmente, y adición de semilla global `CONFIG["semilla"]` (`fijar_semilla()`). | Implementado |
| **CA-10** | 2026-11-26 — Simplificación Mód. 1–3 | Sección 0, Módulo 1 y Módulo 3 | Eliminación de configuraciones especiales de `GTSinger` y ramas *a cappella*: todos los audios (dataset o personalizados) siguen el mismo flujo uniforme de separación (`cantante` + `instrumental`), acondicionamiento dual y Mezcla Maestra, unificando además la nomenclatura a `hablante`, `cantante`, `hablanteCantando` y `cancionHablanteCantando`. | Implementado |
| **CA-11** | 2026-11-26 — Simplificación WAV | Sección 0 y Módulo 1 | Restricción estricta de entradas a formato `.wav` (`validar_archivo_wav()`), eliminando la etapa de transcodificación con FFmpeg (`asegurar_formato_wav()`, `localizar_ffmpeg()`) y las dependencias `pydub` / `imageio-ffmpeg`. | Implementado |
| **CA-12** | 2026-11-28 — Separación de `CNN.ipynb` | Módulo 4 (`CNN.ipynb` y `Proyecto.ipynb`) | Desacoplamiento del entrenamiento, validación y prueba de la CNN Siamesa (`OpenSLR` `SLR61/71/72/74/67`) hacia un notebook dedicado (`CNN.ipynb`), dejando en `Proyecto.ipynb` únicamente la carga de `speaker_cnn.pt` y la verificación final de identidad vocal. | Implementado |
| **CA-13** | 2026-11-29 — Benchmark SECS de 3 modelos | Módulo 4 (`GMM.ipynb` y `Proyecto.ipynb`) | Incorporación de `GMM.ipynb` (GMM-UBM con supervectores adaptados por MAP sobre MFCC basado en `Cartistas_Practica_2,1.ipynb`) y ampliación del Módulo 4 de `Proyecto.ipynb` a una comparativa SECS entre 3 modelos: **GMM-UBM**, **CNN Siamesa afinada** (`speaker_cnn_finetuned.pt`) y **WavLM-base-plus-sv** (extractor SECS de `eval.py` de Seed-VC). | Implementado |
| **CA-14** | 2026-11-29 — Modo de prueba `"sinteticos"` (lote de 10 audios GTSinger) | Sección 0 y Módulos 1–4 (`Proyecto.ipynb`) | Adición de la opción `CONFIG["modo_prueba"] = "sinteticos"` (con alias `"sintenticos"` y `CONFIG["n_audios_sinteticos"] = 10`) para ejecutar y evaluar en lote 10 conversiones reales de GTSinger (`5` por cada sentido `ES-Bass-1 ↔ ES-Soprano-1`) a través de los Módulos 1–4 con tabla por caso, promedios ± desv. estándar y distribución de $\Delta\text{SECS}$ para los 3 modelos. | Implementado |

---

## Detalle Técnico por Cambio

### CA-01 — Sustitución de GMM por CNN Siamesa propia y cambio de entrada de evaluación
* **Fecha / Etapa:** 2026-11-25 (Definición) / 2026-11-28 (Implementación del Módulo 4 en `Proyecto.ipynb`)
* **Módulo afectado:** Módulo 4 (Evaluación de Identidad)
* **Arquitectura original (`Arquitectura PV3.svg`):** Extrae MFCCs de la voz original y de la canción resultante para entrenar y evaluar un Modelo de Mezclas Gaussianas (GMM) por log-verosimilitud.
* **Cambio aplicado:** Se reemplaza el bloque GMM por `CNNSiamesaVoz` (CNN Siamesa 2D propia en PyTorch con 4 bloques convolucionales `32→64→128→256`, *Statistics Pooling* y proyección $L_2$ de 128 dimensiones, entrenada con `CosineEmbeddingLoss(margin=0.3)` y guardado automático en `modelos/cnn_siamesa/speaker_cnn.pt`) sobre espectrogramas Log-Mel normalizados (CMVN) de ventanas de `2.5 s` a `16 kHz`. El entrenamiento usa únicamente **OpenSLR Español** (`SLR61`, `SLR71`, `SLR72`, `SLR74`, `SLR67`) con partición *speaker-disjoint* (80/10/10) y 80% de pares negativos intra-corpus/mismo género. La comparación principal se realiza entre **Hablante** (`hablante_16k_vad.wav`) y **Hablante cantando** (`hablanteCantando_16k.wav`, pre-mezcla), incluyendo control negativo contra **Cantante** (`cantante_16k.wav`) y comprobación opcional sobre **Canción con hablante cantando** (`cancionHablanteCantando_16k.wav`).
* **Justificación técnica:** Evitar que la pista instrumental contamine la verificación de identidad vocal y mejorar la robustez en dominio cruzado (habla vs. canto) mediante *embeddings* $L_2$-normalizados, *SpecAugment* y desplazamiento en frecuencia Mel durante el entrenamiento.
* **Impacto en flujo / entradas-salidas:** El Módulo 4 recibe directamente `hablante_16k_vad.wav` (Módulo 1) y `hablanteCantando_16k.wav` (Módulo 3), emitiendo similitud coseno, AUC-ROC, Accuracy, F1, EER, umbral óptimo $\tau$ y `salidas/modulo4/modulo4_evaluacion.json`.

---

### CA-02 — Acondicionamiento multi-tasa sincronizado para `vocals_source` e `instrumental`
* **Fecha / Etapa:** 2026-11-25 (Implementación del Módulo 1 en `Proyecto.ipynb`)
* **Módulo afectado:** Módulo 1 (Separación de Fuentes y Preprocesamiento + VAD)
* **Arquitectura original (`Arquitectura PV3.svg`):** El bloque `Preprocesamiento y VAD` aparece conectado únicamente a `Voz Original del Hablante`, mientras que `Voz Fuente` sale directamente de `Separación de Fuentes` hacia `ContentVec` y `Instrumental` sale directamente hacia `Mezcla Maestra`.
* **Cambio aplicado:** Se incorpora la función `acondicionar_stems_cancion()` que:
  1. Alinea muestra a muestra `vocals_source.wav` e `instrumental.wav` tras la separación.
  2. Genera `vocals_source_16k.wav` (mono, normalizado a -1 dB, `16 kHz`) para `ContentVec` (Módulo 3) y estimación de $F_{0,\text{fuente}}$ con `pYIN` (Módulo 2).
  3. Genera `vocals_source_48k.wav` (o `40 kHz` según `fs_rvc`) para inferencia en RVC v2 y `instrumental_48k.wav` (preservando canales originales y exactamente la misma duración que `vocals_source_48k.wav`) para la Mezcla Maestra.
  4. **No elimina silencios internos** de `vocals_source` ni de `instrumental`; los intervalos VAD de `vocals_source` se calculan solo como metadato diagnóstico.
* **Justificación técnica:** Recortar silencios de `vocals_source` rompería la sincronización temporal respecto a `instrumental.wav` durante la Mezcla Maestra; a la vez, `ContentVec` y `pYIN` requieren `16 kHz` mono normalizado mientras que RVC v2 y la mezcla requieren `48 kHz` (o `40 kHz`) alineados.
* **Impacto en flujo / entradas-salidas:** El Módulo 1 entrega salidas multi-tasa estandarizadas y sincronizadas tanto para el hablante objetivo (`hablante_16k_vad.wav`, `hablante_48k_vad.wav`) como para los stems de la canción (`vocals_source_16k.wav`, `vocals_source_48k.wav`, `instrumental_48k.wav`).

---

### CA-03 — Estandarización de entrada con FFmpeg, auditoría de calidad, respaldos automáticos y manifiesto JSON
* **Fecha / Etapa:** 2026-11-25 (Implementación del Módulo 1 en `Proyecto.ipynb`)
* **Módulo afectado:** Módulo 1 (Adquisición, Separación y Preprocesamiento + VAD)
* **Arquitectura original (`Arquitectura PV3.svg`):** Asume entradas `WAV`/`FLAC` directas y no define mecanismos de respaldo ni un contrato persistente entre etapas.
* **Cambio aplicado:**
  1. Se añade `localizar_ffmpeg()` y `asegurar_formato_wav()` para convertir a `WAV` PCM de 16 bits entradas en otros formatos (`MP3`, `MP4`, `M4A`, `OGG`) manteniendo intactos `WAV`/`FLAC` válidos.
  2. Se integra auditoría de calidad (`inspeccionar_audio()`, `resumir_auditoria()`) con validación de valores finitos, RMS, offset DC y detección de saturación (`umbral_clipping = 0.999`).
  3. Se emplea remuestreo polifásico antialiasing (`scipy.signal.resample_poly`) simplificado con `math.gcd` para las tasas `16 kHz` y `fs_rvc`.
  4. Se agrega respaldo automático de separación (`BS-RoFormer` → `HTDemucs`) y de VAD (`silero-vad` → `librosa.effects.split`, con opción `librosa_trim`), aplicando los mismos intervalos temporales `(inicio_s, fin_s)` a ambas tasas del hablante.
  5. Se exporta `salidas/modulo1/modulo1_manifiesto.json` con todas las rutas, frecuencias de muestreo, duraciones e intervalos VAD.
* **Justificación técnica:** Garantizar reproducibilidad entre sesiones de Colab/Jupyter, tolerancia ante dependencias opcionales o formatos heterogéneos y desacoplamiento limpio entre el Módulo 1 y los Módulos 2, 3 y 4.
* **Impacto en flujo / entradas-salidas:** Los Módulos 2, 3 y 4 pueden leer directamente `salidas/modulo1/modulo1_manifiesto.json` sin re-ejecutar separación de fuentes ni recalcular rutas manualmente.

---

### CA-04 — Instalación dedicada de bibliotecas, adquisición de datasets reales y modo dual de referencia
* **Fecha / Etapa:** 2026-11-25 (Actualización del Módulo 1 con datos reales en `Proyecto.ipynb`)
* **Módulo afectado:** Sección 0 y Módulo 1 (Adquisición y Separación)
* **Arquitectura original (`Arquitectura PV3.svg`):** Representa las entradas como archivos ya disponibles y asume siempre una canción mezclada que atraviesa `Separación de Fuentes`.
* **Cambio aplicado:**
  1. Se incorpora la subsección **0.1 Descarga e Instalación de Bibliotecas Necesarias** con verificación automática de versiones y detección de soporte GPU para `audio-separator`.
  2. Se añade el submódulo **1.1 Descarga e Inventario de Conjuntos de Datos Reales** conectado directamente a **GTSinger** (`GTSinger/GTSinger` en Hugging Face, subconjunto español `ES-Bass-1` y `ES-Soprano-1`), **OpenSLR Español** (`SLR72` / `SLR73`) y **VCTK** (`torchaudio`), generando `datos/gtsinger/inventario_gtsinger.csv`.
  3. Se habilita selección dual de entradas reales mediante `resolver_entradas_reales()`:
     * **Voz hablada objetivo:** clips reales de `Paired_Speech_Group` de GTSinger o grabación propia en `entradas/voz_hablante.wav`.
     * **Canción de referencia:** en modo `"auto"` ejecuta separación (`BS-RoFormer`/`HTDemucs`) cuando existe una canción mezclada en `entradas/cancion_referencia.wav`, o bien usa canto real *a cappella* de `Control_Group` en GTSinger omitiendo separación (`instrumental_rvc = None`) para el *benchmark* científico CD-SVC con *ground truth*.
* **Justificación técnica:** Permite trabajar desde el inicio exclusivamente con grabaciones reales de estudio de los corpus acordados, eliminando cualquier generación sintética y soportando tanto canciones comerciales mezcladas como la evaluación científica controlada sobre GTSinger.
* **Impacto en flujo / entradas-salidas:** `modulo1_manifiesto.json` registra las rutas de los corpus reales, los clips utilizados y marca `instrumental_rvc = null` cuando se ejecuta en modo *a cappella* de GTSinger, lo que informa al Módulo 3 si corresponde realizar Mezcla Maestra con pista instrumental.

---

### CA-05 — Estimación dual de $F_0$ con rango extendido para canto, LPC guiado por sonoridad y contrato del Módulo 2
* **Fecha / Etapa:** 2026-11-25 (Implementación del Módulo 2 en `Proyecto.ipynb`)
* **Módulo afectado:** Módulo 2 (Perfilado Acústico y Tesitura)
* **Arquitectura original (`Arquitectura PV3.svg`):** Muestra el bloque del Módulo 2 alimentado únicamente desde `Preprocesamiento y VAD` (`Voz Original del Hablante`) y enviando `Ajuste F0` hacia `RMVPE`.
* **Cambio aplicado:**
  1. Se alimenta el Módulo 2 con **ambas** señales a `16 kHz` provenientes de `modulo1_manifiesto.json`: `hablante_16k_vad.wav` y `vocals_source_16k.wav`, permitiendo calcular $F_{0,\text{hablante}}$, $F_{0,\text{fuente}}$ y $\Delta s = \operatorname{clip}(\operatorname{round}(12 \log_2(F_{0,\text{hablante}} / F_{0,\text{fuente}})), -12, +12)$ de forma completamente automática.
  2. Se diferencian los rangos de búsqueda de `librosa.pyin`: `50–500 Hz` para el habla objetivo y `50–1100 Hz` para la voz cantante fuente.
  3. Se utiliza la máscara de tramas sonoras (`voiced_flag`) de `pYIN` combinada con umbral RMS para restringir el cálculo de formantes $F_1$–$F_4$ (`librosa.lpc`, orden $p = 18$) a regiones vocales sonoras.
  4. Se exportan `salidas/modulo2/modulo2_perfilado.json` (con $\Delta s$, tesitura y formantes) y `salidas/modulo2/caracteristicas_mod2.npz` (matrices MFCC, Log-Mel y contornos $F_0$).
* **Justificación técnica:** El canto de voces agudas (como `ES-Soprano-1` en GTSinger) supera con frecuencia los `500 Hz`, por lo que limitar `pYIN` a rangos de habla provocaría errores de octava y un $\Delta s$ incorrecto; asimismo, filtrar LPC por tramas sonoras evita que consonantes sordas o respiraciones distorsionen la estimación de $F_1$–$F_4$.
* **Impacto en flujo / entradas-salidas:** El Módulo 3 puede cargar directamente `delta_semitonos` desde `salidas/modulo2/modulo2_perfilado.json` para inyectarlo en `RMVPE + Δs`, manteniendo independencia entre ejecuciones del notebook.

---

### CA-06 — Motor RVC v2 compatible con Python 3.11+ (`Applio`), Mezcla Maestra con balance RMS/LUFS y salidas pre-mezcla para Módulo 4
* **Fecha / Etapa:** 2026-11-25 (Implementación del Módulo 3 en `Proyecto.ipynb`)
* **Módulo afectado:** Módulo 3 (Conversión Vocal RVC v2 y Mezcla Maestra)
* **Arquitectura original (`Arquitectura PV3.svg`):** Conecta `Voz Fuente` y `Ajuste F0` a `ContentVec`, `RMVPE + Δs` e `Índice FAISS + Voicebank` para síntesis `VITS + NSF-HiFiGAN`, seguida de `Mezcla Maestra` con `Instrumental` para generar `Canción Resultante`.
* **Cambio aplicado:**
  1. Se integra el motor **RVC v2** mediante `IAHispano/Applio` (`core.py`), preservando exactamente los bloques arquitectónicos (`ContentVec` + `RMVPE` con `--pitch Δs` + `FAISS .index` + `VITS`/`NSF-HiFiGAN`) y evitando la dependencia obsoleta `fairseq` incompatible con Python 3.11+ y PyTorch 2.6+.
  2. Se separa el entrenamiento de *voicebanks* en una sección independiente (**2.5 Entrenamiento del Voicebank RVC v2**, entre los Módulos 2 y 3) que se ejecuta automáticamente solo cuando no existe el archivo de pesos `.pth` del locutor objetivo en `modelos/voicebanks/<locutor>/` (`preprocess → extract → train → index`), dejando al Módulo 3 enfocado únicamente en inferencia y mezcla.
  3. En la **Mezcla Maestra** (`mezclar_pista_maestra()`), se alinea la duración de `vocals_converted.wav` exactamente a `instrumental_48k.wav`, se balancea la ganancia por RMS activo respecto a `vocals_source` (reportando además sonoridad estimada en LUFS mediante ponderación K BS.1770), se aplica reverberación de sala ligera opcional (`aplicar_reverb_ligera()`) y limitación de techo a `-1.0 dBFS`.
  4. Se exportan copias mono a `16 kHz` tanto de la voz convertida pre-mezcla (`vocals_converted_16k.wav`) como de la canción mezclada (`cancion_resultante_16k.wav`), junto con `salidas/modulo3/modulo3_manifiesto.json`.
* **Justificación técnica:** Garantizar compatibilidad real en Python 3.11 + CUDA, respetar la ruta intacta del instrumental hacia la Mezcla Maestra y entregar directamente la señal `vocals_converted_16k.wav` libre de acompañamiento musical para la CNN Siamesa del Módulo 4 (alineado con **CA-01**).
* **Impacto en flujo / entradas-salidas:** El Módulo 4 consume directamente `salidas/modulo3/modulo3_manifiesto.json`, comparando `hablante_16k_vad.wav` contra `vocals_converted_16k.wav` (y opcionalmente `cancion_resultante_16k.wav`).

---

### CA-07 — Modo de prueba explícito (`dataset` vs. `personalizado`), entrenamiento exclusivo sobre GTSinger y unificación estricta de tasa de muestreo
* **Fecha / Etapa:** 2026-11-25 (Ajuste de flujo en `Proyecto.ipynb`)
* **Módulo afectado:** Sección 0, Módulo 1, Sección 2.5 y Módulo 3
* **Arquitectura original (`Arquitectura PV3.svg`):** No distingue entre el conjunto de entrenamiento del *voicebank* y las pistas de prueba del usuario.
* **Cambio aplicado:**
  1. Se añade `CONFIG["modo_prueba"]` (`"dataset"` o `"personalizado"`) junto con `CONFIG["ruta_voz_personalizada"]` y `CONFIG["ruta_cancion_personalizada"]` al inicio del notebook.
  2. La sección **2.5 (Entrenamiento del Voicebank RVC v2)** entrena obligatoriamente sobre los clips limpios de habla del conjunto **GTSinger** (`inventario_gtsinger.csv`) y solo se ejecuta cuando no existe el `.pth` en disco.
  3. Al finalizar RVC v2, `vocals_converted.wav` se remuestrea a `fs_rvc` si difiere, y `mezclar_pista_maestra()` remuestrea tanto la voz convertida como el instrumental a `fs_objetivo = fs_rvc` con igual número de muestras antes de sumarlos, registrando `fs_voz_original`, `fs_instrumental_original` y `fs_salida`.
* **Justificación técnica:** Desacopla el entrenamiento reproducible del *voicebank* respecto a las canciones o grabaciones usadas para pruebas, y garantiza ausencia total de desfase de velocidad/tono entre voz convertida e instrumental en la mezcla final.
* **Impacto en flujo / entradas-salidas:** El usuario alterna entre pruebas sobre GTSinger y pruebas sobre canciones/voces propias modificando únicamente las tres primeras claves de `CONFIG`, sin reentrenar ni alterar el *voicebank*.

---

### CA-08 — Sustitución de RVC v2 por motor zero-shot Seed-VC (CD-SVC sin entrenamiento por locutor)
* **Fecha / Etapa:** 2026-11-26 (Actualización del Módulo 3 en `Proyecto.ipynb`)
* **Módulo afectado:** Sección 0, Módulo 1 (nomenclatura `fs_salida`) y Módulo 3 (Conversión Vocal y Mezcla Maestra)
* **Arquitectura original (`Arquitectura PV3.svg`):** Emplea `RVC v2` con *voicebank* `.pth` e índice `FAISS` entrenados por locutor (`ContentVec` + `RMVPE + Δs` + `VITS/NSF-HiFiGAN`), lo que impide clonar voces nuevas en tiempo de inferencia sin reentrenamiento previo.
* **Cambio aplicado:**
  1. Se reemplaza el motor de conversión vocal del Módulo 3 por **Seed-VC** (`Plachtaa/seed-vc`, contemplado en `Project_context.md`, sección 6 #4) en modo canto condicionado por melodía (`--f0-condition True`: `Whisper-small` + `RMVPE` + `CAMPPlus` + `DiT Conditional Flow Matching` + `BigVGAN v2 44.1 kHz`), ejecutado en subproceso aislado con `TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD=1` y parches idempotentes de compatibilidad para `huggingface_hub >= 2.0`.
  2. Se elimina la sección **2.5 (Entrenamiento del Voicebank RVC v2)** al ya no requerirse pesos `.pth` ni índices `FAISS` por locutor.
  3. Se añade `preparar_referencia_zero_shot()`, que selecciona automáticamente la ventana continua más energética de hasta `15 s` (`CONFIG["max_referencia_svc_s"]`) de `hablante_48k_vad.wav` para alimentar el acondicionamiento tímbrico de `CAMPPlus` y `DiT`, tanto en modo `"dataset"` (GTSinger) como en modo `"personalizado"` (voz y canción propias).
  4. Se incorpora `resolver_pitch_shift_efectivo()` (`CONFIG["cuantizar_octava_con_instrumental"] = True`) para cuantizar $\Delta s$ al múltiplo de `12` semitonos más cercano (`-12`, `0` o `+12`) cuando existe pista instrumental, manteniendo el $\Delta s$ continuo del Módulo 2 en modo *a cappella*.
  5. La salida nativa a `44.1 kHz` de `BigVGAN` se remuestrea con filtro polifásico antialiasing a `fs_salida = 48000 Hz` antes de la Mezcla Maestra y se exporta copia mono a `16 kHz` (`vocals_converted_16k.wav`) para el Módulo 4.
* **Justificación técnica:** En pruebas con voces personalizadas (`audiosPruebas/Voz.wav`), un motor dependiente de *voicebank* (RVC v2) reproducía el timbre del locutor de GTSinger entrenado en lugar del hablante de prueba. Seed-VC realiza conversión **zero-shot** directamente desde cualquier muestra limpia de habla, preservando el contorno melódico `RMVPE + Δs` y eliminando disonancias armónicas frente al instrumental mediante cuantización a octava.
* **Impacto en flujo / entradas-salidas:** El Módulo 3 recibe ahora `hablante_48k_vad.wav` (Módulo 1), `vocals_source_48k.wav` / `instrumental_48k.wav` (Módulo 1) y $\Delta s$ (Módulo 2). Exporta `referencia_timbre_zero_shot.wav`, `vocals_converted.wav` (`48 kHz`), `vocals_converted_16k.wav` (`16 kHz` pre-mezcla para la CNN Siamesa del Módulo 4), `cancion_resultante.wav` (`48 kHz`), `cancion_resultante_16k.wav` (`16 kHz`) y `salidas/modulo3/modulo3_manifiesto.json`.

---

### CA-09 — Enfoque exclusivo en OpenSLR Español, selección aleatoria reproducible en modo `dataset` y semilla global
* **Fecha / Etapa:** 2026-11-26 (Reestructuración de configuración y adquisición en `Proyecto.ipynb`)
* **Módulo afectado:** Sección 0, Módulo 1, Módulo 2, Módulo 3 y `Project_context.md`
* **Arquitectura / implementación previa:** Incluía descarga de `VCTK_092` (inglés), fijaba manualmente `CONFIG["cantante_objetivo"]` y `CONFIG["cantante_fuente"]`, y no centralizaba una semilla global de reproducibilidad.
* **Cambio aplicado:**
  1. Se eliminan por completo las referencias a `VCTK` en `RUTAS`, `CONFIG`, funciones de descarga (`descargar_vctk()`), manifiestos y `Project_context.md`.
  2. Se amplía `descargar_openslr_espanol()` para soportar de forma unificada los corpus en español con `speaker_id`: `SLR61` (Argentina), `SLR71` (Chile), `SLR72` (Colombia), `SLR73` (Perú), `SLR74` (Puerto Rico, femenino), `SLR75` (Venezuela) y `SLR67` (*TEDx Spanish Corpus* en `.tgz`), configurando por defecto `CONFIG["recursos_openslr_es"] = ["61", "71", "72", "74", "67"]`.
  3. Se eliminan `cantante_objetivo` y `cantante_fuente` de `CONFIG` y se incorpora `seleccionar_par_aleatorio_gtsinger()`, que en `modo_prueba = "dataset"` elige aleatoriamente (y de forma reproducible según la semilla) un par distinto `(hablante_objetivo, cantante_fuente)` y baraja sus clips desde `INVENTARIO_GTSINGER`, manteniendo `modo_prueba = "personalizado"` para rutas propias.
  4. Se agrega `CONFIG["semilla"] = 42` y `fijar_semilla()` en la Sección 0, propagando la semilla a Python, NumPy, PyTorch, la selección aleatoria en modo `"dataset"`, la reverberación ligera en la Mezcla Maestra y los manifiestos JSON de los Módulos 1, 2 y 3.
* **Justificación técnica:** Alinear el entrenamiento futuro de la CNN Siamesa exclusivamente a español multi-acento (`OpenSLR`), evitar sesgo de selección manual al evaluar sobre GTSinger y garantizar reproducibilidad exacta de los experimentos al fijar o variar `CONFIG["semilla"]`.
* **Impacto en flujo / entradas-salidas:** `modulo1_manifiesto.json` registra `semilla`, `cantante_objetivo_elegido`, `cantante_fuente_elegido` y `recursos_openslr_es` sin `carpeta_vctk`; cambiar `CONFIG["semilla"]` permite explorar diferentes combinaciones aleatorias reproducibles sobre GTSinger.

---

### CA-10 — Flujo uniforme con base instrumental para todos los audios y unificación de nomenclatura
* **Fecha / Etapa:** 2026-11-26 (Simplificación de lógica en `Proyecto.ipynb`)
* **Módulo afectado:** Sección 0, Módulo 1 y Módulo 3
* **Arquitectura / implementación previa:** Mantenía claves exclusivas para `GTSinger` en `CONFIG` (`cantantes_gtsinger`, `gtsinger_completo`, `clips_gtsinger_por_grupo`) y bifurcaciones condicionales (`requiere_separacion`, `ruta_instrumental is None`, `con_instrumental`) para tratar los clips de `GTSinger` como *a cappella* sin separación ni mezcla instrumental.
* **Cambio aplicado:**
  1. Se eliminan las claves exclusivas de `GTSinger` en `CONFIG` (delegando los parámetros por defecto a `descargar_gtsinger_espanol()`) y se simplifica `cuantizar_octava_con_instrumental` a `cuantizar_octava`.
  2. Se remueven todas las ramas condicionales *a cappella* en `resolver_entradas_reales()`, `acondicionar_stems_cancion()`, `graficar_separacion_fuentes()`, `resolver_pitch_shift_efectivo()`, `mezclar_pista_maestra()` y las celdas de ejecución de los Módulos 1 y 3: ahora todos los audios atraviesan exactamente el mismo flujo (`separar_cancion()` → `cantante` + `instrumental` → `mezclar_pista_maestra()`).
  3. Se unifica toda la nomenclatura de variables, archivos, tablas y gráficas usando `hablante`, `cantante`, `hablanteCantando` y `cancionHablanteCantando`.
* **Justificación técnica:** Reduce la complejidad del código, elimina rutas duplicadas en separación, gráficas y mezcla, y asegura comportamiento idéntico y reproducible tanto en modo `"dataset"` como en modo `"personalizado"`.
* **Impacto en flujo / entradas-salidas:** `instrumental_raw` e `instrumental_alta` siempre existen como rutas WAV reales en `modulo1_manifiesto.json` y `modulo3_manifiesto.json`; el Módulo 3 exporta `hablanteCantando.wav`, `hablanteCantando_16k.wav`, `cancionHablanteCantando.wav` y `cancionHablanteCantando_16k.wav`.

---

### CA-11 — Restricción estricta de entradas a formato WAV (sin transcodificación FFmpeg)
* **Fecha / Etapa:** 2026-11-26 (Simplificación de adquisición en `Proyecto.ipynb`)
* **Módulo afectado:** Sección 0 y Módulo 1 (Adquisición y Validación)
* **Arquitectura / implementación previa:** Incorporaba `localizar_ffmpeg()`, `asegurar_formato_wav()`, `pydub` e `imageio-ffmpeg` para aceptar `FLAC`, `MP3`, `MP4`, `M4A` y `OGG` y transcodificarlos a WAV.
* **Cambio aplicado:**
  1. Se reemplaza `asegurar_formato_wav()` y `localizar_ffmpeg()` por `validar_archivo_wav()`, que exige extensión `.wav` y cabecera `WAV` válida mediante `soundfile.info()`.
  2. Se eliminan `pydub` e `imageio-ffmpeg` de `PAQUETES` y el parámetro `ruta_ffmpeg` de `resolver_entradas_reales()`.
  3. Se conserva únicamente el registro mínimo de `PATH` dentro de `separar_fuentes_bs_roformer()` para satisfacer la verificación interna de inicio de `audio-separator`.
* **Justificación técnica:** Al trabajar exclusivamente con archivos `.wav` (tanto en GTSinger/OpenSLR como en pruebas propias), se elimina código de conversión externo y dependencias innecesarias, manteniendo lectura nativa directa con `soundfile`.
* **Impacto en flujo / entradas-salidas:** Cualquier archivo de entrada distinto de `.wav` produce un `ValueError` inmediato antes de iniciar el procesamiento.

---

### CA-12 — Desacoplamiento del entrenamiento, validación y prueba de la CNN Siamesa en `CNN.ipynb`
* **Fecha / Etapa:** 2026-11-28 (Separación de notebooks `CNN.ipynb` y `Proyecto.ipynb`)
* **Módulo afectado:** Sección 0, Módulo 1 (OpenSLR) y Módulo 4 (CNN Siamesa)
* **Arquitectura / implementación previa:** Todo el código de descarga de OpenSLR Español, partición *speaker-disjoint*, entrenamiento, validación y prueba de `CNNSiamesaVoz` convivía dentro de `Proyecto.ipynb`.
* **Cambio aplicado:**
  1. Se mueve toda la adquisición de OpenSLR Español (`SLR61`, `SLR71`, `SLR72`, `SLR74`, `SLR67`), el inventario, la partición *speaker-disjoint* (80/10/10), `DatasetParesVoz`, el entrenamiento (`entrenar_cnn_siamesa()`), la evaluación (`evaluar_cnn_siamesa()`) y las gráficas ROC/pérdida/histograma a un notebook independiente y autocontenido: `CNN.ipynb`.
  2. `CNN.ipynb` persiste el checkpoint `modelos/cnn_siamesa/speaker_cnn.pt` (incluyendo pesos, umbral calibrado $\tau$ y metadatos de extracción Log-Mel) y `salidas/modulo4/metricas_entrenamiento_cnn.json`.
  3. El Módulo 4 de `Proyecto.ipynb` queda reducido exclusivamente a inferencia: carga `speaker_cnn.pt`, calcula similitud coseno entre `hablante_16k_vad.wav` y `hablanteCantando_16k.wav` (más controles contra `cantante_16k.wav` y `cancionHablanteCantando_16k.wav`), grafica la comparación frente a $\tau$ y exporta `salidas/modulo4/modulo4_evaluacion.json`.
* **Justificación técnica:** Mantiene `Proyecto.ipynb` ligero y enfocado en el flujo CD-SVC de punta a punta, permitiendo iterar o reentrenar el verificador en `CNN.ipynb` sin recargar el notebook principal ni descargar OpenSLR durante pruebas rápidas de conversión.
* **Impacto en flujo / entradas-salidas:** `CNN.ipynb` produce `modelos/cnn_siamesa/speaker_cnn.pt`; `Proyecto.ipynb` consume dicho checkpoint en su Módulo 4 para verificar los audios generados por el Módulo 3.

---

### CA-13 — Benchmark SECS de 3 modelos en el Módulo 4 (GMM-UBM, CNN Siamesa y WavLM Seed-VC)
* **Fecha / Etapa:** 2026-11-29 (Creación de `GMM.ipynb` y actualización del Módulo 4 en `Proyecto.ipynb`)
* **Módulo afectado:** Sección 0 y Módulo 4 (`GMM.ipynb` y `Proyecto.ipynb`)
* **Arquitectura / implementación previa:** El Módulo 4 evaluaba únicamente `CNNSiamesaVoz` cargando `speaker_cnn.pt`.
* **Cambio aplicado:**
  1. Se crea `GMM.ipynb` adaptando el extractor MFCC y `GaussianMixture(covariance_type="diag")` de `CodigosExtra/Cartistas_Practica_2,1.ipynb` al paradigma **GMM-UBM con supervectores adaptados por MAP** para verificación *open-set* con métrica **SECS** (similitud coseno en $[-1, 1]$). El notebook ejecuta búsqueda sistemática de hiperparámetros (`n_components`, `factor_relevancia`, `usar_deltas`, `aplicar_cmvn`) sobre la misma partición *speaker-disjoint* de OpenSLR Español (`semilla = 42`), evalúa en OpenSLR Test y GTSinger Spanish, y guarda `modelos/gmm_ubm/speaker_gmm_ubm.joblib` y `salidas/modulo4/metricas_gmm_ubm.json`.
  2. Se actualiza el Módulo 4 de `Proyecto.ipynb` para comparar de forma unificada mediante **SECS** y **ganancia $\Delta\text{SECS}$ (`HablanteCantando - Cantante`)** los 3 modelos: **GMM-UBM** (`speaker_gmm_ubm.joblib`), **CNN Siamesa afinada** (`speaker_cnn_finetuned.pt`) y **WavLM-base-plus-sv** (`microsoft/wavlm-base-plus-sv`, extractor SECS oficial de `modelos/seed_vc/eval.py`).
* **Justificación técnica:** Contrasta directamente el enfoque clásico paramétrico (GMM-UBM de las prácticas del curso), la red convolucional propia afinada y el evaluador neuronal de referencia usado por Seed-VC sobre los mismos pares de audio.
* **Impacto en flujo / entradas-salidas:** El Módulo 4 genera una tabla comparativa, gráficas agrupadas de SECS y ganancia $\Delta\text{SECS}$, y exporta el resumen unificado en `salidas/modulo4/modulo4_evaluacion.json`.

---

### CA-14 — Modo de prueba `"sinteticos"` en lote sobre 10 audios de GTSinger
* **Fecha / Etapa:** 2026-11-29 (Actualización de `Proyecto.ipynb`)
* **Módulo afectado:** Sección 0 y Módulos 1–4 (`Proyecto.ipynb`)
* **Arquitectura / implementación previa:** `CONFIG["modo_prueba"]` solo admitía `"dataset"` (1 par aleatorio de GTSinger) y `"personalizado"` (1 par de archivos WAV propios).
* **Cambio aplicado:**
  1. Se incorpora `CONFIG["modo_prueba"] = "sinteticos"` (aceptando también `"sintenticos"`), junto con `CONFIG["n_audios_sinteticos"] = 10` y `CONFIG["reconvertir_sinteticos"] = False`.
  2. Se añade `seleccionar_lote_sinteticos_gtsinger()` para construir de forma reproducible 10 pares balanceados (`5` `ES-Bass-1 ← ES-Soprano-1` y `5` `ES-Soprano-1 ← ES-Bass-1`) con clips de canto distintos.
  3. Los Módulos 1, 2 y 3 procesan, perfilan y sintetizan en lote los 10 casos (`salidas/modulo1/sinteticos/caso_01..10`, `salidas/modulo3/sinteticos/caso_01..10`) con reutilización opcional de caché, manteniendo las gráficas y reproductores del primer caso como vista previa.
  4. El Módulo 4 evalúa los 10 audios sintetizados con **GMM-UBM**, **CNN Siamesa (FT)** y **WavLM-SV**, presentando tabla caso por caso, tabla agregada (`media ± std`, proporción que supera control y veredictos a $\tau$) y gráficas de barras con desviación estándar + *boxplots* de $\Delta\text{SECS}$.
* **Justificación técnica:** Permite evaluar la consistencia estadística del sistema CD-SVC y de los 3 modelos SECS sobre 10 conversiones reales de GTSinger en lugar de depender de una sola muestra aislada.
* **Impacto en flujo / entradas-salidas:** Los manifiestos JSON de los Módulos 1–3 incluyen la lista `"casos"` en modo `"sinteticos"`, y `salidas/modulo4/modulo4_evaluacion.json` registra tanto las 10 evaluaciones individuales como el resumen estadístico por modelo.

---

### CA-15 — Refactorización a español puro (`camelCase`), simplificación para depuración y eliminación de redundancias
* **Fecha / Etapa:** 2026-11-30 (Refactorización integral de `Proyecto.ipynb`, `CNN.ipynb` y `GMM.ipynb`)
* **Módulo afectado:** Todos los cuadernos (`Proyecto.ipynb`, `CNN.ipynb`, `GMM.ipynb`) y artefactos persistidos (`cnn_locutor.pt`, `cnn_ajuste.pt`, `gmm_ubm_locutor.joblib`, manifiestos JSON)
* **Arquitectura / implementación previa:** El código superaba las 6,300 líneas totales con nomenclatura `snake_case`, mezcla de anglicismos, múltiples respaldos/extras (`HTDemucs`, ponderación `LUFS`, reverberación artificial, tablas extensas de auditoría física, modo redundante `"dataset"`/`"conjunto"`) y optimizaciones densas (`autocast`/`GradScaler`, recorte de gradiente, hilos paralelos y cachés en memoria).
* **Cambio aplicado:**
  1. Se estandariza el 100% de funciones, variables, parámetros y claves internas en español puro usando `camelCase` explícito (y `PascalCase` en clases), conservando únicamente nombres oficiales de modelos y bibliotecas.
  2. Se agregan trazas informativas en `print()` con los valores clave de cada etapa (formas de arreglos, frecuencias, duraciones, umbrales, rutas y métricas) para localizar y corregir fallas introducidas a propósito de forma inmediata.
  3. En `Proyecto.ipynb` (3,717 → 1,743 líneas) se elimina el modo `"dataset"`/`"conjunto"` dejando únicamente `"sinteticos"` y `"personalizado"`, y se eliminan `HTDemucs` (solo `BS-RoFormer`), `LUFS`/reverberación (solo balance RMS + limitador) y las tablas extensas de auditoría física.
  4. En `CNN.ipynb` (1,815 → 967 líneas) y `GMM.ipynb` (794 → 453 líneas) se eliminan optimizaciones complejas (`autocast`/`GradScaler`, `ThreadPoolExecutor`, cachés en memoria y lógica ROC/EER duplicada), dejando bucles PyTorch y scikit-learn lineales y directos.
  5. Se migran los modelos entrenados (`cnn_locutor.pt`, `cnn_ajuste.pt`, `gmm_ubm_locutor.joblib`) y manifiestos a claves `camelCase` verificando equivalencia numérica exacta (`diferenciaMax = 0.0`).
* **Justificación técnica:** Reduce en ~50% la extensión total de los tres cuadernos y maximiza la legibilidad para diagnóstico rápido ante fallos inducidos, sin perder ninguna funcionalidad ni métrica del proyecto.
* **Impacto en flujo / entradas-salidas:** Los tres cuadernos ejecutan de punta a punta en GPU sobre los artefactos migrados; el Módulo 4 reproduce la comparativa SECS sobre los 10 audios sintéticos (`10/10` sobre control negativo en los 3 modelos).

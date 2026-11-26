# Registro de Cambios en la Arquitectura (CD-SVC)

Este documento registra de forma incremental los cambios aplicados respecto a la arquitectura base definida en `Arquitectura PV3.svg` y especificada en `Project_context.md`.

---

## Resumen de Cambios

| ID | Fecha / Etapa | Módulo afectado | Cambio aplicado | Estado |
| :--- | :--- | :--- | :--- | :--- |
| **CA-01** | 2026-11-25 — Diseño base | Módulo 4 (Evaluación) | Sustitución de GMM por CNN Siamesa propia en PyTorch y evaluación sobre voz convertida pre-mezcla. | Definido (pendiente de implementación) |
| **CA-02** | 2026-11-25 — Módulo 1 | Módulo 1 (Adquisición y Separación) | Acondicionamiento multi-tasa sincronizado (sin recorte temporal) para `vocals_source` e `instrumental`. | Implementado |
| **CA-03** | 2026-11-25 — Módulo 1 | Módulo 1 (Preprocesamiento y VAD) | Estandarización de entrada con FFmpeg, auditoría de calidad/clipping, respaldos automáticos de separación y VAD, y contrato JSON entre módulos. | Implementado |
| **CA-04** | 2026-11-25 — Módulo 1 | Sección 0 y Módulo 1 (Adquisición) | Sección dedicada de instalación de bibliotecas, descarga directa de datasets reales (`GTSinger`, `OpenSLR Español`, `VCTK`) y modo dual `archivo_mezclado` / `gtsinger_acappella`. | Implementado |
| **CA-05** | 2026-11-25 — Módulo 2 | Módulo 2 (Perfilado Acústico y Tesitura) | Estimación dual de $F_0$ (`pYIN` con `fmax=500 Hz` en habla y `fmax=1100 Hz` en canto), formantes LPC guiados por tramas sonoras y exportación de perfil `modulo2_perfilado.json` + `caracteristicas_mod2.npz`. | Implementado |
| **CA-06** | 2026-11-25 — Módulo 3 | Módulo 3 (Conversión Vocal RVC v2 y Mezcla Maestra) | Integración de RVC v2 vía `Applio` (`ContentVec` + `RMVPE + Δs` + `FAISS` + `VITS/NSF-HiFiGAN`) sin `fairseq`, entrenamiento opcional de *voicebanks*, mezcla maestra con balance RMS/LUFS + reverb ligera y exportación pre-mezcla a `16 kHz` para Módulo 4. | Implementado |
| **CA-07** | 2026-11-25 — Config / Mód. 1–3 | Sección 0, 2.5 y Módulo 3 | Selección explícita `CONFIG["modo_prueba"]` (`"dataset"` vs. `"personalizado"` con rutas de voz y canción), entrenamiento RVC v2 restringido estrictamente al conjunto GTSinger y estandarización explícita de tasa de muestreo `fs_rvc` entre `vocals_converted.wav`, `instrumental` y `cancion_resultante.wav`. | Implementado (reemplazado en Mód. 3 por CA-08) |
| **CA-08** | 2026-11-26 — Módulo 3 | Sección 0, Módulos 1 y 3 | Sustitución de RVC v2 (entrenamiento por locutor) por el motor **zero-shot Seed-VC** (`Whisper` + `RMVPE + Δs` + `CAMPPlus` + `DiT-CFM` + `BigVGAN 44.1 kHz`), eliminación de la sección 2.5, extracción de ventana de referencia tímbrica óptima (`<= 15 s`), cuantización opcional a octava con instrumental y unificación a `fs_salida = 48 kHz`. | Implementado |

---

## Detalle Técnico por Cambio

### CA-01 — Sustitución de GMM por CNN Siamesa propia y cambio de entrada de evaluación
* **Fecha / Etapa:** 2026-11-25 (Definición inicial de `Project_context.md`)
* **Módulo afectado:** Módulo 4 (Evaluación de Identidad)
* **Arquitectura original (`Arquitectura PV3.svg`):** Extrae MFCCs de la voz original y de la canción resultante para entrenar y evaluar un Modelo de Mezclas Gaussianas (GMM) por log-verosimilitud.
* **Cambio aplicado:** Se reemplaza el bloque GMM por una **Red Neuronal Convolucional Siamesa 2D (PyTorch)** sobre espectrogramas Log-Mel normalizados (CMVN) de ventanas de 2.5–3.0 s a 16 kHz. La comparación principal se realiza entre **Voz Hablada Original** y **Voz Cantada Convertida** (antes de la Mezcla Maestra), dejando opcional la prueba sobre la canción mezclada.
* **Justificación técnica:** Evitar que la pista instrumental contamine la verificación de identidad vocal y mejorar la robustez en dominio cruzado (habla vs. canto) mediante *embeddings* $L_2$-normalizados, *SpecAugment* y *pitch shift* durante el entrenamiento.
* **Impacto en flujo / entradas-salidas:** El Módulo 4 recibe directamente `hablante_16k_vad.wav` (Módulo 1) y `vocals_converted.wav` (Módulo 3), emitiendo similitud coseno, AUC-ROC, Accuracy, EER y umbral óptimo $\tau$.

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

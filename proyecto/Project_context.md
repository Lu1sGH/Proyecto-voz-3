# Contexto del Proyecto: Conversión de Voz Hablada a Canto (CD-SVC)

Este documento define las especificaciones técnicas, arquitectónicas y operativas del proyecto para guiar a un agente de desarrollo (Antigravity / Gemini) en la implementación completa dentro de un **Jupyter Notebook (`.ipynb`)**.

## 1. Objetivo del Proyecto

Desarrollar un sistema modular de **Conversión de Voz Cantada de Dominio Cruzado (*Cross-Domain Singing Voice Conversion*, CD-SVC)** para la materia de **Reconocimiento de Voz**.

* **Entrada 1:** Una canción de referencia (audio completo en formato `WAV` con voz e instrumental).
* **Entrada 2:** Un audio limpio en formato `WAV` de una persona hablando (*hablante*).
* **Salida:** Una nueva versión de la canción donde la persona del audio hablado canta la melodía, ritmo y letra originales sobre la pista instrumental, acompañada de una **evaluación objetiva de similitud de locutor mediante una Red Neuronal Convolucional (CNN) de creación propia**.

## 2. Decisiones Arquitectónicas y Restricciones Clave

El agente debe respetar estrictamente las siguientes reglas de diseño:

1. **Formato de entrega único (`.ipynb`):** Todo el proyecto (instalación de dependencias, preprocesamiento, perfilado, inferencia de conversión, mezcla, entrenamiento/inferencia de la CNN evaluadora y gráficas) debe implementarse de forma organizada y reproducible en **un solo notebook (`.ipynb`)** pensado para ejecutarse en entorno con GPU (Jupyter local o Google Colab).
2. **Motor principal de conversión:** **RVC v2 (*Retrieval-based Voice Conversion*)**, basado en `ContentVec` (SSL) + `RMVPE` (CNN) + índice `FAISS` (cuantificación vectorial / $k$-NN) + `VITS` + `NSF-HiFiGAN`.
3. **Preprocesamiento limpio:** El sistema asume audios de estudio o grabaciones limpias; la etapa de acondicionamiento se denomina **Preprocesamiento y VAD** (normalización, remuestreo multi-tasa y recorte de silencios).
4. **Cambio importante en evaluación (CNN propia en lugar de GMM):** Aunque la arquitectura base contemplaba un GMM en el Módulo 4, **la evaluación con GMM se sustituirá por una CNN de creación propia** diseñada para comparar dos audios (voz original del hablante vs. voz resultante) y determinar si pertenecen al mismo hablante.

## 3. Referencia de Arquitectura

Para visualizar el flujo completo de módulos y señales, el agente debe consultar el diagrama adjunto en el repositorio:

* **Archivo de referencia:** `Arquitectura PV3.svg`

### Notas críticas de implementación sobre el diagrama

* **Sustitución en el Módulo 4:** Al revisar `Arquitectura PV3.svg`, el agente debe tener en cuenta que el bloque final de evaluación con **GMM** se reemplazará en código por el módulo de **Verificación de Locutor mediante CNN Siamesa (creación propia)** detallado en la Sección 4.
* **Ruta del Instrumental:** La pista `Instrumental` separada en el Módulo 1 **no entra a RVC v2**; va directamente a la etapa de **Mezcla Maestra** para sumarse con la `Voz Cantada Convertida`.
* **Entrada a la evaluación de identidad:** Para evitar que la música instrumental contamine la comparación acústica, la CNN evaluadora debe comparar por defecto la **Voz Original del Hablante** contra la **Voz Cantada Convertida** (antes de la mezcla final), permitiendo opcionalmente probar también sobre la canción mezclada.

## 4. Especificación Técnica por Módulo (Secciones del Notebook)

### Módulo 1: Adquisición y Separación

* **Separación de fuentes:** Usar `BS-RoFormer` (preferido) o `HTDemucs` (`audio-separator` / `demucs`) para separar `cancion_referencia` en `vocals_source.wav` e `instrumental.wav`.
* **Preprocesamiento y VAD:**
  * Conversión a mono y normalización de amplitud (p. ej. pico a $-1\text{ dB}$ o RMS).
  * Remuestreo multi-tasa:
    * $f_s = 16\,000\text{ Hz}$ para análisis acústico (MFCC, LPC, pYIN, ContentVec y la CNN evaluadora).
    * $f_s = 40\,000\text{ Hz}$ o $48\,000\text{ Hz}$ para inferencia/entrenamiento de RVC v2 y mezcla musical.
  * Eliminación de silencios con detección de actividad vocal (**VAD**, p. ej. `silero-vad` o `librosa.effects.trim`).

### Módulo 2: Perfilado Acústico y Tesitura

* **Extracción de características:**
  * Filtro de pre-énfasis: $y[n] = x[n] - \alpha x[n-1]$ con $\alpha \approx 0.97$.
  * Ventaneo (Hamming) y **STFT**.
  * **MFCC** (escala Mel + logaritmo + **DCT-II**) y espectrogramas Log-Mel.
  * **LPC** (`librosa.lpc`) para estimar envolvente espectral y frecuencias de formantes ($F_1$–$F_4$).
* **Estimación de $F_0$ y cálculo automático de *Pitch Shift* ($\Delta s$):**
  * Usar `librosa.pyin` (basado en **HMM** y decodificación Viterbi) sobre tramas sonoras de la voz hablada objetivo y de la voz fuente.
  * Calcular las medianas $F_{0,\text{hablante}}$ y $F_{0,\text{fuente}}$ y estimar el desplazamiento en semitonos:
    $$\Delta s = \operatorname{round}\left(12 \cdot \log_2\left(\frac{F_{0,\text{hablante}}}{F_{0,\text{fuente}}}\right)\right)$$
  * Restringir $\Delta s$ a rangos naturales (típicamente $[-12, +12]$ semitonos) para evitar distorsión de formantes.

### Módulo 3: Conversión Vocal con RVC v2 y Mezcla Maestra

* **Extractor de contenido:** `ContentVec` (SSL) sobre `vocals_source` a $16\text{ kHz}$.
* **Extractor de melodía ($F_0$):** `RMVPE` (CNN U-Net) aplicando el desplazamiento $\Delta s$.
* **Recuperación tímbrica:** Índice `FAISS` (cuantificación vectorial / búsqueda $k$-NN) asociado al *voicebank* (`.pth` + `.index`) del locutor.
* **Síntesis:** Generador `VITS` + vocoder `NSF-HiFiGAN` generando `vocals_converted.wav`.
* **Mezcla Maestra:** Igualar duración y frecuencia de muestreo, balancear ganancia (RMS/LUFS), aplicar reverberación ligera opcional a `vocals_converted.wav` y sumar con `instrumental.wav` para exportar `cancion_resultante.wav`.

### Módulo 4: Evaluación de Identidad con CNN Propia (Sustituye al GMM)

> **Nota de diseño:** En sustitución del GMM, se diseñará y entrenará en PyTorch una **Red Neuronal Convolucional Siamesa (Siamese 2D-CNN)** para verificación de locutor (*Speaker Verification*). Su objetivo es recibir dos fragmentos de audio —la voz original del hablante y la voz cantada resultante— y determinar la probabilidad/similitud de que correspondan a la misma persona.

#### Arquitectura sugerida (Creación propia en PyTorch)
* **Representación de entrada:** Segmentos fijos de $2.5$ a $3.0$ segundos a $16\text{ kHz}$ (tras VAD), convertidos a **Espectrogramas Log-Mel** de tamaño $(1, 64, T)$ o $(1, 80, T)$ con normalización por instancia (*CMVN*, media cero y varianza unitaria).
* **Ramas gemelas (*Backbone* CNN compartido):**
  * 4 bloques convolucionales 2D (`Conv2d` $\rightarrow$ `BatchNorm2d` $\rightarrow$ `ReLU` / `LeakyReLU` $\rightarrow$ `MaxPool2d`, con canales progresivos p. ej. $32 \rightarrow 64 \rightarrow 128 \rightarrow 256$).
  * Capa de agregación temporal (*Attentive Statistics Pooling* o *Global Average + Std Pooling*) para resumir el timbre sin depender de la duración exacta ni de la palabra dicha.
  * Capa densa de proyección (*embedding*) de 128 o 256 dimensiones con normalización $L_2$: $\hat{e} = e / \|e\|_2$.
* **Cabeza de comparación:**
  * Dados dos audios $(A, B)$, la red genera los vectores normalizados $(\hat{e}_A, \hat{e}_B)$ y calcula la **Similitud Coseno**:
    $$S(A, B) = \hat{e}_A \cdot \hat{e}_B \in [-1, 1]$$
  * Alternativamente, se puede añadir una cabeza clasificadora ligera sobre $|\hat{e}_A - \hat{e}_B|$ con salida sigmoide para obtener directamente la probabilidad $P(\text{mismo locutor})$.

#### Estrategia de entrenamiento sugerida
* **Formación de pares (dataset balanceado 50% / 50%):**
  * **Pares positivos ($y = 1$):** Dos recortes distintos del mismo hablante.
  * **Pares negativos ($y = 0$):** Un recorte del hablante $i$ y un recorte de otro hablante $j \neq i$ (idealmente incluyendo *hard negatives* del mismo género/tesitura).
* **Función de pérdida recomendada:**
  * **Cosine Embedding Loss** (`nn.CosineEmbeddingLoss(margin=0.3)`) o **Contrastive Loss** sobre la distancia euclidiana de los *embeddings* normalizados (alternativamente **Triplet Margin Loss** si se muestrean tripletas *anchor-positive-negative*).
* **Aumento de datos (*Data Augmentation*) clave para dominio cruzado (Habla $\leftrightarrow$ Canto):**
  * Aplicar *SpecAugment* (enmascaramiento en tiempo y frecuencia) y ligeras variaciones de tono (*pitch shift* de $\pm 2$ a $\pm 4$ semitonos) durante el entrenamiento para forzar a la CNN a ignorar la melodía y enfocarse exclusivamente en el timbre del tracto vocal.
* **División y métricas de validación:**
  * Dividir por **hablantes disjuntos** (*speaker-disjoint split*: 80% entrenamiento, 10% validación, 10% prueba) para garantizar que la CNN generaliza a personas nunca vistas.
  * Reportar **AUC-ROC**, **Accuracy**, **EER (*Equal Error Rate*)** y umbral óptimo de decisión $\tau$ sobre el conjunto de prueba; luego evaluar pares `(Voz Hablada Original, Voz Cantada Convertida)` y compararlos contra `(Voz Hablada Original, Voz Cantante Fuente)`.

#### Datasets recomendados para entrenar la CNN
1. **Para preentrenamiento / base principal (solo español, ligero en GPU local/Colab):**
   * **OpenSLR Español** combinando múltiples variantes regionales con `speaker_id` explícito: **`SLR61`** (Argentina), **`SLR71`** (Chile), **`SLR72`** (Colombia), **`SLR74`** (Puerto Rico, femenino) y **`SLR67`** (*TEDx Spanish Corpus*, 142 locutores de habla espontánea), más opcionalmente `SLR73` (Perú) / `SLR75` (Venezuela).
   * *Recomendación práctica:* Formar la mayoría de los pares negativos dentro del mismo corpus y mismo género (*hard negatives* intra-dataset) junto con normalización **CMVN** para evitar sesgos de micrófono o sala entre corpus.
2. **Para *fine-tuning* de dominio cruzado (Habla $\leftrightarrow$ Canto) y validación final:**
   * **GTSinger** (`ES-Bass-1`, `ES-Soprano-1` con habla + canto pareados) para validar la robustez de la CNN al comparar habla contra canto.
   * **Grabaciones propias:** Incluir grabaciones limpias de prueba únicamente en la fase de evaluación final (sin fuga de datos).

## 5. Conjuntos de Datos del Proyecto

| Uso en el proyecto | Dataset principal | Notas clave |
| :--- | :--- | :--- |
| **Benchmark científico de conversión (CD-SVC)** | **GTSinger** (`ES-Bass-1`, `ES-Soprano-1`) | WAV PCM $48\text{ kHz}$ / 24 bits, estudio limpio, contiene **habla y canto pareados** en español (*ground truth*); selección aleatoria controlada por semilla en modo `"dataset"`. |
| **Pruebas personalizadas** | **Grabaciones propias** (`audiosPruebas/`) | Voz hablada limpia y canción de referencia indicadas por ruta en modo `"personalizado"`. |
| **Entrenamiento de CNN Verificadora (Módulo 4)** | **OpenSLR Español** (`SLR61`, `SLR71`, `SLR72`, `SLR74`, `SLR67`) + validación con **GTSinger** | Múltiples locutores en español con partición *speaker-disjoint*, muestreo negativo intra-corpus y aumento de datos para tolerar cambios de $F_0$. |

## 6. Estado del Arte de Referencia (Top 5)

1. **VOCALOID / VOCALOID6 (Yamaha):** Contraste comercial SVS (síntesis desde partitura y letra frente a SVC).
2. **So-VITS-SVC 4.1:** Precursor arquitectónico directo (*recognition-synthesis* con SSL y VITS).
3. **RVC v2:** Motor principal implementado en este proyecto.
4. **Seed-VC (2024):** Referencia *zero-shot* basada en Diffusion Transformer (DiT) y *Conditional Flow Matching*.
5. **Everyone-Can-Sing (ICASSP 2025):** Frontera académica específica en clonación de voz cantada a partir de habla breve.

## 7. Stack Tecnológico y Estructura del Notebook (`.ipynb`)

* **Entorno:** Python 3.10+, **Jupyter Notebook / Google Colab** con aceleración GPU (`CUDA`).
* **Audio y DSP:** `librosa`, `scipy`, `soundfile`, `numpy`, `torchaudio`, `silero-vad`, `pydub` / `ffmpeg`.
* **Conversión Vocal:** `audio-separator` (BS-RoFormer) o `demucs`, `faiss-cpu`/`faiss-gpu`, inferencia `RVC v2` (`ContentVec` + `RMVPE` + `VITS` + `NSF-HiFiGAN`).
* **Deep Learning (CNN propia):** `torch`, `torchvision` (opcional), `scikit-learn` (solo para métricas `roc_curve`, `auc`, matriz de confusión).
* **Visualización y reproducción interactiva:** `matplotlib`, `IPython.display.Audio`.

### Organización sugerida dentro de `Proyecto.ipynb`

```text
CD_SVC_Proyecto.ipynb
├── 0. Configuración del Entorno e Instalación de Dependencias (GPU check, Drive mount, paths)
├── 1. Módulo 1: Adquisición, Separación de Fuentes (BS-RoFormer/HTDemucs) y Preprocesamiento + VAD
├── 2. Módulo 2: Perfilado Acústico (Pre-énfasis, STFT, MFCC-DCT, LPC) y Cálculo de Pitch Shift (pYIN)
├── 3. Módulo 3: Inferencia de Conversión Vocal (RVC v2) y Mezcla Maestra (Audio interactivo)
├── 4. Módulo 4A: Dataset, Arquitectura y Entrenamiento de la CNN Siamesa de Verificación de Locutor
├── 5. Módulo 4B: Evaluación de la CNN (Curva ROC, EER) y Verificación Voz Original vs. Voz Convertida
└── 6. Resumen de Resultados, Gráficas Diagnósticas y Exportación de Artefactos
```

## 8. Instrucciones Operativas para el Agente

1. **Diseño autocontenido en `.ipynb`:** Escribir todo el código en celdas limpias, modulares y documentadas con encabezados Markdown dentro del notebook. Evitar dispersar lógica en múltiples paquetes externos locales salvo los pesos/repositorios descargados para RVC v2.
2. **Separar entrenamiento e inferencia de la CNN:** Incluir una bandera de configuración (`TRAIN_CNN = False / True`) y guardado/carga automática de pesos (`speaker_cnn.pt`) para no reentrenar la CNN cada vez que se ejecute una prueba de conversión musical.
3. **Consistencia de espectrogramas en la CNN:** Garantizar que la función `extract_logmel_window()` (tasa de $16\text{ kHz}$, duración fija, número de bandas Mel y normalización CMVN) sea exactamente la misma en el entrenamiento de la CNN y al evaluar la voz convertida.
4. **Reproducibilidad visual y auditiva:** Integrar widgets `IPython.display.Audio` al final de cada etapa clave (voz fuente, voz original tras VAD, voz convertida, canción resultante) y generar gráficas claras (espectrogramas, curva $F_0$, pérdidas de entrenamiento de la CNN, curva ROC y puntaje de similitud coseno).
5. **Consulta y reutiliza el código de referencia en `CodigosExtra/`:** Antes de implementar cualquier módulo o submódulo en el notebook principal, inspecciona los archivos `.py` y `.ipynb` contenidos en el directorio `CodigosExtra/` con dos objetivos obligatorios:
   1. **Seguir el flujo esperado:** Identifica la secuencia de pasos, parámetros, librerías y lógica definida para cada módulo o submódulo (por ejemplo, el flujo de preprocesamiento).
   2. **Priorizar la reutilización:** Toma, adapta e integra las secciones de código existentes en esos archivos para la tarea actual siempre que sea posible, evitando reescribir lógica desde cero y ajustando únicamente rutas, variables o interfaces para que encajen limpiamente en el `.ipynb`.
6. **Registro de cambios en la arquitectura (`Cambios_Arquitectura.md`):** Crear y mantener actualizado un archivo Markdown dedicado (p. ej., `Cambios_Arquitectura.md` en la raíz del proyecto) donde se documenten de forma incremental todos los cambios que se vayan realizando sobre la arquitectura originalmente propuesta (en `Arquitectura PV3.svg`), detallando para cada ajuste: fecha o etapa, módulo afectado, cambio aplicado, justificación técnica e impacto en el flujo o en las entradas/salidas.
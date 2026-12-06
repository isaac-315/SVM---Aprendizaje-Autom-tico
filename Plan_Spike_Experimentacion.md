# Plan de experimentación — Spike de segmentación de imágenes

Integrantes: 
- Carlos Moyano
- Pedro González
- Jordy Espinoza
- Isaac Mora

## 1. Preparación del dataset

Se utilizarán exclusivamente las 40 imágenes propias, cada una con su máscara de referencia. No se incorporarán imágenes de repositorios públicos. Se propone una partición fija 80/20, común a todos los integrantes.

| Conjunto | Imágenes | Uso |
|---|---:|---|
| Desarrollo / entrenamiento | 32 | Entrenamiento y validación cruzada |
| Testing | 8 | Evaluación final independiente |
| **Total** | **40** | |

Dentro de las 32 imágenes de desarrollo se realizará validación cruzada de 4 folds: en cada fold se entrenará con 24 imágenes y se validará con 8. Las 8 imágenes de testing permanecerán reservadas hasta congelar la configuración final.

- Utilizar las mismas particiones y semillas en las tres fases.
- Mantener juntas las imágenes relacionadas o provenientes de una misma captura, si existen, para evitar fuga de información; ajustar los tamaños únicamente si la agrupación lo exige y documentarlo.
- Si se utiliza aumento de datos, aplicarlo únicamente al subconjunto de entrenamiento de cada fold.
- Guardar un manifiesto de imágenes y máscaras por partición. No seleccionar hiperparámetros con el conjunto de testing.
- El tamaño reducido del dataset limita la precisión de las estimaciones; informar la variabilidad entre folds y los resultados por imagen en testing.

## 2. Configuración inicial y protocolo

| Parámetro | Valor inicial |
|---|---|
| Epochs | 5 |
| Batch size | 8 |
| Optimizador | Adam |
| Densidad L1, L2, L3 | 8, 8, 8 (referencia de la pizarra) |
| Dropout d1, d2, d3 | 0.1, 0.1, 0.1 |
| Métricas | Dice Score y Accuracy |
| Umbral objetivo | 0.80 en ambas métricas |

### 2.1. Métricas de calidad

Para segmentación binaria (TP, TN, FP y FN calculados sobre píxeles):

- **Dice Score:** `2TP / (2TP + FP + FN)`; métrica principal.
- **Accuracy:** `(TP + TN) / (TP + TN + FP + FN)`; métrica complementaria.

Calcular las métricas por imagen y reportar su promedio y desviación estándar entre folds. Mantener fijo el umbral de binarización (por defecto, 0.5) y documentar el tratamiento de máscaras vacías. El 80 % es una meta interna del Spike, no una garantía universal de calidad.

## 3. Fases del Spike

### Fase 1 — Hiperparámetros de entrenamiento

**Objetivo:** identificar la mejor combinación de epochs, batch size y optimizador.

| Parámetro | Valores candidatos |
|---|---|
| Epochs | 1, 5, 10, 20, 30, 40, 50, 100, 200, 500, 1000 |
| Batch size | 2, 4, 8, 16 |
| Optimizador | Adam, RMSprop |

**Parámetros fijos:** L1 = L2 = L3 = 8; d1 = d2 = d3 = 0.1.

**Matriz teórica adaptada:** 11 × 4 × 2 = 88 configuraciones.

**Matriz operativa propuesta:** comenzar con epochs `[1, 5, 10, 20, 30, 40, 50]`, batch `[2, 4, 8, 16]` y ambos optimizadores. Reservar 100–1000 epochs para ampliaciones justificadas por curvas de aprendizaje y costo computacional.

| Batch size | Actualizaciones por epoch (24 imágenes, sin descartar el último lote) | Observación |
|---:|---:|---|
| 2 | 12 | Mayor frecuencia de actualización; gradiente potencialmente más variable |
| 4 | 6 | Alternativa para datasets pequeños |
| 8 | 3 | Punto de partida recomendado |
| 16 | 2 | Lotes de 16 y 8 imágenes; menos actualizaciones |

No se incluyen batches de 32 o superiores porque, en cada fold, equivaldrían a procesar las 24 imágenes en un único lote. El batch size óptimo se determinará experimentalmente, no por convención. Mantener `drop_last=False` o su equivalente.

**Configuraciones iniciales:** 7 × 4 × 2 = 56.

**Salida:** seleccionar `epochs*`, `batch_size*` y `optimizer*`, registrar métricas, tiempos y curvas de pérdida. Si no se alcanza 0.80, continuar con la mejor configuración provisional para estudiar si la arquitectura mejora el resultado.

### Fase 2 — Densidad de capas

**Objetivo:** evaluar la capacidad de representación de la red modificando las tres capas.

| Parámetro | Valores candidatos |
|---|---|
| L1 | 2, 4, 8, 16, 32, 64 |
| L2 | 2, 4, 8, 16, 32, 64 |
| L3 | 2, 4, 8, 16, 32, 64 |

**Parámetros fijos:** configuración seleccionada en la Fase 1; dropout de 0.1 en las tres capas.

**Configuraciones:** 6 × 6 × 6 = 216.

**Salida:** seleccionar `L1*`, `L2*`, `L3*` en función de Dice, Accuracy, estabilidad y costo. Comparar con la configuración ganadora de la fase anterior. Si se observa una tendencia de mejora al llegar al límite de 64, considerar una extensión con 128 o 256 unidades/filtros, si la arquitectura y el hardware lo permiten.

### Fase 3 — Regularización mediante dropout

**Objetivo:** evaluar el efecto del dropout sobre el desempeño de validación y el sobreajuste.

| Parámetro | Valores candidatos |
|---|---|
| d1 | 0.0, 0.1, 0.2, 0.3 |
| d2 | 0.0, 0.1, 0.2, 0.3 |
| d3 | 0.0, 0.1, 0.2, 0.3 |

**Parámetros fijos:** configuración de entrenamiento seleccionada en la Fase 1 y densidades seleccionadas en la Fase 2.

**Configuraciones:** 4 × 4 × 4 = 64.

**Salida:** seleccionar `d1*`, `d2*`, `d3*` y determinar la configuración final candidata. Comparar curvas de entrenamiento y validación; verificar que el dropout esté activo únicamente durante el entrenamiento.

## 4. Distribución de responsabilidades

| Integrante | Fase | Responsabilidad | Configuraciones iniciales | Entrenamientos (4 folds) |
|---|---|---|---:|---:|
| Carlos Moyano | 1 | Preparar particiones comunes y evaluar epochs, batch size y optimizador | 56 | 224 |
| Pedro González | 2 | Evaluar todas las combinaciones con L1 en `[2, 4, 8]` y L2/L3 en el rango completo | 108 | 432 |
| Jordy Espinoza | 2 | Evaluar todas las combinaciones con L1 en `[16, 32, 64]` y L2/L3 en el rango completo | 108 | 432 |
| Isaac Mora | 3 | Evaluar dropout y consolidar la configuración final candidata | 64 | 256 |
| **Total** | | | **336** | **1344** |

La Fase 2 se divide entre dos integrantes porque concentra la mayor cantidad de configuraciones. Cada responsable registrará resultados con el mismo formato: identificador, parámetros, fold, semilla, Dice, Accuracy, pérdida, tiempo y observaciones.

**Dependencias y entregables:**

- Carlos entrega la configuración ganadora de la Fase 1 y las particiones reproducibles antes de iniciar los entrenamientos de la Fase 2.
- Pedro y Jordy pueden ejecutar sus bloques en paralelo; consolidarán sus resultados en una sola tabla y seleccionarán conjuntamente las densidades ganadoras, sin duplicar configuraciones entre ambos.
- Isaac recibe la configuración consolidada de las fases 1 y 2, ejecuta la Fase 3 y coordina el reentrenamiento y testing final con el equipo.
- Todos revisan y aprueban el ADR, incluyendo alternativas, evidencia, decisión, limitaciones y consecuencias.

Mientras esperan los resultados de la fase anterior, los responsables pueden preparar scripts, automatizar las matrices y verificar el registro de métricas, sin acceder a testing.

## 5. Resumen de experimentos

| Fase | Configuraciones teóricas | Configuraciones operativas iniciales | Entrenamientos con 4 folds |
|---|---:|---:|---:|
| 1. Entrenamiento | 88 | 56 | 224 |
| 2. Densidad | 216 | 216 | 864 |
| 3. Dropout | 64 | 64 | 256 |
| **Total** | **368** | **336** | **1344** |

Los 1344 entrenamientos corresponden a la matriz inicial y no incluyen el reentrenamiento final ni eventuales ampliaciones. Seleccionar por Dice medio de validación, utilizando Accuracy, estabilidad y costo como criterios complementarios. Si el costo es excesivo, acordar una reducción de la matriz antes de ejecutar, registrándola en el ADR.

## 6. Flujo de ejecución y criterios de avance

```mermaid
flowchart TD
    A[Preparar dataset y particiones] --> B[Fase 1: entrenamiento]
    B --> C[Seleccionar hiperparametros]
    C --> D[Fase 2: densidad de capas]
    D --> E[Seleccionar arquitectura]
    E --> F[Fase 3: dropout]
    F --> G{Mejora pendiente justificada?}
    G -->|Si| H[Redefinir rangos usando validacion]
    H --> B
    G -->|No| I[Congelar configuracion final]
    I --> J[Reentrenar con 32 imagenes]
    J --> K[Evaluar en 8 imagenes de testing]
    K --> L[Documentar decision en ADR]
```
El ADR registrará el contexto, alternativas evaluadas, configuración seleccionada, resultados de validación y testing, limitaciones y consecuencias. Si el testing no alcanza la meta, documentar el resultado sin reajustar el modelo sobre esas ocho imágenes.

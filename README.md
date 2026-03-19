# Mini proyecto de ciencia de datos

Este proyecto es un ejemplo chico y didáctico para practicar conceptos básicos de ciencia de datos con Python.

## Qué hace

- Carga un dataset CSV de rendimiento estudiantil.
- Calcula estadísticas descriptivas.
- Valida que los datos tengan formato correcto.
- Mide correlación entre variables y la nota final.
- Ajusta una regresión lineal simple usando horas de estudio.
- Resume el error del modelo para interpretar mejor la predicción.
- Muestra un ranking con barras ASCII.
- Señala algunos hallazgos rápidos del dataset.

## Cómo ejecutarlo

```bash
python3 main.py
```

## Ejemplo simple de inteligencia artificial

También se agregó un archivo pensado para principiantes:

- `simple_ai_example.py`

Este script muestra una regresión lineal muy simple.

### Qué hace este código

- Usa una lista pequeña de horas de estudio y notas.
- "Entrena" un modelo de regresión lineal simple.
- Aprende una fórmula con una recta.
- Usa esa fórmula para predecir una nota nueva.

La idea principal es mostrar, paso a paso, cómo un programa puede aprender una relación entre datos de entrada y resultados.

### Cómo ejecutarlo

```bash
python3 simple_ai_example.py
```

### Qué vas a ver al ejecutarlo

- Los datos de ejemplo usados para entrenar.
- Los valores que aprende el modelo.
- La fórmula final de la recta.
- Una predicción para un nuevo caso.

### Por qué es útil para principiantes

- No usa librerías externas.
- Los datos son muy pequeños y fáciles de entender.
- El código tiene muchos comentarios explicando cada parte.
- Permite aprender la idea general de un modelo antes de usar herramientas más avanzadas.

## Qué conviene mirar

- `data/students_performance.csv`: los datos.
- `main.py`: la lógica del análisis.
- `simple_ai_example.py`: ejemplo básico de IA explicado paso a paso.

## Mejoras agregadas

- Comentarios y docstrings para entender mejor cada función.
- Validaciones del CSV con mensajes de error más claros.
- Más estadísticas: mediana y desviación estándar.
- Medición simple del error del modelo.
- Explicación más detallada de la predicción en `simple_ai_example.py`.

## Ideas para practicar

1. Agregar más estudiantes al CSV.
2. Crear una columna nueva y analizar si se relaciona con la nota.
3. Cambiar la regresión para usar otra variable.
4. Rehacer el mismo proyecto con `pandas`.

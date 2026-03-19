from __future__ import annotations

import csv
import math
from pathlib import Path
from statistics import mean, median


BASE_DIR = Path(__file__).resolve().parent
DATA_FILE = BASE_DIR / "data" / "students_performance.csv"
NUMERIC_FIELDS = (
    "study_hours",
    "sleep_hours",
    "social_media_hours",
    "attendance_percent",
    "final_score",
)


def load_dataset(path: Path) -> list[dict[str, float | str]]:
    """Carga el CSV y convierte las columnas numéricas a float."""

    with path.open(newline="", encoding="utf-8") as file:
        reader = csv.DictReader(file)
        rows: list[dict[str, float | str]] = []
        for line_number, row in enumerate(reader, start=2):
            rows.append(
                {
                    "student": require_text(row, "student", line_number),
                    "study_hours": require_float(row, "study_hours", line_number),
                    "sleep_hours": require_float(row, "sleep_hours", line_number),
                    "social_media_hours": require_float(row, "social_media_hours", line_number),
                    "attendance_percent": require_float(row, "attendance_percent", line_number),
                    "final_score": require_float(row, "final_score", line_number),
                }
            )
    return rows


def require_text(row: dict[str, str], key: str, line_number: int) -> str:
    """Devuelve texto no vacío o lanza un error claro para aprender a depurar datos."""

    value = row.get(key, "").strip()
    if not value:
        raise ValueError(f"Falta el valor '{key}' en la fila {line_number}.")
    return value


def require_float(row: dict[str, str], key: str, line_number: int) -> float:
    """Convierte una columna a float con un mensaje útil si el dato es inválido."""

    raw_value = row.get(key, "").strip()
    if not raw_value:
        raise ValueError(f"Falta el valor '{key}' en la fila {line_number}.")

    try:
        return float(raw_value)
    except ValueError as error:
        raise ValueError(
            f"El valor '{raw_value}' de la columna '{key}' en la fila {line_number} no es numérico."
        ) from error


def column(rows: list[dict[str, float | str]], key: str) -> list[float]:
    """Extrae una lista numérica de una columna del dataset."""

    return [float(row[key]) for row in rows]


def describe(values: list[float]) -> dict[str, float]:
    """Calcula un pequeño resumen estadístico de una lista."""

    return {
        "min": min(values),
        "max": max(values),
        "mean": mean(values),
        "median": median(values),
        "std_dev": standard_deviation(values),
    }


def correlation(x: list[float], y: list[float]) -> float:
    """Calcula correlación de Pearson sin usar librerías externas."""

    x_mean = mean(x)
    y_mean = mean(y)
    numerator = sum((x_i - x_mean) * (y_i - y_mean) for x_i, y_i in zip(x, y))
    x_denominator = math.sqrt(sum((x_i - x_mean) ** 2 for x_i in x))
    y_denominator = math.sqrt(sum((y_i - y_mean) ** 2 for y_i in y))

    if x_denominator == 0 or y_denominator == 0:
        return 0.0

    return numerator / (x_denominator * y_denominator)


def simple_linear_regression(x: list[float], y: list[float]) -> tuple[float, float]:
    """Ajusta una recta y = intercepto + pendiente * x."""

    x_mean = mean(x)
    y_mean = mean(y)
    numerator = sum((x_i - x_mean) * (y_i - y_mean) for x_i, y_i in zip(x, y))
    denominator = sum((x_i - x_mean) ** 2 for x_i in x)

    if denominator == 0:
        return y_mean, 0.0

    slope = numerator / denominator
    intercept = y_mean - slope * x_mean
    return intercept, slope


def predict_score(study_hours: float, intercept: float, slope: float) -> float:
    """Usa el modelo lineal para estimar una nota."""

    return intercept + slope * study_hours


def standard_deviation(values: list[float]) -> float:
    """Calcula desviación estándar poblacional de forma simple."""

    average = mean(values)
    variance = sum((value - average) ** 2 for value in values) / len(values)
    return math.sqrt(variance)


def ascii_bar(label: str, value: float, scale: float = 1.0) -> str:
    """Construye una barra de texto para mostrar resultados en consola."""

    bar_length = max(1, int(value / scale))
    return f"{label:<20} {'#' * bar_length} {value:.1f}"


def print_header(title: str) -> None:
    print(f"\n{title}")
    print("-" * len(title))


def validate_dataset(rows: list[dict[str, float | str]]) -> None:
    """Hace chequeos básicos para detectar problemas comunes en el CSV."""

    if not rows:
        raise ValueError("El dataset está vacío.")

    for index, row in enumerate(rows, start=1):
        for field in NUMERIC_FIELDS:
            value = float(row[field])
            if field in {"study_hours", "sleep_hours", "social_media_hours"} and value < 0:
                raise ValueError(f"La fila {index} tiene un valor negativo en '{field}'.")
            if field == "attendance_percent" and not 0 <= value <= 100:
                raise ValueError(f"La fila {index} tiene asistencia fuera de rango: {value}.")
            if field == "final_score" and not 0 <= value <= 100:
                raise ValueError(f"La fila {index} tiene nota fuera de rango: {value}.")


def find_extreme_students(rows: list[dict[str, float | str]]) -> tuple[dict[str, float | str], dict[str, float | str]]:
    """Devuelve el estudiante con mejor y peor nota."""

    best_student = max(rows, key=lambda row: float(row["final_score"]))
    worst_student = min(rows, key=lambda row: float(row["final_score"]))
    return best_student, worst_student


def residual_summary(
    x_values: list[float], y_values: list[float], intercept: float, slope: float
) -> tuple[float, float]:
    """Resume el error medio absoluto del modelo y su mayor error."""

    absolute_errors = [
        abs(real_score - predict_score(study_hours, intercept, slope))
        for study_hours, real_score in zip(x_values, y_values)
    ]
    return mean(absolute_errors), max(absolute_errors)


def main() -> None:
    rows = load_dataset(DATA_FILE)
    validate_dataset(rows)

    study_hours = column(rows, "study_hours")
    sleep_hours = column(rows, "sleep_hours")
    social_media_hours = column(rows, "social_media_hours")
    attendance = column(rows, "attendance_percent")
    final_scores = column(rows, "final_score")
    best_student, worst_student = find_extreme_students(rows)

    print("Mini proyecto de ciencia de datos: rendimiento estudiantil")
    print(f"Observaciones cargadas: {len(rows)}")

    print_header("1. Vista rápida del dataset")
    for row in rows[:5]:
        print(row)

    print_header("2. Estadísticas descriptivas")
    summaries = {
        "Horas de estudio": describe(study_hours),
        "Horas de sueño": describe(sleep_hours),
        "Horas en redes": describe(social_media_hours),
        "Asistencia (%)": describe(attendance),
        "Nota final": describe(final_scores),
    }
    for label, stats in summaries.items():
        print(
            f"{label:<18} min={stats['min']:.1f} max={stats['max']:.1f} "
            f"promedio={stats['mean']:.2f} mediana={stats['median']:.2f} "
            f"desv={stats['std_dev']:.2f}"
        )

    print_header("3. Correlación con la nota final")
    correlations = {
        "Horas de estudio": correlation(study_hours, final_scores),
        "Horas de sueño": correlation(sleep_hours, final_scores),
        "Horas en redes": correlation(social_media_hours, final_scores),
        "Asistencia": correlation(attendance, final_scores),
    }
    for label, value in sorted(correlations.items(), key=lambda item: abs(item[1]), reverse=True):
        print(f"{label:<18} r = {value:.3f}")

    intercept, slope = simple_linear_regression(study_hours, final_scores)
    predicted_for_6_hours = predict_score(6, intercept, slope)
    mean_absolute_error, max_error = residual_summary(
        study_hours, final_scores, intercept, slope
    )

    print_header("4. Modelo simple de predicción")
    print(f"Modelo: nota_final = {intercept:.2f} + {slope:.2f} * horas_de_estudio")
    print(f"Predicción para 6 horas de estudio: {predicted_for_6_hours:.2f}")
    print(f"Error medio absoluto dentro del dataset: {mean_absolute_error:.2f}")
    print(f"Mayor error observado: {max_error:.2f}")

    print_header("5. Promedio de nota por estudiante (barra ASCII)")
    ranking = sorted(rows, key=lambda row: float(row["final_score"]), reverse=True)
    for row in ranking:
        print(ascii_bar(str(row["student"]), float(row["final_score"]), scale=2))

    print_header("6. Hallazgos rápidos")
    print(
        f"Mejor nota: {best_student['student']} con {float(best_student['final_score']):.1f}"
    )
    print(
        f"Nota más baja: {worst_student['student']} con {float(worst_student['final_score']):.1f}"
    )
    strongest_factor, strongest_value = max(
        correlations.items(), key=lambda item: abs(item[1])
    )
    print(f"Factor más relacionado con la nota final: {strongest_factor} (r = {strongest_value:.3f})")

    print_header("7. Ideas para seguir aprendiendo")
    print("1. Cambiá valores del CSV y volvé a correr el script.")
    print("2. Agregá nuevas columnas, por ejemplo edad o horas de ejercicio.")
    print("3. Probá separar datos en entrenamiento y prueba.")
    print("4. Reescribí el análisis usando pandas y matplotlib.")


if __name__ == "__main__":
    main()

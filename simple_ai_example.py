from __future__ import annotations


# Este archivo muestra un ejemplo MUY simple de inteligencia artificial.
# En este caso usamos regresion lineal, que sirve para encontrar una relacion
# entre una entrada (x) y una salida (y).
#
# Idea del ejemplo:
# - x = horas de estudio
# - y = nota obtenida
#
# El objetivo es construir una formula parecida a:
# nota = intercepto + pendiente * horas_de_estudio
#
# Con esa formula, despues podemos hacer predicciones para nuevos valores.


def mean(values: list[float]) -> float:
    """Calcula el promedio de una lista de numeros."""

    return sum(values) / len(values)


def train_linear_regression(x_values: list[float], y_values: list[float]) -> tuple[float, float]:
    """
    Entrena una regresion lineal simple usando una formula matematica directa.

    Devuelve dos valores:
    - intercept: donde arranca la recta
    - slope: cuanto sube la recta por cada unidad de x
    """

    # Calculamos el promedio de X y de Y.
    # Esto nos ayuda a encontrar la recta que mejor se ajusta a los datos.
    x_mean = mean(x_values)
    y_mean = mean(y_values)

    # Esta parte calcula el numerador de la pendiente.
    # Mide como cambian X e Y juntas.
    numerator = 0.0
    for x, y in zip(x_values, y_values):
        numerator += (x - x_mean) * (y - y_mean)

    # Esta parte calcula el denominador de la pendiente.
    # Mide cuanto varian los valores de X.
    denominator = 0.0
    for x in x_values:
        denominator += (x - x_mean) ** 2

    # Si todos los valores de X fueran iguales, no se puede calcular una pendiente.
    # En ese caso devolvemos una recta horizontal.
    if denominator == 0:
        return y_mean, 0.0

    # Formula de la pendiente.
    slope = numerator / denominator

    # Una vez que tenemos la pendiente, calculamos el intercepto.
    intercept = y_mean - slope * x_mean

    return intercept, slope


def predict(hours_of_study: float, intercept: float, slope: float) -> float:
    """Usa el modelo entrenado para predecir una nota."""

    # Aplicamos la formula de la recta.
    return intercept + slope * hours_of_study


def explain_prediction(hours_of_study: float, intercept: float, slope: float) -> None:
    """Muestra el cálculo paso a paso para que se vea qué hace el modelo."""

    predicted_score = predict(hours_of_study, intercept, slope)
    print("\n4. Prediccion")
    print(f"Usamos la formula: nota = {intercept:.2f} + {slope:.2f} * {hours_of_study}")
    print(f"Resultado: nota = {predicted_score:.2f}")


def main() -> None:
    # Paso 1:
    # Creamos un dataset muy pequeño a mano.
    # Cada posicion de x_values se corresponde con la misma posicion de y_values.
    #
    # Ejemplo:
    # - 1 hora de estudio -> nota 55
    # - 2 horas de estudio -> nota 60
    # - etc.
    x_values = [1, 2, 3, 4, 5, 6]
    y_values = [55, 60, 65, 70, 75, 80]

    print("Ejemplo simple de inteligencia artificial con Python")
    print("Modelo: regresion lineal")

    # Paso 2:
    # Entrenamos el modelo.
    # En este ejemplo, "entrenar" significa calcular la mejor recta
    # que pasa cerca de los puntos del dataset.
    intercept, slope = train_linear_regression(x_values, y_values)

    print("\n1. Datos de entrenamiento")
    for hours, score in zip(x_values, y_values):
        print(f"Horas de estudio: {hours} -> Nota: {score}")

    print("\n2. Parametros aprendidos por el modelo")
    print(f"Intercepto: {intercept:.2f}")
    print(f"Pendiente: {slope:.2f}")

    # Paso 3:
    # Mostramos la formula final aprendida.
    print("\n3. Formula aprendida")
    print(f"nota = {intercept:.2f} + {slope:.2f} * horas_de_estudio")

    # Paso 4:
    # Usamos el modelo para predecir una nota nueva.
    # Este valor no estaba en la lista original.
    new_hours = 7
    explain_prediction(new_hours, intercept, slope)
    predicted_score = predict(new_hours, intercept, slope)
    print(f"Si una persona estudia {new_hours} horas, la nota estimada es {predicted_score:.2f}")

    # Paso 5:
    # Explicacion final para principiantes.
    print("\n5. Explicacion simple")
    print("El programa mira ejemplos anteriores y aprende una recta.")
    print("Despues usa esa recta para estimar resultados nuevos.")
    print("Eso es una forma muy basica de aprendizaje automatico.")
    print("En este caso, cada hora extra de estudio suma 5 puntos porque la pendiente es 5.")


if __name__ == "__main__":
    main()

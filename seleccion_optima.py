"""Script para seleccionar predicciones óptimas basadas en un modelo entero binario."""
from __future__ import annotations

import pathlib
from typing import Dict, Tuple

import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import pandas as pd
import pulp

# Parámetros configurables
ALPHA = 1.0
BETA = 1.0
GAMMA = 1.0
TAU = 0.3  # Umbral mínimo para P_FINAL
MAX_SELECCIONES = 15  # Capacidad máxima permitida

# Archivos de entrada y salida
INPUT_FILE = pathlib.Path("fechas_causa_clasificacion.xlsx")
INPUT_SHEET = "Fechas_Causa_Clasificacion"
OUTPUT_FILE = pathlib.Path("seleccion_optima.xlsx")
OUTPUT_PLOT = pathlib.Path("grafico_seleccion.png")


def cargar_datos() -> pd.DataFrame:
    """Carga los datos desde el archivo Excel de entrada."""
    df = pd.read_excel(INPUT_FILE, sheet_name=INPUT_SHEET)
    return df


def construir_modelo(df: pd.DataFrame) -> Tuple[pulp.LpProblem, Dict[int, pulp.LpVariable]]:
    """Construye el modelo de optimización entero binario usando PuLP."""
    model = pulp.LpProblem("Seleccion_Optima", sense=pulp.LpMaximize)

    decision_vars: Dict[int, pulp.LpVariable] = {}

    # Función objetivo
    terms = []
    for idx, row in df.iterrows():
        if row.get("P_FINAL", 0) >= TAU:
            var = pulp.LpVariable(f"x_{idx}", lowBound=0, upBound=1, cat=pulp.LpBinary)
            decision_vars[idx] = var
            freq = row.get("FREQ_C", 0)
            horas = row.get("HORAS_INTERFERENCIAS_DECIMAL", 0)
            p_final = row.get("P_FINAL", 0)
            coeff = ALPHA * freq + BETA * horas + GAMMA * p_final
            terms.append(coeff * var)
        else:
            # Variables implícitamente fijadas a 0 (no se crean en el modelo)
            continue

    if terms:
        model += pulp.lpSum(terms)
    else:
        model += 0

    # Restricción de capacidad máxima
    if decision_vars:
        model += pulp.lpSum(decision_vars.values()) <= MAX_SELECCIONES, "Capacidad_Maxima"

    return model, decision_vars


def resolver_modelo(model: pulp.LpProblem) -> None:
    """Resuelve el modelo de optimización."""
    model.solve()


def marcar_seleccion(df: pd.DataFrame, decision_vars: Dict[int, pulp.LpVariable]) -> pd.DataFrame:
    """Añade la columna SELECCIONADO según el resultado del modelo."""
    seleccionados = []
    for idx in df.index:
        var = decision_vars.get(idx)
        if var is None:
            seleccionados.append(0)
        else:
            seleccionados.append(int(pulp.value(var) > 0.5))
    df_resultado = df.copy()
    df_resultado["SELECCIONADO"] = seleccionados
    return df_resultado


def guardar_excel(df: pd.DataFrame) -> None:
    """Guarda los datos con la columna de selección en un archivo Excel."""
    df.to_excel(OUTPUT_FILE, index=False)


def graficar_seleccion(df: pd.DataFrame) -> None:
    """Genera y guarda el gráfico de días seleccionados con interferencias."""
    df_sel = df[df["SELECCIONADO"] == 1].copy()
    if df_sel.empty:
        # Si no hay seleccionados, crear un gráfico vacío con mensaje.
        fig, ax = plt.subplots(figsize=(10, 6))
        ax.set_title("Días seleccionados con interferencias")
        ax.set_xlabel("Fecha")
        ax.set_ylabel("Cantidad de interferencias seleccionadas")
        ax.text(0.5, 0.5, "No hay datos seleccionados", transform=ax.transAxes,
                ha="center", va="center")
        fig.savefig(OUTPUT_PLOT, bbox_inches="tight")
        plt.close(fig)
        return

    # Asegurar que la columna FECHA sea datetime
    df_sel["FECHA"] = pd.to_datetime(df_sel["FECHA"])
    interferencias_por_dia = df_sel.groupby("FECHA")["PRED_REDONDEADA"].sum().reset_index()

    fig, ax = plt.subplots(figsize=(10, 6))
    ax.plot(
        interferencias_por_dia["FECHA"],
        interferencias_por_dia["PRED_REDONDEADA"],
        marker="o",
        linestyle="-",
    )
    ax.set_title("Días seleccionados con interferencias")
    ax.set_xlabel("Fecha")
    ax.set_ylabel("Cantidad de interferencias seleccionadas")
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y-%m-%d"))
    plt.xticks(rotation=45)
    fig.tight_layout()
    fig.savefig(OUTPUT_PLOT, bbox_inches="tight")
    plt.close(fig)


def imprimir_resumen(df: pd.DataFrame) -> None:
    """Imprime el resumen de filas seleccionadas y suma de horas de interferencia."""
    df_sel = df[df["SELECCIONADO"] == 1]
    num_filas = len(df_sel)
    total_horas = df_sel["HORAS_INTERFERENCIAS_DECIMAL"].sum()
    print(f"Número de filas seleccionadas: {num_filas}")
    print(f"Suma total de horas de interferencia esperadas: {total_horas:.2f}")


def main() -> None:
    datos = cargar_datos()
    modelo, decision_vars = construir_modelo(datos)
    resolver_modelo(modelo)
    resultado = marcar_seleccion(datos, decision_vars)
    guardar_excel(resultado)
    graficar_seleccion(resultado)
    imprimir_resumen(resultado)


if __name__ == "__main__":
    main()

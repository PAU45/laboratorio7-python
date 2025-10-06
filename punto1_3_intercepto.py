"""Punto 1.3 - Intercepto (β0) de la regresión lineal simple.

Estilo alineado al notebook: cálculo directo, scatter con DataFrame.plot,
recta de regresión y anotación ligera del intercepto.
"""

from pathlib import Path
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

POSSIBLE_FILES = ['ingreso-3.csv']

def cargar_datos():
    for name in POSSIBLE_FILES:
        p = Path(name)
        if p.exists():
            df = pd.read_csv(p)
            if 'horas' not in df.columns or 'ingreso' not in df.columns:
                raise ValueError('Columnas requeridas faltantes.')
            return df[['horas', 'ingreso']].astype(float).dropna()
    raise FileNotFoundError('No se encontró archivo de datos.')

def coeficientes(x: np.ndarray, y: np.ndarray):
    xm = x.mean(); ym = y.mean()
    den = np.sum((x - xm)**2)
    if den == 0:
        raise ZeroDivisionError('Varianza de X cero.')
    beta1 = np.sum((x - xm)*(y - ym)) / den
    beta0 = ym - beta1 * xm
    return beta0, beta1

if __name__ == '__main__':
    df = cargar_datos()
    x = df['horas'].to_numpy(); y = df['ingreso'].to_numpy()
    beta0, beta1 = coeficientes(x, y)
    print('=== Punto 1.3: Intercepto ===')
    print(f'Intercepto (β0): {beta0:.4f}')

    # Gráfico estilo notebook
    fig, ax = plt.subplots(figsize=(8, 4.3))
    df.plot(x='horas', y='ingreso', kind='scatter', ax=ax, alpha=0.7, color='#1f77b4')
    xs = np.linspace(x.min(), x.max(), 200)
    ax.plot(xs, beta0 + beta1 * xs, color='red', linewidth=2, label='Recta')

    # Líneas guía y anotación de β0 (solo simbólica porque x=0 está fuera del rango real)
    ax.axhline(beta0, color='gray', linestyle=':', linewidth=1, alpha=0.7)
    ax.text(0.02, 0.97, f"β₀ = {beta0:,.0f}", transform=ax.transAxes,
            va='top', ha='left', fontsize=10,
            bbox=dict(facecolor='white', alpha=0.65, edgecolor='gray'))
    ax.set_title('Punto 1.3: Intercepto de la Regresión')
    ax.set_xlabel('Horas (semanal)')
    ax.set_ylabel('Ingreso mensual')
    ax.legend()
    fig.tight_layout()
    out = Path('punto1_3_plot.png')
    fig.savefig(out, dpi=120)
    print(f'Gráfico guardado en: {out.resolve()}')
    try:
        plt.show()
    except Exception:
        pass

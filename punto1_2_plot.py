from pathlib import Path
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter


POSSIBLE_FILES = ['ingreso-3.csv']

def cargar_datos():
  
    for name in POSSIBLE_FILES:
        p = Path(name)
        if p.exists():
            df = pd.read_csv(p)
            if 'horas' not in df.columns or 'ingreso' not in df.columns:
                raise ValueError(f"El archivo {name} debe tener columnas 'horas' y 'ingreso'.")
            before = len(df)
            df = df[['horas', 'ingreso']].astype(float).dropna()
            dropped = before - len(df)
            if dropped:
                print(f"[Aviso] Se eliminaron {dropped} filas con NA en 'horas'/'ingreso'.")
            return df
    raise FileNotFoundError(f"No se encontró ninguno de: {POSSIBLE_FILES}")

def ajustar_regresion(x: np.ndarray, y: np.ndarray):
    """Devuelve β0, β1, predicciones y R² para regresión lineal simple."""
    xm = x.mean(); ym = y.mean()
    den = np.sum((x - xm)**2)
    if den == 0:
        raise ZeroDivisionError('Varianza de X cero, no se puede ajustar el modelo.')
    beta1 = np.sum((x - xm)*(y - ym)) / den
    beta0 = ym - beta1 * xm
    y_hat = beta0 + beta1 * x
    sse = np.sum((y - y_hat)**2)
    sst = np.sum((y - ym)**2)
    r2 = 1 - sse / sst
    return beta0, beta1, y_hat, r2

if __name__ == '__main__':
    df = cargar_datos()
    x = df['horas'].to_numpy()
    y = df['ingreso'].to_numpy()
    beta0, beta1, y_hat, r2 = ajustar_regresion(x, y)

    
    r = np.corrcoef(x, y)[0, 1]

  
    print('Head (5 filas):')
    print(df.head(5))
    print('\nCoeficiente de correlación de Pearson (r):', round(r, 4))
    print(f"β₀ (intercepto): {beta0:.4f}")
    print(f"β₁ (pendiente): {beta1:.6f}")
    print(f"R²: {r2:.4f}\n")

   
    plt.style.use('default') 
    fig, ax = plt.subplots(figsize=(8, 4.3))
    df.plot(x='horas', y='ingreso', kind='scatter', ax=ax, color='#1f77b4', alpha=0.7)
    ax.set_title('Distribución horas vs ingreso (Punto 1.2)')
    ax.set_xlabel('Horas (semanal)')
    ax.set_ylabel('Ingreso mensual')


    xs = np.linspace(x.min(), x.max(), 200)
    ax.plot(xs, beta0 + beta1 * xs, color='red', linewidth=2, label='Recta')


    ax.text(
        0.02, 0.98,
        f"r={r:.3f}\nβ₀={beta0:.0f}\nβ₁={beta1:.0f}\nR²={r2:.3f}",
        transform=ax.transAxes,
        va='top', ha='left', fontsize=9,
        bbox=dict(facecolor='white', alpha=0.65, edgecolor='gray')
    )
    ax.legend()
    ax.yaxis.set_major_formatter(FuncFormatter(lambda v, pos: f"{int(v):,}".replace(',', '.')))
    fig.tight_layout()

    out = Path('punto1_2_plot.png')
    fig.savefig(out, dpi=120)
    print(f"Gráfico guardado en: {out.resolve()}")
    try:
        plt.show()
    except Exception:
        pass

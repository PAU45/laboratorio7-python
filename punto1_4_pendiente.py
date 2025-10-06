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
    print('=== Punto 1.4: Pendiente ===')
    print(f'Pendiente (β1): {beta1:.6f}')

    fig, ax = plt.subplots(figsize=(8, 4.3))
    df.plot(x='horas', y='ingreso', kind='scatter', ax=ax, alpha=0.7, color='#1f77b4')
    xs = np.linspace(x.min(), x.max(), 200)
    ys = beta0 + beta1 * xs
    ax.plot(xs, ys, color='red', linewidth=2, label='Recta')

    x1, x2 = x.min(), x.max()
    y1, y2 = beta0 + beta1 * x1, beta0 + beta1 * x2
    ax.plot([x1, x2], [y1, y2], color='green', linewidth=2, alpha=0.35, label='Segmento β₁')
    ax.annotate(
        f"Δy={y2 - y1:.0f}\nΔx={x2 - x1:.2f}\nβ₁≈{beta1:.1f}",
        xy=((x1 + x2)/2, (y1 + y2)/2),
        xytext=(10, 10), textcoords='offset points',
        fontsize=9,
        bbox=dict(facecolor='white', alpha=0.65, edgecolor='gray')
    )
    ax.set_title('Punto 1.4: Pendiente de la Regresión')
    ax.set_xlabel('Horas (semanal)')
    ax.set_ylabel('Ingreso mensual')
    ax.legend()
    fig.tight_layout()
    out = Path('punto1_4_plot.png')
    fig.savefig(out, dpi=120)
    print(f'Gráfico guardado en: {out.resolve()}')
    try:
        plt.show()
    except Exception:
        pass

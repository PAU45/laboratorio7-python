
from pathlib import Path
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter

POSSIBLE_FILES = ['ingreso.csv', 'ingreso-3.csv']

def cargar_datos():

    for name in POSSIBLE_FILES:
        p = Path(name)
        if p.exists():
            df = pd.read_csv(p)
            if 'horas' not in df.columns or 'ingreso' not in df.columns:
                raise ValueError(
                    f"El archivo {name} debe tener columnas 'horas' y 'ingreso'. Columnas presentes: {list(df.columns)}"
                )
           
            before = len(df)
            df = df[['horas', 'ingreso']].astype(float).dropna()
            dropped = before - len(df)
            if dropped:
                print(f"[Aviso] Se eliminaron {dropped} filas con NA en 'horas'/'ingreso'.")
            return df
    raise FileNotFoundError(f"No se encontró ninguno de estos archivos: {POSSIBLE_FILES}")

def ajustar_regresion_simple(x: np.ndarray, y: np.ndarray):

    xm = x.mean(); ym = y.mean()
    num = np.sum((x - xm) * (y - ym))
    den = np.sum((x - xm) ** 2)
    if den == 0:
        raise ZeroDivisionError('Varianza de X cero. No se puede ajustar.')

    beta1 = num / den
    beta0 = ym - beta1 * xm
    y_hat = beta0 + beta1 * x

    residuals = y - y_hat
    sse = np.sum(residuals ** 2)
    sst = np.sum((y - ym) ** 2)
    r2 = 1 - sse / sst

    n = len(x)
    # Varianza residual estimada
    sigma2 = sse / (n - 2)
    se_beta1 = np.sqrt(sigma2 / den)
    se_beta0 = np.sqrt(sigma2 * (1 / n + (xm ** 2) / den))

    return dict(
        beta0=beta0,
        beta1=beta1,
        y_hat=y_hat,
        r2=r2,
        sse=sse,
        sst=sst,
        se_beta0=se_beta0,
        se_beta1=se_beta1,
    )

if __name__ == '__main__':
    df = cargar_datos()
    x = df['horas'].to_numpy()
    y = df['ingreso'].to_numpy()

    results = ajustar_regresion_simple(x, y)
    beta0 = results['beta0']; beta1 = results['beta1']
    y_hat = results['y_hat']; r2 = results['r2']
    sse = results['sse']; sst = results['sst']
    se_b0 = results['se_beta0']; se_b1 = results['se_beta1']

    print('=== Punto 1.1: Modelo Regresión Lineal Simple ===')
    print(f"Intercepto (β0): {beta0:.4f} (EE={se_b0:.4f})")
    print(f"Pendiente  (β1): {beta1:.6f} (EE={se_b1:.6f})")
    print(f"R^2: {r2:.4f}")
    print(f"SSE: {sse:,.2f}")
    print(f"SST: {sst:,.2f}")
    print('\nPrimeras 5 filas (horas, ingreso_real, ingreso_pred):')
    for h, real, pred in list(zip(x, y, y_hat))[:5]:
        print(f'  {h:.3f}\t{real:.2f}\t{pred:.2f}')

 
    USE_JITTER = True
    POINT_ALPHA = 0.40
    POINT_SIZE = 34
    COLORS = {
        'scatter': '#1f77b4',
        'line': '#d62728',
        'conf': '#ff9896'
    }

    plt.style.use('seaborn-v0_8-whitegrid')
    fig, ax = plt.subplots(figsize=(8.2, 5.3))

    if USE_JITTER:
        rng = np.random.default_rng(2024)
        x_plot = x + rng.normal(0, 0.018, size=len(x))
    else:
        x_plot = x

    n = len(x)
    xm = x.mean()
    Sxx = np.sum((x - xm) ** 2)
    sigma2 = sse / (n - 2)
    s = np.sqrt(sigma2)
    x_line = np.linspace(x.min(), x.max(), 250)
    y_line = beta0 + beta1 * x_line
    se_mean = s * np.sqrt(1 / n + (x_line - xm) ** 2 / Sxx)
    t_val = 1.96
    upper = y_line + t_val * se_mean
    lower = y_line - t_val * se_mean

    ax.scatter(
        x_plot, y,
        alpha=POINT_ALPHA,
        s=POINT_SIZE,
        color=COLORS['scatter'],
        edgecolor='white', linewidth=0.5,
        label='Datos'
    )
    ax.fill_between(x_line, lower, upper, color=COLORS['conf'], alpha=0.28, label='IC 95% media')
    ax.plot(x_line, y_line, color=COLORS['line'], linewidth=2.3, label='Recta ajustada')

    ax.set_xlabel('Horas de trabajo semanal', fontsize=11)
    ax.set_ylabel('Ingreso mensual', fontsize=11)
    ax.set_title('Punto 1.1: Regresión Lineal Simple (Ingreso ~ Horas)', fontsize=14, pad=12)

    ax.yaxis.set_major_formatter(FuncFormatter(lambda v, pos: f"{int(v):,}".replace(',', '.')))

    info_box = (
        f"β₀ = {beta0:,.0f}\nβ₁ = {beta1:,.0f}\nEE(β₀)={se_b0:,.0f}\nEE(β₁)={se_b1:,.0f}\nR² = {r2:.3f}"
    )
    ax.text(
        0.02, 0.98, info_box,
        transform=ax.transAxes,
        va='top', ha='left', fontsize=10,
        bbox=dict(facecolor='white', alpha=0.78, boxstyle='round,pad=0.45', edgecolor='#777')
    )

    ax.set_xlim(x.min() - 0.18, x.max() + 0.18)
    y_pad = (y.max() - y.min()) * 0.07
    ax.set_ylim(y.min() - y_pad, y.max() + y_pad)
    ax.legend(frameon=True, fancybox=True, framealpha=0.9, loc='upper left')
    for spine in ['top', 'right']:
        ax.spines[spine].set_visible(False)
    plt.tight_layout()

    out_path = Path('punto1_1_plot.png')
    fig.savefig(out_path, dpi=140)
    print(f"Gráfico guardado en: {out_path.resolve()}")
    try:
        plt.show()
    except Exception:
        pass

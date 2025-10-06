from __future__ import annotations
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt


try:
    import seaborn as sns  # type: ignore
    HAS_SEABORN = True
except ModuleNotFoundError:
    HAS_SEABORN = False


original_df = pd.DataFrame({
    'x1': [1, 2, 3, 4, 5, 6],
    'x2': [1, 2, 3, 1, 2, 7],
    'x3': [32, 30, np.nan, np.nan, 27, 44],
    'x4': [102, 121, 343, np.nan, 121, 125]
})

def imputar_media(df: pd.DataFrame) -> pd.DataFrame:
  
    df2 = df.copy()
    for col in df2.columns:
        if pd.api.types.is_numeric_dtype(df2[col]):
            mean_val = df2[col].mean()
            
            df2[col] = df2[col].fillna(mean_val)
    return df2

if __name__ == '__main__':
    print('=== Punto 2: Imputación por la Media ===')
    print('\nDataFrame original:')
    print(original_df)

    na_counts = original_df.isna().sum()
    print('\nConteo de NaN por columna:')
    print(na_counts)

    medias = original_df.mean(numeric_only=True)
    print('\nMedias (usadas para imputación):')
    print(medias)

    imputado = imputar_media(original_df)

    print('\nDataFrame imputado:')
    print(imputado)

    print('\nConteo de NaN después de imputar (debe ser 0 en cada columna):')
    print(imputado.isna().sum())

    if imputado.isna().any().any():
        print('\n[ADVERTENCIA] Aún existen NaN tras la imputación.')
    else:
        print('\nImputación completada sin NaN restantes.')


    if HAS_SEABORN:
        plt.style.use('seaborn-v0_8-whitegrid')
        sns.set_palette('Set2')
    else:
        plt.style.use('default')

    fig, ax = plt.subplots(figsize=(4, 2.2))
    ax.imshow(original_df.isna(), aspect='auto', cmap='Reds', interpolation='nearest')
    ax.set_xticks(range(len(original_df.columns)))
    ax.set_xticklabels(original_df.columns)
    ax.set_yticks(range(len(original_df)))
    ax.set_yticklabels(range(len(original_df)))
    ax.set_title('Mapa de NaN (antes)')
    for spine in ['top','right','left','bottom']:
        ax.spines[spine].set_visible(False)
    plt.tight_layout()
    plt.savefig('punto2_mapa_nan.png', dpi=130)

    # 2. Barras de cantidad de NaN
    fig, ax = plt.subplots(figsize=(4, 3))
    na_counts.plot(kind='bar', color='#d62728', ax=ax)
    ax.set_title('Conteo de NaN por columna')
    ax.set_ylabel('Cantidad')
    for i, v in enumerate(na_counts):
        ax.text(i, v + 0.05, str(v), ha='center', va='bottom', fontsize=9)
    plt.tight_layout()
    plt.savefig('punto2_barras_nan.png', dpi=130)


    cols_imputadas = [c for c in original_df.columns if original_df[c].isna().any()]
    if cols_imputadas:
       
        fig, axes = plt.subplots(1, len(cols_imputadas), figsize=(5*len(cols_imputadas), 4))
        if len(cols_imputadas) == 1:
            axes = [axes]
        for ax, col in zip(axes, cols_imputadas):
            original_vals = original_df[col].tolist()
            imput_vals = imputado[col].tolist()
            if HAS_SEABORN:
                df_comp = pd.DataFrame({
                    'valor': pd.concat([original_df[col], imputado[col]], ignore_index=True),
                    'estado': ['Original'] * len(original_df) + ['Imputado'] * len(imputado)
                })
                sns.boxplot(data=df_comp, x='estado', y='valor', ax=ax)
            else:
                ax.boxplot([original_vals, imput_vals], labels=['Original', 'Imputado'])
            ax.set_title(f'Boxplot {col}')
        plt.tight_layout()
        plt.savefig('punto2_boxplots.png', dpi=130)

      
        fig, axes = plt.subplots(len(cols_imputadas), 1, figsize=(5, 3.2*len(cols_imputadas)))
        if len(cols_imputadas) == 1:
            axes = [axes]
        for ax, col in zip(axes, cols_imputadas):
            if HAS_SEABORN:
                sns.histplot(original_df[col], kde=False, color='#1f77b4', alpha=0.6, bins=5, label='Original', ax=ax)
                sns.histplot(imputado[col], kde=False, color='#ff7f0e', alpha=0.5, bins=5, label='Imputado', ax=ax)
            else:
                ax.hist(original_df[col].dropna(), bins=5, color='#1f77b4', alpha=0.6, label='Original')
                ax.hist(imputado[col], bins=5, color='#ff7f0e', alpha=0.5, label='Imputado')
            ax.set_title(f'Histograma {col}')
            ax.legend()
        plt.tight_layout()
        plt.savefig('punto2_histogramas.png', dpi=130)

    print('\nGráficos guardados:')
    print('  - punto2_mapa_nan.png')
    print('  - punto2_barras_nan.png')
    if cols_imputadas:
        print('  - punto2_boxplots.png')
        print('  - punto2_histogramas.png')

    try:
        plt.show()
    except Exception:
        pass

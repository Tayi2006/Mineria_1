# Paquete: Analisis de Datos Exploratorios (EDA)
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import math
from abc import ABC, abstractmethod

# Modelos No Supervisados
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.cluster import KMeans, AgglomerativeClustering
from sklearn.manifold import TSNE, trustworthiness
from sklearn.metrics import silhouette_score, davies_bouldin_score, calinski_harabasz_score

# Utilidades para HAC (dendrogramas)
from scipy.cluster.hierarchy import linkage, dendrogram

class AnalisisEDA:

    def __init__(self, path=None, sep=",", decimal=".", index_col=None, nrows=None, df=None):
        if df is not None:
            self.__df = df.copy()
        elif path is not None:
            self.__df = self.__datosCargados(path, sep=sep, decimal=decimal, index_col=index_col, nrows=nrows)
        else:
            self.__df = pd.DataFrame()

    # Getter / Setter del DataFrame
    @property
    def df(self):
        return self.__df

    @df.setter
    def df(self, p_df):
        self.__df = p_df

    # Helpers
    def __validarDF(self):
        if self.__df is None or self.__df.empty:
            raise ValueError("El DataFrame esta vacio. Carga un dataset primero con cargarCSV() o pasando df=...")

    def __columnasNumericas(self):
        self.__validarDF()
        return self.__df.select_dtypes(include=["number"]).columns.tolist()

    def __columnasCategoricas(self):
        self.__validarDF()
        return self.__df.select_dtypes(include=["object", "category"]).columns.tolist()

    # Cargar el dataset
    def __datosCargados(self, path, sep=",", decimal=".", index_col=None, nrows=None):
        return pd.read_csv(
            path,
            sep=sep,
            decimal=decimal,
            index_col=index_col,
            nrows=nrows
        )

    def cargarCSV(self, path, sep=",", decimal=".", index_col=None, nrows=None):
        self.__df = self.__datosCargados(path, sep=sep, decimal=decimal, index_col=index_col, nrows=nrows)
        print(f"Dataset cargado. Dimensiones: {self.__df.shape}")
        return self.__df

    # Verificar tipos de datos
    def tipoDatos(self):
        self.__validarDF()
        print("Tipos de datos por columna:\n")
        print(self.__df.dtypes)

    # Resumen general
    def analisisGeneral(self, head=5):
        self.__validarDF()
        print("Dimensiones:", self.__df.shape)
        print("\nHead:\n")
        print(self.__df.head(head))

        print("\n" + "=" * 40)
        print("Estadisticas Descriptivas (numericas)")
        print("=" * 40)
        try:
            print(self.__df.describe(include=[np.number]).T)
        except Exception:
            print(self.__df.describe().T)

        return self.__df

    # Eliminar columnas irrelevantes
    def eliminarColumnas(self, columnas, inplace=True):
        self.__validarDF()
        if columnas is None or len(columnas) == 0:
            print("No se pasaron columnas para eliminar.")
            return self.__df

        existentes = [c for c in columnas if c in self.__df.columns]
        no_existen = [c for c in columnas if c not in self.__df.columns]

        if len(no_existen) > 0:
            print(f"Columnas que no existen (se ignoran): {no_existen}")

        if len(existentes) == 0:
            print("Ninguna de las columnas indicadas existe en el DataFrame.")
            return self.__df

        if inplace:
            self.__df.drop(columns=existentes, inplace=True)
            print(f"Columnas eliminadas: {existentes}")
            print(f"Dimensiones actuales: {self.__df.shape}")
            return self.__df
        else:
            df_nuevo = self.__df.drop(columns=existentes)
            print(f"Columnas eliminadas (sin modificar original): {existentes}")
            print(f"Dimensiones nuevas: {df_nuevo.shape}")
            return df_nuevo

    # Renombrar columnas
    def renombrarColumnas(self, nuevos_nombres, inplace=True):
        self.__validarDF()
        if nuevos_nombres is None or len(nuevos_nombres) == 0:
            print("No se paso diccionario de renombre.")
            return self.__df

        if inplace:
            self.__df.rename(columns=nuevos_nombres, inplace=True)
            print("Columnas renombradas.")
            return self.__df
        else:
            df_nuevo = self.__df.rename(columns=nuevos_nombres)
            print("Columnas renombradas (sin modificar original).")
            return df_nuevo

    # Eliminar filas duplicadas
    def eliminarDuplicados(self, inplace=True, keep="first"):
        self.__validarDF()
        antes = self.__df.shape[0]
        df_sin = self.__df.drop_duplicates(keep=keep)
        despues = df_sin.shape[0]
        print(f"Se eliminaron {antes - despues} filas duplicadas. Total actual: {despues} filas.")

        if inplace:
            self.__df = df_sin
            return self.__df
        return df_sin

    # Valores faltantes / nulos
    def valores_faltantes(self):
        self.__validarDF()
        missing = self.__df.isna().sum()
        print("Missing values por columna:\n")
        print(missing)
        return missing

    def eliminarNulos(self, inplace=True, how="any", subset=None):
        self.__validarDF()

        nulos_antes = int(self.__df.isnull().sum().sum())
        filas_antes = self.__df.shape[0]

        df_sin = self.__df.dropna(how=how, subset=subset)

        nulos_despues = int(df_sin.isnull().sum().sum())
        filas_despues = df_sin.shape[0]

        print(f"Valores nulos totales antes: {nulos_antes}")
        print(f"Filas eliminadas por nulos: {filas_antes - filas_despues}")
        print(f"Valores nulos restantes: {nulos_despues}")

        if inplace:
            self.__df = df_sin
            return self.__df
        return df_sin

    # Valores unicos
    def valores_unicos(self, columna):
        self.__validarDF()
        if columna not in self.__df.columns:
            print(f"La columna '{columna}' no existe.")
            return None

        vc = self.__df[columna].value_counts(dropna=False)
        print(f"Valores unicos en '{columna}':\n")
        print(vc)
        return vc


    # Convertir categóricas a dummies (one-hot)
    def categoricasADummies(self, columnas=None, drop_first=True, dummy_na=False, dtype=int, inplace=True, excluir=None):
        self.__validarDF()

        if excluir is None:
            excluir = []

        if columnas is None:
            columnas = self.__columnasCategoricas()

        columnas = [c for c in columnas if (c in self.__df.columns) and (c not in excluir)]

        if len(columnas) == 0:
            print("No hay columnas categóricas para convertir a dummies (o fueron excluidas).")
            return self.__df

        print(f"Columnas categóricas convertidas a dummies: {columnas}")

        df_nuevo = pd.get_dummies(
            self.__df,
            columns=columnas,
            drop_first=drop_first,
            dummy_na=dummy_na,
            dtype=dtype
        )

        if inplace:
            self.__df = df_nuevo
            print(f"Dimensiones actuales: {self.__df.shape}")
            return self.__df

        print(f"Dimensiones nuevas: {df_nuevo.shape}")
        return df_nuevo

    # Detectar valores atipicos (IQR)
    def detectarAtipicosIQR(self, columnas=None, factor=1.5):
        self.__validarDF()

        if columnas is None:
            columnas = self.__columnasNumericas()
        else:
            columnas = [c for c in columnas if c in self.__df.columns]

        if len(columnas) == 0:
            print("No hay columnas numericas para detectar atipicos.")
            return pd.DataFrame()

        filas_total = self.__df.shape[0]
        resumen = []

        for col in columnas:
            serie = self.__df[col].dropna()
            if serie.empty:
                continue

            q1 = float(serie.quantile(0.25))
            q3 = float(serie.quantile(0.75))
            iqr = q3 - q1
            lim_inf = q1 - factor * iqr
            lim_sup = q3 + factor * iqr

            mask_out = (self.__df[col] < lim_inf) | (self.__df[col] > lim_sup)
            n_out = int(mask_out.sum())
            pct_out = (n_out / filas_total) * 100 if filas_total > 0 else 0

            resumen.append([col, q1, q3, iqr, lim_inf, lim_sup, n_out, pct_out])

        df_resumen = pd.DataFrame(
            resumen,
            columns=["columna", "q1", "q3", "iqr", "lim_inf", "lim_sup", "n_atipicos", "pct_atipicos"]
        )

        print("Resumen de atipicos (IQR):\n")
        print(df_resumen.sort_values("n_atipicos", ascending=False))
        return df_resumen

    def eliminarAtipicosIQR(self, columnas=None, factor=1.5, inplace=True):
        self.__validarDF()

        if columnas is None:
            columnas = self.__columnasNumericas()
        else:
            columnas = [c for c in columnas if c in self.__df.columns]

        if len(columnas) == 0:
            print("No hay columnas numericas para eliminar atipicos.")
            return self.__df

        mask_keep = np.ones(len(self.__df), dtype=bool)

        for col in columnas:
            serie = self.__df[col].dropna()
            if serie.empty:
                continue

            q1 = float(serie.quantile(0.25))
            q3 = float(serie.quantile(0.75))
            iqr = q3 - q1
            lim_inf = q1 - factor * iqr
            lim_sup = q3 + factor * iqr

            mask_keep &= ~((self.__df[col] < lim_inf) | (self.__df[col] > lim_sup))

        antes = self.__df.shape[0]
        df_filtrado = self.__df.loc[mask_keep].copy()
        despues = df_filtrado.shape[0]

        print(f"Filas eliminadas por atipicos (IQR): {antes - despues}")
        print(f"Total actual: {despues} filas")

        if inplace:
            self.__df = df_filtrado
            return self.__df
        return df_filtrado

    # 9) Graficos
    def graficoBoxplot(self, columnas=None, ncols=3, dpi=150):
        self.__validarDF()

        if columnas is None:
            columnas = self.__columnasNumericas()
        else:
            columnas = [c for c in columnas if c in self.__df.columns]

        n = len(columnas)
        if n == 0:
            print("No hay variables numericas para boxplot.")
            return

        filas = math.ceil(n / ncols)
        fig, axes = plt.subplots(filas, ncols, figsize=(5 * ncols, 4 * filas), dpi=dpi)
        axes = np.array(axes).flatten()

        for i, col in enumerate(columnas):
            sns.boxplot(y=self.__df[col], ax=axes[i])
            axes[i].set_title(f"Boxplot de {col}", fontsize=10)
            axes[i].grid(True, linestyle="--", alpha=0.5)

        for j in range(i + 1, len(axes)):
            fig.delaxes(axes[j])

        plt.tight_layout()
        plt.show()

    def histogramas(self, columnas=None, bins=30, ncols=3, dpi=150):
        self.__validarDF()

        if columnas is None:
            columnas = self.__columnasNumericas()
        else:
            columnas = [c for c in columnas if c in self.__df.columns]

        n = len(columnas)
        if n == 0:
            print("No hay variables numericas para histogramas.")
            return

        filas = math.ceil(n / ncols)
        fig, axes = plt.subplots(filas, ncols, figsize=(5 * ncols, 4 * filas), dpi=dpi)
        axes = np.array(axes).flatten()

        for i, col in enumerate(columnas):
            axes[i].hist(self.__df[col].dropna(), bins=bins, edgecolor="black", alpha=0.7)
            axes[i].set_title(f"Histograma de {col}", fontsize=10)
            axes[i].set_xlabel(col)
            axes[i].set_ylabel("Frecuencia")
            axes[i].grid(True, linestyle="--", alpha=0.5)

        for j in range(i + 1, len(axes)):
            fig.delaxes(axes[j])

        plt.tight_layout()
        plt.show()

    def distribucionVariables(self, columnas=None, bins=30, kde=True, ncols=3, dpi=150):
        self.__validarDF()

        if columnas is None:
            columnas = self.__columnasNumericas()
        else:
            columnas = [c for c in columnas if c in self.__df.columns]

        n = len(columnas)
        if n == 0:
            print("No hay variables numericas para distribucion.")
            return

        filas = math.ceil(n / ncols)
        fig, axes = plt.subplots(filas, ncols, figsize=(5 * ncols, 4 * filas), dpi=dpi)
        axes = np.array(axes).flatten()

        for i, col in enumerate(columnas):
            sns.histplot(self.__df[col].dropna(), bins=bins, kde=kde, ax=axes[i])
            axes[i].set_title(f"Distribucion de {col}", fontsize=10)
            axes[i].set_xlabel(col)
            axes[i].set_ylabel("Frecuencia")
            axes[i].grid(True, linestyle="--", alpha=0.5)

        for j in range(i + 1, len(axes)):
            fig.delaxes(axes[j])

        plt.tight_layout()
        plt.show()

    def datosDensidad(self, columnas=None, ncols=3, dpi=150):
        self.__validarDF()

        if columnas is None:
            columnas = self.__columnasNumericas()
        else:
            columnas = [c for c in columnas if c in self.__df.columns]

        n = len(columnas)
        if n == 0:
            print("No hay variables numericas para densidad.")
            return

        filas = math.ceil(n / ncols)
        fig, axes = plt.subplots(filas, ncols, figsize=(5 * ncols, 4 * filas), dpi=dpi)
        axes = np.array(axes).flatten()

        for i, col in enumerate(columnas):
            sns.kdeplot(x=self.__df[col].dropna(), fill=True, ax=axes[i], linewidth=2)
            axes[i].set_title(f"Densidad de {col}", fontsize=10)
            axes[i].set_xlabel(col)
            axes[i].set_ylabel("Densidad")
            axes[i].grid(True, linestyle="--", alpha=0.5)

        for j in range(i + 1, len(axes)):
            fig.delaxes(axes[j])

        plt.tight_layout()
        plt.show()

    def correlaciones(self, method="pearson"):
        self.__validarDF()
        corr = self.__df.corr(numeric_only=True, method=method)
        print("Matriz de correlaciones:\n")
        print(corr)
        return corr

    def graficoCorrelacion(self, method="pearson", annot=True, fmt=".2f", dpi=150):
        self.__validarDF()
        corr = self.__df.corr(numeric_only=True, method=method)

        plt.figure(figsize=(12, 8), dpi=dpi)
        sns.heatmap(
            corr,
            vmin=-1, vmax=1,
            annot=annot, fmt=fmt,
            linewidths=0.5, linecolor="white",
            square=True
        )
        plt.title("Mapa de Calor de Correlaciones", fontsize=16)
        plt.xticks(rotation=45, ha="right")
        plt.yticks(rotation=0)
        plt.tight_layout()
        plt.show()

        return corr

    def graficosDispersion(self, columnas=None):
        self.__validarDF()

        if columnas is None:
            columnas = self.__columnasNumericas()
        else:
            columnas = [c for c in columnas if c in self.__df.columns]

        if len(columnas) < 2:
            print("No hay suficientes variables numericas para graficar dispersion.")
            return

        sns.pairplot(self.__df[columnas].dropna())
        plt.suptitle("Graficos de Dispersion por Pares", y=1.02)
        plt.show()

    def histogramaClase(self, columna_objetivo, dpi=150):
        self.__validarDF()
        if columna_objetivo not in self.__df.columns:
            print(f"La columna '{columna_objetivo}' no existe en el DataFrame.")
            return

        plt.figure(figsize=(8, 5), dpi=dpi)
        self.__df[columna_objetivo].value_counts(dropna=False).plot(kind="bar")
        plt.title(f"Distribucion de la Clase: {columna_objetivo}")
        plt.xlabel(columna_objetivo)
        plt.ylabel("Frecuencia")
        plt.grid(axis="y", linestyle="--", alpha=0.5)
        plt.tight_layout()
        plt.show()

class NoSupervisado(AnalisisEDA):
    def __init__(self, path=None, sep=",", decimal=".", index_col=None, nrows=None, df=None):
        super().__init__(path=path, sep=sep, decimal=decimal, index_col=index_col, nrows=nrows, df=df)

        # Cache de la última matriz usada (útil para repetir experimentos sin recalcular)
        self.__X_cache = None
        self.__X_index = None
        self.__feature_names = None
        self.__scaler = None

        # Últimos resultados
        self.__acp_resultado = None
        self.__tsne_resultado = None
        self.__umap_resultado = None
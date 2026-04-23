# Paquete: Modelos Supervisados para Analisis EDA
import warnings
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    confusion_matrix,
    ConfusionMatrixDisplay,
    r2_score,
    mean_absolute_error,
    mean_squared_error,
)

from sklearn.neighbors import KNeighborsClassifier
from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor, AdaBoostClassifier
from sklearn.linear_model import LinearRegression, Lasso, LassoCV, Ridge, RidgeCV
from sklearn.svm import SVR

try:
    from xgboost import XGBClassifier
    XGBOOST_DISPONIBLE = True
except Exception:
    XGBClassifier = None
    XGBOOST_DISPONIBLE = False

from paquete_eda import AnalisisEDA

warnings.filterwarnings("ignore")


class Supervisado(AnalisisEDA):
    def __init__(self, path=None, sep=",", decimal=".", index_col=None, nrows=None, df=None):
        super().__init__(path=path, sep=sep, decimal=decimal, index_col=index_col, nrows=nrows, df=df)
        self._X_train = None
        self._X_test = None
        self._y_train = None
        self._y_test = None
        self._columnas_modelo = None
        self._target = None
        self._scaler = None
        self._label_encoder = None
        self._clases = None
        self._ultimo_resultado = None
        self._ultimo_tipo = None
        self._config_rapida = {}

    def _validar_df(self):
        if self.df is None or self.df.empty:
            raise ValueError("El DataFrame está vacío. Carga un dataset primero con cargarCSV() o pasando df=...")

    def _resolver_columnas(self, target, columnas=None):
        self._validar_df()
        if target not in self.df.columns:
            raise ValueError(f"La columna objetivo '{target}' no existe en el DataFrame.")

        if columnas is None:
            columnas = [c for c in self.df.columns if c != target]
        else:
            columnas = [c for c in columnas if c in self.df.columns and c != target]

        if len(columnas) == 0:
            raise ValueError("No hay columnas predictoras disponibles.")
        return columnas

    def _preparar_base(self, target, columnas=None, dummies=True, drop_first=True, dropna=True, tipo="clasificacion"):
        columnas = self._resolver_columnas(target=target, columnas=columnas)
        datos = self.df[columnas + [target]].copy()

        if dropna:
            antes = len(datos)
            datos = datos.dropna(axis=0, how="any")
            if antes != len(datos):
                print(f"Filas eliminadas por nulos para modelado: {antes - len(datos)}")

        if datos.empty:
            raise ValueError("No quedaron datos disponibles después del preprocesamiento.")

        X = datos[columnas].copy()
        y = datos[target].copy()

        if dummies:
            X = pd.get_dummies(X, drop_first=drop_first, dtype=int)

        columnas_finales = X.columns.tolist()
        self._label_encoder = None
        self._clases = None

        if tipo == "clasificacion":
            if (
                pd.api.types.is_object_dtype(y)
                or pd.api.types.is_categorical_dtype(y)
                or pd.api.types.is_bool_dtype(y)
            ):
                self._label_encoder = LabelEncoder()
                y_modelo = self._label_encoder.fit_transform(y.astype(str))
                self._clases = self._label_encoder.classes_.tolist()
            else:
                y_modelo = pd.Series(y).values
                self._clases = sorted(pd.Series(y).dropna().unique().tolist())
            return X, y_modelo, columnas_finales

        y_modelo = pd.to_numeric(y, errors="coerce")
        mask = y_modelo.notna()
        X = X.loc[mask].copy()
        y_modelo = y_modelo.loc[mask].values
        return X, y_modelo, X.columns.tolist()

    def _aplicar_escalado(self, X_train, X_test, escalar=False):
        if not escalar:
            self._scaler = None
            return X_train, X_test

        self._scaler = StandardScaler()
        X_train = self._scaler.fit_transform(X_train)
        X_test = self._scaler.transform(X_test)
        return X_train, X_test

    def _guardar_contexto(self, X_train, X_test, y_train, y_test, columnas, target, resultado, tipo):
        self._X_train = X_train
        self._X_test = X_test
        self._y_train = y_train
        self._y_test = y_test
        self._columnas_modelo = columnas
        self._target = target
        self._ultimo_resultado = resultado
        self._ultimo_tipo = tipo

    def _indices_general(self, matriz_confusion, nombres=None):
        mc = np.array(matriz_confusion)
        precision_global = np.trace(mc) / np.sum(mc) if np.sum(mc) != 0 else 0.0
        error_global = 1 - precision_global
        precision_categoria = pd.DataFrame(
            [mc.diagonal() / np.sum(mc, axis=1, where=np.sum(mc, axis=1) != 0)]
        )
        if nombres is not None and len(nombres) == precision_categoria.shape[1]:
            precision_categoria.columns = nombres
        return {
            "Matriz de Confusión": mc,
            "Precisión Global": float(precision_global),
            "Error Global": float(error_global),
            "Precisión por categoría": precision_categoria,
        }

    def _metricas_clasificacion(self, y_test, y_pred, y_prob=None):
        clases = np.unique(y_test)
        promedio = "binary" if len(clases) == 2 else "weighted"
        metricas = {
            "accuracy": float(accuracy_score(y_test, y_pred)),
            "precision": float(precision_score(y_test, y_pred, average=promedio, zero_division=0)),
            "recall": float(recall_score(y_test, y_pred, average=promedio, zero_division=0)),
            "f1": float(f1_score(y_test, y_pred, average=promedio, zero_division=0)),
            "roc_auc": np.nan,
        }

        if y_prob is not None:
            try:
                if len(clases) == 2:
                    score = y_prob[:, 1] if getattr(y_prob, "ndim", 1) == 2 else y_prob
                    metricas["roc_auc"] = float(roc_auc_score(y_test, score))
                else:
                    metricas["roc_auc"] = float(
                        roc_auc_score(y_test, y_prob, multi_class="ovr", average="weighted")
                    )
            except Exception:
                pass
        return metricas

    def _metricas_regresion(self, y_test, y_pred):
        mse = mean_squared_error(y_test, y_pred)
        return {
            "r2": float(r2_score(y_test, y_pred)),
            "mae": float(mean_absolute_error(y_test, y_pred)),
            "mse": float(mse),
            "rmse": float(np.sqrt(mse)),
        }

    def prepararClasificacion(self, target=None, columnas=None, test_size=0.2, random_state=42,
                              escalar=False, dummies=True, drop_first=True, dropna=True,
                              estratificar=True):
        target = self._resolver_target_rapido(target)
        X, y, columnas_finales = self._preparar_base(
            target=target,
            columnas=columnas,
            dummies=dummies,
            drop_first=drop_first,
            dropna=dropna,
            tipo="clasificacion",
        )
        stratify = y if estratificar and len(np.unique(y)) > 1 else None
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=test_size, random_state=random_state, stratify=stratify
        )
        X_train, X_test = self._aplicar_escalado(X_train, X_test, escalar=escalar)
        print(
            f"Datos de clasificación listos. X_train={np.array(X_train).shape} | "
            f"X_test={np.array(X_test).shape} | escalar={escalar} | dummies={dummies}"
        )
        return X_train, X_test, y_train, y_test, columnas_finales

    def prepararRegresion(self, target=None, columnas=None, test_size=0.2, random_state=42,
                          escalar=False, dummies=True, drop_first=True, dropna=True):
        target = self._resolver_target_rapido(target)
        X, y, columnas_finales = self._preparar_base(
            target=target,
            columnas=columnas,
            dummies=dummies,
            drop_first=drop_first,
            dropna=dropna,
            tipo="regresion",
        )
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=test_size, random_state=random_state
        )
        X_train, X_test = self._aplicar_escalado(X_train, X_test, escalar=escalar)
        print(
            f"Datos de regresión listos. X_train={np.array(X_train).shape} | "
            f"X_test={np.array(X_test).shape} | escalar={escalar} | dummies={dummies}"
        )
        return X_train, X_test, y_train, y_test, columnas_finales

    def _entrenar_clasificacion(self, modelo, target, columnas=None, parametros=None,
                                test_size=0.2, random_state=42, escalar=False,
                                dummies=True, drop_first=True, dropna=True,
                                estratificar=True):
        X_train, X_test, y_train, y_test, columnas_finales = self.prepararClasificacion(
            target=target,
            columnas=columnas,
            test_size=test_size,
            random_state=random_state,
            escalar=escalar,
            dummies=dummies,
            drop_first=drop_first,
            dropna=dropna,
            estratificar=estratificar,
        )
        modelo.fit(X_train, y_train)
        y_pred = modelo.predict(X_test)
        y_prob = None
        if hasattr(modelo, "predict_proba"):
            try:
                y_prob = modelo.predict_proba(X_test)
            except Exception:
                pass

        cm = confusion_matrix(y_test, y_pred)
        resultado = {
            "modelo": modelo,
            "tipo": "clasificacion",
            "target": target,
            "columnas": columnas_finales,
            "parametros": parametros or {},
            "escalar": escalar,
            "y_test": y_test,
            "y_pred": y_pred,
            "y_prob": y_prob,
            "matriz_confusion": cm,
            "clases": self._clases,
            "indices_generales": self._indices_general(cm, self._clases),
        }
        resultado.update(self._metricas_clasificacion(y_test, y_pred, y_prob))
        self._guardar_contexto(X_train, X_test, y_train, y_test, columnas_finales, target, resultado, "clasificacion")
        print(
            f"Modelo listo. accuracy={resultado['accuracy']:.4f} | precision={resultado['precision']:.4f} | "
            f"recall={resultado['recall']:.4f} | f1={resultado['f1']:.4f}"
        )
        return resultado

    def _entrenar_regresion(self, modelo, target, columnas=None, parametros=None,
                            test_size=0.2, random_state=42, escalar=False,
                            dummies=True, drop_first=True, dropna=True):
        X_train, X_test, y_train, y_test, columnas_finales = self.prepararRegresion(
            target=target,
            columnas=columnas,
            test_size=test_size,
            random_state=random_state,
            escalar=escalar,
            dummies=dummies,
            drop_first=drop_first,
            dropna=dropna,
        )
        modelo.fit(X_train, y_train)
        y_pred = modelo.predict(X_test)
        resultado = {
            "modelo": modelo,
            "tipo": "regresion",
            "target": target,
            "columnas": columnas_finales,
            "parametros": parametros or {},
            "escalar": escalar,
            "y_test": y_test,
            "y_pred": y_pred,
        }
        resultado.update(self._metricas_regresion(y_test, y_pred))
        self._guardar_contexto(X_train, X_test, y_train, y_test, columnas_finales, target, resultado, "regresion")
        print(
            f"Modelo listo. r2={resultado['r2']:.4f} | mae={resultado['mae']:.4f} | "
            f"mse={resultado['mse']:.4f} | rmse={resultado['rmse']:.4f}"
        )
        return resultado

    def _comparar_configuraciones(self, ejecutar, configuraciones, metricas, orden):
        filas = []
        for cfg in configuraciones:
            res = ejecutar(**cfg)
            if res is None:
                continue
            fila = {**cfg}
            fila.update({m: res.get(m, np.nan) for m in metricas})
            filas.append(fila)
        tabla = pd.DataFrame(filas)
        if not tabla.empty:
            tabla = tabla.sort_values(list(orden), ascending=False).reset_index(drop=True)
        mejor = tabla.iloc[0].to_dict() if not tabla.empty else None
        return tabla, mejor

    def infoSplit(self):
        if self._X_train is None or self._X_test is None:
            print("Aún no has preparado ni entrenado un modelo.")
            return
        print(f"Target: {self._target}")
        print(f"X_train shape: {np.array(self._X_train).shape}")
        print(f"X_test shape: {np.array(self._X_test).shape}")
        print(f"y_train size: {len(self._y_train)}")
        print(f"y_test size: {len(self._y_test)}")
        print(f"Escalado: {'SI' if self._scaler is not None else 'NO'}")

    def ultimoResultado(self):
        if self._ultimo_resultado is None:
            print("No hay resultados disponibles todavía.")
            return None
        return self._ultimo_resultado

    def indicesGenerales(self, resultado=None):
        if resultado is None:
            resultado = self._ultimo_resultado
        if resultado is None or resultado.get("tipo") != "clasificacion":
            print("No hay resultado de clasificación disponible.")
            return None
        indices = resultado.get("indices_generales")
        for k, v in indices.items():
            print(f"\n{k}:\n{v}")
        return indices

    def matrizConfusionModelo(self, resultado=None, normalize=None, dpi=150):
        if resultado is None:
            resultado = self._ultimo_resultado
        if resultado is None or resultado.get("tipo") != "clasificacion":
            print("No hay resultado de clasificación para graficar.")
            return
        cm = confusion_matrix(resultado["y_test"], resultado["y_pred"], normalize=normalize)
        disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=resultado.get("clases"))
        fig, ax = plt.subplots(figsize=(7, 5), dpi=dpi)
        disp.plot(ax=ax, cmap="Blues", colorbar=False)
        titulo = "Matriz de Confusión"
        if normalize is not None:
            titulo += f" | normalize={normalize}"
        plt.title(titulo)
        plt.tight_layout()
        plt.show()

    def graficoImportancias(self, resultado=None, top_n=15, dpi=150):
        if resultado is None:
            resultado = self._ultimo_resultado
        if resultado is None:
            print("No hay resultado disponible.")
            return None

        modelo = resultado["modelo"]
        columnas = resultado["columnas"]
        importancias, etiqueta = None, "Importancia"

        if hasattr(modelo, "feature_importances_"):
            importancias = modelo.feature_importances_
            etiqueta = "feature_importances_"
        elif hasattr(modelo, "coef_"):
            coefs = np.array(modelo.coef_)
            importancias = np.mean(np.abs(coefs), axis=0) if coefs.ndim > 1 else np.abs(coefs)
            etiqueta = "|coef_|"

        if importancias is None:
            print("El modelo no expone importancias ni coeficientes para graficar.")
            return None

        tabla = pd.DataFrame({"variable": columnas, "importancia": importancias})
        tabla = tabla.sort_values("importancia", ascending=False).head(top_n)
        plt.figure(figsize=(9, 5), dpi=dpi)
        sns.barplot(data=tabla, x="importancia", y="variable")
        plt.title(f"Top {top_n} variables ({etiqueta})")
        plt.xlabel(etiqueta)
        plt.ylabel("Variable")
        plt.tight_layout()
        plt.show()
        return tabla

    def graficoComparacionModelos(self, tabla, x, metrica, titulo=None, dpi=150):
        if tabla is None or len(tabla) == 0:
            print("Tabla vacía.")
            return
        if x not in tabla.columns or metrica not in tabla.columns:
            print("Las columnas indicadas no existen en la tabla.")
            return
        plt.figure(figsize=(9, 4), dpi=dpi)
        plt.plot(tabla[x], tabla[metrica], marker="o")
        plt.title(titulo if titulo is not None else f"{metrica} vs {x}")
        plt.xlabel(x)
        plt.ylabel(metrica)
        plt.grid(True, linestyle="--", alpha=0.4)
        plt.tight_layout()
        plt.show()

    def graficoPrediccionRegresion(self, resultado=None, dpi=150):
        if resultado is None:
            resultado = self._ultimo_resultado
        if resultado is None or resultado.get("tipo") != "regresion":
            print("No hay resultado de regresión para graficar.")
            return
        y_test = np.array(resultado["y_test"])
        y_pred = np.array(resultado["y_pred"])
        minimo, maximo = min(y_test.min(), y_pred.min()), max(y_test.max(), y_pred.max())
        plt.figure(figsize=(6, 6), dpi=dpi)
        plt.scatter(y_test, y_pred, alpha=0.7)
        plt.plot([minimo, maximo], [minimo, maximo], linestyle="--")
        plt.title("Real vs Predicho")
        plt.xlabel("Valor real")
        plt.ylabel("Valor predicho")
        plt.grid(True, linestyle="--", alpha=0.4)
        plt.tight_layout()
        plt.show()

    def graficoResiduos(self, resultado=None, dpi=150):
        if resultado is None:
            resultado = self._ultimo_resultado
        if resultado is None or resultado.get("tipo") != "regresion":
            print("No hay resultado de regresión para graficar.")
            return
        y_test = np.array(resultado["y_test"])
        y_pred = np.array(resultado["y_pred"])
        residuos = y_test - y_pred
        plt.figure(figsize=(8, 4), dpi=dpi)
        plt.scatter(y_pred, residuos, alpha=0.7)
        plt.axhline(0, linestyle="--")
        plt.title("Residuos vs Predicción")
        plt.xlabel("Predicción")
        plt.ylabel("Residuo")
        plt.grid(True, linestyle="--", alpha=0.4)
        plt.tight_layout()
        plt.show()

    def _pedir_columna_si_falta(self, nombre="target", sugerencia=None):
        self._validar_df()
        if sugerencia is None and len(self.df.columns) > 0:
            sugerencia = self.df.columns[-1]

        mensaje = f"Ingrese la columna {nombre}"
        if sugerencia is not None:
            mensaje += f" [{sugerencia}]"
        mensaje += ": "

        valor = input(mensaje).strip()
        if valor == "" and sugerencia is not None:
            valor = sugerencia

        if valor not in self.df.columns:
            raise ValueError(f"La columna '{valor}' no existe en el DataFrame.")
        return valor

    def _resolver_target_rapido(self, target=None):
        if target is not None:
            if target not in self.df.columns:
                raise ValueError(f"La columna objetivo '{target}' no existe en el DataFrame.")
            return target

        target_guardado = self._config_rapida.get("target")
        if target_guardado is not None:
            if target_guardado not in self.df.columns:
                raise ValueError(f"La columna objetivo guardada '{target_guardado}' ya no existe en el DataFrame.")
            return target_guardado

        return self._pedir_columna_si_falta(nombre="objetivo")

    def _parametros_rapidos_clasificacion(self, target=None, columnas=None, **overrides):
        params = {
            "target": self._resolver_target_rapido(target),
            "columnas": columnas if columnas is not None else self._config_rapida.get("columnas"),
            "test_size": self._config_rapida.get("test_size", 0.2),
            "random_state": self._config_rapida.get("random_state", 42),
            "dummies": self._config_rapida.get("dummies", True),
            "drop_first": self._config_rapida.get("drop_first", True),
            "dropna": self._config_rapida.get("dropna", True),
            "estratificar": self._config_rapida.get("estratificar", True),
        }
        params.update(overrides)
        return params

    def _parametros_rapidos_regresion(self, target=None, columnas=None, **overrides):
        params = {
            "target": self._resolver_target_rapido(target),
            "columnas": columnas if columnas is not None else self._config_rapida.get("columnas"),
            "test_size": self._config_rapida.get("test_size", 0.2),
            "random_state": self._config_rapida.get("random_state", 42),
            "dummies": self._config_rapida.get("dummies", True),
            "drop_first": self._config_rapida.get("drop_first", True),
            "dropna": self._config_rapida.get("dropna", True),
        }
        params.update(overrides)
        return params

    def configurarAccesoRapido(self, target=None, columnas=None, test_size=0.2, random_state=42,
                               dummies=True, drop_first=True, dropna=True, estratificar=True,
                               pedir_target=False):
        self._validar_df()

        if target is None and pedir_target:
            target = self._pedir_columna_si_falta(nombre="objetivo")
        elif target is None:
            target = self._config_rapida.get("target")

        if target is not None and target not in self.df.columns:
            raise ValueError(f"La columna objetivo '{target}' no existe en el DataFrame.")

        if columnas is not None:
            columnas = [c for c in columnas if c in self.df.columns and c != target]

        self._config_rapida = {
            "target": target,
            "columnas": columnas,
            "test_size": test_size,
            "random_state": random_state,
            "dummies": dummies,
            "drop_first": drop_first,
            "dropna": dropna,
            "estratificar": estratificar,
        }

        print("Configuración rápida guardada.")
        print(self._config_rapida)
        return self._config_rapida

    def verConfiguracionRapida(self):
        if len(self._config_rapida) == 0:
            print("Aún no hay configuración rápida guardada.")
            return None
        print(self._config_rapida)
        return self._config_rapida

    def resetConfiguracionRapida(self):
        self._config_rapida = {}
        print("Configuración rápida reiniciada.")
        return self._config_rapida

    def vistaRapida(self, n=5):
        self._validar_df()
        return self.df.head(n)

    def shapeRapido(self):
        self._validar_df()
        return self.df.shape

    def tiposRapido(self):
        return self.tipoDatos()

    def edaRapido(self, head=5):
        return self.analisisGeneral(head=head)

    def targetRapido(self, target=None, dpi=150):
        target = self._resolver_target_rapido(target)
        return self.histogramaClase(target, dpi=dpi)

    def correlacionRapida(self, method="pearson", annot=False, fmt=".2f", dpi=150):
        return self.graficoCorrelacion(method=method, annot=annot, fmt=fmt, dpi=dpi)

    def knnRapido(self, target=None, columnas=None, **overrides):
        if not hasattr(self, "knn"):
            raise AttributeError("Este objeto no tiene disponible el método knn().")
        params = self._parametros_rapidos_clasificacion(target=target, columnas=columnas, escalar=True, **overrides)
        return self.knn(**params)

    def knnTuneRapido(self, target=None, columnas=None, configuraciones=None, **overrides):
        if not hasattr(self, "evaluarKnn"):
            raise AttributeError("Este objeto no tiene disponible el método evaluarKnn().")
        params = self._parametros_rapidos_clasificacion(target=target, columnas=columnas, **overrides)
        return self.evaluarKnn(configuraciones=configuraciones, **params)

    def dtRapido(self, target=None, columnas=None, **overrides):
        if not hasattr(self, "arbolDecision"):
            raise AttributeError("Este objeto no tiene disponible el método arbolDecision().")
        params = self._parametros_rapidos_clasificacion(target=target, columnas=columnas, escalar=False, **overrides)
        return self.arbolDecision(**params)

    def dtTuneRapido(self, target=None, columnas=None, configuraciones=None, **overrides):
        if not hasattr(self, "evaluarArbolDecision"):
            raise AttributeError("Este objeto no tiene disponible el método evaluarArbolDecision().")
        params = self._parametros_rapidos_clasificacion(target=target, columnas=columnas, **overrides)
        return self.evaluarArbolDecision(configuraciones=configuraciones, **params)

    def rfRapido(self, target=None, columnas=None, **overrides):
        if not hasattr(self, "randomForest"):
            raise AttributeError("Este objeto no tiene disponible el método randomForest().")
        params = self._parametros_rapidos_clasificacion(target=target, columnas=columnas, escalar=False, **overrides)
        return self.randomForest(**params)

    def rfTuneRapido(self, target=None, columnas=None, configuraciones=None, **overrides):
        if not hasattr(self, "evaluarRandomForest"):
            raise AttributeError("Este objeto no tiene disponible el método evaluarRandomForest().")
        params = self._parametros_rapidos_clasificacion(target=target, columnas=columnas, **overrides)
        return self.evaluarRandomForest(configuraciones=configuraciones, **params)

    def xgbRapido(self, target=None, columnas=None, **overrides):
        if not hasattr(self, "xgboost"):
            raise AttributeError("Este objeto no tiene disponible el método xgboost().")
        params = self._parametros_rapidos_clasificacion(target=target, columnas=columnas, escalar=False, **overrides)
        return self.xgboost(**params)

    def xgbTuneRapido(self, target=None, columnas=None, configuraciones=None, **overrides):
        if not hasattr(self, "evaluarXGBoost"):
            raise AttributeError("Este objeto no tiene disponible el método evaluarXGBoost().")
        params = self._parametros_rapidos_clasificacion(target=target, columnas=columnas, **overrides)
        return self.evaluarXGBoost(configuraciones=configuraciones, **params)

    def adaRapido(self, target=None, columnas=None, **overrides):
        if not hasattr(self, "adaboost"):
            raise AttributeError("Este objeto no tiene disponible el método adaboost().")
        params = self._parametros_rapidos_clasificacion(target=target, columnas=columnas, escalar=False, **overrides)
        return self.adaboost(**params)

    def adaTuneRapido(self, target=None, columnas=None, configuraciones=None, **overrides):
        if not hasattr(self, "evaluarAdaBoost"):
            raise AttributeError("Este objeto no tiene disponible el método evaluarAdaBoost().")
        params = self._parametros_rapidos_clasificacion(target=target, columnas=columnas, **overrides)
        return self.evaluarAdaBoost(configuraciones=configuraciones, **params)

    def benchmarkRapido(self, target=None, columnas=None, modelos=None, **overrides):
        if not hasattr(self, "benchmarkClasificacion"):
            raise AttributeError("Este objeto no tiene disponible el método benchmarkClasificacion().")
        params = self._parametros_rapidos_clasificacion(target=target, columnas=columnas, **overrides)
        return self.benchmarkClasificacion(modelos=modelos, **params)

    def confusionRapida(self, normalize=None, dpi=150):
        return self.matrizConfusionModelo(normalize=normalize, dpi=dpi)

    def importanciasRapidas(self, top_n=15, dpi=150):
        return self.graficoImportancias(top_n=top_n, dpi=dpi)

    def regresionLinealRapida(self, target=None, columnas=None, **overrides):
        if not hasattr(self, "regresionLineal"):
            raise AttributeError("Este objeto no tiene disponible el método regresionLineal().")
        params = self._parametros_rapidos_regresion(target=target, columnas=columnas, escalar=False, **overrides)
        return self.regresionLineal(**params)

    def ridgeRapido(self, target=None, columnas=None, **overrides):
        if not hasattr(self, "ridge"):
            raise AttributeError("Este objeto no tiene disponible el método ridge().")
        params = self._parametros_rapidos_regresion(target=target, columnas=columnas, escalar=True, **overrides)
        return self.ridge(**params)

    def svrRapido(self, target=None, columnas=None, **overrides):
        if not hasattr(self, "svr"):
            raise AttributeError("Este objeto no tiene disponible el método svr().")
        params = self._parametros_rapidos_regresion(target=target, columnas=columnas, escalar=True, **overrides)
        return self.svr(**params)

    def benchmarkRegresionRapido(self, target=None, columnas=None, modelos=None, **overrides):
        if not hasattr(self, "benchmarkRegresion"):
            raise AttributeError("Este objeto no tiene disponible el método benchmarkRegresion().")
        params = self._parametros_rapidos_regresion(target=target, columnas=columnas, **overrides)
        return self.benchmarkRegresion(modelos=modelos, **params)

    def prediccionRapida(self, dpi=150):
        return self.graficoPrediccionRegresion(dpi=dpi)

    def residuosRapidos(self, dpi=150):
        return self.graficoResiduos(dpi=dpi)


    # Alias con nombres más naturales
    def configurar(self, *args, **kwargs):
        return self.configurarAccesoRapido(*args, **kwargs)

    def verConfiguracion(self):
        return self.verConfiguracionRapida()

    def resetConfiguracion(self):
        return self.resetConfiguracionRapida()

    def tipoProblema(self, target=None, umbral_clases=10, proporcion_max_clases=0.05, forzar=None):
        """
        Intenta inferir si el problema es de clasificación o regresión según la variable objetivo.
        Reglas generales:
        - texto/categoría/bool -> clasificación
        - numérico con pocas clases -> clasificación
        - numérico continuo o con muchas clases -> regresión
        """
        if forzar is not None:
            tipo = str(forzar).strip().lower()
            if tipo not in ["clasificacion", "regresion"]:
                raise ValueError("forzar debe ser 'clasificacion' o 'regresion'.")
            return tipo

        target = self._resolver_target_rapido(target)
        y = self.df[target].dropna()

        if y.empty:
            raise ValueError("La columna objetivo no tiene datos suficientes para inferir el tipo de problema.")

        if pd.api.types.is_bool_dtype(y) or pd.api.types.is_object_dtype(y) or pd.api.types.is_categorical_dtype(y):
            return "clasificacion"

        n = len(y)
        n_unicos = y.nunique(dropna=True)

        if pd.api.types.is_integer_dtype(y):
            if n_unicos <= umbral_clases or (n > 0 and (n_unicos / n) <= proporcion_max_clases):
                return "clasificacion"

        if pd.api.types.is_numeric_dtype(y):
            if n_unicos <= 2:
                return "clasificacion"
            if n_unicos <= umbral_clases and (n > 0 and (n_unicos / n) <= 0.20):
                return "clasificacion"
            return "regresion"

        return "clasificacion"

    def describirProblema(self, target=None, umbral_clases=10, proporcion_max_clases=0.05):
        tipo = self.tipoProblema(
            target=target,
            umbral_clases=umbral_clases,
            proporcion_max_clases=proporcion_max_clases
        )
        target = self._resolver_target_rapido(target)
        y = self.df[target].dropna()
        print(f"Columna objetivo: {target}")
        print(f"Tipo inferido: {tipo}")
        print(f"Número de registros no nulos: {len(y)}")
        print(f"Número de valores únicos: {y.nunique(dropna=True)}")
        if tipo == "clasificacion":
            print("Lectura: la variable objetivo luce categórica o con pocas clases, por lo que conviene usar modelos de clasificación.")
        else:
            print("Lectura: la variable objetivo luce continua o con muchos valores distintos, por lo que conviene usar modelos de regresión.")
        return {
            "target": target,
            "tipo": tipo,
            "n": int(len(y)),
            "n_unicos": int(y.nunique(dropna=True)),
        }

    def modelosDisponibles(self, tipo=None):
        clasificacion = ["knn", "arbolDecision", "randomForest", "xgboost", "adaboost"]
        regresion = ["regresionLineal", "lasso", "lassoCV", "ridge", "ridgeCV", "svr", "arbolDecisionRegresion", "randomForestRegresion"]

        if tipo is None:
            return {"clasificacion": clasificacion, "regresion": regresion}
        tipo = str(tipo).strip().lower()
        if tipo == "clasificacion":
            return clasificacion
        if tipo == "regresion":
            return regresion
        raise ValueError("tipo debe ser None, 'clasificacion' o 'regresion'.")

    def head(self, n=5):
        return self.vistaRapida(n=n)

    def forma(self):
        return self.shapeRapido()

    def tipos(self):
        return self.tiposRapido()

    def eda(self, head=5):
        return self.edaRapido(head=head)

    def target(self, target=None, dpi=150):
        return self.targetRapido(target=target, dpi=dpi)

    def correlacion(self, method="pearson", annot=False, fmt=".2f", dpi=150):
        return self.correlacionRapida(method=method, annot=annot, fmt=fmt, dpi=dpi)

    def confusion(self, normalize=None, dpi=150):
        return self.confusionRapida(normalize=normalize, dpi=dpi)

    def importancias(self, top_n=15, dpi=150):
        return self.importanciasRapidas(top_n=top_n, dpi=dpi)

    def interpretarResultado(self, resultado=None):
        if resultado is None:
            resultado = self._ultimo_resultado
        if resultado is None:
            print("No hay resultado disponible para interpretar.")
            return None

        if resultado.get("tipo") == "clasificacion":
            acc = resultado.get("accuracy", np.nan)
            f1 = resultado.get("f1", np.nan)
            rec = resultado.get("recall", np.nan)
            pre = resultado.get("precision", np.nan)
            print("Interpretación breve del modelo de clasificación:")
            print(f"- Exactitud (accuracy): {acc:.4f}. Indica qué proporción total de casos fue clasificada correctamente.")
            print(f"- Precisión: {pre:.4f}. Indica qué tan confiables fueron las predicciones positivas del modelo.")
            print(f"- Recall: {rec:.4f}. Indica qué tan bien detectó los casos reales de la clase positiva o relevante.")
            print(f"- F1-score: {f1:.4f}. Resume el equilibrio entre precisión y recall.")
            if not np.isnan(f1):
                if f1 >= 0.85:
                    print("- Lectura general: el modelo muestra un desempeño fuerte y bastante equilibrado.")
                elif f1 >= 0.70:
                    print("- Lectura general: el modelo tiene un desempeño aceptable a bueno, aunque todavía puede afinarse.")
                else:
                    print("- Lectura general: el modelo todavía tiene margen claro de mejora.")
            return resultado

        if resultado.get("tipo") == "regresion":
            r2 = resultado.get("r2", np.nan)
            mae = resultado.get("mae", np.nan)
            rmse = resultado.get("rmse", np.nan)
            print("Interpretación breve del modelo de regresión:")
            print(f"- R²: {r2:.4f}. Mide cuánta variabilidad del objetivo logra explicar el modelo.")
            print(f"- MAE: {mae:.4f}. Resume el error promedio absoluto en las predicciones.")
            print(f"- RMSE: {rmse:.4f}. Penaliza más los errores grandes y ayuda a ver estabilidad.")
            if not np.isnan(r2):
                if r2 >= 0.80:
                    print("- Lectura general: el modelo explica bastante bien la variabilidad del problema.")
                elif r2 >= 0.50:
                    print("- Lectura general: el modelo captura una parte importante del fenómeno, pero aún puede mejorar.")
                else:
                    print("- Lectura general: el ajuste todavía es limitado y conviene revisar variables o modelo.")
            return resultado

        print("No se pudo interpretar el resultado porque el tipo de modelo no fue reconocido.")
        return resultado

    def interpretarBenchmark(self, tabla):
        if tabla is None or len(tabla) == 0:
            print("No hay tabla de benchmark para interpretar.")
            return None

        print("Interpretación breve del benchmark:")
        mejor = tabla.iloc[0]
        if "f1" in tabla.columns:
            print(f"- El mejor modelo según el orden actual es: {mejor['modelo']}.")
            print(f"- Su F1-score fue {mejor['f1']:.4f} y su accuracy fue {mejor['accuracy']:.4f}.")
            print("- Esto sugiere que, entre los modelos probados, fue el que mejor equilibró aciertos generales y detección de clases.")
        elif "r2" in tabla.columns:
            print(f"- El mejor modelo según el orden actual es: {mejor['modelo']}.")
            print(f"- Su R² fue {mejor['r2']:.4f} y su RMSE fue {mejor['rmse']:.4f}.")
            print("- Esto sugiere que, entre los modelos comparados, fue el que mejor explicó la variabilidad con menor error relativo.")
        return mejor


class Clasificacion(Supervisado):
    def __init__(self, path=None, sep=",", decimal=".", index_col=None, nrows=None, df=None):
        super().__init__(path=path, sep=sep, decimal=decimal, index_col=index_col, nrows=nrows, df=df)

    def benchmark(self, target=None, columnas=None, modelos=None, test_size=0.2,
                  random_state=42, dummies=True, drop_first=True,
                  dropna=True, estratificar=True):
        return self.benchmarkClasificacion(
            target=target, columnas=columnas, modelos=modelos, test_size=test_size,
            random_state=random_state, dummies=dummies, drop_first=drop_first,
            dropna=dropna, estratificar=estratificar
        )

    def knn(self, target=None, columnas=None, n_neighbors=5, weights="uniform", p=2,
            test_size=0.2, random_state=42, escalar=True, dummies=True,
            drop_first=True, dropna=True, estratificar=True):
        modelo = KNeighborsClassifier(n_neighbors=n_neighbors, weights=weights, p=p)
        return self._entrenar_clasificacion(
            modelo=modelo,
            target=target,
            columnas=columnas,
            parametros={"n_neighbors": n_neighbors, "weights": weights, "p": p},
            test_size=test_size,
            random_state=random_state,
            escalar=escalar,
            dummies=dummies,
            drop_first=drop_first,
            dropna=dropna,
            estratificar=estratificar,
        )

    def evaluarKnn(self, target=None, configuraciones=None, columnas=None, test_size=0.2,
                   random_state=42, escalar=True, dummies=True, drop_first=True,
                   dropna=True, estratificar=True):
        if configuraciones is None:
            configuraciones = [
                {"n_neighbors": 3, "weights": "uniform", "p": 2},
                {"n_neighbors": 5, "weights": "uniform", "p": 2},
                {"n_neighbors": 7, "weights": "distance", "p": 2},
                {"n_neighbors": 9, "weights": "distance", "p": 1},
            ]
        tabla, mejor = self._comparar_configuraciones(
            ejecutar=lambda **cfg: self.knn(
                target=target, columnas=columnas, test_size=test_size, random_state=random_state,
                escalar=escalar, dummies=dummies, drop_first=drop_first, dropna=dropna,
                estratificar=estratificar, **cfg
            ),
            configuraciones=configuraciones,
            metricas=["accuracy", "precision", "recall", "f1", "roc_auc"],
            orden=["f1", "accuracy"],
        )
        print("Evaluación KNN:")
        print(tabla)
        if mejor is not None:
            print(f"Mejor configuración KNN: {mejor}")
        return tabla, mejor

    def arbolDecision(self, target=None, columnas=None, max_depth=None, min_samples_split=2,
                      min_samples_leaf=1, criterion="gini", test_size=0.2,
                      random_state=42, escalar=False, dummies=True,
                      drop_first=True, dropna=True, estratificar=True):
        modelo = DecisionTreeClassifier(
            max_depth=max_depth,
            min_samples_split=min_samples_split,
            min_samples_leaf=min_samples_leaf,
            criterion=criterion,
            random_state=random_state,
        )
        return self._entrenar_clasificacion(
            modelo=modelo,
            target=target,
            columnas=columnas,
            parametros={
                "max_depth": max_depth,
                "min_samples_split": min_samples_split,
                "min_samples_leaf": min_samples_leaf,
                "criterion": criterion,
            },
            test_size=test_size,
            random_state=random_state,
            escalar=escalar,
            dummies=dummies,
            drop_first=drop_first,
            dropna=dropna,
            estratificar=estratificar,
        )

    def evaluarArbolDecision(self, target=None, configuraciones=None, columnas=None, test_size=0.2,
                             random_state=42, escalar=False, dummies=True,
                             drop_first=True, dropna=True, estratificar=True):
        if configuraciones is None:
            configuraciones = [
                {"max_depth": None, "min_samples_split": 2, "min_samples_leaf": 1, "criterion": "gini"},
                {"max_depth": 3, "min_samples_split": 2, "min_samples_leaf": 1, "criterion": "gini"},
                {"max_depth": 5, "min_samples_split": 4, "min_samples_leaf": 2, "criterion": "entropy"},
                {"max_depth": 8, "min_samples_split": 6, "min_samples_leaf": 2, "criterion": "gini"},
            ]
        tabla, mejor = self._comparar_configuraciones(
            ejecutar=lambda **cfg: self.arbolDecision(
                target=target, columnas=columnas, test_size=test_size, random_state=random_state,
                escalar=escalar, dummies=dummies, drop_first=drop_first, dropna=dropna,
                estratificar=estratificar, **cfg
            ),
            configuraciones=configuraciones,
            metricas=["accuracy", "precision", "recall", "f1", "roc_auc"],
            orden=["f1", "accuracy"],
        )
        print("Evaluación Árbol de Decisión:")
        print(tabla)
        if mejor is not None:
            print(f"Mejor configuración Árbol de Decisión: {mejor}")
        return tabla, mejor

    def randomForest(self, target=None, columnas=None, n_estimators=100, max_depth=None,
                     min_samples_split=2, min_samples_leaf=1, test_size=0.2,
                     random_state=42, escalar=False, dummies=True,
                     drop_first=True, dropna=True, estratificar=True):
        modelo = RandomForestClassifier(
            n_estimators=n_estimators,
            max_depth=max_depth,
            min_samples_split=min_samples_split,
            min_samples_leaf=min_samples_leaf,
            random_state=random_state,
        )
        return self._entrenar_clasificacion(
            modelo=modelo,
            target=target,
            columnas=columnas,
            parametros={
                "n_estimators": n_estimators,
                "max_depth": max_depth,
                "min_samples_split": min_samples_split,
                "min_samples_leaf": min_samples_leaf,
            },
            test_size=test_size,
            random_state=random_state,
            escalar=escalar,
            dummies=dummies,
            drop_first=drop_first,
            dropna=dropna,
            estratificar=estratificar,
        )

    def evaluarRandomForest(self, target=None, configuraciones=None, columnas=None, test_size=0.2,
                            random_state=42, escalar=False, dummies=True,
                            drop_first=True, dropna=True, estratificar=True):
        if configuraciones is None:
            configuraciones = [
                {"n_estimators": 100, "max_depth": None, "min_samples_split": 2, "min_samples_leaf": 1},
                {"n_estimators": 200, "max_depth": 5, "min_samples_split": 2, "min_samples_leaf": 1},
                {"n_estimators": 300, "max_depth": 8, "min_samples_split": 4, "min_samples_leaf": 2},
                {"n_estimators": 500, "max_depth": None, "min_samples_split": 6, "min_samples_leaf": 2},
            ]
        tabla, mejor = self._comparar_configuraciones(
            ejecutar=lambda **cfg: self.randomForest(
                target=target, columnas=columnas, test_size=test_size, random_state=random_state,
                escalar=escalar, dummies=dummies, drop_first=drop_first, dropna=dropna,
                estratificar=estratificar, **cfg
            ),
            configuraciones=configuraciones,
            metricas=["accuracy", "precision", "recall", "f1", "roc_auc"],
            orden=["f1", "accuracy"],
        )
        print("Evaluación Random Forest:")
        print(tabla)
        if mejor is not None:
            print(f"Mejor configuración Random Forest: {mejor}")
        return tabla, mejor

    def xgboost(self, target=None, columnas=None, n_estimators=100, learning_rate=0.1,
                max_depth=3, subsample=1.0, colsample_bytree=1.0, test_size=0.2,
                random_state=42, escalar=False, dummies=True,
                drop_first=True, dropna=True, estratificar=True):
        if not XGBOOST_DISPONIBLE:
            print("XGBoost no está instalado. Instala con: pip install xgboost")
            return None
        # dtype numérico por compatibilidad con xgboost
        modelo = XGBClassifier(
            n_estimators=n_estimators,
            learning_rate=learning_rate,
            max_depth=max_depth,
            subsample=subsample,
            colsample_bytree=colsample_bytree,
            random_state=random_state,
            eval_metric="logloss",
        )
        return self._entrenar_clasificacion(
            modelo=modelo,
            target=target,
            columnas=columnas,
            parametros={
                "n_estimators": n_estimators,
                "learning_rate": learning_rate,
                "max_depth": max_depth,
                "subsample": subsample,
                "colsample_bytree": colsample_bytree,
            },
            test_size=test_size,
            random_state=random_state,
            escalar=escalar,
            dummies=dummies,
            drop_first=drop_first,
            dropna=dropna,
            estratificar=estratificar,
        )

    def evaluarXGBoost(self, target=None, configuraciones=None, columnas=None, test_size=0.2,
                       random_state=42, escalar=False, dummies=True,
                       drop_first=True, dropna=True, estratificar=True):
        if not XGBOOST_DISPONIBLE:
            print("XGBoost no está instalado. Instala con: pip install xgboost")
            return pd.DataFrame(), None
        if configuraciones is None:
            configuraciones = [
                {"n_estimators": 100, "learning_rate": 0.1, "max_depth": 3, "subsample": 1.0, "colsample_bytree": 1.0},
                {"n_estimators": 200, "learning_rate": 0.05, "max_depth": 4, "subsample": 0.9, "colsample_bytree": 0.9},
                {"n_estimators": 300, "learning_rate": 0.05, "max_depth": 5, "subsample": 0.8, "colsample_bytree": 0.8},
            ]
        tabla, mejor = self._comparar_configuraciones(
            ejecutar=lambda **cfg: self.xgboost(
                target=target, columnas=columnas, test_size=test_size, random_state=random_state,
                escalar=escalar, dummies=dummies, drop_first=drop_first, dropna=dropna,
                estratificar=estratificar, **cfg
            ),
            configuraciones=configuraciones,
            metricas=["accuracy", "precision", "recall", "f1", "roc_auc"],
            orden=["f1", "accuracy"],
        )
        print("Evaluación XGBoost:")
        print(tabla)
        if mejor is not None:
            print(f"Mejor configuración XGBoost: {mejor}")
        return tabla, mejor

    def _crear_adaboost(self, estimator=None, n_estimators=50, learning_rate=1.0, random_state=42):
        if estimator is None:
            estimator = DecisionTreeClassifier(max_depth=1, random_state=random_state)
        try:
            return AdaBoostClassifier(
                estimator=estimator,
                n_estimators=n_estimators,
                learning_rate=learning_rate,
                random_state=random_state,
            )
        except TypeError:
            return AdaBoostClassifier(
                base_estimator=estimator,
                n_estimators=n_estimators,
                learning_rate=learning_rate,
                random_state=random_state,
            )

    def adaboost(self, target=None, columnas=None, n_estimators=50, learning_rate=1.0,
                 test_size=0.2, random_state=42, escalar=False, dummies=True,
                 drop_first=True, dropna=True, estratificar=True, estimator=None):
        modelo = self._crear_adaboost(
            estimator=estimator,
            n_estimators=n_estimators,
            learning_rate=learning_rate,
            random_state=random_state,
        )
        return self._entrenar_clasificacion(
            modelo=modelo,
            target=target,
            columnas=columnas,
            parametros={"n_estimators": n_estimators, "learning_rate": learning_rate},
            test_size=test_size,
            random_state=random_state,
            escalar=escalar,
            dummies=dummies,
            drop_first=drop_first,
            dropna=dropna,
            estratificar=estratificar,
        )

    def evaluarAdaBoost(self, target=None, configuraciones=None, columnas=None, test_size=0.2,
                        random_state=42, escalar=False, dummies=True,
                        drop_first=True, dropna=True, estratificar=True):
        if configuraciones is None:
            configuraciones = [
                {"n_estimators": 30, "learning_rate": 0.5},
                {"n_estimators": 50, "learning_rate": 0.8},
                {"n_estimators": 80, "learning_rate": 1.0},
            ]
        tabla, mejor = self._comparar_configuraciones(
            ejecutar=lambda **cfg: self.adaboost(
                target=target, columnas=columnas, test_size=test_size, random_state=random_state,
                escalar=escalar, dummies=dummies, drop_first=drop_first, dropna=dropna,
                estratificar=estratificar, **cfg
            ),
            configuraciones=configuraciones,
            metricas=["accuracy", "precision", "recall", "f1", "roc_auc"],
            orden=["f1", "accuracy"],
        )
        print("Evaluación AdaBoost:")
        print(tabla)
        if mejor is not None:
            print(f"Mejor configuración AdaBoost: {mejor}")
        return tabla, mejor

    def benchmarkClasificacion(self, target=None, columnas=None, modelos=None, test_size=0.2,
                               random_state=42, dummies=True, drop_first=True,
                               dropna=True, estratificar=True):
        if modelos is None:
            modelos = ["KNN", "DT", "RF", "XGB", "ADA"]

        filas = []
        for nombre in modelos:
            nombre_up = nombre.upper()
            if nombre_up == "KNN":
                res = self.knn(target=target, columnas=columnas, test_size=test_size, random_state=random_state,
                               escalar=True, dummies=dummies, drop_first=drop_first, dropna=dropna,
                               estratificar=estratificar)
            elif nombre_up == "DT":
                res = self.arbolDecision(target=target, columnas=columnas, test_size=test_size, random_state=random_state,
                                         escalar=False, dummies=dummies, drop_first=drop_first, dropna=dropna,
                                         estratificar=estratificar)
            elif nombre_up == "RF":
                res = self.randomForest(target=target, columnas=columnas, test_size=test_size, random_state=random_state,
                                        escalar=False, dummies=dummies, drop_first=drop_first, dropna=dropna,
                                        estratificar=estratificar)
            elif nombre_up in ["XGB", "XGBOOST"]:
                res = self.xgboost(target=target, columnas=columnas, test_size=test_size, random_state=random_state,
                                   escalar=False, dummies=dummies, drop_first=drop_first, dropna=dropna,
                                   estratificar=estratificar)
            elif nombre_up in ["ADA", "ADABOOST"]:
                res = self.adaboost(target=target, columnas=columnas, test_size=test_size, random_state=random_state,
                                    escalar=False, dummies=dummies, drop_first=drop_first, dropna=dropna,
                                    estratificar=estratificar)
            else:
                print(f"Modelo no reconocido en benchmark: {nombre}")
                continue

            if res is None:
                continue

            filas.append({
                "modelo": nombre,
                "accuracy": res["accuracy"],
                "precision": res["precision"],
                "recall": res["recall"],
                "f1": res["f1"],
                "roc_auc": res["roc_auc"],
            })

        tabla = pd.DataFrame(filas)
        if not tabla.empty:
            tabla = tabla.sort_values(["f1", "accuracy"], ascending=False).reset_index(drop=True)
        mejor = tabla.iloc[0].to_dict() if not tabla.empty else None
        print("Benchmark de clasificación:")
        print(tabla)
        if mejor is not None:
            print(f"Mejor modelo benchmark: {mejor}")
        return tabla, mejor

    def BM(self, target=None, columnas=None, test_size=0.2, random_state=42,
           dummies=True, drop_first=True, dropna=True, estratificar=True):
        tabla, mejor = self.benchmarkClasificacion(
            target=target,
            columnas=columnas,
            test_size=test_size,
            random_state=random_state,
            dummies=dummies,
            drop_first=drop_first,
            dropna=dropna,
            estratificar=estratificar,
        )
        return tabla, mejor

    def ADA_grid_search(self, param_grid=None, target=None, columnas=None, test_size=0.2,
                        random_state=42, escalar=False, dummies=True,
                        drop_first=True, dropna=True, estratificar=True):
        X_train, X_test, y_train, y_test, columnas_finales = self.prepararClasificacion(
            target=target,
            columnas=columnas,
            test_size=test_size,
            random_state=random_state,
            escalar=escalar,
            dummies=dummies,
            drop_first=drop_first,
            dropna=dropna,
            estratificar=estratificar,
        )
        grid = GridSearchCV(
            self._crear_adaboost(random_state=random_state),
            param_grid=param_grid,
            cv=5,
            scoring="accuracy",
            n_jobs=-1,
            verbose=0,
        )
        grid.fit(X_train, y_train)
        print("Mejores hiperparámetros encontrados:")
        print(grid.best_params_)
        print("\nMejor puntuación de validación cruzada:")
        print(grid.best_score_)
        mejor_modelo = grid.best_estimator_
        y_pred = mejor_modelo.predict(X_test)
        y_prob = mejor_modelo.predict_proba(X_test) if hasattr(mejor_modelo, "predict_proba") else None
        cm = confusion_matrix(y_test, y_pred)
        resultado = {
            "modelo": mejor_modelo,
            "tipo": "clasificacion",
            "target": target,
            "columnas": columnas_finales,
            "parametros": grid.best_params_,
            "escalar": escalar,
            "y_test": y_test,
            "y_pred": y_pred,
            "y_prob": y_prob,
            "matriz_confusion": cm,
            "clases": self._clases,
            "indices_generales": self._indices_general(cm, self._clases),
            "best_score_cv": float(grid.best_score_),
        }
        resultado.update(self._metricas_clasificacion(y_test, y_pred, y_prob))
        self._guardar_contexto(X_train, X_test, y_train, y_test, columnas_finales, target, resultado, "clasificacion")
        self.indicesGenerales(resultado)
        return resultado


class Regresion(Supervisado):
    def __init__(self, path=None, sep=",", decimal=".", index_col=None, nrows=None, df=None):
        super().__init__(path=path, sep=sep, decimal=decimal, index_col=index_col, nrows=nrows, df=df)

    def benchmark(self, target=None, columnas=None, modelos=None, test_size=0.2,
                  random_state=42, dummies=True, drop_first=True, dropna=True):
        return self.benchmarkRegresion(
            target=target, columnas=columnas, modelos=modelos, test_size=test_size,
            random_state=random_state, dummies=dummies, drop_first=drop_first, dropna=dropna
        )

    def regresionLineal(self, target=None, columnas=None, test_size=0.2, random_state=42,
                        escalar=False, dummies=True, drop_first=True, dropna=True):
        return self._entrenar_regresion(
            modelo=LinearRegression(),
            target=target,
            columnas=columnas,
            parametros={},
            test_size=test_size,
            random_state=random_state,
            escalar=escalar,
            dummies=dummies,
            drop_first=drop_first,
            dropna=dropna,
        )

    def lasso(self, target=None, columnas=None, alpha=1.0, test_size=0.2, random_state=42,
              escalar=True, dummies=True, drop_first=True, dropna=True):
        return self._entrenar_regresion(
            modelo=Lasso(alpha=alpha, random_state=random_state),
            target=target,
            columnas=columnas,
            parametros={"alpha": alpha},
            test_size=test_size,
            random_state=random_state,
            escalar=escalar,
            dummies=dummies,
            drop_first=drop_first,
            dropna=dropna,
        )

    def lassoCV(self, target=None, columnas=None, cv=5, test_size=0.2, random_state=42,
                escalar=True, dummies=True, drop_first=True, dropna=True):
        return self._entrenar_regresion(
            modelo=LassoCV(cv=cv, random_state=random_state),
            target=target,
            columnas=columnas,
            parametros={"cv": cv},
            test_size=test_size,
            random_state=random_state,
            escalar=escalar,
            dummies=dummies,
            drop_first=drop_first,
            dropna=dropna,
        )

    def ridge(self, target=None, columnas=None, alpha=1.0, test_size=0.2, random_state=42,
              escalar=True, dummies=True, drop_first=True, dropna=True):
        return self._entrenar_regresion(
            modelo=Ridge(alpha=alpha, random_state=random_state),
            target=target,
            columnas=columnas,
            parametros={"alpha": alpha},
            test_size=test_size,
            random_state=random_state,
            escalar=escalar,
            dummies=dummies,
            drop_first=drop_first,
            dropna=dropna,
        )

    def ridgeCV(self, target=None, columnas=None, alphas=(0.1, 1.0, 10.0), cv=5,
                test_size=0.2, random_state=42, escalar=True,
                dummies=True, drop_first=True, dropna=True):
        return self._entrenar_regresion(
            modelo=RidgeCV(alphas=alphas, cv=cv),
            target=target,
            columnas=columnas,
            parametros={"alphas": alphas, "cv": cv},
            test_size=test_size,
            random_state=random_state,
            escalar=escalar,
            dummies=dummies,
            drop_first=drop_first,
            dropna=dropna,
        )

    def svr(self, target=None, columnas=None, kernel="rbf", C=1.0, epsilon=0.1,
            test_size=0.2, random_state=42, escalar=True,
            dummies=True, drop_first=True, dropna=True):
        return self._entrenar_regresion(
            modelo=SVR(kernel=kernel, C=C, epsilon=epsilon),
            target=target,
            columnas=columnas,
            parametros={"kernel": kernel, "C": C, "epsilon": epsilon},
            test_size=test_size,
            random_state=random_state,
            escalar=escalar,
            dummies=dummies,
            drop_first=drop_first,
            dropna=dropna,
        )

    def arbolDecisionRegresion(self, target=None, columnas=None, max_depth=None,
                               min_samples_split=2, min_samples_leaf=1,
                               test_size=0.2, random_state=42, escalar=False,
                               dummies=True, drop_first=True, dropna=True):
        return self._entrenar_regresion(
            modelo=DecisionTreeRegressor(
                max_depth=max_depth,
                min_samples_split=min_samples_split,
                min_samples_leaf=min_samples_leaf,
                random_state=random_state,
            ),
            target=target,
            columnas=columnas,
            parametros={
                "max_depth": max_depth,
                "min_samples_split": min_samples_split,
                "min_samples_leaf": min_samples_leaf,
            },
            test_size=test_size,
            random_state=random_state,
            escalar=escalar,
            dummies=dummies,
            drop_first=drop_first,
            dropna=dropna,
        )

    def randomForestRegresion(self, target=None, columnas=None, n_estimators=100,
                              max_depth=None, min_samples_split=2,
                              min_samples_leaf=1, test_size=0.2,
                              random_state=42, escalar=False,
                              dummies=True, drop_first=True, dropna=True):
        return self._entrenar_regresion(
            modelo=RandomForestRegressor(
                n_estimators=n_estimators,
                max_depth=max_depth,
                min_samples_split=min_samples_split,
                min_samples_leaf=min_samples_leaf,
                random_state=random_state,
            ),
            target=target,
            columnas=columnas,
            parametros={
                "n_estimators": n_estimators,
                "max_depth": max_depth,
                "min_samples_split": min_samples_split,
                "min_samples_leaf": min_samples_leaf,
            },
            test_size=test_size,
            random_state=random_state,
            escalar=escalar,
            dummies=dummies,
            drop_first=drop_first,
            dropna=dropna,
        )

    def benchmarkRegresion(self, target=None, columnas=None, modelos=None, test_size=0.2,
                           random_state=42, dummies=True, drop_first=True,
                           dropna=True):
        if modelos is None:
            modelos = ["LR", "LASSO", "LASSOCV", "RIDGE", "RIDGECV", "SVR", "DTR", "RFR"]

        filas = []
        for nombre in modelos:
            nombre_up = nombre.upper()
            if nombre_up in ["LR", "LINEAR", "REGRESIONLINEAL"]:
                res = self.regresionLineal(target=target, columnas=columnas, test_size=test_size,
                                           random_state=random_state, escalar=False,
                                           dummies=dummies, drop_first=drop_first, dropna=dropna)
            elif nombre_up == "LASSO":
                res = self.lasso(target=target, columnas=columnas, test_size=test_size,
                                 random_state=random_state, escalar=True,
                                 dummies=dummies, drop_first=drop_first, dropna=dropna)
            elif nombre_up == "LASSOCV":
                res = self.lassoCV(target=target, columnas=columnas, test_size=test_size,
                                   random_state=random_state, escalar=True,
                                   dummies=dummies, drop_first=drop_first, dropna=dropna)
            elif nombre_up == "RIDGE":
                res = self.ridge(target=target, columnas=columnas, test_size=test_size,
                                 random_state=random_state, escalar=True,
                                 dummies=dummies, drop_first=drop_first, dropna=dropna)
            elif nombre_up == "RIDGECV":
                res = self.ridgeCV(target=target, columnas=columnas, test_size=test_size,
                                   random_state=random_state, escalar=True,
                                   dummies=dummies, drop_first=drop_first, dropna=dropna)
            elif nombre_up == "SVR":
                res = self.svr(target=target, columnas=columnas, test_size=test_size,
                               random_state=random_state, escalar=True,
                               dummies=dummies, drop_first=drop_first, dropna=dropna)
            elif nombre_up in ["DTR", "ARBOL", "ARBOLDECISIONREGRESION"]:
                res = self.arbolDecisionRegresion(target=target, columnas=columnas, test_size=test_size,
                                                  random_state=random_state, escalar=False,
                                                  dummies=dummies, drop_first=drop_first, dropna=dropna)
            elif nombre_up in ["RFR", "RF", "RANDOMFORESTREGRESION"]:
                res = self.randomForestRegresion(target=target, columnas=columnas, test_size=test_size,
                                                 random_state=random_state, escalar=False,
                                                 dummies=dummies, drop_first=drop_first, dropna=dropna)
            else:
                print(f"Modelo no reconocido en benchmark: {nombre}")
                continue

            filas.append({
                "modelo": nombre,
                "r2": res["r2"],
                "mae": res["mae"],
                "mse": res["mse"],
                "rmse": res["rmse"],
            })

        tabla = pd.DataFrame(filas)
        if not tabla.empty:
            tabla = tabla.sort_values(["r2", "rmse"], ascending=[False, True]).reset_index(drop=True)
        mejor = tabla.iloc[0].to_dict() if not tabla.empty else None
        print("Benchmark de regresión:")
        print(tabla)
        if mejor is not None:
            print(f"Mejor modelo benchmark: {mejor}")
        return tabla, mejor

    def compararLasso(self, target=None, alphas=(0.01, 0.1, 1.0, 10.0), columnas=None,
                      test_size=0.2, random_state=42, escalar=True,
                      dummies=True, drop_first=True, dropna=True):
        configs = [{"alpha": a} for a in alphas]
        tabla, mejor = self._comparar_configuraciones(
            ejecutar=lambda **cfg: self.lasso(
                target=target, columnas=columnas, test_size=test_size, random_state=random_state,
                escalar=escalar, dummies=dummies, drop_first=drop_first, dropna=dropna, **cfg
            ),
            configuraciones=configs,
            metricas=["r2", "mae", "mse", "rmse"],
            orden=["r2", "rmse"],
        )
        print("Comparación Lasso:")
        print(tabla)
        return tabla, mejor

    def compararRidge(self, target=None, alphas=(0.01, 0.1, 1.0, 10.0), columnas=None,
                      test_size=0.2, random_state=42, escalar=True,
                      dummies=True, drop_first=True, dropna=True):
        configs = [{"alpha": a} for a in alphas]
        tabla, mejor = self._comparar_configuraciones(
            ejecutar=lambda **cfg: self.ridge(
                target=target, columnas=columnas, test_size=test_size, random_state=random_state,
                escalar=escalar, dummies=dummies, drop_first=drop_first, dropna=dropna, **cfg
            ),
            configuraciones=configs,
            metricas=["r2", "mae", "mse", "rmse"],
            orden=["r2", "rmse"],
        )
        print("Comparación Ridge:")
        print(tabla)
        return tabla, mejor

    def compararSVR(self, target=None, configuraciones=None, columnas=None, test_size=0.2,
                    random_state=42, escalar=True, dummies=True,
                    drop_first=True, dropna=True):
        if configuraciones is None:
            configuraciones = [
                {"kernel": "rbf", "C": 1.0, "epsilon": 0.1},
                {"kernel": "rbf", "C": 10.0, "epsilon": 0.1},
                {"kernel": "linear", "C": 1.0, "epsilon": 0.2},
            ]
        tabla, mejor = self._comparar_configuraciones(
            ejecutar=lambda **cfg: self.svr(
                target=target, columnas=columnas, test_size=test_size, random_state=random_state,
                escalar=escalar, dummies=dummies, drop_first=drop_first, dropna=dropna, **cfg
            ),
            configuraciones=configuraciones,
            metricas=["r2", "mae", "mse", "rmse"],
            orden=["r2", "rmse"],
        )
        print("Comparación SVR:")
        print(tabla)
        return tabla, mejor

    def compararArbolDecisionRegresion(self, target=None, configuraciones=None, columnas=None,
                                       test_size=0.2, random_state=42, escalar=False,
                                       dummies=True, drop_first=True, dropna=True):
        if configuraciones is None:
            configuraciones = [
                {"max_depth": None, "min_samples_split": 2, "min_samples_leaf": 1},
                {"max_depth": 5, "min_samples_split": 2, "min_samples_leaf": 1},
                {"max_depth": 8, "min_samples_split": 4, "min_samples_leaf": 2},
            ]
        tabla, mejor = self._comparar_configuraciones(
            ejecutar=lambda **cfg: self.arbolDecisionRegresion(
                target=target, columnas=columnas, test_size=test_size, random_state=random_state,
                escalar=escalar, dummies=dummies, drop_first=drop_first, dropna=dropna, **cfg
            ),
            configuraciones=configuraciones,
            metricas=["r2", "mae", "mse", "rmse"],
            orden=["r2", "rmse"],
        )
        print("Comparación Árbol de Decisión Regresión:")
        print(tabla)
        return tabla, mejor

    def compararRandomForestRegresion(self, target=None, configuraciones=None, columnas=None,
                                      test_size=0.2, random_state=42, escalar=False,
                                      dummies=True, drop_first=True, dropna=True):
        if configuraciones is None:
            configuraciones = [
                {"n_estimators": 100, "max_depth": None},
                {"n_estimators": 200, "max_depth": 5},
                {"n_estimators": 300, "max_depth": 8},
            ]
        tabla, mejor = self._comparar_configuraciones(
            ejecutar=lambda **cfg: self.randomForestRegresion(
                target=target, columnas=columnas, test_size=test_size, random_state=random_state,
                escalar=escalar, dummies=dummies, drop_first=drop_first, dropna=dropna, **cfg
            ),
            configuraciones=configuraciones,
            metricas=["r2", "mae", "mse", "rmse"],
            orden=["r2", "rmse"],
        )
        print("Comparación Random Forest Regresión:")
        print(tabla)
        return tabla, mejor


class Universal(Clasificacion, Regresion):
    """
    Clase unificada que detecta el tipo de problema según el target
    y redirige benchmark e interpretación al flujo correcto.
    """
    def __init__(self, path=None, sep=",", decimal=".", index_col=None, nrows=None, df=None):
        super().__init__(path=path, sep=sep, decimal=decimal, index_col=index_col, nrows=nrows, df=df)

    def benchmarkAutomatico(self, target=None, columnas=None, modelos=None, tipo=None,
                            test_size=0.2, random_state=42, dummies=True,
                            drop_first=True, dropna=True, estratificar=True):
        tipo = self.tipoProblema(target=target, forzar=tipo)
        if tipo == "clasificacion":
            return self.benchmarkClasificacion(
                target=target, columnas=columnas, modelos=modelos, test_size=test_size,
                random_state=random_state, dummies=dummies, drop_first=drop_first,
                dropna=dropna, estratificar=estratificar
            )
        return self.benchmarkRegresion(
            target=target, columnas=columnas, modelos=modelos, test_size=test_size,
            random_state=random_state, dummies=dummies, drop_first=drop_first,
            dropna=dropna
        )

    def benchmark(self, target=None, columnas=None, modelos=None, tipo=None,
                  test_size=0.2, random_state=42, dummies=True,
                  drop_first=True, dropna=True, estratificar=True):
        return self.benchmarkAutomatico(
            target=target, columnas=columnas, modelos=modelos, tipo=tipo,
            test_size=test_size, random_state=random_state, dummies=dummies,
            drop_first=drop_first, dropna=dropna, estratificar=estratificar
        )

    def resumenAutomatico(self, target=None, tipo=None):
        info = self.describirProblema(target=target) if tipo is None else {
            "target": self._resolver_target_rapido(target),
            "tipo": str(tipo).strip().lower()
        }
        modelos = self.modelosDisponibles(info["tipo"])
        print("\nModelos sugeridos para este problema:")
        for m in modelos:
            print(f"- {m}")
        return {"problema": info, "modelos": modelos}

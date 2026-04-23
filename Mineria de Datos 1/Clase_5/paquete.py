import pandas as pd
from sklearn.preprocessing import StandardScaler


class AnalisisDatosExploratorio:
    def __init__(self, path: str, num: int):
        self.__df = self.__cargarDatos(path, num)

    @property
    def df(self):
        return self.__df

    @df.setter
    def df(self, p_df):
        self.__df = p_df

    def analisisNumerico(self):
        self.__df = self.__df.select_dtypes(include=["number"])
        return self.__df

    def analisisCompleto(self):
        self.__df = pd.get_dummies(self.__df)
        return self.__df

    def __cargarDatos(self, path, num):
        if num == 1:
            return pd.read_csv(
                path,
                delimiter=",",
                decimal=".",
                index_col=0
            )

        if num == 2:
            return pd.read_csv(
                path,
                sep=";",
                decimal="."
            )

        raise ValueError("num debe ser 1 o 2")

    def analisis(self):
        self.__df = pd.DataFrame(
            StandardScaler().fit_transform(self.__df),
            columns=self.__df.columns,
            index=self.__df.index
        )
        return self.__df

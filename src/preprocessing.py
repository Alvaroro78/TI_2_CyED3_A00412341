"""Funciones reutilizables de preparación de datos para GoEmotions (CyED3 IT2)."""
import re
import pandas as pd

BASE_URL = "https://raw.githubusercontent.com/google-research/google-research/master/goemotions/data"


# ---------- Paso 1: carga ----------
def cargar_split(ruta_o_url):
    """Carga un TSV de GoEmotions (sin encabezado)."""
    return pd.read_csv(ruta_o_url, sep="\t", header=None, names=["text", "labels", "id"])


def parsear_labels(serie_labels):
    """Convierte '2,25' -> [2, 25]."""
    return serie_labels.astype(str).str.split(",").apply(lambda xs: [int(x) for x in xs])


# ---------- Paso 2: sentimiento ----------
def construir_grupos(emotions, sentiment_mapping):
    """Traduce el mapeo oficial (nombres) a conjuntos de IDs."""
    return {
        "pos": {emotions.index(e) for e in sentiment_mapping["positive"]},
        "neg": {emotions.index(e) for e in sentiment_mapping["negative"]},
        "amb": {emotions.index(e) for e in sentiment_mapping["ambiguous"]},
        "neutral": emotions.index("neutral"),
    }


def asignar_sentimiento(ids, grupos):
    """Devuelve 'positive', 'negative' o el motivo de exclusión (revisado en orden)."""
    s = set(ids)
    if grupos["neutral"] in s:
        return "excluido_neutral"
    if s & grupos["amb"]:
        return "excluido_ambiguo"
    if s & grupos["pos"] and s & grupos["neg"]:
        return "excluido_mixto"
    if s <= grupos["pos"]:
        return "positive"
    if s <= grupos["neg"]:
        return "negative"
    return "excluido_desconocido"


# ---------- Paso 3: duplicados ----------
def normalizar_para_duplicados(texto):
    """Versión del texto SOLO para comparar duplicados (no es el preprocesamiento final)."""
    texto = texto.lower().strip()
    return re.sub(r"\s+", " ", texto)  # varios espacios -> uno


def deduplicar(df):
    """
    1) Elimina textos repetidos con sentimientos distintos (conflicto).
    2) De los repetidos sin conflicto, conserva la primera aparición.
    Devuelve (df_limpio, reporte).
    """
    df = df.copy()
    df["text_norm"] = df["text"].apply(normalizar_para_duplicados)

    n_sentimientos = df.groupby("text_norm")["sentimiento"].nunique()
    textos_conflicto = n_sentimientos[n_sentimientos > 1].index

    sin_conflicto = df[~df["text_norm"].isin(textos_conflicto)]
    limpio = sin_conflicto.drop_duplicates(subset="text_norm", keep="first")

    reporte = {
        "filas_entrada": len(df),
        "textos_en_conflicto": len(textos_conflicto),
        "filas_eliminadas_por_conflicto": len(df) - len(sin_conflicto),
        "filas_eliminadas_por_repeticion": len(sin_conflicto) - len(limpio),
        "filas_salida": len(limpio),
    }
    return limpio, reporte

    # ---------- Paso 4: muestreo ----------
def muestrear_balanceado(df, n_por_clase=500, seed=42):
    """Toma n comentarios al azar de cada sentimiento, de forma reproducible."""
    return df.groupby("sentimiento", group_keys=False).sample(n=n_por_clase, random_state=seed)

# ---------- Paso 5: preprocesamiento de texto ----------
import string

PUNTUACION = set(string.punctuation) | {"’", "‘", "“", "”", "…", "–", "—"}
TOKENS_ESPECIALES = {"[name]", "[religion]"}
NEGACIONES_BASE = {"no", "not", "nor", "never", "none", "nothing", "nobody", "neither", "nowhere"}

# Regex del tokenizador, en orden de prioridad:
#   1) tokens enmascarados [name] / [religion]
#   2) palabras, con contracción opcional (don't, it's)
#   3) cualquier otro carácter suelto que no sea espacio (puntuación, emojis)
_PATRON_TOKEN = re.compile(r"\[name\]|\[religion\]|[a-z0-9]+(?:'[a-z]+)?|[^\w\s]")


def minusculas(texto):
    return texto.lower()


def tokenizar(texto):
    texto = texto.replace("’", "'")  # unificar apóstrofo curvo -> recto
    return _PATRON_TOKEN.findall(texto)


def es_puntuacion(token):
    return all(ch in PUNTUACION for ch in token)


def quitar_puntuacion(tokens):
    return [t for t in tokens if not es_puntuacion(t)]


def construir_stopwords(lista_stopwords):
    """Stopwords de NLTK MENOS las negaciones (excepción documentada)."""
    negaciones = NEGACIONES_BASE | {w for w in lista_stopwords if w.endswith("n't")}
    return set(lista_stopwords) - negaciones


def quitar_stopwords(tokens, stopwords):
    return [t for t in tokens if t not in stopwords]


def preprocesar(texto, stopwords):
    """Pipeline completo: minúsculas -> tokenizar -> sin puntuación -> sin stopwords."""
    tokens = tokenizar(minusculas(texto))
    tokens = quitar_puntuacion(tokens)
    return quitar_stopwords(tokens, stopwords)
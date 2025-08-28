import streamlit as st
import pandas as pd
import plotly.express as px
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score

st.set_page_config(page_title="Demo Streamlit + ML", page_icon="🎈", layout="wide")

# --- Sidebar ---
st.sidebar.title("🎛️ Controles")
data_src = st.sidebar.radio("Fuente de datos", ["Ejemplo (Iris)", "Subir CSV"])
test_size = st.sidebar.slider("Proporción test", 0.1, 0.5, 0.2, 0.05)
max_depth = st.sidebar.slider("max_depth (RandomForest)", 1, 20, 5)
random_state = st.sidebar.number_input("random_state", value=42, step=1)

st.title("Demo Streamlit: EDA + Clasificador")
st.write(
    "Pequeño flujo: carga/selección de datos → exploración → entrenamiento de un modelo "
    "de **RandomForest** con hiperparámetros controlados desde la barra lateral."
)

# --- Carga de datos ---
def load_sample():
    from sklearn.datasets import load_iris
    iris = load_iris(as_frame=True)
    df = iris.frame
    return df, iris.target_names

@st.cache_data
def read_csv(uploaded_file):
    return pd.read_csv(uploaded_file)

if data_src == "Ejemplo (Iris)":
    df, target_names = load_sample()
    target_col = "target"
else:
    uploaded = st.file_uploader("Sube un CSV (con una columna target opcional)", type=["csv"])
    if not uploaded:
        st.info("👆 Sube un archivo para continuar o usa el ejemplo Iris.")
        st.stop()
    df = read_csv(uploaded)
    # Heurística simple: si existe 'target', la usamos; si no, no hay modelado
    target_col = "target" if "target" in df.columns else None
    target_names = None

st.subheader("Vista rápida de los datos")
st.dataframe(df.head(), use_container_width=True)

# --- EDA mínimo ---
st.subheader("Exploración")
num_cols = df.select_dtypes(include="number").columns.tolist()
if len(num_cols) >= 2:
    x_col = st.selectbox("Eje X", num_cols, index=0)
    y_col = st.selectbox("Eje Y", num_cols, index=1)
    color_col = st.selectbox("Color (opcional)", [None] + df.columns.tolist(), index=0)
    fig = px.scatter(df, x=x_col, y=y_col, color=color_col if color_col else None, height=400)
    st.plotly_chart(fig, use_container_width=True)
else:
    st.warning("No hay suficientes columnas numéricas para graficar.")

# --- Entrenamiento rápido (si hay 'target') ---
st.subheader("Modelo rápido (RandomForest)")
if target_col is None:
    st.info("No se encontró columna 'target' en el CSV. Salta a la sección de exploración.")
else:
    X = df.drop(columns=[target_col])
    y = df[target_col]
    # Eliminamos no-numéricas (demo simple). En la práctica conviene preprocesar.
    X = X.select_dtypes(include="number")
    if X.empty:
        st.error("Las features no numéricas fueron descartadas y no quedó nada para entrenar.")
        st.stop()

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=random_state, stratify=y if y.nunique() > 1 else None
    )

    @st.cache_resource
    def get_model(_max_depth, _random_state):
        return RandomForestClassifier(max_depth=_max_depth, random_state=_random_state, n_estimators=200)

    clf = get_model(max_depth, random_state)
    clf.fit(X_train, y_train)
    preds = clf.predict(X_test)
    acc = accuracy_score(y_test, preds)

    col1, col2 = st.columns(2)
    with col1:
        st.metric("Accuracy (test)", f"{acc:.3f}")
    with col2:
        st.write("Dimensiones:", {"X_train": X_train.shape, "X_test": X_test.shape})

    # Importancias
    if hasattr(clf, "feature_importances_"):
        fi = pd.DataFrame({"feature": X.columns, "importance": clf.feature_importances_}).sort_values("importance", ascending=False)
        st.write("Importancia de variables")
        st.bar_chart(fi.set_index("feature"))

st.caption("Tip: usa el botón 'Rerun' en la barra superior si cambias el CSV.")
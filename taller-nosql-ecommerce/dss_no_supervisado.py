"""
Sistema de Soporte a la Toma de Decisiones (DSS) - ML No Supervisado
Conectado a MongoDB Atlas (ecommerce_taller.ordenes) y articulado con
el pipeline entrenado en Taller_ML_no_supervisado..ipynb.
"""

# Librerías estándar y de ciencia de datos
from pathlib import Path

import joblib  # Para cargar el diccionario con los modelos y escaladores serializados
import numpy as np  # Para operaciones numéricas y manejo de valores nulos (np.nan)
import pandas as pd  # Para manipulación tabular de los documentos extraídos de MongoDB
import plotly.express as px  # Para generar gráficos interactivos en la interfaz web
import streamlit as st  # Framework principal para construir la aplicación web del DSS
from pymongo import MongoClient  # Cliente oficial para conectarse a MongoDB Atlas
from pymongo.errors import PyMongoError  # Captura de excepciones específicas de red o base de datos

# ==============================================================================
# CONFIGURACIÓN DE PÁGINA Y CONSTANTES
# ==============================================================================
# Configura el título de la pestaña del navegador, el ícono y el ancho completo ("wide")
st.set_page_config(
    page_title="DSS E-Commerce | ML No Supervisado",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded",
)

# Cadena de conexión y nombres de recursos en MongoDB Atlas
MONGO_URI = "mongodb+srv://estudiante_taller:claseIA@cluster0.wrt7oj0.mongodb.net/"
DB_NAME = "ecommerce_taller"
COLLECTION_NAME = "ordenes"
MODEL_PATH = Path(__file__).resolve().parent / "modelo_no_supervisado.joblib"  # Archivo generado por el notebook


# ==============================================================================
# CARGA DE MODELO Y DATOS
# ==============================================================================
@st.cache_resource
def cargar_artefactos(path: str | Path = MODEL_PATH) -> dict | None:
    """
    Carga el pipeline entrenado desde disco usando @st.cache_resource.
    Se usa cache_resource porque los modelos de scikit-learn y escaladores
    son objetos pesados no serializables como tablas; así se mantienen en memoria
    entre recargas de la app sin volver a leer el archivo .joblib.
    """
    try:
        # Deserializa el diccionario con scaler, kmeans, isolation_forest, pca, columnas y medianas
        return joblib.load(path)
    except FileNotFoundError:
        # Retorna None para mostrar un mensaje amigable en la UI si aún no se ejecutó el notebook
        return None


@st.cache_data(ttl=300)
def cargar_datos_mongodb() -> pd.DataFrame:
    """
    Extrae las órdenes actualizadas desde MongoDB Atlas usando @st.cache_data.
    Se usa cache_data con ttl=300 (5 minutos) para evitar consultar la base de datos
    en cada interacción del usuario (clics, filtros), refrescando automáticamente cada 5 min.
    """
    # Abre conexión con timeout de 8 segundos para no colgar la app si hay problemas de red
    client = MongoClient(MONGO_URI, serverSelectionTimeoutMS=8000)
    db = client[DB_NAME]  # Selecciona la base de datos
    coleccion = db[COLLECTION_NAME]  # Selecciona la colección 'ordenes'
    registros = list(coleccion.find({}))  # Descarga todos los documentos en una lista de dicts
    client.close()  # Cierra la conexión inmediatamente para liberar recursos
    if not registros:
        return pd.DataFrame()
    return pd.DataFrame(registros)  # Convierte la lista de documentos JSON en un DataFrame


def preprocesar_ordenes(
    df_raw: pd.DataFrame, columnas_modelo: list[str], medianas: dict | None = None
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """
    Aplica exactamente la misma limpieza e ingeniería de características del notebook,
    manejando posibles excepciones de esquema en MongoDB (campos faltantes o tipos mixtos).
    Retorna (df_referencia_con_id, X_limpio_listo_para_escalar).
    """
    df = df_raw.copy()  # Copia defensiva para no mutar el DataFrame original en caché

    # Conservamos el _id como texto solo para auditoría visual (no entra al modelo)
    df["id_orden_ref"] = df["_id"].astype(str) if "_id" in df.columns else df.index.astype(str)

    # 1. Extraer mes_orden desde fecha_orden (si falla el parseo, queda NaN)
    if "fecha_orden" in df.columns:
        df["mes_orden"] = pd.to_datetime(df["fecha_orden"], errors="coerce").dt.month
    else:
        df["mes_orden"] = np.nan

    # 2. Calcular cantidad_items desde la longitud de la lista 'items'
    if "items" in df.columns:
        df["cantidad_items"] = df["items"].apply(
            lambda x: len(x) if isinstance(x, (list, tuple)) else np.nan
        )
    else:
        df["cantidad_items"] = np.nan

    # 3. Crear bandera binaria tiene_resena (1 si hay texto válido, 0 si es nulo o vacío)
    if "resena" in df.columns:
        df["tiene_resena"] = df["resena"].apply(
            lambda x: 1 if (x is not None and pd.notna(x) and str(x).strip() != "") else 0
        )
    else:
        df["tiene_resena"] = 0

    # 4. Asegurar que las métricas numéricas clave sean float/int válidas
    for col in ["total_orden", "tiempo_entrega_dias"]:
        df[col] = pd.to_numeric(df[col], errors="coerce") if col in df.columns else np.nan

    # Eliminar columnas identificadoras o de estado (aprendizaje no supervisado)
    cols_a_eliminar = [c for c in ["_id", "id_cliente", "estado"] if c in df.columns]
    df_modelo = df.drop(columns=cols_a_eliminar)

    # Garantizar que existan todas las columnas que espera el modelo entrenado
    for col in columnas_modelo:
        if col not in df_modelo.columns:
            df_modelo[col] = np.nan

    # Ordenar columnas exactamente igual que durante el entrenamiento
    X = df_modelo[columnas_modelo].copy()

    # Imputar valores nulos usando las medianas aprendidas en el entrenamiento
    for col in columnas_modelo:
        mediana_val = medianas.get(col) if medianas else None
        if mediana_val is None or pd.isna(mediana_val):
            mediana_val = X[col].median()  # Fallback a la mediana actual si no estaba guardada
        if pd.isna(mediana_val):
            mediana_val = 0.0  # Fallback final si toda la columna fuera nula
        X[col] = X[col].fillna(mediana_val)

    return df[["id_orden_ref"]].copy(), X


def asignar_etiquetas_negocio(resumen_clusters: pd.DataFrame) -> dict[int, str]:
    """
    Asigna automáticamente una etiqueta descriptiva de negocio a cada clúster
    comparando sus promedios contra la mediana global de los clústeres.
    Esto evita hardcodear IDs (0, 1, 2, 3), ya que KMeans puede permutar etiquetas.
    """
    etiquetas = {}
    med_total = resumen_clusters["total_orden"].median()
    med_entrega = resumen_clusters["tiempo_entrega_dias"].median()
    med_items = resumen_clusters["cantidad_items"].median()

    for cluster_id, row in resumen_clusters.iterrows():
        alto_valor = row["total_orden"] >= med_total
        entrega_lenta = row["tiempo_entrega_dias"] > med_entrega
        alto_volumen = row["cantidad_items"] >= med_items

        # Reglas de negocio para nombrar cada perfil operativo/comercial
        if alto_valor and not entrega_lenta:
            etiquetas[cluster_id] = f"Clúster {cluster_id}: VIP / Alto Valor Eficiente"
        elif alto_valor and entrega_lenta:
            etiquetas[cluster_id] = f"Clúster {cluster_id}: Alto Valor con Riesgo Logístico"
        elif not alto_valor and entrega_lenta:
            etiquetas[cluster_id] = f"Clúster {cluster_id}: Logística Crítica / Demora Alta"
        elif alto_volumen:
            etiquetas[cluster_id] = f"Clúster {cluster_id}: Volumen Estándar / Multi-ítem"
        else:
            etiquetas[cluster_id] = f"Clúster {cluster_id}: Ticket Bajo / Compra Rápida"

    return etiquetas


def explicar_desviacion(row: pd.Series, medias: pd.Series, stds: pd.Series) -> str:
    """
    Calcula el puntaje Z (desviaciones estándar respecto a la media) de cada orden
    anómala para generar una explicación legible en lenguaje natural.
    """
    motivos = []
    for col, nombre in [
        ("total_orden", "Monto"),
        ("tiempo_entrega_dias", "Días de entrega"),
        ("cantidad_items", "Cantidad de ítems"),
    ]:
        std_val = stds[col] if stds[col] > 0 else 1.0  # Evita división por cero
        z = (row[col] - medias[col]) / std_val
        if z > 1.8:
            motivos.append(f"{nombre} muy superior al promedio ({row[col]:.1f} vs {medias[col]:.1f})")
        elif z < -1.8:
            motivos.append(f"{nombre} muy inferior al promedio ({row[col]:.1f} vs {medias[col]:.1f})")
    if not motivos:
        motivos.append("Combinación inusual de variables respecto al patrón general")
    return " | ".join(motivos)


# ==============================================================================
# INTERFAZ PRINCIPAL Y EJECUCIÓN DEL PIPELINE EN VIVO
# ==============================================================================
st.title("📊 Sistema de Soporte a la Toma de Decisiones (DSS)")
st.caption(
    "Segmentación comercial y detección de anomalías operativas con ML No Supervisado "
    "| Fuente: MongoDB Atlas (`ecommerce_taller.ordenes`)"
)

# 1. Cargar artefactos serializados
artefactos = cargar_artefactos()
if artefactos is None:
    st.error(
        f"No se encontró `{MODEL_PATH}`. Ejecuta primero el notebook `Taller_ML_no_supervisado..ipynb`."
    )
    st.stop()

# 2. Cargar datos en vivo desde MongoDB Atlas
try:
    df_raw = cargar_datos_mongodb()
except PyMongoError as e:
    st.error(f"Error de conexión con MongoDB Atlas: {e}")
    st.stop()

if df_raw.empty:
    st.warning("La colección `ordenes` está vacía.")
    st.stop()

# 3. Extraer componentes del pipeline entrenado
scaler = artefactos["scaler"]
kmeans = artefactos["kmeans"]
iso_forest = artefactos["isolation_forest"]
pca = artefactos["pca"]
columnas_modelo = artefactos["columnas_modelo"]
medianas_entrenamiento = artefactos.get("medianas", None)

# 4. Preprocesar datos en vivo y aplicar transformaciones (sin re-entrenar: solo .transform / .predict)
df_ref, X_limpio = preprocesar_ordenes(df_raw, columnas_modelo, medianas_entrenamiento)
X_scaled = scaler.transform(X_limpio)  # Escala usando los parámetros aprendidos en el notebook

# 5. Generar predicciones y coordenadas PCA
df_analisis = pd.concat([df_ref, X_limpio], axis=1)
df_analisis["Cluster"] = kmeans.predict(X_scaled)  # Asigna segmento (0..3)
df_analisis["Anomalia"] = np.where(iso_forest.predict(X_scaled) == -1, "Atípica", "Normal")
pca_coords = pca.transform(X_scaled)  # Proyecta a 2 dimensiones para graficar
df_analisis["PCA_1"] = pca_coords[:, 0]
df_analisis["PCA_2"] = pca_coords[:, 1]

# 6. Calcular tabla resumen de perfiles reales por clúster
resumen_clusters = (
    df_analisis.groupby("Cluster")
    .agg(
        Ordenes=("Cluster", "count"),
        total_orden=("total_orden", "mean"),
        tiempo_entrega_dias=("tiempo_entrega_dias", "mean"),
        cantidad_items=("cantidad_items", "mean"),
        tasa_resenas=("tiene_resena", "mean"),
        pct_anomalias=("Anomalia", lambda s: (s == "Atípica").mean() * 100),
    )
    .round(2)
)
etiquetas_negocio = asignar_etiquetas_negocio(resumen_clusters)
df_analisis["Segmento"] = df_analisis["Cluster"].map(etiquetas_negocio)

# 7. Mostrar KPIs ejecutivos en la parte superior
col1, col2, col3, col4 = st.columns(4)
col1.metric("Total Órdenes Analizadas", f"{len(df_analisis):,}")
col2.metric("Ticket Promedio", f"${df_analisis['total_orden'].mean():,.2f}")
col3.metric("Entrega Promedio", f"{df_analisis['tiempo_entrega_dias'].mean():.1f} días")
n_anomalias = int((df_analisis["Anomalia"] == "Atípica").sum())
col4.metric(
    "Órdenes Atípicas",
    f"{n_anomalias:,}",
    f"{(n_anomalias / len(df_analisis) * 100):.1f}% del total",
    delta_color="inverse",
)

# ==============================================================================
# PESTAÑAS DEL DSS
# ==============================================================================
tab1, tab2, tab3, tab4 = st.tabs(
    [
        "🗺️ Mapa de Segmentación y Perfiles",
        "🎯 Motor de Estrategia Prescriptiva",
        "🚨 Auditoría de Anomalías Operativas",
        "⚡ Clasificador en Tiempo Real",
    ]
)

# --- PESTAÑA 1: MAPA PCA Y TABLA DE PERFILES ---
with tab1:
    st.subheader("Proyección PCA de Segmentos y Anomalías")
    # Gráfico interactivo Plotly: color por segmento, forma por estado de anomalía
    fig_pca = px.scatter(
        df_analisis,
        x="PCA_1",
        y="PCA_2",
        color="Segmento",
        symbol="Anomalia",
        symbol_map={"Normal": "circle", "Atípica": "x"},
        hover_data={
            "id_orden_ref": True,
            "total_orden": ":.2f",
            "tiempo_entrega_dias": ":.1f",
            "cantidad_items": True,
            "mes_orden": True,
            "tiene_resena": True,
            "PCA_1": False,
            "PCA_2": False,
        },
        title="Mapa Bidimensional (PCA) de Órdenes por Clúster y Anomalía",
        height=520,
    )
    fig_pca.update_traces(marker=dict(size=8, opacity=0.82))
    st.plotly_chart(fig_pca, use_container_width=True)

    st.subheader("Tabla Comparativa de Perfiles por Clúster (Promedios Reales)")
    tabla_mostrar = resumen_clusters.copy()
    tabla_mostrar.insert(0, "Etiqueta_Negocio", [etiquetas_negocio[c] for c in tabla_mostrar.index])
    tabla_mostrar["tasa_resenas"] = (tabla_mostrar["tasa_resenas"] * 100).round(1).astype(str) + "%"
    tabla_mostrar["pct_anomalias"] = tabla_mostrar["pct_anomalias"].astype(str) + "%"
    st.dataframe(tabla_mostrar, use_container_width=True)

# --- PESTAÑA 2: MOTOR DE ESTRATEGIA PRESCRIPTIVA ---
with tab2:
    st.subheader("Diagnóstico y Recomendaciones Accionables por Segmento")
    cluster_sel = st.selectbox(
        "Selecciona un clúster para analizar:",
        options=list(etiquetas_negocio.keys()),
        format_func=lambda c: etiquetas_negocio[c],
    )
    perfil = resumen_clusters.loc[cluster_sel]
    global_avg = df_analisis[["total_orden", "tiempo_entrega_dias", "cantidad_items", "tiene_resena"]].mean()

    # Métricas comparativas del clúster seleccionado vs promedio global
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Ticket Promedio", f"${perfil['total_orden']:,.2f}", f"{perfil['total_orden'] - global_avg['total_orden']:+.2f} vs global")
    c2.metric("Tiempo de Entrega", f"{perfil['tiempo_entrega_dias']:.1f} días", f"{perfil['tiempo_entrega_dias'] - global_avg['tiempo_entrega_dias']:+.1f} d vs global", delta_color="inverse")
    c3.metric("Ítems por Orden", f"{perfil['cantidad_items']:.1f}", f"{perfil['cantidad_items'] - global_avg['cantidad_items']:+.1f} vs global")
    c4.metric("Tasa de Reseñas", f"{perfil['tasa_resenas'] * 100:.1f}%", f"{(perfil['tasa_resenas'] - global_avg['tiene_resena']) * 100:+.1f}% vs global")

    # Reglas prescriptivas basadas en el desempeño relativo del segmento
    st.markdown("### Plan de Acción Recomendado")
    if perfil["total_orden"] >= global_avg["total_orden"]:
        st.success("**Estrategia Comercial (Alto Valor):** Programa de fidelización VIP, envío prioritario y acceso anticipado a lanzamientos.")
    else:
        st.info("**Estrategia Comercial (Crecimiento de Ticket):** Venta cruzada (cross-selling) y paquetes por volumen (bundles).")

    if perfil["tiempo_entrega_dias"] > global_avg["tiempo_entrega_dias"]:
        st.warning("**Plan de Choque Logístico:** Auditar transportadoras, optimizar última milla y activar alertas proactivas al cliente.")
    else:
        st.success("**Desempeño Logístico Óptimo:** Mantener acuerdos actuales de despacho y destacar rapidez en campañas.")

# --- PESTAÑA 3: AUDITORÍA DE ANOMALÍAS OPERATIVAS ---
with tab3:
    st.subheader("Alerta Temprana: Órdenes Atípicas (IsolationForest)")
    df_anom = df_analisis[df_analisis["Anomalia"] == "Atípica"].copy()
    if df_anom.empty:
        st.info("No se detectaron órdenes atípicas.")
    else:
        medias_glob = df_analisis[["total_orden", "tiempo_entrega_dias", "cantidad_items"]].mean()
        stds_glob = df_analisis[["total_orden", "tiempo_entrega_dias", "cantidad_items"]].std()
        df_anom["Motivo_Desviacion"] = df_anom.apply(
            lambda r: explicar_desviacion(r, medias_glob, stds_glob), axis=1
        )

        # Sliders interactivos para filtrar anomalías por monto y días de entrega
        f1, f2 = st.columns(2)
        min_m, max_m = float(df_anom["total_orden"].min()), float(df_anom["total_orden"].max())
        rango_monto = f1.slider("Filtrar por monto ($):", min_value=min_m, max_value=max_m if max_m > min_m else min_m + 1.0, value=(min_m, max_m if max_m > min_m else min_m + 1.0))
        min_d, max_d = float(df_anom["tiempo_entrega_dias"].min()), float(df_anom["tiempo_entrega_dias"].max())
        rango_dias = f2.slider("Filtrar por días de entrega:", min_value=min_d, max_value=max_d if max_d > min_d else min_d + 1.0, value=(min_d, max_d if max_d > min_d else min_d + 1.0))

        df_anom_filt = df_anom[
            (df_anom["total_orden"].between(rango_monto[0], rango_monto[1]))
            & (df_anom["tiempo_entrega_dias"].between(rango_dias[0], rango_dias[1]))
        ]
        fig_anom = px.scatter(
            df_analisis, x="tiempo_entrega_dias", y="total_orden", color="Anomalia",
            color_discrete_map={"Normal": "#90A4AE", "Atípica": "#E53935"},
            hover_data=["id_orden_ref", "cantidad_items", "Segmento"],
            title="Distribución Monto vs. Días de Entrega (Anomalías en Rojo)", height=420,
        )
        st.plotly_chart(fig_anom, use_container_width=True)
        st.dataframe(df_anom_filt[["id_orden_ref", "Segmento", "total_orden", "tiempo_entrega_dias", "cantidad_items", "mes_orden", "Motivo_Desviacion"]], use_container_width=True)

# --- PESTAÑA 4: CLASIFICADOR EN TIEMPO REAL ---
with tab4:
    st.subheader("Simulador y Clasificador de Nuevas Órdenes")
    with st.form("form_nueva_orden"):
        fc1, fc2, fc3 = st.columns(3)
        total_in = fc1.number_input("Total de la orden ($)", min_value=0.0, value=150.0, step=10.0)
        entrega_in = fc2.number_input("Tiempo de entrega (días)", min_value=0.0, value=4.0, step=1.0)
        items_in = fc3.number_input("Cantidad de ítems", min_value=1, value=2, step=1)
        fc4, fc5 = st.columns(2)
        mes_in = fc4.slider("Mes de la orden", min_value=1, max_value=12, value=6)
        resena_in = fc5.selectbox("¿Tiene reseña?", options=[0, 1], format_func=lambda x: "Sí (1)" if x == 1 else "No (0)")
        submitted = st.form_submit_button("Evaluar Orden")

    if submitted:
        # Construir DataFrame de 1 fila respetando el orden exacto de columnas_modelo
        datos_nuevo = pd.DataFrame([{
            "total_orden": total_in, "tiempo_entrega_dias": entrega_in,
            "cantidad_items": items_in, "mes_orden": mes_in, "tiene_resena": resena_in,
        }])[columnas_modelo]
        datos_scaled = scaler.transform(datos_nuevo)  # Escalar con el mismo RobustScaler
        cluster_pred = int(kmeans.predict(datos_scaled)[0])
        anom_pred = int(iso_forest.predict(datos_scaled)[0])

        r1, r2 = st.columns(2)
        r1.success(f"**Segmento Asignado:** {etiquetas_negocio.get(cluster_pred, f'Clúster {cluster_pred}')}")
        if anom_pred == -1:
            r2.error("**Estado de Anomalía:** 🚨 ATÍPICA (Requiere revisión)")
            st.warning("**Protocolo Operativo:** Retener despacho automático, validar facturación/fraude y confirmar disponibilidad logística.")
        else:
            r2.info("**Estado de Anomalía:** ✅ NORMAL")
            st.success("**Protocolo Operativo:** Procesar por flujo estándar correspondiente al segmento asignado.")

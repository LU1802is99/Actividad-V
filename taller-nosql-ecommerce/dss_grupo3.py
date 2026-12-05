"""
Sistema de Soporte a la Toma de Decisiones (DSS) - Grupo 3
Política de Compras, Liquidación y Precios Dinámicos de Inventario
Célula de Planeación de Demanda, Compras & Pricing

Conectado en vivo a MongoDB Atlas (ecommerce_taller: productos + ordenes)
y articulado con el modelo no supervisado de Taller_ML_no_supervisado..ipynb.
"""

from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st
from pymongo import MongoClient
from pymongo.errors import PyMongoError
from sklearn.cluster import AgglomerativeClustering
from sklearn.metrics import davies_bouldin_score, silhouette_score

# ==============================================================================
# CONFIGURACIÓN DE PÁGINA Y CONSTANTES
# ==============================================================================
st.set_page_config(
    page_title="DSS Grupo 3 | Surtido, Liquidación y Pricing",
    page_icon="📦",
    layout="wide",
    initial_sidebar_state="expanded",
)

MONGO_URI = "mongodb+srv://estudiante_taller:claseIA@cluster0.wrt7oj0.mongodb.net/"
DB_NAME = "ecommerce_taller"
MODEL_PATH = Path(__file__).resolve().parent / "modelo_grupo3.joblib"

PALETA_POLITICAS = {
    "Reabastecimiento Prioritario": "#d62728",
    "Ajuste de Precio al Alza": "#2ca02c",
    "Liquidación por Sobrestock": "#ff7f0e",
    "Descontinuación": "#7f7f7f",
}


# ==============================================================================
# PIPELINE EN MONGODB ATLAS (productos -> ordenes)
# ==============================================================================
PIPELINE_GRUPO3 = [
    # 1. Limpieza de precio_base usando $replaceOne + $trim + $toDouble (con validación regex)
    {
        "$addFields": {
            "precio_base_str": {
                "$cond": [
                    {"$eq": [{"$type": "$precio_base"}, "string"]},
                    {
                        "$trim": {
                            "input": {
                                "$replaceOne": {
                                    "input": "$precio_base",
                                    "find": {"$literal": "$"},
                                    "replacement": "",
                                }
                            }
                        }
                    },
                    None,
                ]
            }
        }
    },
    {
        "$addFields": {
            "precio_base_limpio": {
                "$cond": [
                    {
                        "$and": [
                            {"$ne": ["$precio_base_str", None]},
                            {"$regexMatch": {"input": "$precio_base_str", "regex": r"^[0-9]+(\.[0-9]+)?$"}},
                        ]
                    },
                    {"$toDouble": "$precio_base_str"},
                    {
                        "$cond": [
                            {"$in": [{"$type": "$precio_base"}, ["double", "int", "long", "decimal"]]},
                            {"$toDouble": "$precio_base"},
                            None,
                        ]
                    },
                ]
            }
        }
    },
    # 2. Left Lookup desde productos hacia ordenes ($unwind sobre items)
    {
        "$lookup": {
            "from": "ordenes",
            "let": {"prod_id": "$_id"},
            "pipeline": [
                {"$match": {"estado": {"$ne": "Cancelada"}}},
                {"$unwind": "$items"},
                {"$match": {"$expr": {"$eq": ["$items.id_producto", "$$prod_id"]}}},
                {
                    "$addFields": {
                        "precio_unit_str": {
                            "$cond": [
                                {"$eq": [{"$type": "$items.precio_unit"}, "string"]},
                                {
                                    "$trim": {
                                        "input": {
                                            "$replaceOne": {
                                                "input": "$items.precio_unit",
                                                "find": {"$literal": "$"},
                                                "replacement": "",
                                            }
                                        }
                                    }
                                },
                                None,
                            ]
                        },
                        "entrega_valida": {
                            "$cond": [{"$gte": ["$tiempo_entrega_dias", 0]}, "$tiempo_entrega_dias", None]
                        },
                    }
                },
                {
                    "$addFields": {
                        "precio_unit_limpio": {
                            "$cond": [
                                {
                                    "$and": [
                                        {"$ne": ["$precio_unit_str", None]},
                                        {"$regexMatch": {"input": "$precio_unit_str", "regex": r"^[0-9]+(\.[0-9]+)?$"}},
                                    ]
                                },
                                {"$toDouble": "$precio_unit_str"},
                                {
                                    "$cond": [
                                        {"$in": [{"$type": "$items.precio_unit"}, ["double", "int", "long", "decimal"]]},
                                        {"$toDouble": "$items.precio_unit"},
                                        None,
                                    ]
                                },
                            ]
                        }
                    }
                },
                {
                    "$group": {
                        "_id": "$items.id_producto",
                        "unidades_vendidas": {"$sum": "$items.cantidad"},
                        "unidades_entregadas": {
                            "$sum": {"$cond": [{"$eq": ["$estado", "Entregada"]}, "$items.cantidad", 0]}
                        },
                        "ordenes_distintas": {"$addToSet": "$_id"},
                        "precio_unit_prom": {"$avg": "$precio_unit_limpio"},
                        "calificacion_media": {"$avg": "$resena.calificacion"},
                        "entrega_media_dias": {"$avg": "$entrega_valida"},
                        "total_lineas": {"$sum": 1},
                        "lineas_devueltas": {
                            "$sum": {"$cond": [{"$eq": ["$estado", "Devuelta"]}, 1, 0]}
                        },
                        "ingreso_bruto": {
                            "$sum": {"$multiply": ["$items.cantidad", "$precio_unit_limpio"]}
                        },
                        "fecha_min": {"$min": "$fecha_orden"},
                        "fecha_max": {"$max": "$fecha_orden"},
                    }
                },
            ],
            "as": "metricas",
        }
    },
    {"$unwind": {"path": "$metricas", "preserveNullAndEmptyArrays": True}},
    # 3. Ventana global de fechas para velocidad de salida y cobertura de stock
    {
        "$setWindowFields": {
            "output": {
                "global_fecha_min": {"$min": "$metricas.fecha_min"},
                "global_fecha_max": {"$max": "$metricas.fecha_max"},
            }
        }
    },
    {
        "$addFields": {
            "unidades_vendidas_ok": {"$ifNull": ["$metricas.unidades_vendidas", 0]},
            "dias_ventana": {
                "$max": [
                    1,
                    {
                        "$ifNull": [
                            {
                                "$dateDiff": {
                                    "startDate": "$global_fecha_min",
                                    "endDate": "$global_fecha_max",
                                    "unit": "day",
                                }
                            },
                            1,
                        ]
                    },
                ]
            },
        }
    },
    {
        "$addFields": {
            "velocidad_diaria": {"$divide": ["$unidades_vendidas_ok", "$dias_ventana"]},
            "velocidad_mensual": {"$divide": ["$unidades_vendidas_ok", {"$divide": ["$dias_ventana", 30.0]}]},
        }
    },
    # 4. Proyección final con cobertura de stock, margen y calificación media
    {
        "$project": {
            "_id": 1,
            "sku": 1,
            "nombre": 1,
            "categoria": 1,
            "marca": 1,
            "precio_base_raw": "$precio_base",
            "precio_base_limpio": 1,
            "stock": 1,
            "peso_kg": "$atributos.peso_kg",
            "dias_ventana": 1,
            "unidades_vendidas": "$unidades_vendidas_ok",
            "unidades_entregadas": {"$ifNull": ["$metricas.unidades_entregadas", 0]},
            "ordenes_distintas": {"$size": {"$ifNull": ["$metricas.ordenes_distintas", []]}},
            "precio_unit_prom": "$metricas.precio_unit_prom",
            "velocidad_diaria": 1,
            "velocidad_mensual": 1,
            "cobertura_stock_dias": {
                "$cond": [
                    {"$gt": ["$velocidad_diaria", 0]},
                    {"$divide": ["$stock", "$velocidad_diaria"]},
                    None,
                ]
            },
            "margen_unitario": {
                "$cond": [
                    {"$and": [{"$ne": ["$precio_base_limpio", None]}, {"$ne": ["$metricas.precio_unit_prom", None]}]},
                    {"$subtract": ["$metricas.precio_unit_prom", "$precio_base_limpio"]},
                    None,
                ]
            },
            "margen_pct": {
                "$cond": [
                    {"$and": [{"$gt": ["$precio_base_limpio", 0]}, {"$ne": ["$metricas.precio_unit_prom", None]}]},
                    {
                        "$multiply": [
                            {
                                "$divide": [
                                    {"$subtract": ["$metricas.precio_unit_prom", "$precio_base_limpio"]},
                                    "$precio_base_limpio",
                                ]
                            },
                            100,
                        ]
                    },
                    None,
                ]
            },
            "calificacion_media": "$metricas.calificacion_media",
            "entrega_media_dias": "$metricas.entrega_media_dias",
            "tasa_devolucion": {
                "$cond": [
                    {"$gt": [{"$ifNull": ["$metricas.total_lineas", 0]}, 0]},
                    {"$divide": ["$metricas.lineas_devueltas", "$metricas.total_lineas"]},
                    0.0,
                ]
            },
            "ingreso_bruto": {"$ifNull": ["$metricas.ingreso_bruto", 0.0]},
        }
    },
    {"$sort": {"_id": 1}},
]


# ==============================================================================
# CARGA DE ARTEFACTOS Y DATOS EN VIVO
# ==============================================================================
@st.cache_resource
def cargar_artefactos(path: str | Path = MODEL_PATH) -> dict | None:
    try:
        return joblib.load(path)
    except FileNotFoundError:
        return None


@st.cache_data(ttl=300)
def cargar_catalogo_pipeline() -> pd.DataFrame:
    client = MongoClient(MONGO_URI, serverSelectionTimeoutMS=8000)
    db = client[DB_NAME]
    registros = list(db["productos"].aggregate(PIPELINE_GRUPO3))
    client.close()
    if not registros:
        return pd.DataFrame()

    df = pd.DataFrame(registros)
    df["precio_base_imputado"] = df["precio_base_limpio"].fillna(df["precio_unit_prom"])
    df["precio_base_imputado"] = df["precio_base_imputado"].fillna(
        df.groupby("categoria")["precio_base_imputado"].transform("median")
    )
    df["cobertura_stock_dias"] = df["cobertura_stock_dias"].fillna(np.inf)
    df["valor_inventario"] = df["stock"] * df["precio_base_imputado"]
    df["margen_unitario"] = df["precio_unit_prom"] - df["precio_base_imputado"]
    df["margen_pct"] = (
        (df["precio_unit_prom"] - df["precio_base_imputado"]) / df["precio_base_imputado"]
    ) * 100
    return df


def aplicar_reglas_grupo3(
    df: pd.DataFrame,
    cobertura_objetivo_dias: int,
    umbral_sobrestock_dias: int,
    desc_sobrestock_pct: int,
    desc_descont_pct: int,
) -> pd.DataFrame:
    out = df.copy()
    med_vel = out["velocidad_mensual"].median()
    med_cal = out["calificacion_media"].median()
    med_dev = out["tasa_devolucion"].median()

    def _politica(row: pd.Series) -> str:
        if row["cobertura_stock_dias"] <= cobertura_objetivo_dias:
            return "Reabastecimiento Prioritario"
        if row["velocidad_mensual"] < med_vel and (
            row["tasa_devolucion"] > med_dev or row["calificacion_media"] < med_cal
        ):
            return "Descontinuación"
        if row["cobertura_stock_dias"] > umbral_sobrestock_dias:
            return "Liquidación por Sobrestock"
        return "Ajuste de Precio al Alza"

    out["politica"] = out.apply(_politica, axis=1)
    out["stock_objetivo"] = np.ceil(out["velocidad_diaria"] * cobertura_objetivo_dias).astype(int)

    def _unidades_compra(row: pd.Series) -> int:
        if row["politica"] == "Reabastecimiento Prioritario":
            return max(int(row["stock_objetivo"]) - int(row["stock"]), 0)
        return 0

    def _unidades_liquidar(row: pd.Series) -> int:
        if row["politica"] == "Descontinuación":
            return int(row["stock"])
        if row["politica"] == "Liquidación por Sobrestock":
            return max(int(row["stock"]) - int(row["stock_objetivo"]), 0)
        return 0

    def _descuento_pct(row: pd.Series) -> int:
        if row["politica"] == "Liquidación por Sobrestock":
            return desc_sobrestock_pct
        if row["politica"] == "Descontinuación":
            return desc_descont_pct
        return 0

    def _accion(row: pd.Series) -> str:
        pol = row["politica"]
        if pol == "Reabastecimiento Prioritario":
            return f"Orden de compra: +{row['orden_compra_uds']} uds"
        if pol == "Ajuste de Precio al Alza":
            return "Incrementar precio +5% a +10%"
        if pol == "Liquidación por Sobrestock":
            return f"Liquidar {row['unidades_a_liquidar']} uds (desc. {row['descuento_sugerido_pct']}%)"
        return f"Evacuar 100% ({row['unidades_a_liquidar']} uds, desc. {row['descuento_sugerido_pct']}%) y retirar"

    out["orden_compra_uds"] = out.apply(_unidades_compra, axis=1)
    out["unidades_a_liquidar"] = out.apply(_unidades_liquidar, axis=1)
    out["descuento_sugerido_pct"] = out.apply(_descuento_pct, axis=1)
    out["capital_bruto_estancado"] = out["unidades_a_liquidar"] * out["precio_base_imputado"]
    out["capital_liberado_est"] = out["capital_bruto_estancado"] * (
        1 - out["descuento_sugerido_pct"] / 100.0
    )
    out["accion_sugerida"] = out.apply(_accion, axis=1)
    return out


# ==============================================================================
# INTERFAZ PRINCIPAL
# ==============================================================================
st.title("📦 Tablero de Decisiones de Surtido, Liquidación y Pricing (Grupo 3)")
st.caption(
    "Célula de Planeación de Demanda, Compras & Pricing | "
    "Fuente en vivo: MongoDB Atlas (`ecommerce_taller.productos` + `ordenes`)"
)

artefactos = cargar_artefactos()
if artefactos is None:
    st.error(
        f"No se encontró `{MODEL_PATH}`. Ejecuta primero el notebook `Taller_ML_no_supervisado..ipynb`."
    )
    st.stop()

try:
    df_raw = cargar_catalogo_pipeline()
except PyMongoError as e:
    st.error(f"Error de conexión con MongoDB Atlas: {e}")
    st.stop()

if df_raw.empty:
    st.warning("No se obtuvieron productos desde MongoDB Atlas.")
    st.stop()

# Aplicar modelo no supervisado guardado (scaler, kmeans, pca) + Ward sobre datos en vivo
cobertura_cap_fallback = artefactos.get("cobertura_cap_fallback", 1095.0)
df_raw["cobertura_cap"] = df_raw["cobertura_stock_dias"].replace([np.inf, -np.inf], cobertura_cap_fallback)

features_modelo = artefactos["features"]
medianas_modelo = artefactos.get("medianas", {})
X_live = df_raw[features_modelo].copy()
for col in features_modelo:
    val = medianas_modelo.get(col, X_live[col].median())
    X_live[col] = X_live[col].fillna(0.0 if pd.isna(val) else val)

scaler = artefactos["scaler"]
kmeans = artefactos["kmeans"]
pca = artefactos["pca"]
k_opt = artefactos.get("k_opt", 4)

X_scaled = scaler.transform(X_live)
df_raw["cluster_kmeans"] = kmeans.predict(X_scaled)
ward_live = AgglomerativeClustering(n_clusters=k_opt, linkage="ward")
df_raw["cluster_ward"] = ward_live.fit_predict(X_scaled)
pca_coords = pca.transform(X_scaled)
df_raw["PCA_1"] = pca_coords[:, 0]
df_raw["PCA_2"] = pca_coords[:, 1]

# Sidebar de controles gerenciales
st.sidebar.header("⚙️ Parámetros de Decisión")
cobertura_obj = st.sidebar.slider("Cobertura objetivo (días)", 30, 365, 180, step=15)
umbral_sobre = st.sidebar.slider("Umbral de sobrestock (días)", 180, 730, 365, step=15)
desc_sobre = st.sidebar.slider("Descuento Sobrestock (%)", 10, 50, 25, step=5)
desc_descont = st.sidebar.slider("Descuento Descontinuación (%)", 15, 60, 35, step=5)

df_sku = aplicar_reglas_grupo3(df_raw, cobertura_obj, umbral_sobre, desc_sobre, desc_descont)

st.sidebar.divider()
st.sidebar.header("🔎 Filtros de Catálogo")
cats_sel = st.sidebar.multiselect(
    "Categoría", sorted(df_sku["categoria"].dropna().unique()), default=sorted(df_sku["categoria"].dropna().unique())
)
pols_sel = st.sidebar.multiselect(
    "Política Accionable", list(PALETA_POLITICAS.keys()), default=list(PALETA_POLITICAS.keys())
)

df_vista = df_sku[df_sku["categoria"].isin(cats_sel) & df_sku["politica"].isin(pols_sel)].copy()

# KPIs Ejecutivos
col1, col2, col3, col4 = st.columns(4)
n_reab = int((df_vista["politica"] == "Reabastecimiento Prioritario").sum())
val_inv = df_vista["valor_inventario"].sum()
cap_estancado = df_vista["capital_bruto_estancado"].sum()
cap_liberado = df_vista["capital_liberado_est"].sum()

col1.metric("SKUs en Vista", f"{len(df_vista)}", f"{n_reab} para reabastecer")
col2.metric("Valor Total Inventario", f"${val_inv:,.2f}")
col3.metric("Capital Bruto Estancado", f"${cap_estancado:,.2f}")
col4.metric("Capital Liberado Estimado", f"${cap_liberado:,.2f}")

# Pestañas principales
tab1, tab2, tab3, tab4 = st.tabs([
    "🎯 Matriz de SKU y Surtido",
    "💰 Simulador de Capital Liberado",
    "🧬 Clustering (Ward vs. K-Means)",
    "🧹 Auditoría Pipeline MongoDB",
])

with tab1:
    st.subheader("Matriz Visual de SKUs: Velocidad de Salida vs. Cobertura de Stock")
    fig_matriz = px.scatter(
        df_vista,
        x="velocidad_mensual",
        y="cobertura_cap",
        size="valor_inventario",
        color="politica",
        color_discrete_map=PALETA_POLITICAS,
        hover_name="nombre",
        hover_data={
            "sku": True,
            "categoria": True,
            "stock": True,
            "precio_base_imputado": ":.2f",
            "margen_pct": ":.1f",
            "calificacion_media": ":.2f",
            "accion_sugerida": True,
            "cobertura_cap": ":.1f",
            "velocidad_mensual": ":.2f",
        },
        labels={
            "velocidad_mensual": "Velocidad de Salida (uds / mes)",
            "cobertura_cap": "Cobertura de Stock (días)",
            "politica": "Política",
        },
        height=470,
    )
    fig_matriz.add_hline(y=cobertura_obj, line_dash="dash", line_color="#d62728", annotation_text=f"Obj: {cobertura_obj}d")
    fig_matriz.add_hline(y=umbral_sobre, line_dash="dot", line_color="#ff7f0e", annotation_text=f"Sobrestock: {umbral_sobre}d")
    st.plotly_chart(fig_matriz, use_container_width=True)

    st.subheader("Plan Accionable por SKU (Orden de Compra o Descuento Sugerido)")
    cols_tabla = [
        "sku", "nombre", "categoria", "stock", "precio_base_imputado",
        "velocidad_mensual", "cobertura_stock_dias", "margen_pct",
        "calificacion_media", "cluster_ward", "politica",
        "orden_compra_uds", "unidades_a_liquidar", "descuento_sugerido_pct",
        "capital_liberado_est", "accion_sugerida",
    ]
    st.dataframe(
        df_vista[cols_tabla].sort_values("capital_liberado_est", ascending=False),
        use_container_width=True,
        hide_index=True,
    )
    csv_bytes = df_vista[cols_tabla].to_csv(index=False).encode("utf-8-sig")
    st.download_button(
        "⬇️ Descargar Plan de Compras y Liquidación (CSV)",
        data=csv_bytes,
        file_name="plan_surtido_liquidacion_grupo3.csv",
        mime="text/csv",
    )

with tab2:
    st.subheader("Estimación de Capital Liberado al Liquidar Inventario Estancado")
    df_liq = df_vista[df_vista["unidades_a_liquidar"] > 0].copy()
    if df_liq.empty:
        st.info("No hay SKUs con inventario para liquidar bajo los filtros actuales.")
    else:
        escenarios = pd.DataFrame([
            {"Escenario": "Conservador (20% desc.)", "Descuento": 0.20},
            {"Escenario": f"Personalizado ({desc_sobre}% / {desc_descont}%)", "Descuento": None},
            {"Escenario": "Base (30% desc.)", "Descuento": 0.30},
            {"Escenario": "Agresivo (45% desc.)", "Descuento": 0.45},
        ])
        rows_esc = []
        bruto_tot = df_liq["capital_bruto_estancado"].sum()
        for _, r in escenarios.iterrows():
            if r["Descuento"] is None:
                lib = df_liq["capital_liberado_est"].sum()
            else:
                lib = bruto_tot * (1 - r["Descuento"])
            rows_esc.append({
                "Escenario": r["Escenario"],
                "Capital Bruto Estancado": round(bruto_tot, 2),
                "Capital Liberado Neto": round(lib, 2),
                "Sacrificio por Descuento": round(bruto_tot - lib, 2),
            })
        df_esc = pd.DataFrame(rows_esc)

        c1, c2 = st.columns([1, 1.3])
        with c1:
            st.dataframe(df_esc, use_container_width=True, hide_index=True)
        with c2:
            por_cat = (
                df_liq.groupby(["categoria", "politica"], as_index=False)["capital_liberado_est"]
                .sum()
                .round(2)
            )
            fig_cat = px.bar(
                por_cat,
                x="categoria",
                y="capital_liberado_est",
                color="politica",
                color_discrete_map=PALETA_POLITICAS,
                title="Capital Liberado Estimado por Categoría y Política",
                labels={"capital_liberado_est": "Capital Liberado ($)", "categoria": "Categoría"},
            )
            st.plotly_chart(fig_cat, use_container_width=True)

with tab3:
    st.subheader("Validación del Modelado No Supervisado (Ward vs. K-Means)")
    df_val = pd.DataFrame(artefactos.get("validacion", []))
    if not df_val.empty:
        st.dataframe(df_val, use_container_width=True, hide_index=True)

    sil_ward_live = silhouette_score(X_scaled, df_raw["cluster_ward"])
    db_ward_live = davies_bouldin_score(X_scaled, df_raw["cluster_ward"])
    sil_km_live = silhouette_score(X_scaled, df_raw["cluster_kmeans"])
    db_km_live = davies_bouldin_score(X_scaled, df_raw["cluster_kmeans"])

    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Silueta Ward (k=4)", f"{sil_ward_live:.4f}")
    m2.metric("Davies-Bouldin Ward", f"{db_ward_live:.4f}")
    m3.metric("Silueta K-Means (k=4)", f"{sil_km_live:.4f}")
    m4.metric("Davies-Bouldin K-Means", f"{db_km_live:.4f}")

    fig_pca = px.scatter(
        df_vista,
        x="PCA_1",
        y="PCA_2",
        color=df_vista["cluster_ward"].astype(str),
        symbol="politica",
        hover_name="nombre",
        hover_data=["sku", "velocidad_mensual", "cobertura_cap", "margen_pct"],
        title="Proyección PCA 2D de Clústeres Jerárquicos (Ward, k=4)",
        labels={"color": "Clúster Ward"},
        height=440,
    )
    st.plotly_chart(fig_pca, use_container_width=True)

    perfil_cluster = (
        df_vista.groupby("cluster_ward")
        .agg(
            SKUs=("sku", "count"),
            Stock_Prom=("stock", "mean"),
            Vel_Mensual=("velocidad_mensual", "mean"),
            Cobertura_Dias=("cobertura_cap", "mean"),
            Margen_Pct=("margen_pct", "mean"),
            Calif_Media=("calificacion_media", "mean"),
            Valor_Inv_Total=("valor_inventario", "sum"),
        )
        .round(2)
        .reset_index()
    )
    st.dataframe(perfil_cluster, use_container_width=True, hide_index=True)

with tab4:
    st.subheader("Auditoría de Limpieza en MongoDB Atlas (`$replaceOne` + `$toDouble`)")
    df_sucios = df_raw[df_raw["precio_base_limpio"].isna()][
        ["sku", "nombre", "categoria", "precio_base_raw", "precio_unit_prom", "precio_base_imputado"]
    ]
    st.write(
        f"Total SKUs procesados mediante *Left Lookup* (`productos` → `ordenes`): **{len(df_raw)}** | "
        f"Precios corruptos/nulos imputados: **{len(df_sucios)}**"
    )
    st.dataframe(df_sucios, use_container_width=True, hide_index=True)

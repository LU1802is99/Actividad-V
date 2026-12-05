# 🛒 Taller Práctico: Bases de Datos NoSQL y Machine Learning con MongoDB Atlas
**Especialización en Ciencia de Datos**

Este repositorio contiene el material completo para desarrollar la ruta de trabajo en **Antigravity IDE**, combinando consultas avanzadas en **MongoDB Atlas** con modelos de **Aprendizaje Supervisado y No Supervisado** en Python sobre la base de datos `ecommerce_taller`, así como el despliegue web de los entregables en **GitHub Pages** y **Streamlit**.

---

## 🔗 Enlaces de Entregables (Despliegue Web)

### 👤 Fase 1: Talleres Individuales
* **Taller 1 (Consultas NoSQL)**
* **Taller 2 (Modelos Supervisados - HTML)**
* **Taller 3 (Modelos No Supervisados - HTML)**

### 👥 Fase 2: Proyecto Grupal (Actividad 4)
* **📓 Notebook Grupal en formato HTML (GitHub Pages)**
* **🚀 Aplicación Web Interactiva (Streamlit)**

---

## 👥 Integrantes del Grupo (Fase 2)

* **[Nombre Completo Integrante 1]** – [@usuarioGitHub1](https://github.com)
* **[Nombre Completo Integrante 2]** – [@usuarioGitHub2](https://github.com)
* **[Nombre Completo Integrante 3]** – [@usuarioGitHub3](https://github.com)

---

## 📁 Estructura del Repositorio

```text
├── individual/                      # Entregables Fase 1 (Individual)
│   ├── taller_consultas.mongodb.js  # 40 consultas NoSQL en MongoDB
│   ├── Taller_nosql.ipynb           # Modelos supervisados + versión .html
│   └── Taller_ML_no_supervisado.ipynb # Modelos no supervisados + versión .html
├── grupal/                          # Entregables Fase 2 (Trabajo Colaborativo)
│   ├── notebooks/
│   │   ├── proyecto_grupal.ipynb    # Código fuente del análisis y modelado grupal
│   │   └── proyecto_grupal.html     # Versión exportada para GitHub Pages
│   └── app/
│       ├── app.py                   # Código principal de la aplicación en Streamlit
│       └── requirements.txt         # Librerías necesarias para el despliegue
├── 6_Proyectos_Decision_No_Supervisado_Mongo.pdf # Documento guía del proyecto
└── README.md                        # Documentación principal del repositorio
```

---

## 📋 Requisitos Previos

1. **Editor de código:** Tener instalado **Antigravity IDE** (o Visual Studio Code).
2. **Extensión de MongoDB:** Instalar **MongoDB for VS Code** (`mongodb.mongodb-vscode`) desde la pestaña de extensiones (`Ctrl + Shift + X`).
3. **Entorno de Python y Jupyter:** Contar con Python 3.9+ y la extensión de **Jupyter** instalada en el editor, junto con las librerías necesarias para los notebooks y la app:
   ```bash
   pip install pymongo dnspython pandas numpy scikit-learn matplotlib seaborn streamlit
   ```

---

## 🚀 Cómo Clonar y Colaborar en Antigravity

1. Abre **Antigravity IDE**.
2. Abre la terminal integrada (`Ctrl + ñ` o `Ctrl + ` `) o usa la opción **Clone Git Repository** en la pantalla de inicio.
3. Ejecuta el siguiente comando con la URL de este repositorio:
   ```bash
   git clone https://github.com
   cd nombre-repositorio
   ```
4. **Flujo de trabajo grupal:** Antes de iniciar a editar cualquier archivo en la carpeta `grupal/`, ejecuta `git pull` para descargar los últimos cambios de tus compañeros. Al finalizar tu aporte, sube tus cambios con `git add .`, `git commit -m "Descripción del cambio"` y `git push`.

---

## 🗺️ Ruta de Desarrollo de los Talleres (Orden Obligatorio)

El desarrollo del repositorio se divide en **4 etapas progresivas**: las tres primeras se realizan de **manera individual** y la cuarta se desarrolla **en grupos de 3 estudiantes**.

### 👤 Fase 1: Desarrollo Individual (Actividades 1 a 3)

| Orden | Archivo en el Repositorio | Enfoque y Descripción |
| :---: | :--- | :--- |
| **1** | **`taller_consultas.mongodb.js`** | **Consultas NoSQL en MongoDB:** Desarrollo de 40 consultas progresivas (niveles bajo, medio, alto y muy alto) directamente sobre el clúster usando el *Playground* de MongoDB. |
| **2** | **`Taller_nosql.ipynb`** | **Modelos Supervisados:** Extracción de datos desde MongoDB hacia Python (`pymongo`) y construcción de modelos predictivos de aprendizaje supervisado. |
| **3** | **`Taller_ML_no_supervisado.ipynb`** | **Modelos No Supervisados:** Aplicación de técnicas de segmentación, clustering y reducción de dimensionalidad sobre los datos extraídos de `ecommerce_taller`. |

### 👥 Fase 2: Desarrollo Grupal (Actividad 4)

| Orden | Archivo en el Repositorio | Enfoque y Descripción |
| :---: | :--- | :--- |
| **4** | **`6_Proyectos_Decision_No_Supervisado_Mongo.pdf`** | **Proyecto Aplicado (Grupos de 3 estudiantes):** Revisión del documento guía, desarrollo del notebook grupal, despliegue de la aplicación interactiva en Streamlit y entrega de enlaces en Moodle. |

---

## 🔌 Conexión a MongoDB Atlas (`ecommerce_taller`)

Para trabajar en el archivo **`taller_consultas.mongodb.js`** y extraer datos hacia Python, configura la conexión en Antigravity siguiendo estos pasos:

> **Nota importante:** Evita usar el enlace rápido `Connect` que aparece encima de la línea 1 del código, ya que en ocasiones no guarda la sesión. Conéctate desde el panel lateral:

1. Haz clic en el **ícono de la hoja de MongoDB** en la barra lateral izquierda.
2. En la sección **Connections**, haz clic en **Add Connection** (o en el ícono `+`).
3. Selecciona **Connect with Connection String**.
4. Pega la siguiente URI de solo lectura y presiona **Enter**:
   ```text
   mongodb+srv://estudiante_taller:claseIA@cluster0.wrt7oj0.mongodb.net/
   ```
5. Si el ícono junto a `cluster0.wrt7oj0.mongodb.net` aparece desconectado, haz **clic derecho** sobre él y selecciona **Connect** hasta que cambie a una **hoja verde**.

---

## 🗄️ Estructura de la Base de Datos

El clúster cuenta con tres colecciones principales dentro de **`ecommerce_taller`**:

| Colección | Campos principales |
| :--- | :--- |
| **`clientes`** | `_id`, `nombre`, `email`, `ciudad`, `segmento`, `fecha_registro`, `direccion {pais, depto}` |
| **`ordenes`** | `_id`, `id_cliente`, `fecha_orden`, `canal_venta`, `metodo_pago`, `estado`, `tiempo_entrega_dias`, `items [{id_producto, cantidad, precio_unit}]`, `total_orden`, `resena` |
| **`productos`** | `_id`, `sku`, `nombre`, `categoria`, `marca`, `precio_base` (ej. `"$47.38"`), `stock`, `atributos {color, talla, peso_kg}` |

---

## ▶️ Consejos para Ejecutar el Código y la App

* **En `taller_consultas.mongodb.js`:** Selecciona con el mouse únicamente las líneas de la consulta que deseas probar, haz **clic derecho** y elige **Run Selected Lines From Playground** (o usa el botón **Play** `▶` arriba a la derecha para correr todo el archivo).
* **En los notebooks (`.ipynb`):** Selecciona tu intérprete de Python en la esquina superior derecha de Antigravity antes de ejecutar las celdas. Para publicar en GitHub Pages, exporta cada notebook a `.html` y súbelo al repositorio.
* **En la app de Streamlit (local):** Ejecuta en la terminal `streamlit run grupal/app/app.py` para probarla antes de desplegarla en Streamlit Community Cloud.

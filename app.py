import streamlit as st
import pickle
import json
import pandas as pd
import numpy as np
import os

# Configuración de la página
st.set_page_config(
    page_title="Predicción de Rendimiento Académico",
    page_icon="📚",
    layout="wide"
)

# Título principal
st.title("📚 Predicción de Rendimiento Académico")

# Explicación del modelo
st.markdown("""
Este modelo predice el rendimiento académico de los estudiantes en **3 clases**:
- **0** → Rendimiento bajo
- **1** → Rendimiento medio  
- **2** → Rendimiento alto
""")

# Carga de recursos
@st.cache_resource
def cargar_modelo():
    """Carga el modelo entrenado desde modelo.pkl o modelo_mlp.pkl"""
    # Intentar cargar modelo.pkl primero, luego modelo_mlp.pkl
    archivos_modelo = ['modelo.pkl', 'modelo_mlp.pkl']
    
    for archivo in archivos_modelo:
        try:
            if os.path.exists(archivo):
                with open(archivo, 'rb') as f:
                    modelo = pickle.load(f)
                return modelo
        except Exception as e:
            continue
    
    # Si no se encontró ningún archivo
    st.error(f"❌ Error: No se encontró ningún archivo de modelo ({', '.join(archivos_modelo)})")
    return None

@st.cache_data
def cargar_columnas():
    """Carga la lista de columnas desde columnas.json"""
    try:
        with open('columnas.json', 'r', encoding='utf-8') as f:
            columnas = json.load(f)
        return columnas
    except FileNotFoundError:
        st.error("❌ Error: No se encontró el archivo columnas.json")
        return None
    except Exception as e:
        st.error(f"❌ Error al cargar las columnas: {str(e)}")
        return None

# Cargar modelo y columnas
modelo = cargar_modelo()
COLUMNAS = cargar_columnas()

# Si no se pueden cargar los recursos, detener la ejecución
if modelo is None or COLUMNAS is None:
    st.stop()

# Función para construir el vector de entrada
def construir_input(selecciones):
    """
    Construye el DataFrame de entrada a partir de las selecciones del usuario.
    
    Args:
        selecciones: diccionario con las selecciones del usuario
        
    Returns:
        DataFrame con una fila y las columnas en el orden de COLUMNAS
    """
    # Inicializar todas las columnas en 0
    datos = {col: 0 for col in COLUMNAS}
    
    # Mapeo de selecciones a columnas
    mapeo = {
        'estado_tareas': {
            'Completo': 'estado_tareas_Completo',
            'Parcial': 'estado_tareas_Parcial',
            'No completo': 'estado_tareas_NoCompleto'
        },
        'asistencia': {
            'Alta': 'indice_asistencia_Alta',
            'Media': 'indice_asistencia_Media',
            'Baja': 'indice_asistencia_Baja'
        },
        'horas_sueno': {
            'Adecuado': 'horas_sueno_Adecuado',
            'Corto': 'horas_sueno_Corto',
            'Largo': 'horas_sueno_Largo'
        },
        'tiempo_redes': {
            'Alto': 'tiempo_redes_Alto',
            'Moderado': 'tiempo_redes_Moderado',
            'Bajo': 'tiempo_redes_Bajo'
        },
        'horas_estudio': {
            'Altas': 'horas_estudio_Altas',
            'Medias': 'horas_estudio_Medias',
            'Bajas': 'horas_estudio_Bajas'
        },
        'participacion': {
            'Muy alta': 'participacion_clase_muyAlta',
            'Alta': 'participacion_clase_Alta',
            'Media': 'participacion_clase_Media',
            'Baja': 'participacion_clase_Baja',
            'Muy baja': 'participacion_clase_muyBaja'
        },
        'motivacion': {
            'Muy alta': 'motivacion_muyAlta',
            'Alta': 'motivacion_Alta',
            'Media': 'motivacion_Media',
            'Baja': 'motivacion_Baja',
            'Muy baja': 'motivacion_muyBaja'
        },
        'nivel_estres': {
            'Bajo': 'nivel_estres_Bajo',
            'Moderado': 'nivel_estres_Moderado',
            'Alto': 'nivel_estres_Alto'
        },
        'apoyo_familiar': {
            'Alto': 'apoyo_familiar_Alta',
            'Medio': 'apoyo_familiar_Media',
            'Bajo': 'apoyo_familiar_Baja'
        },
        'ansiedad_examen': {
            'Alta': 'ansiedad_examen_Alta',
            'Media': 'ansiedad_examen_Media',
            'Baja': 'ansiedad_examen_Bajo'
        },
        'procrastinacion': {
            'Mínimo': 'procrastinacion_minimo',
            'Ocasional': 'procrastinacion_ocasional',
            'Frecuente': 'procrastinacion_frecuente',
            'Constante': 'procrastinacion_constante'
        },
        'dispositivo_propio': {
            'Sí tiene': 'dispositivo_propio_si',
            'Comparte': 'dispositivo_propio_comparte',
            'No tiene': 'dispositivo_propio_noTiene'
        },
        'tecnologia_educativa': {
            'Frecuente': 'tecnologia_educativa_Frecuente',
            'Ocasional': 'tecnologia_educativa_Ocasional',
            'No usa': 'tecnologia_educativa_NoUsa'
        },
        'acceso_internet': {
            'Siempre': 'acceso_internet_Siempre',
            'A veces': 'acceso_internet_Aveces',
            'No tiene': 'acceso_internet_NoTiene'
        }
    }
    
    # Asignar 1 a la columna correspondiente según la selección
    for clave, valor in selecciones.items():
        if clave in mapeo and valor in mapeo[clave]:
            columna = mapeo[clave][valor]
            if columna in datos:
                datos[columna] = 1
    
    # Crear DataFrame asegurando el orden exacto de COLUMNAS
    # Primero crear un diccionario ordenado según COLUMNAS
    datos_ordenados = {col: datos.get(col, 0) for col in COLUMNAS}
    df = pd.DataFrame([datos_ordenados], columns=COLUMNAS)
    
    # Verificación adicional: asegurar que todas las columnas estén presentes
    if len(df.columns) != len(COLUMNAS):
        raise ValueError(f"Error: El DataFrame tiene {len(df.columns)} columnas pero se esperan {len(COLUMNAS)}")
    
    return df

# Barra lateral con controles
st.sidebar.header("📋 Características del Estudiante")

# Estado de tareas
estado_tareas = st.sidebar.selectbox(
    "Estado de tareas",
    ["Completo", "Parcial", "No completo"],
    index=0
)

# Asistencia
asistencia = st.sidebar.selectbox(
    "Asistencia",
    ["Alta", "Media", "Baja"],
    index=0
)

# Horas de sueño
horas_sueno = st.sidebar.selectbox(
    "Horas de sueño",
    ["Adecuado", "Corto", "Largo"],
    index=0
)

# Tiempo en redes sociales
tiempo_redes = st.sidebar.selectbox(
    "Tiempo en redes sociales",
    ["Alto", "Moderado", "Bajo"],
    index=2
)

# Horas de estudio
horas_estudio = st.sidebar.selectbox(
    "Horas de estudio",
    ["Altas", "Medias", "Bajas"],
    index=0
)

# Participación en clase
participacion = st.sidebar.selectbox(
    "Participación en clase",
    ["Muy alta", "Alta", "Media", "Baja", "Muy baja"],
    index=1
)

# Motivación
motivacion = st.sidebar.selectbox(
    "Motivación",
    ["Muy alta", "Alta", "Media", "Baja", "Muy baja"],
    index=1
)

# Nivel de estrés
nivel_estres = st.sidebar.selectbox(
    "Nivel de estrés",
    ["Bajo", "Moderado", "Alto"],
    index=0
)

# Apoyo familiar
apoyo_familiar = st.sidebar.selectbox(
    "Apoyo familiar",
    ["Alto", "Medio", "Bajo"],
    index=0
)

# Ansiedad ante exámenes
ansiedad_examen = st.sidebar.selectbox(
    "Ansiedad ante exámenes",
    ["Alta", "Media", "Baja"],
    index=2
)

# Procrastinación
procrastinacion = st.sidebar.selectbox(
    "Procrastinación",
    ["Mínimo", "Ocasional", "Frecuente", "Constante"],
    index=0
)

# Dispositivo propio
dispositivo_propio = st.sidebar.selectbox(
    "Dispositivo propio",
    ["Sí tiene", "Comparte", "No tiene"],
    index=2
)

# Uso de tecnología educativa
tecnologia_educativa = st.sidebar.selectbox(
    "Uso de tecnología educativa",
    ["Frecuente", "Ocasional", "No usa"],
    index=1
)

# Acceso a internet
acceso_internet = st.sidebar.selectbox(
    "Acceso a internet",
    ["Siempre", "A veces", "No tiene"],
    index=0
)

# Diccionario con todas las selecciones
selecciones = {
    'estado_tareas': estado_tareas,
    'asistencia': asistencia,
    'horas_sueno': horas_sueno,
    'tiempo_redes': tiempo_redes,
    'horas_estudio': horas_estudio,
    'participacion': participacion,
    'motivacion': motivacion,
    'nivel_estres': nivel_estres,
    'apoyo_familiar': apoyo_familiar,
    'ansiedad_examen': ansiedad_examen,
    'procrastinacion': procrastinacion,
    'dispositivo_propio': dispositivo_propio,
    'tecnologia_educativa': tecnologia_educativa,
    'acceso_internet': acceso_internet
}

# Botón de predicción
st.markdown("---")
if st.button("🔮 Predecir Rendimiento", type="primary", use_container_width=True):
    try:
        # Construir el vector de entrada
        input_df = construir_input(selecciones)
        
        # DEBUG: Verificar cuántas columnas tienen valor 1
        columnas_activadas = input_df.sum(axis=1).values[0]
        columnas_con_uno = input_df.columns[input_df.iloc[0] == 1].tolist()
        
        # Verificar que el orden de las columnas sea correcto
        orden_correcto = list(input_df.columns) == COLUMNAS
        
        # Verificar que los valores sean correctos (solo 0s y 1s)
        valores_unicos = set(input_df.iloc[0].values)
        valores_correctos = valores_unicos.issubset({0, 1})
        
        # Realizar predicción
        # Para modelos de Keras, predict() devuelve probabilidades, no clases directamente
        pred_output = modelo.predict(input_df, verbose=0)
        
        # Obtener probabilidades
        if len(pred_output.shape) > 1 and pred_output.shape[1] > 1:
            # Es un array de probabilidades (modelo de Keras con softmax)
            probabilidades = pred_output[0]
            # La clase predicha es la que tiene la probabilidad más alta
            prediccion = int(np.argmax(probabilidades))
        else:
            # Es una clase directa (modelo scikit-learn u otro)
            if isinstance(pred_output, np.ndarray):
                prediccion = int(pred_output.flat[0])
            else:
                prediccion = int(pred_output)
            
            # Intentar obtener probabilidades
            try:
                if hasattr(modelo, 'predict_proba'):
                    probabilidades = modelo.predict_proba(input_df)[0]
                else:
                    probabilidades = None
            except:
                probabilidades = None
        
        # Mapeo de clases a texto
        clases = {
            0: "Rendimiento bajo",
            1: "Rendimiento medio",
            2: "Rendimiento alto"
        }
        
        # Mostrar resultado principal
        st.markdown("### 📊 Resultado de la Predicción")
        
        # DEBUG: Mostrar información de depuración
        with st.expander("🔍 Información de Depuración", expanded=True):
            st.write(f"**Columnas activadas (valor=1):** {int(columnas_activadas)} de {len(COLUMNAS)}")
            st.write(f"**Total de columnas esperadas:** {len(COLUMNAS)}")
            st.write(f"**Orden de columnas correcto:** {'✅ Sí' if orden_correcto else '❌ NO - ESTE ES EL PROBLEMA'}")
            st.write(f"**Valores correctos (solo 0s y 1s):** {'✅ Sí' if valores_correctos else '❌ NO'}")
            
            # Mostrar muestra del vector (primeras 5 y últimas 5 columnas)
            st.write("**Muestra del vector de entrada (primeras 5 columnas):**")
            muestra_inicio = input_df.iloc[0, :5].to_dict()
            for col, val in muestra_inicio.items():
                st.write(f"  - {col}: {val}")
            
            st.write("**Muestra del vector de entrada (últimas 5 columnas):**")
            muestra_fin = input_df.iloc[0, -5:].to_dict()
            for col, val in muestra_fin.items():
                st.write(f"  - {col}: {val}")
            
            if columnas_con_uno:
                st.write(f"**Columnas con valor 1 ({len(columnas_con_uno)}):**")
                for col in columnas_con_uno:
                    st.write(f"- {col}")
            else:
                st.warning("⚠️ **PROBLEMA DETECTADO:** Ninguna columna tiene valor 1. El vector de entrada está todo en ceros.")
            
            # Mostrar probabilidades si están disponibles
            st.markdown("---")
            st.write(f"**Clase predicha por el modelo:** {prediccion}")
            
            if probabilidades is not None:
                st.write("**Probabilidades del modelo:**")
                prob_dict = {
                    'Rendimiento bajo (0)': f"{probabilidades[0]:.4f} ({probabilidades[0]*100:.2f}%)",
                    'Rendimiento medio (1)': f"{probabilidades[1]:.4f} ({probabilidades[1]*100:.2f}%)",
                    'Rendimiento alto (2)': f"{probabilidades[2]:.4f} ({probabilidades[2]*100:.2f}%)"
                }
                for clase, prob in prob_dict.items():
                    st.write(f"- {clase}: {prob}")
                
                # Análisis detallado
                prob_max = max(probabilidades)
                clase_max = np.argmax(probabilidades)
                
                st.markdown("---")
                st.write("**Análisis de la predicción:**")
                if probabilidades[0] > 0.7:
                    st.error(f"⚠️ **PROBLEMA DETECTADO:** El modelo está muy seguro de que es rendimiento bajo ({probabilidades[0]*100:.1f}%).")
                    st.write("**Posibles causas:**")
                    st.write("1. El modelo está sesgado hacia la clase 0 (fue entrenado con datos desbalanceados)")
                    st.write("2. El modelo tiene un problema y siempre predice clase 0")
                    st.write("3. Las características seleccionadas, aunque parecen positivas, según el modelo indican bajo rendimiento")
                    st.write("4. El modelo fue entrenado con una codificación diferente de las variables")
                elif probabilidades[0] > 0.5:
                    st.warning(f"⚠️ El modelo predice rendimiento bajo con {probabilidades[0]*100:.1f}% de confianza.")
                elif prob_max < 0.5:
                    st.info(f"ℹ️ El modelo no está muy seguro. La probabilidad máxima es {prob_max*100:.1f}% para la clase {clase_max}.")
                else:
                    st.success(f"✅ El modelo está seguro de la clase {clase_max} con {prob_max*100:.1f}% de confianza.")
            else:
                st.warning("⚠️ No se pudieron obtener las probabilidades del modelo. Solo se muestra la clase predicha.")
        
        # Color según la clase predicha
        if prediccion == 0:
            st.error(f"**Clase predicha: {prediccion} - {clases[prediccion]}**")
        elif prediccion == 1:
            st.warning(f"**Clase predicha: {prediccion} - {clases[prediccion]}**")
        else:
            st.success(f"**Clase predicha: {prediccion} - {clases[prediccion]}**")
        
        # Mostrar probabilidades si están disponibles
        if probabilidades is not None:
            st.markdown("#### 📈 Probabilidades por Clase")
            
            # Crear DataFrame con las probabilidades
            prob_df = pd.DataFrame({
                'Clase': ['Rendimiento bajo', 'Rendimiento medio', 'Rendimiento alto'],
                'Probabilidad': probabilidades
            })
            
            # Mostrar tabla
            st.dataframe(prob_df, use_container_width=True, hide_index=True)
            
            # Mostrar gráfico de barras
            st.bar_chart(prob_df.set_index('Clase'))
        
    except Exception as e:
        st.error(f"❌ Error al realizar la predicción: {str(e)}")
        st.exception(e)


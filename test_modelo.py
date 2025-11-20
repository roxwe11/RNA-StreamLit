"""
Script de prueba para verificar el comportamiento del modelo
"""
import pickle
import json
import pandas as pd
import numpy as np

# Cargar modelo y columnas
print("Cargando modelo y columnas...")
with open('modelo_mlp.pkl', 'rb') as f:
    modelo = pickle.load(f)

with open('columnas.json', 'r', encoding='utf-8') as f:
    COLUMNAS = json.load(f)

print(f"Modelo cargado. Tipo: {type(modelo)}")
print(f"Columnas esperadas: {len(COLUMNAS)}")

# Crear varios vectores de prueba
print("\n" + "="*60)
print("PRUEBA 1: Vector con características POSITIVAS (debería predecir alto)")
print("="*60)

# Vector con todas las características positivas
vector_positivo = {col: 0 for col in COLUMNAS}
vector_positivo['estado_tareas_Completo'] = 1
vector_positivo['indice_asistencia_Alta'] = 1
vector_positivo['horas_sueno_Adecuado'] = 1
vector_positivo['tiempo_redes_Bajo'] = 1
vector_positivo['horas_estudio_Altas'] = 1
vector_positivo['participacion_clase_muyAlta'] = 1
vector_positivo['motivacion_muyAlta'] = 1
vector_positivo['nivel_estres_Bajo'] = 1
vector_positivo['apoyo_familiar_Alta'] = 1
vector_positivo['ansiedad_examen_Bajo'] = 1
vector_positivo['procrastinacion_minimo'] = 1
vector_positivo['dispositivo_propio_si'] = 1
vector_positivo['tecnologia_educativa_Frecuente'] = 1
vector_positivo['acceso_internet_Siempre'] = 1

df_positivo = pd.DataFrame([vector_positivo], columns=COLUMNAS)
pred_positivo = modelo.predict(df_positivo)[0]
if isinstance(pred_positivo, np.ndarray):
    pred_positivo = int(pred_positivo.flat[0])
else:
    pred_positivo = int(pred_positivo)

try:
    # Para modelos de Keras, obtener probabilidades directamente
    prob_raw = modelo.predict(df_positivo, verbose=0)
    if len(prob_raw.shape) > 1 and prob_raw.shape[1] > 1:
        prob_positivo = prob_raw[0]
        print(f"Predicción: {pred_positivo}")
        print(f"Probabilidades: Bajo={prob_positivo[0]:.4f}, Medio={prob_positivo[1]:.4f}, Alto={prob_positivo[2]:.4f}")
    else:
        print(f"Predicción: {pred_positivo} (sin probabilidades)")
except Exception as e:
    print(f"Predicción: {pred_positivo} (error al obtener probabilidades: {e})")

print("\n" + "="*60)
print("PRUEBA 2: Vector con características NEGATIVAS (debería predecir bajo)")
print("="*60)

# Vector con todas las características negativas
vector_negativo = {col: 0 for col in COLUMNAS}
vector_negativo['estado_tareas_NoCompleto'] = 1
vector_negativo['indice_asistencia_Baja'] = 1
vector_negativo['horas_sueno_Corto'] = 1
vector_negativo['tiempo_redes_Alto'] = 1
vector_negativo['horas_estudio_Bajas'] = 1
vector_negativo['participacion_clase_muyBaja'] = 1
vector_negativo['motivacion_muyBaja'] = 1
vector_negativo['nivel_estres_Alto'] = 1
vector_negativo['apoyo_familiar_Baja'] = 1
vector_negativo['ansiedad_examen_Alta'] = 1
vector_negativo['procrastinacion_constante'] = 1
vector_negativo['dispositivo_propio_noTiene'] = 1
vector_negativo['tecnologia_educativa_NoUsa'] = 1
vector_negativo['acceso_internet_NoTiene'] = 1

df_negativo = pd.DataFrame([vector_negativo], columns=COLUMNAS)
pred_negativo = modelo.predict(df_negativo)[0]
if isinstance(pred_negativo, np.ndarray):
    pred_negativo = int(pred_negativo.flat[0])
else:
    pred_negativo = int(pred_negativo)

try:
    prob_raw = modelo.predict(df_negativo, verbose=0)
    if len(prob_raw.shape) > 1 and prob_raw.shape[1] > 1:
        prob_negativo = prob_raw[0]
        print(f"Predicción: {pred_negativo}")
        print(f"Probabilidades: Bajo={prob_negativo[0]:.4f}, Medio={prob_negativo[1]:.4f}, Alto={prob_negativo[2]:.4f}")
    else:
        print(f"Predicción: {pred_negativo} (sin probabilidades)")
except Exception as e:
    print(f"Predicción: {pred_negativo} (error al obtener probabilidades: {e})")

print("\n" + "="*60)
print("PRUEBA 3: Vector con características MEDIAS (debería predecir medio)")
print("="*60)

# Vector con características medias
vector_medio = {col: 0 for col in COLUMNAS}
vector_medio['estado_tareas_Parcial'] = 1
vector_medio['indice_asistencia_Media'] = 1
vector_medio['horas_sueno_Adecuado'] = 1
vector_medio['tiempo_redes_Moderado'] = 1
vector_medio['horas_estudio_Medias'] = 1
vector_medio['participacion_clase_Media'] = 1
vector_medio['motivacion_Media'] = 1
vector_medio['nivel_estres_Moderado'] = 1
vector_medio['apoyo_familiar_Media'] = 1
vector_medio['ansiedad_examen_Media'] = 1
vector_medio['procrastinacion_ocasional'] = 1
vector_medio['dispositivo_propio_comparte'] = 1
vector_medio['tecnologia_educativa_Ocasional'] = 1
vector_medio['acceso_internet_Aveces'] = 1

df_medio = pd.DataFrame([vector_medio], columns=COLUMNAS)
pred_medio = modelo.predict(df_medio)[0]
if isinstance(pred_medio, np.ndarray):
    pred_medio = int(pred_medio.flat[0])
else:
    pred_medio = int(pred_medio)

try:
    prob_raw = modelo.predict(df_medio, verbose=0)
    if len(prob_raw.shape) > 1 and prob_raw.shape[1] > 1:
        prob_medio = prob_raw[0]
        print(f"Predicción: {pred_medio}")
        print(f"Probabilidades: Bajo={prob_medio[0]:.4f}, Medio={prob_medio[1]:.4f}, Alto={prob_medio[2]:.4f}")
    else:
        print(f"Predicción: {pred_medio} (sin probabilidades)")
except Exception as e:
    print(f"Predicción: {pred_medio} (error al obtener probabilidades: {e})")

print("\n" + "="*60)
print("CONCLUSION:")
print("="*60)
if pred_positivo == pred_negativo == pred_medio:
    print("PROBLEMA: El modelo SIEMPRE predice la misma clase. El modelo esta defectuoso.")
elif pred_positivo == 0:
    print("ADVERTENCIA: El modelo predice 'bajo' incluso con caracteristicas positivas.")
    print("   Esto sugiere que el modelo esta sesgado o mal entrenado.")
else:
    print("OK: El modelo parece estar funcionando correctamente (diferentes predicciones para diferentes inputs).")


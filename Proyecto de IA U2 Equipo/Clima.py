# Proyecto: Análisis Climático con Teorema de Bayes, Naive Bayes y Redes Bayesianas 
# Autor: Ulises Lugo Lopez 22170706 
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.impute import SimpleImputer
from sklearn.naive_bayes import GaussianNB
from sklearn.metrics import accuracy_score, f1_score, confusion_matrix
from pgmpy.models import DiscreteBayesianNetwork
from pgmpy.estimators import MaximumLikelihoodEstimator
from pgmpy.inference import VariableElimination
import networkx as nx
import matplotlib.pyplot as plt
import warnings



warnings.filterwarnings('ignore')


# Carga de Datos y Configuración Inicial

# Cargar el dataset 
df = pd.read_csv('weatherAUS.csv')

# Variables definidas
variables_interes = ['Location', 'Cloud3pm', 'Humidity3pm', 'Pressure3pm', 'RainToday', 'RainTomorrow']
df_filtered = df[variables_interes].copy()

# Fase 1: Teorema de Bayes (Cálculos Paso a Paso)

print("--- FASE 1: TEOREMA DE BAYES (PROCEDIMIENTO) ---")

estaciones = ['Sydney', 'Perth', 'Melbourne']

for estacion in estaciones:
    df_est = df_filtered[df_filtered['Location'] == estacion].dropna(subset=['Cloud3pm', 'RainTomorrow'])
    total_dias = len(df_est)
    
    if total_dias == 0:
        continue
        
    print(f"\n{'='*40}")
    print(f"ESTACIÓN: {estacion.upper()} (Total de días evaluados: {total_dias})")
    print(f"{'='*40}")
    
    # a. Prior
    dias_lluvia_manana = len(df_est[df_est['RainTomorrow'] == 'Yes'])
    p_lluvia_manana = dias_lluvia_manana / total_dias
    print("\na. Probabilidad Prior: P(LluviaTomorrow)")
    print(f"   Fórmula: Días que llovió al día siguiente / Total de días")
    print(f"   Cálculo: {dias_lluvia_manana} / {total_dias} = {p_lluvia_manana:.4f}")
    
    # b. Likelihood
    df_lluvia_manana = df_est[df_est['RainTomorrow'] == 'Yes']
    dias_nublados_dado_lluvia = len(df_lluvia_manana[df_lluvia_manana['Cloud3pm'] > 5])
    p_nubes_dado_lluvia = dias_nublados_dado_lluvia / len(df_lluvia_manana) if len(df_lluvia_manana) > 0 else 0
    print("\nb. Likelihood: P(Nubes | LluviaTomorrow)")
    print(f"   Fórmula: Días nublados (dado que llovió) / Total de días que llovió")
    print(f"   Cálculo: {dias_nublados_dado_lluvia} / {len(df_lluvia_manana)} = {p_nubes_dado_lluvia:.4f}")
    
    # c. Evidencia
    dias_nublados_total = len(df_est[df_est['Cloud3pm'] > 5])
    p_nubes = dias_nublados_total / total_dias
    print("\nc. Evidencia: P(Nubes)")
    print(f"   Fórmula: Total de días nublados / Total de días")
    print(f"   Cálculo: {dias_nublados_total} / {total_dias} = {p_nubes:.4f}")
    
    # Probabilidad Posterior
    p_lluvia_dado_nubes = (p_nubes_dado_lluvia * p_lluvia_manana) / p_nubes if p_nubes > 0 else 0
    print("\n-> Aplicación del Teorema de Bayes:")
    print("   P(Lluvia|Nubes) = [P(Nubes|Lluvia) * P(LluviaTomorrow)] / P(Nubes)")
    print(f"   Sustitución: [{p_nubes_dado_lluvia:.4f} * {p_lluvia_manana:.4f}] / {p_nubes:.4f} = {p_lluvia_dado_nubes:.4f}")

    # Respuesta analítica automática
    cambio = p_lluvia_dado_nubes - p_lluvia_manana
    tendencia = "aumenta" if cambio > 0 else "disminuye"
    print(f"\nRESPUESTA A PREGUNTA DEL PROYECTO:")
    print(f"Sabiendo que hoy está nublado, la probabilidad de lluvia {tendencia} en un {abs(cambio)*100:.2f}% respecto a la probabilidad base (Prior).")

# ==========================================
# Fase 2: Clasificador Naive Bayes
# ==========================================
print("\n--- FASE 2: NAIVE BAYES ---")

# 1. Preprocesamiento
df_ml = df_filtered.drop(columns=['Location']).copy()

# Eliminar filas donde nuestra variable a predecir es nula (crucial para evitar errores)
df_ml = df_ml.dropna(subset=['RainTomorrow'])

# Mapear variables categóricas binarias a enteros
df_ml['RainToday'] = df_ml['RainToday'].map({'No': 0, 'Yes': 1})
df_ml['RainTomorrow'] = df_ml['RainTomorrow'].map({'No': 0, 'Yes': 1})

# Separar características (X) y objetivo (y)
X = df_ml[['Cloud3pm', 'Humidity3pm', 'Pressure3pm', 'RainToday']]
y = df_ml['RainTomorrow'].astype(int)

# Imputación de valores nulos SOLO en las variables de entrada (X)
imputer = SimpleImputer(strategy='mean')
X_imputed = pd.DataFrame(imputer.fit_transform(X), columns=X.columns)

# División en entrenamiento y prueba
X_train, X_test, y_train, y_test = train_test_split(X_imputed, y, test_size=0.3, random_state=42)

# 2. Entrenamiento con GaussianNB
gnb = GaussianNB()
gnb.fit(X_train, y_train)
y_pred = gnb.predict(X_test)

# 3. Evaluación
print("Accuracy:", accuracy_score(y_test, y_pred))
print("F1-Score:", f1_score(y_test, y_pred))
print("Matriz de Confusión:\n", confusion_matrix(y_test, y_pred))

# ==========================================
# Fase 3: Redes Bayesianas
# ==========================================
print("\n--- FASE 3: REDES BAYESIANAS ---")

# Para pgmpy discretizamos las variables continuas
df_bn = df_filtered.dropna().copy()

df_bn['Cloud3pm_Disc'] = np.where(df_bn['Cloud3pm'] > 5, 'Alta', 'Baja')
df_bn['Humidity_Disc'] = np.where(df_bn['Humidity3pm'] > 60, 'Alta', 'Baja')
# 1012 hPa es la presión atmosférica media aproximada
df_bn['Pressure_Disc'] = np.where(df_bn['Pressure3pm'] < 1012, 'Baja', 'Alta') 
df_bn['RainTomorrow'] = df_bn['RainTomorrow'] 

data_bn = df_bn[['Cloud3pm_Disc', 'Humidity_Disc', 'Pressure_Disc', 'RainTomorrow']]

# 1. Diseño de la estructura (Grafo Dirigido con DiscreteBayesianNetwork)
model = DiscreteBayesianNetwork([
    ('Pressure_Disc', 'Cloud3pm_Disc'),     # Presión influye en nubes
    ('Cloud3pm_Disc', 'Humidity_Disc'),     # Nubes influyen en humedad
    ('Humidity_Disc', 'RainTomorrow'),      # Humedad influye en lluvia
    ('Pressure_Disc', 'RainTomorrow')       # Presión influye en lluvia
])

# 2. Aprendizaje de parámetros (Máxima Verosimilitud)
model.fit(data_bn, estimator=MaximumLikelihoodEstimator)

# Inicializar motor de inferencia
infer = VariableElimination(model)

# 3. Inferencia Probabilística
print("\nConsultas de Inferencia:")

# a. Probabilidad de lluvia si presión es baja y no hay nubes (Nubes='Baja')
q_a = infer.query(variables=['RainTomorrow'], evidence={'Pressure_Disc': 'Baja', 'Cloud3pm_Disc': 'Baja'})
print("\nP(Lluvia | Presión=Baja, Nubes=Baja):")
print(q_a)

# b. Variable más probable de ser causa si sabemos que llovió (diagnóstico)
q_b_humedad = infer.query(variables=['Humidity_Disc'], evidence={'RainTomorrow': 'Yes'})
q_b_presion = infer.query(variables=['Pressure_Disc'], evidence={'RainTomorrow': 'Yes'})
q_b_nubes = infer.query(variables=['Cloud3pm_Disc'], evidence={'RainTomorrow': 'Yes'})

print("\nAnálisis de causas dado que llovió (RainTomorrow=Yes):")
print("Humedad:\n", q_b_humedad)
print("Presión:\n", q_b_presion)
print("Nubes:\n", q_b_nubes)

# 4. Visualización automática del Grafo 
print("\nGenerando visualización del grafo...")
plt.figure(figsize=(10, 7)) # Lienzo ligeramente más grande

# Extraer nodos y bordes
grafo_visual = nx.DiGraph(model.edges())

# Diccionario para traducir
nombres_espanol = {
    'Pressure_Disc': 'Presión Atmosférica',
    'Cloud3pm_Disc': 'Nubes a las 3:00 PM',
    'Humidity_Disc': 'Humedad',
    'RainTomorrow': '¿Lloverá Mañana?'
}

# Definir la posición de los nodos (layout)
posiciones = nx.spring_layout(grafo_visual, seed=42, k=2)

# Dibujar los nodos
nx.draw_networkx_nodes(grafo_visual, posiciones, node_size=5500, 
                       node_color="#AEC6CF", edgecolors="#34495E", linewidths=2)

# Dibujar las "flechas" 
nx.draw_networkx_edges(grafo_visual, posiciones, arrowsize=25, arrows=True,
                       edge_color="#34495E", width=2.5, 
                       node_size=5500, 
                       connectionstyle="arc3,rad=0.15")

# Dibujar los textos del grafo
nx.draw_networkx_labels(grafo_visual, posiciones, labels=nombres_espanol, 
                        font_size=11, font_weight="bold", font_color="#17202A")

# Título del gráfico y limpieza visual
plt.title("Red Bayesiana: Dependencias del Sistema Climático", 
          fontsize=16, fontweight='bold', color='#17202A', pad=20)
plt.axis('off') # Esto oculta el cuadro y los números de los ejes X e Y

# Guardar la imagen
plt.tight_layout()
plt.savefig("Grafo_Red_Bayesiana.png", format="png", dpi=300, bbox_inches='tight')
print("Grafo guardado como 'Grafo_Red_Bayesiana.png'")

# Mostrar la ventana
plt.show()
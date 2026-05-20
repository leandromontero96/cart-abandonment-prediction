"""
Entrenamiento de modelos de predicción de abandono de carrito
Implementa múltiples algoritmos y comparación de performance
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.metrics import (classification_report, confusion_matrix, roc_auc_score,
                             roc_curve, precision_recall_curve, f1_score)
import joblib
import warnings
warnings.filterwarnings('ignore')

# Intentar importar XGBoost
try:
    from xgboost import XGBClassifier
    XGBOOST_AVAILABLE = True
except ImportError:
    XGBOOST_AVAILABLE = False
    print("XGBoost no disponible. Instalando...")

def preparar_datos(df):
    """
    Prepara los datos para entrenamiento
    """
    # Codificar variables categóricas
    le_dispositivo = LabelEncoder()
    le_categoria = LabelEncoder()

    df['dispositivo_encoded'] = le_dispositivo.fit_transform(df['dispositivo'])
    df['categoria_encoded'] = le_categoria.fit_transform(df['categoria'])

    # Guardar encoders
    joblib.dump(le_dispositivo, '../models/le_dispositivo.pkl')
    joblib.dump(le_categoria, '../models/le_categoria.pkl')

    # Features para el modelo
    features = [
        'dispositivo_encoded', 'hora', 'dia_semana', 'usuario_nuevo',
        'paginas_vistas', 'tiempo_sitio_min', 'items_carrito',
        'precio_total', 'tiempo_checkout_min', 'categoria_encoded',
        'tiene_cupon', 'metodo_pago_guardado', 'direccion_guardada',
        'visitas_producto', 'stock_disponible', 'costo_envio'
    ]

    X = df[features]
    y = df['abandono']

    return X, y, features

def entrenar_modelos(X_train, X_test, y_train, y_test):
    """
    Entrena múltiples modelos y compara resultados
    """
    resultados = {}

    print("\n" + "="*60)
    print("ENTRENANDO MODELOS DE PREDICCIÓN DE ABANDONO DE CARRITO")
    print("="*60)

    # 1. Logistic Regression
    print("\n[1/4] Entrenando Logistic Regression...")
    lr = LogisticRegression(max_iter=1000, random_state=42, class_weight='balanced')
    lr.fit(X_train, y_train)
    y_pred_lr = lr.predict(X_test)
    y_proba_lr = lr.predict_proba(X_test)[:, 1]

    resultados['Logistic Regression'] = {
        'model': lr,
        'y_pred': y_pred_lr,
        'y_proba': y_proba_lr,
        'roc_auc': roc_auc_score(y_test, y_proba_lr),
        'f1': f1_score(y_test, y_pred_lr)
    }

    # 2. Random Forest
    print("[2/4] Entrenando Random Forest...")
    rf = RandomForestClassifier(n_estimators=200, max_depth=15, min_samples_split=10,
                                min_samples_leaf=5, random_state=42, n_jobs=-1,
                                class_weight='balanced')
    rf.fit(X_train, y_train)
    y_pred_rf = rf.predict(X_test)
    y_proba_rf = rf.predict_proba(X_test)[:, 1]

    resultados['Random Forest'] = {
        'model': rf,
        'y_pred': y_pred_rf,
        'y_proba': y_proba_rf,
        'roc_auc': roc_auc_score(y_test, y_proba_rf),
        'f1': f1_score(y_test, y_pred_rf)
    }

    # 3. Gradient Boosting
    print("[3/4] Entrenando Gradient Boosting...")
    gb = GradientBoostingClassifier(n_estimators=150, learning_rate=0.1, max_depth=7,
                                    min_samples_split=10, random_state=42)
    gb.fit(X_train, y_train)
    y_pred_gb = gb.predict(X_test)
    y_proba_gb = gb.predict_proba(X_test)[:, 1]

    resultados['Gradient Boosting'] = {
        'model': gb,
        'y_pred': y_pred_gb,
        'y_proba': y_proba_gb,
        'roc_auc': roc_auc_score(y_test, y_proba_gb),
        'f1': f1_score(y_test, y_pred_gb)
    }

    # 4. XGBoost (si está disponible)
    if XGBOOST_AVAILABLE:
        print("[4/4] Entrenando XGBoost...")
        scale_pos_weight = (y_train == 0).sum() / (y_train == 1).sum()
        xgb = XGBClassifier(n_estimators=150, learning_rate=0.1, max_depth=7,
                           scale_pos_weight=scale_pos_weight, random_state=42,
                           eval_metric='logloss')
        xgb.fit(X_train, y_train)
        y_pred_xgb = xgb.predict(X_test)
        y_proba_xgb = xgb.predict_proba(X_test)[:, 1]

        resultados['XGBoost'] = {
            'model': xgb,
            'y_pred': y_pred_xgb,
            'y_proba': y_proba_xgb,
            'roc_auc': roc_auc_score(y_test, y_proba_xgb),
            'f1': f1_score(y_test, y_pred_xgb)
        }
    else:
        print("[4/4] XGBoost no disponible")

    return resultados

def evaluar_modelos(resultados, y_test, features):
    """
    Evalúa y compara los modelos entrenados
    """
    print("\n" + "="*60)
    print("COMPARACIÓN DE MODELOS")
    print("="*60)

    comparacion = []
    for nombre, resultado in resultados.items():
        y_pred = resultado['y_pred']
        y_proba = resultado['y_proba']

        # Calcular métricas
        from sklearn.metrics import accuracy_score, precision_score, recall_score

        accuracy = accuracy_score(y_test, y_pred)
        precision = precision_score(y_test, y_pred)
        recall = recall_score(y_test, y_pred)
        f1 = resultado['f1']
        roc_auc = resultado['roc_auc']

        comparacion.append({
            'Modelo': nombre,
            'Accuracy': accuracy,
            'Precision': precision,
            'Recall': recall,
            'F1-Score': f1,
            'ROC-AUC': roc_auc
        })

        print(f"\n{nombre}:")
        print(f"  Accuracy:  {accuracy:.4f}")
        print(f"  Precision: {precision:.4f}")
        print(f"  Recall:    {recall:.4f}")
        print(f"  F1-Score:  {f1:.4f}")
        print(f"  ROC-AUC:   {roc_auc:.4f}")

    df_comparacion = pd.DataFrame(comparacion)

    # Identificar mejor modelo
    mejor_modelo_nombre = df_comparacion.loc[df_comparacion['ROC-AUC'].idxmax(), 'Modelo']
    mejor_modelo = resultados[mejor_modelo_nombre]['model']

    print(f"\n{'='*60}")
    print(f"MEJOR MODELO: {mejor_modelo_nombre}")
    print(f"ROC-AUC: {df_comparacion['ROC-AUC'].max():.4f}")
    print(f"{'='*60}")

    # Guardar mejor modelo
    joblib.dump(mejor_modelo, '../models/best_model.pkl')
    joblib.dump(features, '../models/features.pkl')

    return df_comparacion, mejor_modelo_nombre, mejor_modelo

def analizar_feature_importance(modelo, features, modelo_nombre):
    """
    Analiza y visualiza la importancia de las features
    """
    if hasattr(modelo, 'feature_importances_'):
        importances = modelo.feature_importances_
        indices = np.argsort(importances)[::-1]

        print(f"\n{'='*60}")
        print(f"FEATURE IMPORTANCE - {modelo_nombre}")
        print(f"{'='*60}")

        for i in range(len(features)):
            print(f"{i+1}. {features[indices[i]]}: {importances[indices[i]]:.4f}")

        # Crear visualización
        plt.figure(figsize=(12, 6))
        plt.title(f'Feature Importance - {modelo_nombre}')
        plt.bar(range(len(features)), importances[indices])
        plt.xticks(range(len(features)), [features[i] for i in indices], rotation=45, ha='right')
        plt.tight_layout()
        plt.savefig('../models/feature_importance.png', dpi=300, bbox_inches='tight')
        plt.close()

def calcular_impacto_negocio(y_test, y_proba, threshold=0.5):
    """
    Calcula el impacto de negocio del modelo
    """
    y_pred = (y_proba >= threshold).astype(int)

    # Parámetros de negocio
    sesiones_mes = 100000
    tasa_conversion_sin_intervencion = 0.30
    tasa_conversion_con_email = 0.50
    costo_email = 0.10
    ticket_promedio = 85

    # Identificar casos de alto riesgo
    alto_riesgo = (y_pred == 1)
    true_positives = ((y_pred == 1) & (y_test == 1)).sum()
    false_positives = ((y_pred == 1) & (y_test == 0)).sum()

    # Calcular recuperación de ingresos
    carritos_recuperados = true_positives * tasa_conversion_con_email
    ingresos_recuperados = carritos_recuperados * ticket_promedio

    # Calcular costos
    emails_enviados = true_positives + false_positives
    costo_campana = emails_enviados * costo_email

    # Beneficio neto por mes (escalado)
    factor_escala = sesiones_mes / len(y_test)
    beneficio_neto_mes = (ingresos_recuperados - costo_campana) * factor_escala
    beneficio_neto_anual = beneficio_neto_mes * 12

    print(f"\n{'='*60}")
    print("IMPACTO DE NEGOCIO")
    print(f"{'='*60}")
    print(f"Sesiones mensuales estimadas: {sesiones_mes:,}")
    print(f"Carritos en riesgo identificados: {int(alto_riesgo.sum() * factor_escala):,}/mes")
    print(f"Carritos recuperados estimados: {int(carritos_recuperados * factor_escala):,}/mes")
    print(f"Ingresos recuperados: ${int(ingresos_recuperados * factor_escala):,}/mes")
    print(f"Costo de campaña: ${int(costo_campana * factor_escala):,}/mes")
    print(f"Beneficio neto: ${int(beneficio_neto_mes):,}/mes")
    print(f"Beneficio neto anual: ${int(beneficio_neto_anual):,}")
    print(f"ROI: {((ingresos_recuperados/costo_campana - 1) * 100):.1f}%")

    return beneficio_neto_anual

if __name__ == "__main__":
    print("Cargando datos...")
    df = pd.read_csv('../data/cart_sessions.csv')

    print(f"Total de sesiones: {len(df)}")
    print(f"Tasa de abandono: {df['abandono'].mean()*100:.2f}%")

    # Preparar datos
    X, y, features = preparar_datos(df)

    # Split train/test
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    print(f"\nTrain set: {len(X_train)} sesiones")
    print(f"Test set: {len(X_test)} sesiones")

    # Entrenar modelos
    resultados = entrenar_modelos(X_train, X_test, y_train, y_test)

    # Evaluar modelos
    df_comparacion, mejor_modelo_nombre, mejor_modelo = evaluar_modelos(
        resultados, y_test, features
    )

    # Analizar feature importance
    analizar_feature_importance(mejor_modelo, features, mejor_modelo_nombre)

    # Calcular impacto de negocio
    mejor_proba = resultados[mejor_modelo_nombre]['y_proba']
    beneficio_anual = calcular_impacto_negocio(y_test, mejor_proba)

    # Guardar comparación
    df_comparacion.to_csv('../models/model_comparison.csv', index=False)

    print(f"\n{'='*60}")
    print("ENTRENAMIENTO COMPLETADO")
    print(f"{'='*60}")
    print(f"Mejor modelo guardado en: ../models/best_model.pkl")
    print(f"Beneficio estimado: ${int(beneficio_anual):,} USD/año")

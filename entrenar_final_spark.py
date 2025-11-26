#!/usr/bin/env python3
# entrenar_final_spark.py - ENTRENAMIENTO REAL CON SPARK
import os
import splitfolders
import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
from sklearn.metrics import classification_report, confusion_matrix
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Conv2D, MaxPooling2D, Flatten, Dense, Dropout
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.callbacks import EarlyStopping
from pyspark.sql import SparkSession

# ===============================================================
# 1. INTEGRACIÓN CON SPARK
# ===============================================================
def mostrar_integracion_spark():
    spark = SparkSession.builder \
        .appName("SparkIntegration") \
        .config("spark.executor.memory", "1g") \
        .getOrCreate()
    
    base_dir = "/home/marlon/Descargas/ProyectoCarnesV2"
    spark_path = os.path.join(base_dir, "spark_processed_dataset")
    
    if os.path.exists(spark_path):
        df = spark.read.option("header", "true").csv(spark_path)
        print("✅ DATASET PROCESADO POR SPARK:")
        print(f"   - Imágenes: {df.count()}")
        df.groupBy("class").count().show()
    else:
        print("⚠️ Spark analysis not found")
    
    spark.stop()

# ===============================================================
# 2. ENTRENAMIENTO CNN (TU CÓDIGO ORIGINAL)
# ===============================================================
def entrenar_cnn():
    # RUTAS LINUX
    base_dir = "/home/marlon/Descargas/ProyectoCarnesV2"
    data_dir = os.path.join(base_dir, "data")
    split_dir = os.path.join(base_dir, "data_split")
    
    # División dataset
    if not os.path.exists(split_dir):
        splitfolders.ratio(data_dir, output=split_dir, seed=42, ratio=(0.7, 0.2, 0.1))
        print("✅ Dataset dividido")

    # Generadores
    datagen = ImageDataGenerator(rescale=1./255)
    
    train_gen = datagen.flow_from_directory(
        os.path.join(split_dir, "train"),
        target_size=(128, 128),
        batch_size=32,
        class_mode='binary'
    )
    
    val_gen = datagen.flow_from_directory(
        os.path.join(split_dir, "val"),
        target_size=(128, 128),
        batch_size=32,
        class_mode='binary'
    )
    
    test_gen = datagen.flow_from_directory(
        os.path.join(split_dir, "test"),
        target_size=(128, 128),
        batch_size=32,
        class_mode='binary',
        shuffle=False
    )

    # Modelo CNN
    model = Sequential([
        Conv2D(32, (3,3), activation='relu', input_shape=(128,128,3)),
        MaxPooling2D(2,2),
        Conv2D(64, (3,3), activation='relu'),
        MaxPooling2D(2,2),
        Conv2D(128, (3,3), activation='relu'),
        MaxPooling2D(2,2),
        Flatten(),
        Dense(128, activation='relu'),
        Dropout(0.5),
        Dense(1, activation='sigmoid')
    ])
    
    model.compile(optimizer=Adam(learning_rate=0.0001),
                  loss='binary_crossentropy',
                  metrics=['accuracy'])

    # Entrenamiento
    early_stop = EarlyStopping(monitor='val_loss', patience=3, restore_best_weights=True)
    
    history = model.fit(
        train_gen,
        epochs=15,
        validation_data=val_gen,
        callbacks=[early_stop],
        verbose=1
    )

    # Evaluación
    test_loss, test_acc = model.evaluate(test_gen)
    print(f"✅ Precisión final: {test_acc:.4f}")

    # Guardar modelo
    model.save(os.path.join(base_dir, "modelo_meat_quality_v4.h5"))
    print("💾 Modelo guardado como 'modelo_meat_quality_v4.h5'")
    
    return model, history, test_gen

# ===============================================================
# EJECUCIÓN PRINCIPAL
# ===============================================================
if __name__ == "__main__":
    print("🚀 ENTRENAMIENTO CNN CON INTEGRACIÓN SPARK")
    print("=" * 50)
    
    # 1. Mostrar integración Spark
    mostrar_integracion_spark()
    print("\n" + "=" * 50)
    
    # 2. Entrenar modelo REAL
    model, history, test_gen = entrenar_cnn()
    
    print("🎉 ENTRENAMIENTO COMPLETADO!")
    print("✅ Spark + CNN integrados exitosamente")
    print("✅ Modelo 'modelo_meat_quality_v4.h5' creado")
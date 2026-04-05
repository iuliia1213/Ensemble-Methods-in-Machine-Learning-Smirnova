import kagglehub
from kagglehub import KaggleDatasetAdapter
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split, cross_val_score, GridSearchCV, KFold, cross_validate
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.cluster import KMeans
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor, StackingRegressor
from sklearn.linear_model import LinearRegression
from sklearn.neighbors import LocalOutlierFactor
from sklearn.model_selection import RandomizedSearchCV
from xgboost import XGBRegressor
from sklearn.metrics import mean_squared_error, r2_score, mean_absolute_error
import warnings
import joblib
import time
import xgboost as xgb
from sklearn.pipeline import Pipeline

warnings.filterwarnings('ignore')

# Загрузка данных
try:
    dataset_path = kagglehub.dataset_download("yashdev01/spotify-tracks-dataset")
    print("Путь к файлам датасета:", dataset_path)

    music_data = pd.read_csv(f"{dataset_path}/spotify-tracks-dataset.csv")
    music_data = music_data.drop_duplicates().dropna()

    # Ограничение до 10 000 строк
    music_data = music_data.iloc[:10000]

    print("Размер набора данных после ограничения до 10 000 строк:", music_data.shape)
    print("Размер набора данных после очистки:", music_data.shape)
    print("\nПервые 5 записей:")
    print(music_data.head())
    print("\nИнформация о датасете:")
    print(music_data.info())
except Exception as e:
    print(f"Ошибка при загрузке данных: {e}")
    raise

# Важные признаки и целевая переменная
features = [
    'danceability', 'energy', 'key', 'loudness', 'mode',
    'speechiness', 'acousticness', 'instrumentalness',
    'liveness', 'valence', 'tempo', 'duration_ms'
]
target_variable = 'popularity'

if target_variable not in music_data.columns:
    possible_targets = [col for col in music_data.columns if 'popular' in col.lower()]
    if possible_targets:
        target_variable = possible_targets[0]
    else:
        raise ValueError("Целевая переменная 'popularity' не найдена в датасете.")

X = music_data[features]
y = music_data[target_variable]
X = X.fillna(X.mean())

# Масштабирование данных
scaler = StandardScaler()
scaler_for_clustering = StandardScaler()
X_scaled_for_clustering = scaler_for_clustering.fit_transform(X)

# KMeans кластеризация
kmeans = KMeans(n_clusters=3, random_state=42)
clusters = kmeans.fit_predict(X_scaled_for_clustering)
music_data['cluster'] = clusters

# PCA для визуализации кластеров
pca = PCA(n_components=2)
X_pca = pca.fit_transform(X_scaled_for_clustering)

plt.figure(figsize=(8, 6))
scatter = plt.scatter(X_pca[:, 0], X_pca[:, 1], c=clusters, cmap='viridis')
plt.title('Кластеризация с помощью KMeans (после PCA)')
plt.xlabel('PC1')
plt.ylabel('PC2')
plt.colorbar(scatter, label='Кластер')
plt.show()

# LOF для обнаружения аномалий
lof = LocalOutlierFactor(n_neighbors=20)
outliers = lof.fit_predict(X_scaled_for_clustering)
music_data['outlier'] = outliers

# Визуализация аномалий до очистки
X_pca_before = pca.transform(scaler_for_clustering.transform(X))
plt.figure(figsize=(8, 6))
colors = ['blue' if label == 1 else 'red' for label in outliers]
plt.scatter(X_pca_before[:, 0], X_pca_before[:, 1], c=colors, alpha=0.6)
plt.title('Аномалии до очистки (LOF)')
plt.xlabel('PC1')
plt.ylabel('PC2')
plt.legend(handles=[
    plt.Line2D([0], [0], marker='o', color='w', markerfacecolor='blue', markersize=10, label='Норма'),
    plt.Line2D([0], [0], marker='o', color='w', markerfacecolor='red', markersize=10, label='Аномалия')
], loc='upper right')
plt.show()

# Удаление аномалий
music_data_clean = music_data[outliers == 1].copy()

# Обновление данных
X_clean = music_data_clean[features]
y_clean = music_data_clean[target_variable]

# PCA после очистки
X_scaled_clean = scaler_for_clustering.fit_transform(X_clean)
X_pca_after = PCA(n_components=2).fit_transform(X_scaled_clean)

plt.figure(figsize=(8, 6))
plt.scatter(X_pca_after[:, 0], X_pca_after[:, 1], c='blue', alpha=0.6)
plt.title('Данные после очистки (аномалии удалены)')
plt.xlabel('PC1')
plt.ylabel('PC2')
plt.show()

# Заполнение пропусков
X_clean = X_clean.fillna(X_clean.mean())

# Делим данные на обучающую и тестовую выборки
X_train, X_test, y_train, y_test = train_test_split(X_clean, y_clean, test_size=0.2, random_state=42)

# Масштабирование
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# Базовые модели без гиперпараметров
base_models = {
    'Random Forest': RandomForestRegressor(n_estimators=100, random_state=42),
    'Gradient Boosting': GradientBoostingRegressor(n_estimators=100, random_state=42),
    'XGBoost': XGBRegressor(n_estimators=100, random_state=42, verbosity=0),
    'Linear Regression': LinearRegression()
}
print("\nОценки базовых моделей без гиперпараметров:")
base_results = {}

pipelines = [
    ('Random Forest', Pipeline([
        ('scaler', StandardScaler()),
        ('regressor', RandomForestRegressor(n_estimators=100, random_state=42))
    ])),
    ('Gradient Boosting', Pipeline([
        ('scaler', StandardScaler()),
        ('regressor', GradientBoostingRegressor(n_estimators=100, random_state=42))
    ])),
    ('XGBoost', Pipeline([
        ('scaler', StandardScaler()),
        ('regressor', XGBRegressor(n_estimators=100, random_state=42, verbosity=0))
    ])),
    ('Linear Regression', Pipeline([
        ('scaler', StandardScaler()),
        ('regressor', LinearRegression())
    ]))
]


for name, pipe in pipelines:
    start_time = time.time()
    pipe.fit(X_train, y_train)
    elapsed = time.time() - start_time
    y_pred = pipe.predict(X_test)
    mse = mean_squared_error(y_test, y_pred)
    rmse = np.sqrt(mse)
    mae = mean_absolute_error(y_test, y_pred)
    r2 = r2_score(y_test, y_pred)

    print(f"\n{name}:")
    print(f" Время обучения: {elapsed:.2f} сек")
    print(f" MSE: {mse:.4f}")
    print(f" RMSE: {rmse:.4f}")
    print(f" MAE: {mae:.4f}")
    print(f" R2: {r2:.4f}")

    # Сохраняем все метрики, включая время обучения
    base_results[name] = {
        'MSE': mse,
        'RMSE': rmse,
        'MAE': mae,
        'R2': r2,
        'Training Time (s)': elapsed
    }


# Гиперпараметры для RandomizedSearchCV
# Random Forest — оптимизированный поиск
rf_params = {
    'n_estimators': [100, 200],
    'max_depth': [10, 15, 20, None],
    'min_samples_split': [2, 5, 10],
    'min_samples_leaf': [1, 2, 4],
    'max_features': ['sqrt', 'log2'],
    'bootstrap': [True, False]
}

grid_rf = RandomizedSearchCV(
    RandomForestRegressor(random_state=42),
    rf_params,
    n_iter=20,  # тестируем только 20 случайных комбинаций
    cv=3,
    scoring='neg_mean_squared_error',
    n_jobs=-1,
    random_state=42,
    verbose=1
)

print("\nRandomizedSearch для Random Forest...")
start_time = time.time()
grid_rf.fit(X_train_scaled, y_train)
print(f"Время: {time.time() - start_time:.2f} сек")
print(f"Лучшие параметры RF: {grid_rf.best_params_}")
print(f"Лучший score RF: {-grid_rf.best_score_:.4f}")

# XGBoost — оптимизированный поиск
xgb_params = {
    'n_estimators': [150, 250, 350],
    'learning_rate': [0.01, 0.03, 0.05, 0.1],
    'max_depth': [4, 6, 8, 10],
    'subsample': [0.7, 0.8, 0.9, 1.0],
    'colsample_bytree': [0.7, 0.8, 0.9, 1.0],
    'gamma': [0, 0.05, 0.1, 0.2],
    'reg_lambda': [0.1, 0.5, 1.0, 2.0],
    'min_child_weight': [1, 3, 5]
}

xgb_grid = RandomizedSearchCV(
    XGBRegressor(verbosity=0, random_state=42),
    xgb_params,
    n_iter=30,  
    cv=3,
    scoring='neg_mean_squared_error',
    n_jobs=-1,
    random_state=42,
    verbose=1
)

print("\nУлучшенный RandomizedSearch для XGBoost...")
start_time = time.time()
xgb_grid.fit(X_train_scaled, y_train)
print(f"Время: {time.time() - start_time:.2f} сек")
print(f"Лучшие параметры XGB : {xgb_grid.best_params_}")
print(f"Лучший score XGB : {-xgb_grid.best_score_:.4f}")


# Gradient Boosting — оптимизированный поиск
gb_params = {
    'n_estimators': [100, 200],
    'learning_rate': [0.05, 0.1, 0.2],
    'max_depth': [3, 4, 5],
    'min_samples_split': [2, 5],
    'min_samples_leaf': [1, 2],
    'subsample': [0.8, 0.9, 1.0]
}

gb_grid = RandomizedSearchCV(
    GradientBoostingRegressor(random_state=42),
    gb_params,
    n_iter=15,
    cv=3,
    scoring='neg_mean_squared_error',
    n_jobs=-1,
    random_state=42,
    verbose=1
)

print("\nRandomizedSearch для Gradient Boosting...")
start_time = time.time()
gb_grid.fit(X_train_scaled, y_train)
print(f"Время: {time.time() - start_time:.2f} сек")
print(f"Лучшие параметры GB: {gb_grid.best_params_}")

# Линейная регрессия (без гиперпараметров)
from sklearn.linear_model import Ridge, Lasso

linear_params = [
    {'regressor': [LinearRegression()], 'regressor__fit_intercept': [True]},
    {'regressor': [Ridge()],
     'regressor__alpha': [0.1, 1.0, 10.0],
     'regressor__random_state': [42]},
    {'regressor': [Lasso()],
     'regressor__alpha': [0.1, 1.0, 10.0],
     'regressor__random_state': [42],
     'regressor__max_iter': [5000]}
]

print("\nРасширенный GridSearch Linear Regression (с регуляризацией)...")
pipeline_linear_extended = Pipeline([('scaler', StandardScaler()), ('regressor', LinearRegression())])
linear_grid = GridSearchCV(pipeline_linear_extended, linear_params, cv=5, scoring='neg_mean_squared_error', n_jobs=-1, verbose=1)
start_time = time.time()
linear_grid.fit(X_train, y_train)
print(f"Время: {time.time() - start_time:.2f} сек")
print(f"Лучшие параметры Linear: {linear_grid.best_params_}")
best_linear = linear_grid.best_estimator_

# Обновление моделей с лучшими гиперпараметрами
best_rf = grid_rf.best_estimator_
best_xgb = xgb_grid.best_estimator_
best_gb = gb_grid.best_estimator_
best_linear = best_linear

# Оценка лучших моделей (после гиперпараметрической настройки)
models_best = {
    'Random Forest': best_rf,
    'XGBoost': best_xgb,
    'Gradient Boosting': best_gb,
    'Linear Regression': best_linear
}
print("\nОценка лучших моделей после GridSearchCV:")
results = {}

for name, model in models_best.items():
    print(f"\nКросс‑валидация для модели: {name}")
    start_cv = time.time()
    cv_results = cross_validate(
        model,
        X_train_scaled,
        y_train,
        cv=5,
        scoring=('neg_mean_squared_error', 'r2', 'neg_mean_absolute_error'),
        n_jobs=-1
    )
    cv_time = time.time() - start_cv
    mse_scores = -cv_results['test_neg_mean_squared_error']
    r2_scores = cv_results['test_r2']
    mae_scores = -cv_results['test_neg_mean_absolute_error']

    print(f"{name} — среднее MSE: {np.mean(mse_scores):.4f} ± {np.std(mse_scores):.4f}")
    print(f"{name} — среднее R2: {np.mean(r2_scores):.4f} ± {np.std(r2_scores):.4f}")
    print(f"{name} — среднее MAE: {np.mean(mae_scores):.4f} ± {np.std(mae_scores):.4f}")
    print(f"Кросс‑валидация заняла {cv_time:.2f} сек")

    results[name] = {
        'MSE': np.mean(mse_scores),
        'RMSE': np.sqrt(np.mean(mse_scores)),
        'MAE': np.mean(mae_scores),
        'R2': np.mean(r2_scores),
        'Training Time (s)': cv_time
    }

# Обучение финального ансамбля
final_estimators = [
    ('rf', best_rf),
    ('xgb', best_xgb),
    ('gb', best_gb)
]

print("\nОбучение финального ансамбля...")
start_time = time.time()
final_stacking_model = StackingRegressor(
    estimators=final_estimators,
    final_estimator=LinearRegression(),
    cv=5
)
final_stacking_model.fit(X_train_scaled, y_train)
final_training_time = time.time() - start_time

# Предсказания и метрики финального ансамбля
final_predictions = final_stacking_model.predict(X_test_scaled)
mse_final = mean_squared_error(y_test, final_predictions)
rmse_final = np.sqrt(mse_final)
mae_final = mean_absolute_error(y_test, final_predictions)
r2_final = r2_score(y_test, final_predictions)

# Итоговые метрики финального ансамбля
print(f"\nРезультаты финального ансамбля:")
print(f" MSE: {mse_final:.4f}")
print(f" RMSE: {rmse_final:.4f}")
print(f" MAE: {mae_final:.4f}")
print(f" R2: {r2_final:.4f}")
print(f"Время обучения финального ансамбля: {final_training_time:.2f} сек")

# ДЛЯ СОЗДАНИЯ И ВЫВОДА ИТОГОВОЙ ТАБЛИЦЫ

# Создаём список всех моделей с конкретными названиями
all_models = [
    'Random Forest (базовая)',
    'Gradient Boosting (базовая)',
    'XGBoost (базовая)',
    'Linear Regression (базовая)',
    'Random Forest (улучшенная)',
    'Gradient Boosting (улучшенная)',
    'XGBoost (улучшенная)',
    'Linear Regression (улучшенная)',
    'Финальный ансамбль'
]

# Собираем метрики для всех моделей
MSE_list = [
    base_results['Random Forest']['MSE'],
    base_results['Gradient Boosting']['MSE'],
    base_results['XGBoost']['MSE'],
    base_results['Linear Regression']['MSE'],
    results['Random Forest']['MSE'],
    results['Gradient Boosting']['MSE'],
    results['XGBoost']['MSE'],
    results['Linear Regression']['MSE'],
    mse_final
]

RMSE_list = [
    base_results['Random Forest']['RMSE'],
    base_results['Gradient Boosting']['RMSE'],
    base_results['XGBoost']['RMSE'],
    base_results['Linear Regression']['RMSE'],
    results['Random Forest']['RMSE'],
    results['Gradient Boosting']['RMSE'],
    results['XGBoost']['RMSE'],
    results['Linear Regression']['RMSE'],
    rmse_final
]

MAE_list = [
    base_results['Random Forest']['MAE'],
    base_results['Gradient Boosting']['MAE'],
    base_results['XGBoost']['MAE'],
    base_results['Linear Regression']['MAE'],
    results['Random Forest']['MAE'],
    results['Gradient Boosting']['MAE'],
    results['XGBoost']['MAE'],
    results['Linear Regression']['MAE'],
    mae_final
]

R2_list = [
    base_results['Random Forest']['R2'],
    base_results['Gradient Boosting']['R2'],
    base_results['XGBoost']['R2'],
    base_results['Linear Regression']['R2'],
    results['Random Forest']['R2'],
    results['Gradient Boosting']['R2'],
    results['XGBoost']['R2'],
    results['Linear Regression']['R2'],
    r2_final
]

# Создаём DataFrame напрямую, гарантируя одинаковую длину всех списков
comparison_df = pd.DataFrame({
    'Модель': all_models,
    'MSE': MSE_list,
    'RMSE': RMSE_list,
    'MAE': MAE_list,
    'R2': R2_list
})

# Добавляем столбец 'Статус' с одинаковой длиной
comparison_df['Статус'] = [
    'Базовая', 'Базовая', 'Базовая', 'Базовая',
    'Улучшенная', 'Улучшенная', 'Улучшенная', 'Улучшенная',
    'Финальный ансамбль'
]

# Заполняем время обучения
training_times = [
    base_results['Random Forest']['Training Time (s)'],
    base_results['Gradient Boosting']['Training Time (s)'],
    base_results['XGBoost']['Training Time (s)'],
    base_results['Linear Regression']['Training Time (s)'],
    results['Random Forest']['Training Time (s)'],
    results['Gradient Boosting']['Training Time (s)'],
    results['XGBoost']['Training Time (s)'],
    results['Linear Regression']['Training Time (s)'],
    final_training_time
]
comparison_df['Training Time (s)'] = training_times

# Порядок отображения: чередуем базовые и улучшенные модели, в конце — ансамбль
order = [0, 4, 1, 5, 2, 6, 3, 7, 8]
comparison_df = comparison_df.iloc[order].reset_index(drop=True)

# Вывод таблицы
print("\nИтоговая таблица сравнения моделей:")
print(comparison_df.round(4))


# Построение графика

plt.figure(figsize=(18, 12))
plt.suptitle('Сравнение моделей: базовые (до) vs улучшенные (после)', fontsize=16)

metrics = ['MSE', 'RMSE', 'MAE', 'R2']

for i, metric in enumerate(metrics):
    plt.subplot(2, 2, i + 1)
    model_names = comparison_df['Модель'].tolist()
    values = comparison_df[metric].tolist()

    # Определяем цвета: красный для базовых, синий для остальных
    colors = []
    for status in comparison_df['Статус']:
        if status == 'Базовая':
            colors.append('salmon')  # красный для базовых
        else:
            colors.append('skyblue')  # синий для улучшенных и ансамбля

    x = np.arange(len(model_names))
    bars = plt.bar(x, values, color=colors, width=0.6)

    plt.xticks(x, model_names, rotation=45, ha='right')
    plt.title(metric)
    plt.ylabel(metric)
    plt.grid(axis='y', alpha=0.3)

    # Легенда с двумя цветами
    from matplotlib.patches import Patch
    legend_elements = [
        Patch(facecolor='salmon', label='Базовые (до)'),
        Patch(facecolor='skyblue', label='Улучшенные (после)')
    ]
    plt.legend(handles=legend_elements, loc='upper right')

plt.tight_layout(rect=[0, 0, 1, 0.96])
plt.show()


# Сохраняем модель и scaler
joblib.dump(final_stacking_model, 'final_model.pkl')
joblib.dump(scaler, 'scaler.pkl')
print("\nМодель и scaler успешно сохранены.")

# Финальное сообщение
print("\nАнализ завершён успешно!")
print(f"Всего обработано: {len(music_data)} записей")
print(f"После очистки осталось: {len(music_data_clean)} записей")
print(f"Удалено аномалий: {len(music_data) - len(music_data_clean)}")

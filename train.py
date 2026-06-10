import pandas as pd 
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error, r2_score
import joblib

df = pd.read_csv("weather.csv")

df["time"] = pd.to_datetime(df["time"])
df = df.sort_values("time").reset_index(drop=True)


df["temp_lag_1"] = df["temperature"].shift(1)
df["temp_lag_2"] = df["temperature"].shift(2)
df["temp_lag_3"] = df["temperature"].shift(3)


df["snow_lag_1"] = df["snowfall"].shift(1)
df["hum_lag_1"] = df["humidity"].shift(1)

df["target"] = df["temperature"]


df = df.dropna()

feuters = ["temp_lag_1", "temp_lag_2", "temp_lag_3", "snow_lag_1", "hum_lag_1"]
x = df[feuters]
y = df["target"]


x_train, x_test, y_train, y_test = train_test_split(
    x, y, train_size=0.5, random_state=42, shuffle=False
)

model = LinearRegression()
model.fit(x_train, y_train)
print("Модель обучена успешно!")

y_pred = model.predict(x_test)

mse = mean_squared_error(y_test, y_pred)
r2 = r2_score(y_test, y_pred)

print(f"Mean Squared Error (MSE): {mse:.4f}")
print(f"Коэффициент детерминации (R2): {r2:.4f}")




comprasion = pd.DataFrame({
  'Реальность (y_test)': y_test.values.flatten(),
  'Реальность (y_pred)': y_pred.flatten()

}, index=y_test.index)

print("\nСравнение первых 10 предсказаний:")
print(comprasion.head(10))


joblib.dump(model, "train.pkl")

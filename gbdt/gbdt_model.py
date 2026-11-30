from xgboost import XGBRegressor
from sklearn.model_selection import train_test_split
from sklearn.metrics import root_mean_squared_error

# 1. Split dataset into training and testing sets
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# 2. Initialize the regression model
model = XGBRegressor(
    objective="reg:squarederror",
    n_estimators=100,
    learning_rate=0.1,
    max_depth=5,
    reg_lambda=1.0,
)

# 3. Train the model and evaluate predictions
model.fit(X_train, y_train)
predictions = model.predict(X_test)
rmse = root_mean_squared_error(y_test, predictions)

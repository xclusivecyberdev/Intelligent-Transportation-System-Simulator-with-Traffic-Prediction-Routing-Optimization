"""
Traffic Prediction Models
Implements LSTM, Prophet, and Gradient Boosting for traffic forecasting
"""

import numpy as np
import pandas as pd
from typing import Dict, List, Tuple, Optional
from datetime import datetime, timedelta
import pickle
import warnings
warnings.filterwarnings('ignore')

try:
    from tensorflow import keras
    from keras.models import Sequential
    from keras.layers import LSTM, Dense, Dropout
    TENSORFLOW_AVAILABLE = True
except ImportError:
    TENSORFLOW_AVAILABLE = False

try:
    from prophet import Prophet
    PROPHET_AVAILABLE = True
except ImportError:
    PROPHET_AVAILABLE = False

from sklearn.ensemble import GradientBoostingRegressor
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
import joblib


class TrafficDataGenerator:
    """Generate synthetic traffic data for training"""

    @staticmethod
    def generate_historical_data(
        num_days: int = 365,
        num_roads: int = 10,
        interval_minutes: int = 15
    ) -> pd.DataFrame:
        """
        Generate synthetic historical traffic data

        Args:
            num_days: Number of days to generate
            num_roads: Number of road segments
            interval_minutes: Time interval in minutes

        Returns:
            DataFrame with traffic data
        """
        start_date = datetime.now() - timedelta(days=num_days)
        timestamps = pd.date_range(
            start=start_date,
            periods=num_days * (24 * 60 // interval_minutes),
            freq=f'{interval_minutes}min'
        )

        data = []

        for road_id in range(num_roads):
            for ts in timestamps:
                # Base traffic pattern
                hour = ts.hour
                day_of_week = ts.dayofweek
                is_weekend = day_of_week >= 5

                # Morning rush (7-9 AM)
                morning_rush = 50 * np.exp(-((hour - 8) ** 2) / 2) if not is_weekend else 0

                # Evening rush (5-7 PM)
                evening_rush = 60 * np.exp(-((hour - 18) ** 2) / 2) if not is_weekend else 0

                # Base traffic
                base_traffic = 20 + 10 * np.sin(2 * np.pi * hour / 24)

                # Weekend pattern
                weekend_factor = 0.6 if is_weekend else 1.0

                # Combine patterns
                traffic_volume = (
                    (base_traffic + morning_rush + evening_rush) * weekend_factor +
                    np.random.normal(0, 5)
                )

                traffic_volume = max(0, traffic_volume)

                # Speed (inversely related to volume)
                speed_limit = 50 + road_id * 5  # km/h
                congestion_factor = 1 - (traffic_volume / 100.0) * 0.5
                avg_speed = speed_limit * congestion_factor + np.random.normal(0, 3)
                avg_speed = max(10, min(avg_speed, speed_limit))

                data.append({
                    'timestamp': ts,
                    'road_id': road_id,
                    'traffic_volume': traffic_volume,
                    'avg_speed': avg_speed,
                    'hour': hour,
                    'day_of_week': day_of_week,
                    'is_weekend': int(is_weekend),
                    'month': ts.month,
                    'day_of_month': ts.day
                })

        return pd.DataFrame(data)


class LSTMTrafficPredictor:
    """LSTM-based traffic prediction model"""

    def __init__(self, sequence_length: int = 12, features: int = 1):
        """
        Args:
            sequence_length: Number of time steps to look back
            features: Number of input features
        """
        if not TENSORFLOW_AVAILABLE:
            raise ImportError("TensorFlow is required for LSTM predictor")

        self.sequence_length = sequence_length
        self.features = features
        self.model = None
        self.scaler = StandardScaler()

    def build_model(self, units: List[int] = [64, 32]):
        """Build LSTM model architecture"""
        model = Sequential()

        # First LSTM layer
        model.add(LSTM(
            units[0],
            return_sequences=len(units) > 1,
            input_shape=(self.sequence_length, self.features)
        ))
        model.add(Dropout(0.2))

        # Additional LSTM layers
        for i in range(1, len(units)):
            return_seq = i < len(units) - 1
            model.add(LSTM(units[i], return_sequences=return_seq))
            model.add(Dropout(0.2))

        # Output layer
        model.add(Dense(1))

        model.compile(optimizer='adam', loss='mse', metrics=['mae'])
        self.model = model

        return model

    def prepare_sequences(
        self,
        data: np.ndarray
    ) -> Tuple[np.ndarray, np.ndarray]:
        """
        Prepare sequential data for LSTM

        Args:
            data: 1D array of traffic values

        Returns:
            Tuple of (X, y) arrays
        """
        # Normalize data
        data_scaled = self.scaler.fit_transform(data.reshape(-1, 1))

        X, y = [], []

        for i in range(len(data_scaled) - self.sequence_length):
            X.append(data_scaled[i:i + self.sequence_length])
            y.append(data_scaled[i + self.sequence_length])

        return np.array(X), np.array(y)

    def train(
        self,
        traffic_data: np.ndarray,
        validation_split: float = 0.2,
        epochs: int = 50,
        batch_size: int = 32
    ) -> Dict:
        """
        Train LSTM model

        Args:
            traffic_data: 1D array of traffic values
            validation_split: Validation data proportion
            epochs: Training epochs
            batch_size: Batch size

        Returns:
            Training history
        """
        if self.model is None:
            self.build_model()

        X, y = self.prepare_sequences(traffic_data)

        history = self.model.fit(
            X, y,
            validation_split=validation_split,
            epochs=epochs,
            batch_size=batch_size,
            verbose=0
        )

        return history.history

    def predict(self, recent_data: np.ndarray, steps_ahead: int = 1) -> np.ndarray:
        """
        Predict future traffic

        Args:
            recent_data: Recent traffic data (length >= sequence_length)
            steps_ahead: Number of steps to predict

        Returns:
            Predicted values
        """
        if self.model is None:
            raise ValueError("Model not trained yet")

        # Prepare input
        input_seq = recent_data[-self.sequence_length:]
        input_scaled = self.scaler.transform(input_seq.reshape(-1, 1))

        predictions = []

        for _ in range(steps_ahead):
            # Predict next value
            pred_scaled = self.model.predict(
                input_scaled.reshape(1, self.sequence_length, self.features),
                verbose=0
            )

            # Inverse transform
            pred = self.scaler.inverse_transform(pred_scaled)[0, 0]
            predictions.append(pred)

            # Update sequence
            input_scaled = np.vstack([input_scaled[1:], pred_scaled])

        return np.array(predictions)

    def save(self, filepath: str):
        """Save model to file"""
        if self.model is None:
            raise ValueError("No model to save")

        self.model.save(filepath)
        joblib.dump(self.scaler, filepath + '.scaler')

    def load(self, filepath: str):
        """Load model from file"""
        from keras.models import load_model
        self.model = load_model(filepath)
        self.scaler = joblib.load(filepath + '.scaler')


class ProphetTrafficPredictor:
    """Facebook Prophet-based traffic prediction"""

    def __init__(self):
        """Initialize Prophet predictor"""
        if not PROPHET_AVAILABLE:
            raise ImportError("Prophet is required for this predictor")

        self.model = None

    def train(self, df: pd.DataFrame, timestamp_col: str = 'timestamp',
             value_col: str = 'traffic_volume') -> None:
        """
        Train Prophet model

        Args:
            df: DataFrame with timestamp and value columns
            timestamp_col: Name of timestamp column
            value_col: Name of value column
        """
        # Prepare data for Prophet
        prophet_df = pd.DataFrame({
            'ds': df[timestamp_col],
            'y': df[value_col]
        })

        # Initialize and train model
        self.model = Prophet(
            yearly_seasonality=True,
            weekly_seasonality=True,
            daily_seasonality=True,
            changepoint_prior_scale=0.05
        )

        # Add custom seasonalities
        self.model.add_seasonality(
            name='rush_hour',
            period=1,
            fourier_order=5
        )

        self.model.fit(prophet_df)

    def predict(self, periods: int = 96, freq: str = '15min') -> pd.DataFrame:
        """
        Predict future traffic

        Args:
            periods: Number of periods to predict
            freq: Frequency of predictions

        Returns:
            DataFrame with predictions
        """
        if self.model is None:
            raise ValueError("Model not trained yet")

        # Create future dataframe
        future = self.model.make_future_dataframe(periods=periods, freq=freq)

        # Predict
        forecast = self.model.predict(future)

        return forecast[['ds', 'yhat', 'yhat_lower', 'yhat_upper']]

    def save(self, filepath: str):
        """Save model"""
        with open(filepath, 'wb') as f:
            pickle.dump(self.model, f)

    def load(self, filepath: str):
        """Load model"""
        with open(filepath, 'rb') as f:
            self.model = pickle.load(f)


class GradientBoostingTrafficPredictor:
    """Gradient Boosting-based traffic prediction"""

    def __init__(self, n_estimators: int = 100):
        """
        Args:
            n_estimators: Number of boosting stages
        """
        self.model = GradientBoostingRegressor(
            n_estimators=n_estimators,
            learning_rate=0.1,
            max_depth=5,
            random_state=42
        )
        self.scaler = StandardScaler()
        self.feature_columns = None

    def prepare_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Engineer features from traffic data

        Args:
            df: DataFrame with traffic data

        Returns:
            DataFrame with engineered features
        """
        features = df.copy()

        # Time-based features
        if 'timestamp' in features.columns:
            features['hour'] = features['timestamp'].dt.hour
            features['day_of_week'] = features['timestamp'].dt.dayofweek
            features['month'] = features['timestamp'].dt.month
            features['is_weekend'] = (features['day_of_week'] >= 5).astype(int)
            features['is_rush_hour'] = (
                ((features['hour'] >= 7) & (features['hour'] <= 9)) |
                ((features['hour'] >= 17) & (features['hour'] <= 19))
            ).astype(int)

        # Lag features
        if 'traffic_volume' in features.columns:
            for lag in [1, 2, 3, 6, 12, 24]:
                features[f'traffic_lag_{lag}'] = features['traffic_volume'].shift(lag)

            # Rolling statistics
            features['traffic_rolling_mean_6'] = (
                features['traffic_volume'].rolling(window=6).mean()
            )
            features['traffic_rolling_std_6'] = (
                features['traffic_volume'].rolling(window=6).std()
            )

        return features.dropna()

    def train(
        self,
        df: pd.DataFrame,
        target_col: str = 'traffic_volume',
        feature_cols: Optional[List[str]] = None
    ) -> Dict:
        """
        Train Gradient Boosting model

        Args:
            df: DataFrame with features
            target_col: Target column name
            feature_cols: List of feature column names

        Returns:
            Training metrics
        """
        # Prepare features
        df_features = self.prepare_features(df)

        if feature_cols is None:
            # Use all numeric columns except target
            feature_cols = [col for col in df_features.select_dtypes(
                include=[np.number]).columns if col != target_col and col != 'road_id']

        self.feature_columns = feature_cols

        X = df_features[feature_cols].values
        y = df_features[target_col].values

        # Scale features
        X_scaled = self.scaler.fit_transform(X)

        # Split data
        split_idx = int(len(X_scaled) * 0.8)
        X_train, X_test = X_scaled[:split_idx], X_scaled[split_idx:]
        y_train, y_test = y[:split_idx], y[split_idx:]

        # Train model
        self.model.fit(X_train, y_train)

        # Evaluate
        y_pred = self.model.predict(X_test)

        metrics = {
            'mae': mean_absolute_error(y_test, y_pred),
            'rmse': np.sqrt(mean_squared_error(y_test, y_pred)),
            'r2': r2_score(y_test, y_pred)
        }

        return metrics

    def predict(self, features: pd.DataFrame) -> np.ndarray:
        """
        Predict traffic

        Args:
            features: DataFrame with feature columns

        Returns:
            Predicted values
        """
        if self.feature_columns is None:
            raise ValueError("Model not trained yet")

        X = features[self.feature_columns].values
        X_scaled = self.scaler.transform(X)

        return self.model.predict(X_scaled)

    def get_feature_importance(self) -> Dict[str, float]:
        """Get feature importance scores"""
        if self.feature_columns is None:
            raise ValueError("Model not trained yet")

        importance = dict(zip(
            self.feature_columns,
            self.model.feature_importances_
        ))

        return dict(sorted(importance.items(), key=lambda x: x[1], reverse=True))

    def save(self, filepath: str):
        """Save model"""
        joblib.dump({
            'model': self.model,
            'scaler': self.scaler,
            'feature_columns': self.feature_columns
        }, filepath)

    def load(self, filepath: str):
        """Load model"""
        data = joblib.load(filepath)
        self.model = data['model']
        self.scaler = data['scaler']
        self.feature_columns = data['feature_columns']

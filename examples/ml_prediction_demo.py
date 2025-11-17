"""
Machine Learning Prediction Demo
Demonstrates traffic prediction using various ML models
"""

import numpy as np
import pandas as pd
from ml.traffic_predictor import (
    TrafficDataGenerator,
    GradientBoostingTrafficPredictor,
    LSTMTrafficPredictor
)
import matplotlib.pyplot as plt


def main():
    print("=" * 60)
    print("ITS Simulator - ML Prediction Demo")
    print("=" * 60)

    # Generate synthetic traffic data
    print("\n1. Generating historical traffic data...")
    data_gen = TrafficDataGenerator()
    df = data_gen.generate_historical_data(num_days=90, num_roads=5, interval_minutes=15)
    print(f"   Generated {len(df)} data points over 90 days")

    # Filter data for one road
    road_data = df[df['road_id'] == 0].copy()
    print(f"   Focusing on road 0: {len(road_data)} samples")

    # Gradient Boosting Model
    print("\n2. Training Gradient Boosting model...")
    gb_predictor = GradientBoostingTrafficPredictor(n_estimators=100)

    metrics = gb_predictor.train(road_data, target_col='traffic_volume')

    print(f"   Model Performance:")
    print(f"   - MAE:  {metrics['mae']:.2f}")
    print(f"   - RMSE: {metrics['rmse']:.2f}")
    print(f"   - R²:   {metrics['r2']:.3f}")

    print(f"\n   Top 5 Important Features:")
    importance = gb_predictor.get_feature_importance()
    for i, (feature, score) in enumerate(list(importance.items())[:5], 1):
        print(f"   {i}. {feature}: {score:.3f}")

    # Make predictions
    print("\n3. Making predictions...")
    test_data = gb_predictor.prepare_features(road_data.tail(100))

    if gb_predictor.feature_columns:
        predictions = gb_predictor.predict(test_data)

        actual = test_data['traffic_volume'].values
        predicted = predictions

        # Plot results
        plt.figure(figsize=(14, 6))

        plt.subplot(1, 2, 1)
        plt.plot(actual, label='Actual', linewidth=2)
        plt.plot(predicted, label='Predicted', linewidth=2, alpha=0.7)
        plt.title('Traffic Volume Prediction (Gradient Boosting)', fontweight='bold')
        plt.xlabel('Time Step')
        plt.ylabel('Traffic Volume')
        plt.legend()
        plt.grid(True, alpha=0.3)

        plt.subplot(1, 2, 2)
        plt.scatter(actual, predicted, alpha=0.5)
        plt.plot([actual.min(), actual.max()], [actual.min(), actual.max()],
                'r--', linewidth=2, label='Perfect Prediction')
        plt.title('Actual vs Predicted', fontweight='bold')
        plt.xlabel('Actual Traffic Volume')
        plt.ylabel('Predicted Traffic Volume')
        plt.legend()
        plt.grid(True, alpha=0.3)

        plt.tight_layout()
        plt.savefig('outputs/prediction_results.png', dpi=300, bbox_inches='tight')
        print("   Saved prediction plot to outputs/prediction_results.png")

    # LSTM Model (if TensorFlow available)
    print("\n4. Training LSTM model...")
    try:
        lstm_predictor = LSTMTrafficPredictor(sequence_length=12, features=1)

        traffic_values = road_data['traffic_volume'].values

        print("   Building LSTM architecture...")
        lstm_predictor.build_model(units=[64, 32])

        print("   Training model (this may take a while)...")
        history = lstm_predictor.train(
            traffic_values,
            validation_split=0.2,
            epochs=20,
            batch_size=32
        )

        print(f"   Final training loss: {history['loss'][-1]:.4f}")
        print(f"   Final validation loss: {history['val_loss'][-1]:.4f}")

        # Make predictions
        recent_data = traffic_values[-50:-10]
        predictions = lstm_predictor.predict(recent_data, steps_ahead=10)

        print(f"\n   Next 10 predictions: {predictions}")

        # Save model
        lstm_predictor.save('outputs/lstm_model.h5')
        print("   Saved LSTM model to outputs/lstm_model.h5")

    except ImportError:
        print("   TensorFlow not available, skipping LSTM demo")
    except Exception as e:
        print(f"   Error training LSTM: {e}")

    print("\n" + "=" * 60)
    print("ML Prediction demo complete!")
    print("=" * 60)


if __name__ == '__main__':
    import os
    os.makedirs('outputs', exist_ok=True)
    main()

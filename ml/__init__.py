"""Machine learning module for traffic prediction"""
from .traffic_predictor import (
    TrafficDataGenerator,
    LSTMTrafficPredictor,
    ProphetTrafficPredictor,
    GradientBoostingTrafficPredictor
)

__all__ = [
    'TrafficDataGenerator',
    'LSTMTrafficPredictor',
    'ProphetTrafficPredictor',
    'GradientBoostingTrafficPredictor'
]

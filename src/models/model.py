import pandas as pd
from sklearn.model_selection import train_test_split, cross_val_score, GridSearchCV
from sklearn.ensemble import RandomForestClassifier, VotingClassifier, StackingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.neural_network import MLPClassifier
from xgboost import XGBClassifier
from lightgbm import LGBMClassifier
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score
from sklearn.feature_selection import SelectKBest, chi2
from imblearn.over_sampling import SMOTE
import joblib
import numpy as np
import os
import shap
import optuna
from optuna.samplers import TPESampler


def optimize_hyperparameters(X_train, y_train, model_name):
    """
    Optimize hyperparameters using Optuna for better model performance.
    """
    def objective(trial):
        if model_name == "RandomForest":
            params = {
                'n_estimators': trial.suggest_int('n_estimators', 100, 500),
                'max_depth': trial.suggest_int('max_depth', 10, 50),
                'min_samples_split': trial.suggest_int('min_samples_split', 2, 10),
                'min_samples_leaf': trial.suggest_int('min_samples_leaf', 1, 5),
                'random_state': 42
            }
            model = RandomForestClassifier(**params)
        elif model_name == "XGBoost":
            params = {
                'n_estimators': trial.suggest_int('n_estimators', 100, 500),
                'max_depth': trial.suggest_int('max_depth', 3, 10),
                'learning_rate': trial.suggest_float('learning_rate', 0.01, 0.3),
                'subsample': trial.suggest_float('subsample', 0.6, 1.0),
                'colsample_bytree': trial.suggest_float('colsample_bytree', 0.6, 1.0),
                'random_state': 42,
                'use_label_encoder': False,
                'eval_metric': 'mlogloss'
            }
            model = XGBClassifier(**params)
        elif model_name == "LightGBM":
            params = {
                'n_estimators': trial.suggest_int('n_estimators', 100, 500),
                'max_depth': trial.suggest_int('max_depth', -1, 20),
                'learning_rate': trial.suggest_float('learning_rate', 0.01, 0.3),
                'num_leaves': trial.suggest_int('num_leaves', 20, 100),
                'random_state': 42
            }
            model = LGBMClassifier(**params)
        elif model_name == "SVM":
            params = {
                'C': trial.suggest_float('C', 0.1, 10.0),
                'kernel': trial.suggest_categorical('kernel', ['rbf', 'linear', 'poly']),
                'gamma': trial.suggest_categorical('gamma', ['scale', 'auto']),
                'random_state': 42
            }
            model = SVC(**params, probability=True)
        else:
            return 0.0

        scores = cross_val_score(model, X_train, y_train, cv=5, scoring='accuracy')
        return scores.mean()

    study = optuna.create_study(direction='maximize', sampler=TPESampler())
    study.optimize(objective, n_trials=20)
    return study.best_params


def advanced_feature_engineering(X, severity_weights=None):
    """
    Apply advanced feature engineering techniques.
    """
    X_processed = X.copy()

    # Add symptom severity weighting if provided
    if severity_weights is not None:
        for symptom, weight in severity_weights.items():
            if symptom in X_processed.columns:
                X_processed[symptom] = X_processed[symptom] * weight

    # Add symptom combinations (interaction features)
    symptom_cols = X_processed.columns
    interaction_data = {}
    for i in range(len(symptom_cols)):
        for j in range(i+1, len(symptom_cols)):
            col1, col2 = symptom_cols[i], symptom_cols[j]
            interaction_data[f'{col1}_{col2}_interaction'] = X_processed[col1] * X_processed[col2]

    if interaction_data:
        interaction_df = pd.DataFrame(interaction_data)
        X_processed = pd.concat([X_processed, interaction_df], axis=1)

    # Feature selection using chi-squared test
    selector = SelectKBest(chi2, k=min(50, len(X_processed.columns)))
    X_selected = selector.fit_transform(X_processed, pd.Series([0]*len(X_processed)))  # Dummy y for selection

    # Get selected feature names
    selected_features = X_processed.columns[selector.get_support()].tolist()

    return X_selected, selected_features


def train_advanced_models(X, y):
    """
    Train advanced ensemble models with hyperparameter optimization.
    """
    # Encode disease labels
    le = LabelEncoder()
    y_encoded = le.fit_transform(y)

    # Save the label encoder
    os.makedirs("src/models", exist_ok=True)
    joblib.dump(le, "src/models/label_encoder.pkl")

    # Handle class imbalance with SMOTE
    smote = SMOTE(random_state=42)
    X_resampled, y_resampled = smote.fit_resample(X, y_encoded)

    # Split data
    X_train, X_test, y_train, y_test = train_test_split(X_resampled, y_resampled, test_size=0.2, random_state=42)

    # Scale features for neural network and SVM
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)
    joblib.dump(scaler, "src/models/scaler.pkl")

    # Optimize hyperparameters for each model
    print("🔧 Optimizing hyperparameters...")
    rf_params = optimize_hyperparameters(X_train, y_train, "RandomForest")
    xgb_params = optimize_hyperparameters(X_train, y_train, "XGBoost")
    lgbm_params = optimize_hyperparameters(X_train, y_train, "LightGBM")
    svm_params = optimize_hyperparameters(X_train_scaled, y_train, "SVM")

    # Define optimized models
    models = {
        "RandomForest": RandomForestClassifier(**rf_params),
        "XGBoost": XGBClassifier(**xgb_params),
        "LightGBM": LGBMClassifier(**lgbm_params),
        "SVM": SVC(**svm_params),
        "NeuralNetwork": MLPClassifier(hidden_layer_sizes=(100, 50), max_iter=1000, random_state=42),
        "LogisticRegression": LogisticRegression(max_iter=1000, random_state=42)
    }

    # Train individual models and evaluate
    trained_models = {}
    model_scores = {}

    for name, model in models.items():
        print(f"🚀 Training {name}...")
        if name in ["SVM", "NeuralNetwork"]:
            model.fit(X_train_scaled, y_train)
        else:
            model.fit(X_train, y_train)

        # Evaluate on test set
        if name in ["SVM", "NeuralNetwork"]:
            y_pred = model.predict(X_test_scaled)
            y_proba = model.predict_proba(X_test_scaled)
        else:
            y_pred = model.predict(X_test)
            y_proba = model.predict_proba(X_test)

        accuracy = accuracy_score(y_test, y_pred)
        precision = precision_score(y_test, y_pred, average='weighted')
        recall = recall_score(y_test, y_pred, average='weighted')
        f1 = f1_score(y_test, y_pred, average='weighted')

        model_scores[name] = {
            'accuracy': accuracy,
            'precision': precision,
            'recall': recall,
            'f1': f1
        }

        trained_models[name] = model
        joblib.dump(model, f"src/models/{name}.pkl")
        print(f"✅ {name} trained — Accuracy: {accuracy:.4f}, F1: {f1:.4f}")
    # Create weighted voting ensemble
    estimators = [(name, model) for name, model in trained_models.items()]
    weights = [score['f1'] for score in model_scores.values()]  # Weight by F1 score

    voting_clf = VotingClassifier(estimators=estimators, voting='soft', weights=weights)
    voting_clf.fit(X_train, y_train)
    joblib.dump(voting_clf, "src/models/Ensemble_Voting.pkl")

    # Create stacking ensemble
    base_estimators = [(name, model) for name, model in list(trained_models.items())[:-1]]  # Exclude NN for stacking
    stacking_clf = StackingClassifier(
        estimators=base_estimators,
        final_estimator=LogisticRegression(random_state=42),
        cv=5
    )
    stacking_clf.fit(X_train, y_train)
    joblib.dump(stacking_clf, "src/models/Ensemble_Stacking.pkl")

    return trained_models, model_scores, voting_clf, stacking_clf


def load_advanced_models():
    """
    Load all trained models including ensembles.
    """
    model_names = ["RandomForest", "XGBoost", "LightGBM", "SVM", "NeuralNetwork",
                   "LogisticRegression", "Ensemble_Voting", "Ensemble_Stacking"]

    models = {}
    for name in model_names:
        path = f"src/models/{name}.pkl"
        if os.path.exists(path):
            models[name] = joblib.load(path)

    return models


def advanced_ensemble_predict(models, input_data, all_diseases, severity_weights=None, return_all=False):
    """
    Make predictions using advanced ensemble methods with severity weighting.
    """
    # Load label encoder
    le = joblib.load("src/models/label_encoder.pkl")

    # Apply feature engineering to input data
    if severity_weights:
        input_processed, _ = advanced_feature_engineering(pd.DataFrame([input_data], columns=all_diseases), severity_weights)
    else:
        input_processed = np.array(input_data).reshape(1, -1)

    # Load scaler for models that need it
    scaler = joblib.load("src/models/scaler.pkl") if os.path.exists("src/models/scaler.pkl") else None

    # Get predictions from all models
    predictions = {}
    probabilities = {}

    for name, model in models.items():
        try:
            if name in ["SVM", "NeuralNetwork"] and scaler:
                input_scaled = scaler.transform(input_processed)
                pred = model.predict(input_scaled)
                prob = model.predict_proba(input_scaled)
            else:
                pred = model.predict(input_processed)
                prob = model.predict_proba(input_processed)

            predictions[name] = le.inverse_transform(pred)[0]
            probabilities[name] = prob[0]
        except Exception as e:
            print(f"Warning: Could not get prediction from {name}: {e}")
            continue

    # Ensemble prediction using weighted voting
    if 'Ensemble_Voting' in models:
        ensemble_pred = models['Ensemble_Voting'].predict(input_processed)
        ensemble_prob = models['Ensemble_Voting'].predict_proba(input_processed)
        final_prediction = le.inverse_transform(ensemble_pred)[0]
        final_probabilities = ensemble_prob[0]
    else:
        # Fallback to majority voting
        if predictions:
            pred_counts = pd.Series(list(predictions.values())).value_counts()
            final_prediction = pred_counts.index[0]

            # Average probabilities
            prob_df = pd.DataFrame(probabilities)
            final_probabilities = prob_df.mean(axis=1).values
        else:
            # If no predictions available, return default values
            final_prediction = "Unknown"
            final_probabilities = np.array([0.0])

    decoded_diseases = le.inverse_transform(np.arange(len(le.classes_)))

    if return_all:
        # Return predictions from all models
        return predictions, probabilities
    else:
        return final_probabilities, final_prediction


def explain_prediction_advanced(models, input_data, feature_names, severity_weights=None):
    """
    Provide advanced SHAP-based explanation with severity consideration.
    """
    try:
        # Use RandomForest for explanation (most interpretable)
        rf_model = models.get('RandomForest')
        if rf_model is None:
            return [("Model not available for explanation", "RandomForest model required")]

        # Apply feature engineering
        if severity_weights:
            input_df = pd.DataFrame([input_data], columns=feature_names)
            input_processed, selected_features = advanced_feature_engineering(input_df, severity_weights)
        else:
            input_processed = np.array(input_data).reshape(1, -1)
            selected_features = feature_names

        explainer = shap.TreeExplainer(rf_model)
        shap_values = explainer.shap_values(input_processed)

        # Get feature importance
        if isinstance(shap_values, list):
            shap_values = shap_values[0]

        feature_importance = dict(zip(selected_features, shap_values[0]))
        top_features = sorted(feature_importance.items(), key=lambda x: abs(x[1]), reverse=True)[:10]

        return top_features
    except Exception as e:
        return [("Error in explanation", str(e))]


def get_model_performance_summary(model_scores):
    """
    Generate a summary of model performance metrics.
    """
    summary = {}
    for model_name, scores in model_scores.items():
        summary[model_name] = {
            'Accuracy': ".4f",
            'Precision': ".4f",
            'Recall': ".4f",
            'F1-Score': ".4f"
        }
    return summary

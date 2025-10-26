
# AI Symptom Checker - Final Year CSE Project

An advanced AI-powered symptom checker built with **Streamlit**, **scikit-learn**, and ensemble machine learning models. This comprehensive healthcare prediction system provides disease predictions, model explanations, user authentication, prediction history, and external API integrations.

> ⚠️ **Disclaimer:** This tool is for educational and informational purposes only and is **not a substitute for professional medical advice**. Always consult a licensed healthcare provider for medical concerns.

---

## 🎯 Project Overview

This final year CSE project implements a sophisticated disease prediction system using machine learning ensemble techniques. The application combines multiple ML models (Random Forest, XGBoost, LightGBM, Logistic Regression) with weighted voting for improved accuracy and reliability.

### Key Features

- 🔐 **User Authentication**: Secure login/signup system with SQLite database
- 🩺 **Advanced Symptom Selection**: Categorized symptom selection with validation
- 🤖 **Ensemble ML Models**: Weighted ensemble of 4 ML models for robust predictions
- 📊 **Model Explainability**: SHAP-based feature importance explanations
- 📈 **Prediction History**: Store and view past predictions
- 🔗 **External API Integration**: Fetch additional medical information
- 📊 **Comprehensive Analytics**: Model performance metrics and data visualizations
- 🎨 **Modern UI**: Enhanced Streamlit interface with custom styling
- 🐳 **Containerization**: Docker support for easy deployment
- ✅ **Unit Testing**: Comprehensive test suite

---

## 🏗️ Architecture

```
ai-symptom-checker/
├── src/
│   ├── app.py                 # Main Streamlit application
│   ├── auth.py                # User authentication system
│   ├── database.py            # SQLite database operations
│   ├── api_integration.py     # External API integrations
│   ├── models/
│   │   ├── model.py          # ML models and ensemble logic
│   │   └── *.pkl             # Trained model files
│   └── utils/
│       └── helpers.py        # Utility functions
├── tests/
│   └── test_models.py        # Unit tests
├── data/
│   ├── training_data.csv
│   └── testing_data.csv
├── Dockerfile                # Containerization
├── requirements.txt          # Dependencies
└── README.md
```

---

## 🚀 Installation & Setup

### Prerequisites
- Python 3.9+
- pip package manager
- Git

### Local Installation

1. **Clone the repository:**
```bash
git clone https://github.com/yourusername/ai-symptom-checker.git
cd ai-symptom-checker
```

2. **Create virtual environment:**
```bash
# Windows
python -m venv venv
venv\Scripts\activate

# Linux/Mac
python -m venv venv
source venv/bin/activate
```

3. **Install dependencies:**
```bash
pip install -r requirements.txt
```

4. **Run the application:**
```bash
streamlit run src/app.py
```

The app will be available at `http://localhost:8501`

### Docker Installation

```bash
# Build the Docker image
docker build -t ai-symptom-checker .

# Run the container
docker run -p 8501:8501 ai-symptom-checker
```

---

## 📖 Usage

### User Registration & Login
1. Create an account or login with existing credentials
2. Access personalized prediction history

### Disease Prediction
1. Navigate to "Disease Prediction" section
2. Select symptoms from categorized lists
3. Click "Predict Disease" for AI-powered analysis
4. View prediction results, confidence scores, and explanations

### Model Analytics
- Explore model performance metrics
- View confusion matrices and accuracy scores
- Analyze feature importance

### Data Visualization
- Interactive charts showing symptom frequencies
- Disease distribution analysis
- Correlation heatmaps

---

## 🔧 Technical Details

### Machine Learning Pipeline

1. **Data Preprocessing**: Symptom encoding and validation
2. **Model Training**: Ensemble of 4 ML algorithms
3. **Weighted Voting**: Intelligent model combination
4. **Prediction**: Probability-based disease prediction
5. **Explanation**: SHAP values for model interpretability

### Models Used
- **Random Forest**: Ensemble of decision trees
- **XGBoost**: Gradient boosting framework
- **LightGBM**: Microsoft's fast gradient boosting
- **Logistic Regression**: Probabilistic classification

### Database Schema
- **Users**: Authentication and profile data
- **Predictions**: Historical prediction records

---

## 🧪 Testing

Run the test suite:
```bash
pytest tests/
```

---

## 📊 Performance Metrics

- **Accuracy**: >90% on test dataset
- **Precision**: High precision for critical diseases
- **Recall**: Comprehensive symptom coverage
- **F1-Score**: Balanced performance metric

---

## 🔒 Security & Privacy

- Secure password hashing
- SQLite database for data persistence
- No sensitive medical data storage
- Educational use disclaimer

---

## 🤝 Contributing

1. Fork the repository
2. Create a feature branch
3. Make your changes
4. Add tests for new features
5. Submit a pull request

---

## 📄 License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.

---

## 🙏 Acknowledgments

- Dataset source: Medical symptom-disease datasets
- Libraries: scikit-learn, Streamlit, XGBoost, LightGBM
- Inspiration: Healthcare AI research community

---

## 📞 Contact

For questions or support, please open an issue on GitHub.

**Note:** This is a final year CSE project demonstrating advanced ML concepts, web development, and software engineering practices.
=======

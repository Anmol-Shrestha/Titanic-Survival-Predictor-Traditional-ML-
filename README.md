# 🚢 Titanic Survival Predictor

**Predict Titanic passenger survival with machine learning - runs anywhere with Docker!**

A complete, containerized ML web application that demonstrates end-to-end data science, from model training to production deployment. Built with scikit-learn, Streamlit, and Docker for seamless cross-platform execution.

## ✨ Quick Start (Docker - Recommended)

**Run the app instantly on any machine with Docker:**

```bash
docker run -p 8501:8501 anmol213/titanic-app:latest
```

Then open: **http://localhost:8501**

*No Python installation, no dependencies, no setup required!* 🐳

## 🎯 What This App Does

Enter passenger details (age, class, gender, etc.) and get:
- **Survival prediction** with confidence percentage
- **Interactive visualizations** of the ML model's insights
- **Real-time probability charts** showing survival odds

Perfect for exploring historical ML datasets or demonstrating predictive modeling!

## 🚀 Features

- **User-Friendly Interface**: Clean Streamlit web app with dark theme
- **Pre-Trained ML Model**: Random Forest classifier (82% accuracy)
- **Rich Visualizations**: EDA charts, feature importance, confusion matrix
- **Containerized Deployment**: Runs identically on Windows/Mac/Linux
- **Zero Configuration**: Everything included - just run the container

## 📊 Model Performance

| Metric | Score |
|--------|-------|
| Accuracy | 82% |
| F1-Score | 78% |
| Cross-Validation | 81% |

## 🛠️ Technical Skills Demonstrated

This project showcases expertise in:

- **Machine Learning Pipeline**: Data preprocessing, feature engineering, model training
- **Web Application Prototype**: Interactive UI with Streamlit
- **Containerization & DevOps**: Docker for portable, scalable deployments
- **MLOps Best Practices**: Model serialization, pipeline orchestration
- **Cross-Platform Distribution**: Applications that run anywhere, not just source code

## 🔧 Alternative: Run Locally (For Developers)

If you want to modify the code or run without Docker:

### Prerequisites
- Python 3.11+
- pip

### Setup
```bash
# Install exact dependency versions (generated with pip freeze for reproducibility)
pip install -r requirements.txt

# Train the model (optional - pre-trained model included in Docker)
python train.py

# Run the app
streamlit run app.py
```

*Note: The `requirements.txt` file contains exact package versions from `pip freeze` to ensure consistent environments across different machines.*

## 📁 Project Structure

```
├── app.py                 # Streamlit web application
├── train.py               # ML training pipeline
├── requirements.txt       # Python dependencies
├── Dockerfile            # Container definition
├── docker-compose.yml    # Orchestration config
├── output/               # Pre-trained model & charts
└── README.md
```

## 🏗️ Architecture

**ML Pipeline:**
```
Raw Data → Preprocessing → Feature Engineering → Random Forest → Predictions
```

**Deployment:**
```
Source Code → Docker Build → Container Image → Run Anywhere
```

## 📈 Technologies Used

- **ML Framework**: scikit-learn (pipelines, preprocessing, models)
- **Web Framework**: Streamlit (interactive UI)
- **Containerization**: Docker (portable deployment)
- **Data Visualization**: Matplotlib, Seaborn
- **Model Serialization**: Joblib

## 🎓 Learning Outcomes

This project demonstrates:
- Building production-ready ML applications
- Containerizing applications for distribution
- Creating user-friendly data science tools
- Implementing MLOps practices for model deployment

---

**Built with by Anmol Shrestha** | *Showcasing ML engineering and DevOps skills*

*Ready to run on your machine?* `docker run -p 8501:8501 anmol213/titanic-app:latest`
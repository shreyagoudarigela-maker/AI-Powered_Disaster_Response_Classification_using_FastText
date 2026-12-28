# AI-Powered Disaster Response Classification using FastText

**FastText Word Embeddings + Optimized Artificial Neural Network**

## Project Description

This project is an AI-powered Disaster Response Classification system that uses Natural Language Processing (NLP), FastText word embeddings, and an optimized Artificial Neural Network (ANN) to classify disaster-related social media messages into 10 humanitarian response categories.

The application helps identify important disaster-related information such as urgent needs, infrastructure damage, injured people, rescue efforts, and evacuation information.

## Live Demo

https://ai-powereddisasterresponseclassificationusingfasttext-ann.streamlit.app/

## Project Objective

- Classify disaster-related tweets into 10 humanitarian categories.
- Generate meaningful sentence representations using FastText word embeddings.
- Train and optimize an Artificial Neural Network using Optuna.
- Support individual and bulk text predictions.
- Provide model performance analytics through a Streamlit application.

## Technologies Used

- Python
- Natural Language Processing (NLP)
- FastText
- Gensim
- Artificial Neural Network (ANN)
- TensorFlow / Keras
- Optuna
- Scikit-learn
- Pandas
- NumPy
- Matplotlib
- Seaborn
- Streamlit
- Git and GitHub

## Application Screenshots

### Home Page
![Home Page1](screenshots/fast_text_home1.png)
![Home Page2](screenshots/fast_text_home2.png)

### Single Prediction
![Single Prediction1](screenshots/fast_text_single_pred1.png)
![Single Prediction2](screenshots/fast_text_single_pred2.png)

### Bulk Prediction
![Bulk Prediction1](screenshots/fast_text_bulk_pred1.png)
![Bulk Prediction2](screenshots/fast_text_bulk_pred2.png)
![Bulk Prediction3](screenshots/fast_text_bulk_pred3.png)

### Model Analytics
![Model Analytics1](screenshots/model_performance1.png)
![Model Analytics2](screenshots/model_analysis2.png)
![Model Analytics3](screenshots/model_analysis3.png)

## Machine Learning and Deep Learning Models

The project uses the following techniques:

- FastText Skip-gram for learning word embeddings.
- Mean pooling for sentence-level representation.
- StandardScaler for feature standardization.
- Optimized Artificial Neural Network for multiclass classification.
- Optuna for hyperparameter optimization.

## Dataset

**Dataset:** QCRI HumAID Dataset

The dataset contains disaster-related social media messages classified into humanitarian information categories.

| Dataset Split | Number of Records |
|---|---:|
| Training | 53,531 |
| Validation | 7,793 |
| Testing | 15,160 |
| **Total** | **76,484** |

### Target Categories

The dataset contains 10 humanitarian response categories:

1. Caution and Advice
2. Displaced People and Evacuations
3. Infrastructure and Utility Damage
4. Injured or Dead People
5. Missing or Found People
6. Not Humanitarian
7. Other Relevant Information
8. Requests or Urgent Needs
9. Rescue, Volunteering or Donation Effort
10. Sympathy and Support

## Exploratory Data Analysis (EDA)

Exploratory Data Analysis was performed to understand the dataset.

- Dataset distribution analysis.
- Class distribution visualization.
- Text length analysis.
- Category frequency analysis.
- Identification of class imbalance.

## Data Preprocessing

Text preprocessing was performed to improve the quality of input messages.

The preprocessing steps include:

- HTML entity decoding.
- Converting text to lowercase.
- Expanding contractions.
- Removing URLs.
- Handling user mentions.
- Processing retweet indicators.
- Removing hashtag symbols while retaining words.
- Removing unnecessary special characters.
- Removing extra whitespace.
- Tokenizing text.

## Feature Engineering and Feature Extraction

FastText was used to convert text into numerical representations.

### FastText Configuration

| Parameter | Value |
|---|---|
| Architecture | Skip-gram |
| Vector Size | 100 |
| Window Size | 5 |
| Minimum Word Count | 2 |
| Epochs | 20 |
| Random Seed | 42 |

### Sentence Embedding Generation

- Word embeddings were generated using the trained FastText model.
- Mean pooling was applied to generate sentence-level embeddings.
- Each sentence was represented using a 100-dimensional vector.
- StandardScaler was fitted on training data and applied to validation and testing data.

## Overall Project Workflow

1. Dataset loading.
2. Exploratory Data Analysis.
3. Text preprocessing.
4. FastText Skip-gram training.
5. Sentence embedding generation.
6. Feature standardization.
7. ANN model development.
8. Hyperparameter optimization using Optuna.
9. Model evaluation.
10. Streamlit deployment.

## Model Training

An Artificial Neural Network was developed using TensorFlow and Keras.

The model uses:

- Input layer with 100-dimensional sentence embeddings.
- Fully connected Dense layers.
- ReLU activation.
- Dropout regularization.
- Adam optimizer.
- Softmax output layer for 10-class classification.

## Hyperparameter Tuning

Optuna was used to optimize the ANN model.

The optimization process explored:

- Number of neurons.
- Hidden layer configuration.
- Dropout rate.
- Learning rate.
- Batch size.

The best-performing configuration was selected based on validation performance.

## Final Model Performance

The optimized FastText + ANN model achieved the following test results:

| Evaluation Metric | Score |
|---|---:|
| Test Accuracy | **73.28%** |
| Test Macro F1 | **69.07%** |
| Test Weighted F1 | **72.46%** |

## Streamlit Deployment

The trained model was integrated into a Streamlit application.

The application provides an interactive interface for disaster response classification.

## How to Run the Project

### 1. Clone the Repository

```bash
git clone https://github.com/shreyagoudarigela-maker/AI-Powered_Disaster_Response_Classification_using_FastText.git
```

### 2. Navigate to the Project Folder

```bash
cd AI-Powered_Disaster_Response_Classification_using_FastText
```

### 3. Create a Virtual Environment

```bash
python -m venv venv
```

### 4. Activate the Environment

Windows:

```bash
venv\Scripts\activate
```

### 5. Install Dependencies

```bash
pip install -r requirements.txt
```

### 6. Run the Application

```bash
streamlit run app.py
```

## Project Structure

```text
AI-Powered_Disaster_Response_Classification_using_FastText/
│
├── app.py
├── prediction.py
├── requirements.txt
├── test_models.py
├── test_prediction.py
├── .gitignore
├── .gitattributes
├── README.md
│
├── fasttext_ann_artifacts/
│   ├── fasttext_model.model
│   ├── fasttext_model.model.wv.vectors_ngrams.npy
│   ├── optuna_ann_model.keras
│   ├── scaler.pkl
│   └── label_encoder.pkl
│
└── screenshots/
    ├── home.png
    ├── single_prediction.png
    ├── bulk_prediction.png
    └── model_analytics.png
```

## Prediction Workflow

1. User enters a disaster-related message.
2. The input text is preprocessed.
3. FastText generates word embeddings.
4. Mean pooling generates a sentence embedding.
5. StandardScaler transforms the embedding.
6. The optimized ANN predicts the category.
7. The application displays the predicted category and confidence score.

## Key Features

- FastText Skip-gram word embeddings.
- 100-dimensional sentence representations.
- Optimized ANN classification.
- Optuna hyperparameter tuning.
- Single text prediction.
- Bulk CSV prediction.
- Model performance analytics.
- Interactive Streamlit interface.

## Project Information

**Project Title:** AI-Powered Disaster Response Classification using FastText

**Domain:** Natural Language Processing and Deep Learning

**Model:** FastText + Optimized ANN

**Framework:** TensorFlow / Keras

**Deployment:** Streamlit

## Future Improvements

- Experiment with transformer-based embeddings.
- Improve classification performance for minority categories.
- Add multilingual disaster message classification.
- Integrate real-time disaster information sources.
- Explore advanced deep learning architectures.

## Conclusion

This project demonstrates how FastText word embeddings and an optimized Artificial Neural Network can be combined to classify disaster-related social media messages into humanitarian response categories.

The Streamlit application provides an interactive solution for individual and bulk predictions, making the classification process accessible and easy to use.

## Author

**Shreya**

B.Tech – Computer Science and Engineering

Interested in Data Science, Artificial Intelligence, Machine Learning, NLP and Generative AI.

GitHub: https://github.com/shreyagoudarigela-maker/AI-Powered_Disaster_Response_Classification_using_FastText

Linkedin: https://lnkd.in/p/dnGfukpH

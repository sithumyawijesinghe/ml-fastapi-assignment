# Iris Classification with FastAPI

## Problem Description
This project deploys a machine learning model (Logistic Regression) trained on the Iris dataset.  
The API predicts the iris flower species (`setosa`, `versicolor`, or `virginica`) based on 4 input features.

## Model Choice
- **Dataset**: Built-in `sklearn` iris dataset  
- **Model**: Logistic Regression (simple, interpretable, good for classification)  
- **Accuracy**: ~95% on test data  

## API Endpoints
- `GET /` → Health check  
- `POST /predict` → Predict iris species  
- `GET /model-info` → Model metadata  

## Example Usage
### Request
```json
POST /predict
{
  "sepal_length": 5.1,
  "sepal_width": 3.5,
  "petal_length": 1.4,
  "petal_width": 0.2
}

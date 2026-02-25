# Regularization Techniques

This repository contains a Jupyter Notebook focused on implementing and comparing various **regularization techniques** to combat **overfitting** in deep learning models. 

## Project Overview

The project uses the **IMDB dataset**, which consists of 50,000 highly polarized movie reviews (split into 25,000 for training and 25,000 for testing). The primary goal is to perform binary classification (positive vs. negative reviews) while ensuring the model generalizes well to unseen data.

## Key Concepts & Techniques

The notebook demonstrates several strategies to improve model performance and prevent overfitting:

* **L1 Regularization (Lasso):** Adds a penalty proportional to the absolute value of the magnitude of coefficients. It can shrink some coefficients to zero, effectively performing feature selection.
* **L2 Regularization (Ridge):** Adds a penalty proportional to the square of the magnitude of coefficients. It helps keep weights small and reduces model complexity.
* **Dropout:** A technique where randomly selected neurons are ignored during training, preventing neurons from co-adapting too much.
* **Early Stopping:** A method to stop training as soon as the validation loss starts to increase, preventing the model from learning noise in the training set.

## Dataset Details

- **Source:** Keras IMDB dataset.
- **Input:** 10,000 most frequent words (multi-hot encoded).
- **Target:** Binary (0 for negative, 1 for positive).

## Implementation

The notebook follows these steps:
1.  **Data Preprocessing:** Converting text sequences into multi-hot encoded vectors.
2.  **Model Building:** Creating a baseline model and comparing it with versions using L1, L2, and Dropout.
3.  **Training & Evaluation:** Training the models and plotting training vs. validation loss/accuracy to identify overfitting.
4.  **Results:** Observing how regularization helps the validation loss stay lower for more epochs compared to a non-regularized model.

## Requirements

To run this notebook, you will need the following libraries:
- `tensorflow` / `keras`
- `numpy`
- `matplotlib`

## How to Use

1. Clone this repository.
2. Ensure you have the required dependencies installed.
3. Open `regularization.ipynb` in Jupyter Notebook or Google Colab.
4. Run all cells to see the comparison between different models.

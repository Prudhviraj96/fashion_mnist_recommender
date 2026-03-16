# Fashion MNIST Recommender

A Streamlit app that classifies Fashion-MNIST images and provides outfit recommendations based on the predicted class.

## Features
- Upload an image and get a predicted Fashion-MNIST category
- Style recommendations: category, age group, occasions, and tips
- Clean, modern Streamlit UI

## Project Structure
- `main.py` – Streamlit app
- `trained_model/` – saved TensorFlow model
- `testing_img/` – sample images for testing
- `config.toml` – Streamlit configuration

## Setup
```bash
pip install -r requirements.txt
```

## Run
```bash
streamlit run main.py
```

## Notes
- `credentials.toml` is excluded from git.

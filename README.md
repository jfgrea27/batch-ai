# Batch AI

Batch AI builds reproducible ML training workflows. This project is mainly here for learning Airflow.


## Architecture

TODO add diagram when stable

## Pipelines

### Coffee Sales

The coffee sales dataset, taken from [Kaggle](https://www.kaggle.com/datasets/anassarfraz13/coffee-sales-dataset/data) includes transactions on coffee.

The `coffee_train` pipeline fits a regression using Multi-Layer Perceptron on the dataset. 


# TODO

- Add hyperparameter sweeps - comment on which one is the best for NN
- Tell why you chose this kind of model architecture in blog post. 
- Model artifact
- MLFlow/Weights&Biases to track experiments
- Automate pipeline
- Add visualizations of the data/database.
- Deploy to k8s.
- Write a blog post with deploying to production, why chose technologies I did, etc. 
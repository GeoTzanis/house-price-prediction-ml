# House Price Prediction (ML)

A simple, **entry-level project** in machine learning that predicts California house prices with linear regression. I built it to practise the basic ML workflow, so it is not meant for real-world price estimates.

Originally worked on in November 2026, uploaded in January 2027.

## Dataset
The **California Housing** dataset from scikit-learn, based on the 1990 US census. It has 8 numeric features, and the target is the median house value in units of $100,000.

## Steps
1. Load and inspect the data
2. Split it into training (80%) and test (20%) sets
3. Scale the features with `StandardScaler`
4. Train a `LinearRegression` model
5. Evaluate it and plot actual vs predicted values

## Results
- **Mean Absolute Error (MAE):** **about 0.53**, or roughly **$53,000**.

## Limitations
- House values in the dataset are capped at about $500,000.
- The data is from 1990 and does not reflect current prices.
- A linear model cannot capture more complex patterns in the data.


<img width="641" height="483" alt="image" src="https://github.com/user-attachments/assets/3133be63-f11d-45c2-a551-d276ffb278dc" />


The model follows the general trend but tends to underestimate expensive houses. The vertical line at 5.0 comes from the dataset's price cap.

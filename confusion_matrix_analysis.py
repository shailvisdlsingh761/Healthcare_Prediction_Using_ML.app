import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import SVC
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, confusion_matrix, precision_score, recall_score, f1_score
import pickle
import os
import matplotlib.pyplot as plt
import seaborn as sns

# Paths for dataset
feature_files = {
    "Diabetes": "Datasets\diabetes_data.csv",
    "Heart Disease": "Datasets\heart_disease_data.csv",
    "Lung Cancer": "Datasets\preprocessed_lungs_data.csv",
    "Thyroid": "Datasets\preprocessed_hypothyroid.csv",
    "Parkinson's" : "Datasets\parkinson_data.csv",
}

# Function to load the data
def load_data(disease):
    file_path = feature_files.get(disease)
    if os.path.exists(file_path):
        df = pd.read_csv(file_path)
        return df
    else:
        raise FileNotFoundError(f"Dataset for {disease} not found!")

# Function to train and evaluate models
def train_and_evaluate_models(df, target_column):
    if target_column not in df.columns:
        raise KeyError(f"Target column '{target_column}' not found in the dataset!")
    
    X = df.drop(columns=[target_column])  # Features
    y = df[target_column]  # Target variable

    # Scale the data
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    # Split the data into training and testing sets
    X_train, X_test, y_train, y_test = train_test_split(X_scaled, y, test_size=0.2, random_state=42)

    # Initialize the models
    models = {
        "Logistic Regression": LogisticRegression(max_iter=1000),
        "Decision Tree": DecisionTreeClassifier(),
        "Random Forest": RandomForestClassifier(),
        "K Neighbors": KNeighborsClassifier(),
        "SVC": SVC()
    }

    # Dictionary to store accuracies of the models
    accuracies = {}

    # Train and evaluate each model
    for model_name, model in models.items():
        model.fit(X_train, y_train)
        y_pred = model.predict(X_test)
        accuracy = accuracy_score(y_test, y_pred)
        accuracies[model_name] = accuracy

    return accuracies, models, X_test, y_test, models

# Function to create necessary directories (output and trained_models)
def create_output_and_models_folders():
    output_dir = "output"
    models_dir = "backup"
    
    if not os.path.exists(output_dir):
        os.makedirs(output_dir)
    if not os.path.exists(models_dir):
        os.makedirs(models_dir)

    return output_dir, models_dir

# Function to save the best model
def save_best_model(accuracies, models, best_model_path):
    best_model_name = max(accuracies, key=accuracies.get)  # Get the model with the highest accuracy
    best_model = models[best_model_name]
    print(f"Saving the best model: {best_model_name} with accuracy: {accuracies[best_model_name]:.4f}")
    
    with open(best_model_path, 'wb') as f:
        pickle.dump(best_model, f)

# Function to load the best model for later use
def load_best_model(best_model_path):
    with open(best_model_path, 'rb') as f:
        best_model = pickle.load(f)
    return best_model

#function to plot the graph
import matplotlib.pyplot as plt
import numpy as np

def save_accuracy_comparison(accuracies, disease, output_dir):
    model_names = list(accuracies.keys())
    accuracy_values = list(accuracies.values())

    # Darker shades for each bar
    colors = ['#1e3a5f', '#2f4c6a', '#3f5e7d', '#2c6b3e', '#4a7b4f']  # Different shades of blue and green
    
    # Create the figure and set the background color
    fig, ax = plt.subplots(figsize=(10, 6))
    
    # Set figure background color
    fig.patch.set_facecolor('#f7f7f7')  # Set light grey background color for figure

    # Plot the bars with the desired colors
    bars = ax.bar(model_names, [acc * 100 for acc in accuracy_values], color=colors)

    # Display accuracy value on top of the bars in percentage format
    for bar in bars:
        yval = bar.get_height()
        accuracy_percentage = f'{yval:.2f}%'
        
        # If accuracy is greater than 90%, place the label on the bar itself
        if yval > 92:
            ax.text(bar.get_x() + bar.get_width() / 2, yval - 5, accuracy_percentage, ha='center', va='center', fontsize=12, color='white')
        else:
            # For accuracy <= 90%, label is just above the bar
            ax.text(bar.get_x() + bar.get_width() / 2, yval + 0.5, accuracy_percentage, ha='center', va='bottom', fontsize=12, color='black')

    # Set labels, title, and y-limits
    ax.set_xlabel('Model')
    ax.set_ylabel('Accuracy (%)')
    ax.set_title(f'Accuracy Comparison for {disease}')
    ax.set_ylim([0, 100])  # Keep the scale from 0 to 100 on the y-axis

    plt.xticks(rotation=45)
    # Customizing y-ticks to show percentages (0, 10, ..., 100)
    plt.yticks(np.arange(0, 101, 10))
    
    # Add gridlines and minor adjustments for better clarity
    ax.get_yaxis().grid(True, linestyle='--', alpha=0.8)  # Force the grid on the y-axis
    
    # Ensure the grid appears, even for all kinds of graphs
    plt.gca().get_yaxis().grid(True)  # Explicitly enable y-axis gridlines

    # Set axes background color
    ax.set_facecolor('white')  # White background for the axes (plot area)
    
    # Set consistent border color for the axes
    ax.spines['top'].set_color('black')
    ax.spines['right'].set_color('black')
    ax.spines['left'].set_color('black')
    ax.spines['bottom'].set_color('black')

    # Save the plot as a PNG image
    plt.tight_layout()
    plt.savefig(f"{output_dir}/accuracy_comparison_{disease.replace(' ', '_').lower()}.png")
    plt.close()


# Function to plot confusion matrix and save it as an image
def save_confusion_matrix(y_test, y_pred, disease, output_dir):
    cm = confusion_matrix(y_test, y_pred)
    
    # Plot confusion matrix with more colors and heatmap on the left side
    plt.figure(figsize=(7, 5))
    sns.set(font_scale=1.2)
    ax = sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", cbar=True, annot_kws={"size": 16}, linewidths=0.5, square=True)
    ax.set_title(f'Confusion Matrix for {disease}', fontsize=16)
    ax.set_xlabel('Predicted', fontsize=14)
    ax.set_ylabel('Actual', fontsize=14)

    # Display gridlines for better readability
    ax.grid(True, linestyle='--', alpha=0.7)

    # Save the confusion matrix plot as a PNG image
    plt.tight_layout()
    plt.savefig(f"{output_dir}/confusion_matrix_{disease.replace(' ', '_').lower()}.png")
    plt.close()

    # Print confusion matrix analysis
    print(f"\nConfusion Matrix for {disease}:\n{cm}")
    print("\nConfusion Matrix Analysis:")

    # Extract TP, FP, TN, FN
    tn, fp, fn, tp = cm.ravel()
    
    # Calculate precision, recall, specificity, f1-score, accuracy
    precision = precision_score(y_test, y_pred)
    recall = recall_score(y_test, y_pred)
    specificity = tn / (tn + fp) if (tn + fp) > 0 else 0  # Avoid division by zero
    f1 = f1_score(y_test, y_pred)
    accuracy = (tp + tn) / (tp + tn + fp + fn)

    # Potential issues based on threshold of 0.6
    flag = 0
    if precision < 0.6:
        print(f"Potential Issue: Low precision (below 0.6), model may produce too many false positives.")
        flag = 1
    if recall < 0.6:
        print(f"Potential Issue: Low recall (below 0.6), model misses many true positives.")
        flag = 1
    if specificity < 0.6:
        print(f"Potential Issue: Low specificity (below 0.6), model may produce too many false positives.")
        flag = 1
    if f1 < 0.6:
        print(f"Potential Issue: Low F1-Score (below 0.6), model has poor balance between precision and recall.")
        flag = 1
    if accuracy < 0.6:
        print(f"Potential Issue: Low accuracy (below 0.6), model may underperform or suffer from class imbalance.")
        flag = 1
    if flag == 0:
        print("No issue found.")

# Main logic for training and comparing models for a given disease
def train_and_save_best_model_for_disease(disease, target_column="Outcome"):
    try:
        df = load_data(disease)
        print(f"\nTraining models for {disease}...\n")
        
        output_dir, models_dir = create_output_and_models_folders()
        
        accuracies, models, X_test, y_test, all_models = train_and_evaluate_models(df, target_column)
        
        # Find the best model
        best_model_name = max(accuracies, key=accuracies.get)
        best_model = all_models[best_model_name]
        # Print the accuracies of the models for comparison
        print(f"Model Comparison for {disease}:")
        for model_name, accuracy in accuracies.items():
            if model_name == best_model_name:
                print(f"{model_name} ({accuracy}%) - Selected as the best model due to its highest accuracy, robustness, and ability to handle complex data.")
            else:
                if model_name == "Logistic Regression":
                    reason = "Assumes linearity, which may not be suitable for complex heart disease patterns."
                elif model_name == "Decision Tree":
                    reason = "Has high accuracy but is prone to overfitting, making it less stable for medical diagnosis."
                elif model_name == "SVM":
                    reason = "Computationally expensive and may struggle with imbalanced heart disease data."
                elif model_name == "K Neighbors":
                    reason = "Sensitive to irrelevant features and slow for large datasets."
                else:
                    reason = "Not suitable compared to the best-performing model."

                print(f"{model_name} ({accuracy}%) - Not the best choice because {reason}.")
        # for model_name, accuracy in accuracies.items():
        #     print(f"{model_name}: {accuracy:.4f}")
        
        # Save the accuracy comparison plot
        save_accuracy_comparison(accuracies, disease, output_dir)
        
        
        # Get predictions for confusion matrix
        y_pred_best = best_model.predict(X_test)
        
        # Save the confusion matrix plot for the best model
        save_confusion_matrix(y_test, y_pred_best, disease, output_dir)
        
        # Save each model in the trained_models directory
        model_path = f"{models_dir}/best_model_{disease.replace(' ', '_').lower()}_{best_model_name.replace(' ', '_').lower()}.sav"
        save_best_model(accuracies, all_models, model_path)
        
    except FileNotFoundError as e:
        print(str(e))
    except KeyError as e:
        print(str(e))

# Train and save models for each disease
diseases = ["Diabetes", "Heart Disease", "Lung Cancer", "Thyroid", "Parkinson's"]

for disease in diseases:
    train_and_save_best_model_for_disease(disease)

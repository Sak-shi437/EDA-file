# EDA-file

Titanic Dataset: Exploratory Data Analysis and Feature Engineering
Project Overview
This notebook explores the Titanic passenger dataset using Python. The main objective is to understand the dataset through Exploratory Data Analysis (EDA), examine individual and pairwise relationships between features, identify data-quality issues, and create additional features that may be useful for a future machine-learning model.

The notebook focuses on analysis and feature engineering. It does not build or evaluate a predictive model.
Objectives
- Load and inspect the Titanic training and test datasets.
- Understand the types and meanings of the dataset columns.
- Perform univariate analysis on numerical and categorical features.
- Examine distributions, central tendency, dispersion, skewness, missing values, and potential outliers.
- Perform bivariate analysis to explore relationships between passenger features and survival.
- Engineer additional features from existing columns.
Tools and Libraries
The notebook uses:
- Python
- Pandas – loading, inspecting, filtering, and transforming tabular data.
- NumPy – numerical operations.
- Matplotlib – plotting distributions and other visualizations.
- Seaborn – statistical visualizations, including heatmaps and pair plots.
Install the libraries with:
pip install numpy pandas matplotlib seaborn jupyter
Dataset
The notebook loads two CSV files:
- train (1).csv – the training dataset, loaded into df.
- test (1).csv – the test dataset, loaded into df1.
The notebook currently uses Google Colab-style paths:
df = pd.read_csv("/content/train (1).csv")
df1 = pd.read_csv("/content/test (1).csv")
If you run it locally, update these paths to the locations of your CSV files.
Main columns explored
Column	Description in the analysis
PassengerId	Passenger identifier
Survived	Survival outcome; used to compare passenger groups
Pclass	Passenger class
Name	Passenger name
Sex	Passenger sex
Age	Passenger age
SibSp	Number of siblings/spouses aboard
Parch	Number of parents/children aboard
Ticket	Ticket identifier
Fare	Ticket fare
Cabin	Cabin information
Embarked	Port of embarkation
The notebook groups columns broadly as:
- Numerical: Age, Fare, PassengerId
- Categorical: Survived, Pclass, Sex, SibSp, Parch, Embarked
- Mixed/text-like: Name, Ticket, Cabin
Work Performed
1. Data loading and initial inspection
The notebook imports the required libraries, reads the training CSV, and inspects the dataset using methods such as head() and the DataFrame display.
2. Exploratory Data Analysis
The notebook describes EDA as an iterative process used to support model building, analysis and reporting, validation of assumptions, missing-value handling, feature engineering, and outlier detection.
Univariate analysis
Univariate analysis examines one feature at a time.

Numerical features – Age and Fare:
- Summary statistics using describe().
- Histograms and KDE plots to inspect distributions.
- Skewness calculations.
- Box plots to inspect spread and potential outliers.
- Filtering records with high values (Age > 65 and Fare > 250).
- Missing-value checks.
The notebook records these observations for Age:
- The age distribution is described as approximately normal.
- Around 20% of age values are missing.
- Some potential outliers are present.
Categorical features:
- Category frequencies using value_counts().
- Bar and pie charts for Embarked.
- Missing-value checking for Sex.
- Survival-related categorical exploration.
3. Bivariate analysis
Bivariate analysis studies the relationship between two features. The notebook outlines approaches for:
- Numerical vs. numerical: scatter plots, regression plots, 2D histograms/KDE plots, and correlation.
- Numerical vs. categorical: bar plots, box plots, KDE plots, violin plots, and scatter plots.
- Categorical vs. categorical: cross-tabulations, heatmaps, and stacked bar plots.
The notebook uses cross-tabulations and visualizations to examine relationships involving:
- Survived and Pclass
- Survived and Sex
- Survived and Embarked
- Sex and Embarked
- Pclass and Embarked
It also compares age distributions for passengers who survived and those who did not, and calculates the mean age for first-class passengers.
4. Feature engineering
The notebook creates or derives the following features:
New feature	How it is created	Purpose
individual_fare	Fare / (SibSp + Parch + 1)	Estimates fare per person in the passenger's travelling family/group, using the available family counts.
family_size	SibSp + Parch + 1	Counts the passenger along with the listed siblings/spouses and parents/children aboard.
family_type	Derived from family_size	Groups passengers into alone, small, or large family categories.
surname	Extracted from Name before the comma	Extracts the passenger's surname.
title	Extracted from Name after the comma	Extracts the passenger's title.
deck	First character of Cabin	Extracts a deck label from the cabin value.
The family grouping function in the notebook uses:
- alone – family size is 1.
- small – family size is greater than 1 and less than 5.
- large – all other family sizes (5 or more).
The notebook also groups several less common titles (including Rev., Dr., Col., Major., Capt., and Jonkheer.) into other.

For cabin analysis, missing Cabin values are filled with M, after which the first character is extracted into deck. The notebook compares deck with passenger class and survival.
Key Analysis Notes
- The notebook investigates missing values in Age, Fare, Sex, and Cabin.
- It uses distribution plots and box plots to inspect the numerical features.
- It uses skewness to describe distribution asymmetry and visualizes potential extreme values.
- It explores survival proportions across passenger class, sex, embarkation port, age, family type, and deck.
- It creates engineered features that could be considered in later predictive modelling.
These are exploratory steps; visual patterns and cross-tabulations alone do not establish causation.
How to Run
1. Download or clone the project files.
2. Place the Titanic training and test CSV files in an accessible folder.
3. Open Titanic_dataset.ipynb in Jupyter Notebook, JupyterLab, or Google Colab.
4. Update the CSV file paths in the data-loading cells if necessary.
5. Run the notebook cells in order.
Notes and Scope
- The notebook is an EDA and feature-engineering exercise, not a complete end-to-end prediction pipeline.
- No model training, validation, or prediction results are included in the notebook.
- The notebook contains an analysis note proposing an is_alone feature, while the implemented code creates family_type with an alone category instead. There is no separate is_alone column created in the current notebook.
- The notebook includes a correlation heatmap and a pair plot for df1; the pair plot uses the test DataFrame as written in the notebook.
Possible Next Steps
- Review and document the findings for each feature.
- Decide on suitable strategies for missing values.
- Inspect potential outliers before deciding whether to retain, transform, or otherwise handle them.
- Compare the distributions of original and transformed features where appropriate.
- Apply consistent feature engineering to both training and test datasets.
- Build and evaluate a classification model to predict Survived.
Project: Titanic Dataset – EDA and Feature Engineering
Notebook: Titanic_dataset.ipynb

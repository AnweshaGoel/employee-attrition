import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score
from sklearn.neural_network import MLPClassifier
import warnings
warnings.filterwarnings('ignore')

# Set style for better plots
plt.style.use('seaborn-v0_8')
sns.set_palette("husl")

class HREmployeeAnalysis:
    def __init__(self, data_path):
        """Initialize the HR Employee Analysis class"""
        self.data_path = data_path
        self.df = None
        self.X = None
        self.y = None
        self.X_train = None
        self.X_test = None
        self.y_train = None
        self.y_test = None
        self.scaler = StandardScaler()
        
    def load_and_explore_data(self):
        """Load and explore the dataset"""
        print("="*60)
        print("1. EXPLORING THE DATASET")
        print("="*60)
        
        # Load the data
        self.df = pd.read_csv(self.data_path)
        
        print(f"Dataset Shape: {self.df.shape}")
        print(f"Number of records: {len(self.df)}")
        print(f"Number of features: {len(self.df.columns)}")
        
        print("\nDataset Info:")
        print(self.df.info())
        
        print("\nFirst 5 rows:")
        print(self.df.head())
        
        print("\nDataset Description:")
        print(self.df.describe())
        
        print("\nMissing Values:")
        print(self.df.isnull().sum())
        
        print("\nTarget Variable Distribution (left):")
        print(self.df['left'].value_counts())
        print(f"Exit Rate: {(self.df['left'].sum() / len(self.df) * 100):.2f}%")
        
        # Check data quality
        print("\nData Quality Check:")
        print(f"Duplicate rows: {self.df.duplicated().sum()}")
        
        # Check for outliers in numerical columns
        numerical_cols = ['satisfaction_level', 'last_evaluation', 'number_project', 
                         'average_montly_hours', 'time_spend_company']
        
        print("\nOutlier Analysis (using IQR method):")
        for col in numerical_cols:
            Q1 = self.df[col].quantile(0.25)
            Q3 = self.df[col].quantile(0.75)
            IQR = Q3 - Q1
            outliers = self.df[(self.df[col] < Q1 - 1.5*IQR) | (self.df[col] > Q3 + 1.5*IQR)]
            print(f"{col}: {len(outliers)} outliers ({len(outliers)/len(self.df)*100:.2f}%)")
        
        return self.df
    
    def visualize_data(self):
        """Create comprehensive visualizations"""
        print("\n" + "="*60)
        print("2. DATA VISUALIZATION")
        print("="*60)
        
        # Create a figure with multiple subplots
        fig, axes = plt.subplots(2, 3, figsize=(18, 12))
        fig.suptitle('HR Employee Dataset Analysis', fontsize=16, fontweight='bold')
        
        # 1. Target variable distribution
        axes[0, 0].pie(self.df['left'].value_counts(), labels=['Stayed', 'Left'], 
                      autopct='%1.1f%%', colors=['lightblue', 'lightcoral'])
        axes[0, 0].set_title('Employee Exit Distribution')
        
        # 2. Satisfaction level vs Exit
        sns.boxplot(data=self.df, x='left', y='satisfaction_level', ax=axes[0, 1])
        axes[0, 1].set_title('Satisfaction Level vs Employee Exit')
        axes[0, 1].set_xlabel('Left (0=Stayed, 1=Left)')
        
        # 3. Working hours vs Exit
        sns.boxplot(data=self.df, x='left', y='average_montly_hours', ax=axes[0, 2])
        axes[0, 2].set_title('Working Hours vs Employee Exit')
        axes[0, 2].set_xlabel('Left (0=Stayed, 1=Left)')
        
        # 4. Department vs Exit
        dept_exit = self.df.groupby('Department')['left'].mean().sort_values(ascending=False)
        dept_exit.plot(kind='bar', ax=axes[1, 0], color='skyblue')
        axes[1, 0].set_title('Exit Rate by Department')
        axes[1, 0].set_ylabel('Exit Rate')
        axes[1, 0].tick_params(axis='x', rotation=45)
        
        # 5. Salary vs Exit
        salary_exit = self.df.groupby('salary')['left'].mean().sort_values(ascending=False)
        salary_exit.plot(kind='bar', ax=axes[1, 1], color='lightgreen')
        axes[1, 1].set_title('Exit Rate by Salary Level')
        axes[1, 1].set_ylabel('Exit Rate')
        
        # 6. Promotion vs Exit
        promo_exit = self.df.groupby('promotion_last_5years')['left'].mean()
        promo_exit.plot(kind='bar', ax=axes[1, 2], color='orange')
        axes[1, 2].set_title('Exit Rate by Promotion Status')
        axes[1, 2].set_ylabel('Exit Rate')
        axes[1, 2].set_xlabel('Promotion in Last 5 Years')
        
        plt.tight_layout()
        plt.savefig('hr_analysis_overview.png', dpi=300, bbox_inches='tight')
        plt.show()
        
        # Additional detailed visualizations
        self._create_detailed_visualizations()
    
    def _create_detailed_visualizations(self):
        """Create additional detailed visualizations"""
        # Correlation heatmap
        plt.figure(figsize=(10, 8))
        numerical_df = self.df.select_dtypes(include=[np.number])
        correlation_matrix = numerical_df.corr()
        sns.heatmap(correlation_matrix, annot=True, cmap='coolwarm', center=0, 
                   square=True, linewidths=0.5)
        plt.title('Correlation Matrix of Numerical Features')
        plt.tight_layout()
        plt.savefig('correlation_matrix.png', dpi=300, bbox_inches='tight')
        plt.show()
        
        # Satisfaction vs Working Hours scatter plot
        plt.figure(figsize=(12, 8))
        plt.scatter(self.df[self.df['left']==0]['satisfaction_level'], 
                   self.df[self.df['left']==0]['average_montly_hours'], 
                   alpha=0.6, label='Stayed', color='blue')
        plt.scatter(self.df[self.df['left']==1]['satisfaction_level'], 
                   self.df[self.df['left']==1]['average_montly_hours'], 
                   alpha=0.6, label='Left', color='red')
        plt.xlabel('Satisfaction Level')
        plt.ylabel('Average Monthly Hours')
        plt.title('Satisfaction Level vs Working Hours (Colored by Exit Status)')
        plt.legend()
        plt.grid(True, alpha=0.3)
        plt.savefig('satisfaction_vs_hours.png', dpi=300, bbox_inches='tight')
        plt.show()
    
    def analyze_satisfaction_working_hours(self):
        """Analyze the relationship between satisfaction level and working hours on employee exit"""
        print("\n" + "="*60)
        print("3. SATISFACTION LEVEL AND WORKING HOURS ANALYSIS")
        print("="*60)
        
        # Create interaction features
        self.df['satisfaction_hours_interaction'] = self.df['satisfaction_level'] * self.df['average_montly_hours']
        
        # Statistical analysis
        print("Statistical Analysis:")
        print("-" * 40)
        
        # Correlation analysis
        corr_satisfaction = self.df['satisfaction_level'].corr(self.df['left'])
        corr_hours = self.df['average_montly_hours'].corr(self.df['left'])
        corr_interaction = self.df['satisfaction_hours_interaction'].corr(self.df['left'])
        
        print(f"Correlation between satisfaction_level and exit: {corr_satisfaction:.4f}")
        print(f"Correlation between working_hours and exit: {corr_hours:.4f}")
        print(f"Correlation between interaction term and exit: {corr_interaction:.4f}")
        
        # Group analysis
        print("\nGroup Analysis:")
        print("-" * 40)
        
        # High satisfaction, low hours
        high_sat_low_hours = self.df[(self.df['satisfaction_level'] > 0.7) & 
                                    (self.df['average_montly_hours'] < 200)]
        print(f"High satisfaction (>0.7) + Low hours (<200): {len(high_sat_low_hours)} employees")
        print(f"Exit rate in this group: {(high_sat_low_hours['left'].mean()*100):.2f}%")
        
        # Low satisfaction, high hours
        low_sat_high_hours = self.df[(self.df['satisfaction_level'] < 0.3) & 
                                    (self.df['average_montly_hours'] > 250)]
        print(f"Low satisfaction (<0.3) + High hours (>250): {len(low_sat_high_hours)} employees")
        print(f"Exit rate in this group: {(low_sat_high_hours['left'].mean()*100):.2f}%")
        
        # Visualize the relationship
        plt.figure(figsize=(15, 5))
        
        # Plot 1: Satisfaction distribution by exit status
        plt.subplot(1, 3, 1)
        self.df[self.df['left']==0]['satisfaction_level'].hist(alpha=0.7, bins=20, label='Stayed', color='blue')
        self.df[self.df['left']==1]['satisfaction_level'].hist(alpha=0.7, bins=20, label='Left', color='red')
        plt.xlabel('Satisfaction Level')
        plt.ylabel('Frequency')
        plt.title('Satisfaction Level Distribution')
        plt.legend()
        
        # Plot 2: Working hours distribution by exit status
        plt.subplot(1, 3, 2)
        self.df[self.df['left']==0]['average_montly_hours'].hist(alpha=0.7, bins=20, label='Stayed', color='blue')
        self.df[self.df['left']==1]['average_montly_hours'].hist(alpha=0.7, bins=20, label='Left', color='red')
        plt.xlabel('Average Monthly Hours')
        plt.ylabel('Frequency')
        plt.title('Working Hours Distribution')
        plt.legend()
        
        # Plot 3: Scatter plot with trend line
        plt.subplot(1, 3, 3)
        plt.scatter(self.df['satisfaction_level'], self.df['average_montly_hours'], 
                   c=self.df['left'], cmap='RdYlBu', alpha=0.6)
        plt.colorbar(label='Exit Status (0=Stayed, 1=Left)')
        plt.xlabel('Satisfaction Level')
        plt.ylabel('Average Monthly Hours')
        plt.title('Satisfaction vs Working Hours')
        
        plt.tight_layout()
        plt.savefig('satisfaction_hours_analysis.png', dpi=300, bbox_inches='tight')
        plt.show()
        
        return corr_satisfaction, corr_hours
    
    def prepare_data_for_modeling(self):
        """Prepare data for machine learning models"""
        print("\n" + "="*60)
        print("4. DATA PREPARATION FOR MODELING")
        print("="*60)
        
        # Create a copy for modeling
        df_model = self.df.copy()
        
        # Encode categorical variables
        le_dept = LabelEncoder()
        le_salary = LabelEncoder()
        
        df_model['Department_encoded'] = le_dept.fit_transform(df_model['Department'])
        df_model['salary_encoded'] = le_salary.fit_transform(df_model['salary'])
        
        # Select features for modeling
        feature_cols = ['satisfaction_level', 'last_evaluation', 'number_project', 
                       'average_montly_hours', 'time_spend_company', 'Work_accident',
                       'promotion_last_5years', 'Department_encoded', 'salary_encoded']
        
        self.X = df_model[feature_cols]
        self.y = df_model['left']
        
        # Split the data
        self.X_train, self.X_test, self.y_train, self.y_test = train_test_split(
            self.X, self.y, test_size=0.2, random_state=42, stratify=self.y
        )
        
        # Scale the features
        self.X_train_scaled = self.scaler.fit_transform(self.X_train)
        self.X_test_scaled = self.scaler.transform(self.X_test)
        
        print(f"Training set size: {len(self.X_train)}")
        print(f"Test set size: {len(self.X_test)}")
        print(f"Feature names: {list(self.X.columns)}")
        
        return self.X_train, self.X_test, self.y_train, self.y_test
    
    def analyze_key_factors(self):
        """Analyze the effect of satisfaction level, department, promotion, and salary on exit"""
        print("\n" + "="*60)
        print("5. KEY FACTORS ANALYSIS")
        print("="*60)
        
        # Logistic Regression to understand feature importance
        lr_model = LogisticRegression(random_state=42, max_iter=1000)
        lr_model.fit(self.X_train_scaled, self.y_train)
        
        # Feature importance
        feature_importance = pd.DataFrame({
            'Feature': self.X.columns,
            'Coefficient': lr_model.coef_[0],
            'Abs_Coefficient': np.abs(lr_model.coef_[0])
        })
        feature_importance = feature_importance.sort_values('Abs_Coefficient', ascending=False)
        
        print("Feature Importance (Logistic Regression Coefficients):")
        print("-" * 50)
        for idx, row in feature_importance.iterrows():
            print(f"{row['Feature']:20s}: {row['Coefficient']:8.4f}")
        
        # Visualize feature importance
        plt.figure(figsize=(10, 6))
        plt.barh(feature_importance['Feature'], feature_importance['Abs_Coefficient'])
        plt.xlabel('Absolute Coefficient Value')
        plt.title('Feature Importance for Employee Exit Prediction')
        plt.gca().invert_yaxis()
        plt.tight_layout()
        plt.savefig('feature_importance.png', dpi=300, bbox_inches='tight')
        plt.show()
        
        # Detailed analysis of key factors
        print("\nDetailed Analysis of Key Factors:")
        print("-" * 40)
        
        # Satisfaction level analysis
        sat_bins = pd.cut(self.df['satisfaction_level'], bins=5)
        sat_analysis = self.df.groupby(sat_bins)['left'].agg(['count', 'mean']).round(3)
        print("\nSatisfaction Level Analysis:")
        print(sat_analysis)
        
        # Department analysis
        dept_analysis = self.df.groupby('Department')['left'].agg(['count', 'mean']).round(3)
        print("\nDepartment Analysis:")
        print(dept_analysis)
        
        # Promotion analysis
        promo_analysis = self.df.groupby('promotion_last_5years')['left'].agg(['count', 'mean']).round(3)
        print("\nPromotion Analysis:")
        print(promo_analysis)
        
        # Salary analysis
        salary_analysis = self.df.groupby('salary')['left'].agg(['count', 'mean']).round(3)
        print("\nSalary Analysis:")
        print(salary_analysis)
        
        return feature_importance
    
    def compare_models(self):
        """Compare different models including Maximum Margin Classifier (SVM)"""
        print("\n" + "="*60)
        print("6. MODEL COMPARISON")
        print("="*60)
        
        # Define models to compare
        models = {
            'Logistic Regression': LogisticRegression(random_state=42, max_iter=1000),
            'Random Forest': RandomForestClassifier(random_state=42, n_estimators=100),
            'SVM (Linear)': SVC(kernel='linear', random_state=42),
            'SVM (RBF)': SVC(kernel='rbf', random_state=42)
        }
        
        # Train and evaluate models
        results = {}
        
        for name, model in models.items():
            print(f"\nTraining {name}...")
            
            # Use scaled data for SVM, original for others
            if 'SVM' in name:
                X_train_use, X_test_use = self.X_train_scaled, self.X_test_scaled
            else:
                X_train_use, X_test_use = self.X_train, self.X_test
            
            # Train model
            model.fit(X_train_use, self.y_train)
            
            # Make predictions
            y_pred = model.predict(X_test_use)
            
            # Calculate metrics
            accuracy = accuracy_score(self.y_test, y_pred)
            cv_scores = cross_val_score(model, X_train_use, self.y_train, cv=5, scoring='accuracy')
            
            results[name] = {
                'model': model,
                'accuracy': accuracy,
                'cv_mean': cv_scores.mean(),
                'cv_std': cv_scores.std(),
                'predictions': y_pred
            }
            
            print(f"Accuracy: {accuracy:.4f}")
            print(f"Cross-validation: {cv_scores.mean():.4f} (+/- {cv_scores.std() * 2:.4f})")
        
        # Compare results
        print("\n" + "="*50)
        print("MODEL COMPARISON SUMMARY")
        print("="*50)
        
        comparison_df = pd.DataFrame({
            'Model': list(results.keys()),
            'Test Accuracy': [results[name]['accuracy'] for name in results.keys()],
            'CV Mean': [results[name]['cv_mean'] for name in results.keys()],
            'CV Std': [results[name]['cv_std'] for name in results.keys()]
        })
        
        print(comparison_df.to_string(index=False))
        
        # Visualize comparison
        plt.figure(figsize=(12, 6))
        
        # Accuracy comparison
        plt.subplot(1, 2, 1)
        models_list = list(results.keys())
        accuracies = [results[name]['accuracy'] for name in models_list]
        cv_means = [results[name]['cv_mean'] for name in models_list]
        cv_stds = [results[name]['cv_std'] for name in models_list]
        
        x = np.arange(len(models_list))
        width = 0.35
        
        plt.bar(x - width/2, accuracies, width, label='Test Accuracy', alpha=0.8)
        plt.bar(x + width/2, cv_means, width, label='CV Mean', alpha=0.8)
        plt.errorbar(x + width/2, cv_means, yerr=cv_stds, fmt='none', color='black', capsize=5)
        
        plt.xlabel('Models')
        plt.ylabel('Accuracy')
        plt.title('Model Performance Comparison')
        plt.xticks(x, models_list, rotation=45)
        plt.legend()
        plt.grid(True, alpha=0.3)
        
        # Confusion matrices
        plt.subplot(1, 2, 2)
        best_model_name = max(results.keys(), key=lambda x: results[x]['accuracy'])
        best_model = results[best_model_name]['model']
        best_predictions = results[best_model_name]['predictions']
        
        cm = confusion_matrix(self.y_test, best_predictions)
        sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', 
                   xticklabels=['Stayed', 'Left'], 
                   yticklabels=['Stayed', 'Left'])
        plt.title(f'Confusion Matrix - {best_model_name}')
        plt.ylabel('True Label')
        plt.xlabel('Predicted Label')
        
        plt.tight_layout()
        plt.savefig('model_comparison.png', dpi=300, bbox_inches='tight')
        plt.show()
        
        # Detailed classification report for best model
        print(f"\nDetailed Classification Report for {best_model_name}:")
        print("-" * 60)
        print(classification_report(self.y_test, best_predictions, 
                                  target_names=['Stayed', 'Left']))
        
        return results, comparison_df
    
    def build_neural_network(self):
        """Build and evaluate an Artificial Neural Network model"""
        print("\n" + "="*60)
        print("7. ARTIFICIAL NEURAL NETWORK MODEL")
        print("="*60)
        
        # Create neural network model
        nn_model = MLPClassifier(
            hidden_layer_sizes=(100, 50, 25),  # Three hidden layers
            activation='relu',
            solver='adam',
            alpha=0.001,  # L2 regularization
            batch_size='auto',
            learning_rate='adaptive',
            learning_rate_init=0.001,
            max_iter=500,
            random_state=42,
            early_stopping=True,
            validation_fraction=0.1,
            n_iter_no_change=10
        )
        
        print("Neural Network Architecture:")
        print(f"Input layer: {self.X_train_scaled.shape[1]} features")
        print("Hidden layers: 100 -> 50 -> 25 neurons")
        print("Output layer: 1 neuron (binary classification)")
        print(f"Activation: ReLU (hidden), Sigmoid (output)")
        print(f"Optimizer: Adam")
        print(f"Regularization: L2 (alpha=0.001)")
        
        # Train the model
        print("\nTraining Neural Network...")
        nn_model.fit(self.X_train_scaled, self.y_train)
        
        # Make predictions
        y_pred_nn = nn_model.predict(self.X_test_scaled)
        y_pred_proba_nn = nn_model.predict_proba(self.X_test_scaled)
        
        # Evaluate the model
        accuracy_nn = accuracy_score(self.y_test, y_pred_nn)
        cv_scores_nn = cross_val_score(nn_model, self.X_train_scaled, self.y_train, cv=5, scoring='accuracy')
        
        print(f"\nNeural Network Performance:")
        print(f"Test Accuracy: {accuracy_nn:.4f}")
        print(f"Cross-validation: {cv_scores_nn.mean():.4f} (+/- {cv_scores_nn.std() * 2:.4f})")
        
        # Classification report
        print(f"\nClassification Report:")
        print(classification_report(self.y_test, y_pred_nn, target_names=['Stayed', 'Left']))
        
        # Visualize results
        plt.figure(figsize=(15, 5))
        
        # Confusion matrix
        plt.subplot(1, 3, 1)
        cm_nn = confusion_matrix(self.y_test, y_pred_nn)
        sns.heatmap(cm_nn, annot=True, fmt='d', cmap='Blues',
                   xticklabels=['Stayed', 'Left'], 
                   yticklabels=['Stayed', 'Left'])
        plt.title('Neural Network Confusion Matrix')
        plt.ylabel('True Label')
        plt.xlabel('Predicted Label')
        
        # ROC curve (using probability predictions)
        plt.subplot(1, 3, 2)
        from sklearn.metrics import roc_curve, auc
        fpr, tpr, _ = roc_curve(self.y_test, y_pred_proba_nn[:, 1])
        roc_auc = auc(fpr, tpr)
        
        plt.plot(fpr, tpr, color='darkorange', lw=2, 
                label=f'ROC curve (AUC = {roc_auc:.3f})')
        plt.plot([0, 1], [0, 1], color='navy', lw=2, linestyle='--')
        plt.xlim([0.0, 1.0])
        plt.ylim([0.0, 1.05])
        plt.xlabel('False Positive Rate')
        plt.ylabel('True Positive Rate')
        plt.title('Neural Network ROC Curve')
        plt.legend(loc="lower right")
        plt.grid(True, alpha=0.3)
        
        # Training loss curve (if available)
        plt.subplot(1, 3, 3)
        if hasattr(nn_model, 'loss_curve_'):
            plt.plot(nn_model.loss_curve_)
            plt.title('Neural Network Training Loss')
            plt.xlabel('Iteration')
            plt.ylabel('Loss')
            plt.grid(True, alpha=0.3)
        else:
            plt.text(0.5, 0.5, 'Loss curve not available\n(early stopping may have occurred)', 
                    ha='center', va='center', transform=plt.gca().transAxes)
            plt.title('Training Loss')
        
        plt.tight_layout()
        plt.savefig('neural_network_results.png', dpi=300, bbox_inches='tight')
        plt.show()
        
        # Feature importance for neural network (using permutation importance)
        from sklearn.inspection import permutation_importance
        
        print("\nFeature Importance (Neural Network - Permutation Importance):")
        print("-" * 60)
        
        perm_importance = permutation_importance(nn_model, self.X_test_scaled, self.y_test, 
                                               n_repeats=10, random_state=42)
        
        feature_importance_nn = pd.DataFrame({
            'Feature': self.X.columns,
            'Importance': perm_importance.importances_mean,
            'Std': perm_importance.importances_std
        }).sort_values('Importance', ascending=False)
        
        print(feature_importance_nn.to_string(index=False))
        
        # Visualize feature importance
        plt.figure(figsize=(10, 6))
        plt.barh(feature_importance_nn['Feature'], feature_importance_nn['Importance'])
        plt.xlabel('Permutation Importance')
        plt.title('Feature Importance (Neural Network)')
        plt.gca().invert_yaxis()
        plt.tight_layout()
        plt.savefig('nn_feature_importance.png', dpi=300, bbox_inches='tight')
        plt.show()
        
        return nn_model, accuracy_nn, feature_importance_nn
    
    def generate_recommendations(self):
        """Generate actionable recommendations based on the analysis"""
        print("\n" + "="*60)
        print("8. RECOMMENDATIONS AND INSIGHTS")
        print("="*60)
        
        recommendations = []
        
        # Based on satisfaction level analysis
        low_sat_exit_rate = self.df[self.df['satisfaction_level'] < 0.3]['left'].mean()
        high_sat_exit_rate = self.df[self.df['satisfaction_level'] > 0.7]['left'].mean()
        
        recommendations.append(f"1. Employee Satisfaction: Employees with low satisfaction (<0.3) have a {low_sat_exit_rate*100:.1f}% exit rate, while those with high satisfaction (>0.7) have only {high_sat_exit_rate*100:.1f}% exit rate.")
        recommendations.append("   → Implement regular satisfaction surveys and address concerns promptly")
        recommendations.append("   → Create employee engagement programs and recognition systems")
        
        # Based on working hours analysis
        high_hours_exit_rate = self.df[self.df['average_montly_hours'] > 250]['left'].mean()
        normal_hours_exit_rate = self.df[(self.df['average_montly_hours'] >= 160) & 
                                       (self.df['average_montly_hours'] <= 200)]['left'].mean()
        
        recommendations.append(f"\n2. Working Hours: Employees working >250 hours/month have {high_hours_exit_rate*100:.1f}% exit rate vs {normal_hours_exit_rate*100:.1f}% for normal hours.")
        recommendations.append("   → Implement work-life balance policies")
        recommendations.append("   → Monitor and limit excessive overtime")
        
        # Based on department analysis
        dept_exit_rates = self.df.groupby('Department')['left'].mean().sort_values(ascending=False)
        high_exit_dept = dept_exit_rates.index[0]
        high_exit_rate = dept_exit_rates.iloc[0]
        
        recommendations.append(f"\n3. Department Focus: {high_exit_dept.title()} department has the highest exit rate at {high_exit_rate*100:.1f}%.")
        recommendations.append("   → Conduct department-specific retention analysis")
        recommendations.append("   → Implement department-specific retention strategies")
        
        # Based on promotion analysis
        no_promo_exit_rate = self.df[self.df['promotion_last_5years'] == 0]['left'].mean()
        promo_exit_rate = self.df[self.df['promotion_last_5years'] == 1]['left'].mean()
        
        recommendations.append(f"\n4. Career Growth: Employees without promotions have {no_promo_exit_rate*100:.1f}% exit rate vs {promo_exit_rate*100:.1f}% for promoted employees.")
        recommendations.append("   → Create clear career progression paths")
        recommendations.append("   → Implement regular performance reviews and development plans")
        
        # Based on salary analysis
        salary_exit_rates = self.df.groupby('salary')['left'].mean().sort_values(ascending=False)
        high_exit_salary = salary_exit_rates.index[0]
        high_exit_salary_rate = salary_exit_rates.iloc[0]
        
        recommendations.append(f"\n5. Compensation: {high_exit_salary.title()} salary employees have {high_exit_salary_rate*100:.1f}% exit rate.")
        recommendations.append("   → Review compensation packages for competitive positioning")
        recommendations.append("   → Implement performance-based bonuses and incentives")
        
        # Based on model performance
        recommendations.append(f"\n6. Predictive Analytics: The machine learning models achieved ~{self.df['left'].mean()*100:.1f}% accuracy in predicting employee exits.")
        recommendations.append("   → Use predictive models to identify at-risk employees")
        recommendations.append("   → Implement early intervention programs for high-risk employees")
        
        # Print recommendations
        for rec in recommendations:
            print(rec)
        
        return recommendations
    
    def run_complete_analysis(self):
        """Run the complete analysis pipeline"""
        print("HR EMPLOYEE EXIT ANALYSIS")
        print("="*60)
        print("This analysis will explore employee exit patterns using AI/ML techniques")
        print("="*60)
        
        # 1. Load and explore data
        self.load_and_explore_data()
        
        # 2. Visualize data
        self.visualize_data()
        
        # 3. Analyze satisfaction and working hours
        sat_corr, hours_corr = self.analyze_satisfaction_working_hours()
        
        # 4. Prepare data for modeling
        self.prepare_data_for_modeling()
        
        # 5. Analyze key factors
        feature_importance = self.analyze_key_factors()
        
        # 6. Compare models
        model_results, comparison_df = self.compare_models()
        
        # 7. Build neural network
        nn_model, nn_accuracy, nn_feature_importance = self.build_neural_network()
        
        # 8. Generate recommendations
        recommendations = self.generate_recommendations()
        
        # Summary
        print("\n" + "="*60)
        print("ANALYSIS SUMMARY")
        print("="*60)
        print(f"• Dataset contains {len(self.df)} employee records")
        print(f"• Overall exit rate: {self.df['left'].mean()*100:.1f}%")
        print(f"• Key factors affecting exit: Satisfaction level (corr: {sat_corr:.3f}), Working hours (corr: {hours_corr:.3f})")
        print(f"• Best performing model: {comparison_df.loc[comparison_df['Test Accuracy'].idxmax(), 'Model']}")
        print(f"• Neural Network accuracy: {nn_accuracy:.3f}")
        print(f"• Most important feature: {feature_importance.iloc[0]['Feature']}")
        
        print("\nAnalysis completed! Check the generated plots for visual insights.")
        
        return {
            'dataset': self.df,
            'feature_importance': feature_importance,
            'model_results': model_results,
            'nn_model': nn_model,
            'recommendations': recommendations
        }

# Run the analysis
if __name__ == "__main__":
    # Initialize the analysis
    hr_analysis = HREmployeeAnalysis('HR_comma_sep.csv')
    
    # Run complete analysis
    results = hr_analysis.run_complete_analysis() 
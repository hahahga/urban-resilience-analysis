# Urban Resilience Analysis

[![Python 3.8+](https://img.shields.io/badge/python-3.8+-blue.svg)](https://www.python.org/downloads/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)

A comprehensive framework for analyzing urban resilience across Chinese cities using statistical methods, spatial analysis, and machine learning techniques.

## Features

- **Distribution Fitting**: Analyze probability distributions of resilience indicators
- **Lorenz Curve Analysis**: Assess inequality in urban resilience distribution
- **Correlation Analysis**: Explore relationships between resilience factors
- **Feature Importance**: Identify key drivers of urban resilience
- **Spatial Clustering**: Discover patterns in geographic distribution
- **Outlier Detection**: Identify anomalous cities
- **Monte Carlo Comparison**: Compare real data with simulated scenarios

## Project Structure

```
urban-resilience-analysis/
├── src/
│   ├── __init__.py
│   ├── config.py
│   └── urban_resilience_analysis.py
├── data/
│   ├── china_city_real_data.csv
│   └── china_city_monte_carlo_data.csv
├── outputs/
│   ├── figures/
│   │   ├── distribution_fit.png
│   │   ├── lorenz_curve.png
│   │   ├── correlation_matrix.png
│   │   ├── feature_importance.png
│   │   ├── clustering_map.png
│   │   ├── outlier_analysis.png
│   │   ├── data_comparison.png
│   │   └── comprehensive_dashboard.png
│   └── tables/
│       ├── real_city_analysis.csv
│       └── monte_carlo_analysis.csv
├── notebooks/
│   └── analysis_demo.ipynb
├── requirements.txt
├── LICENSE
└── README.md
```

## Installation

### 1. Clone the Repository

```bash
git clone https://github.com/yourusername/urban-resilience-analysis.git
cd urban-resilience-analysis
```

### 2. Create Virtual Environment

```bash
python -m venv venv
source venv/bin/activate  # Linux/Mac
# or
.\venv\Scripts\activate  # Windows
```

### 3. Install Dependencies

```bash
pip install -r requirements.txt
```

## Data Description

### Real City Data (`china_city_real_data.csv`)

| Column | Description |
|--------|-------------|
| City | City name (Chinese) |
| Lon | Longitude |
| Lat | Latitude |
| Real_GDP | GDP (trillion CNY) |
| Real_Population | Population (10,000 people) |
| Real_Hospital_Beds | Hospital beds per 1000 people |
| Real_Resilience | Calculated resilience score |

### Monte Carlo Data (`china_city_monte_carlo_data.csv`)

Simulated data for comparison with real-world observations.

## Usage

### Command Line

```bash
cd src
python urban_resilience_analysis.py --real_data ../data/china_city_real_data.csv --mc_data ../data/china_city_monte_carlo_data.csv --output ../outputs
```

### Python API

```python
from src.urban_resilience_analysis import UrbanResilienceAnalyzer

# Initialize analyzer
analyzer = UrbanResilienceAnalyzer(
    real_data_path='data/china_city_real_data.csv',
    mc_data_path='data/china_city_monte_carlo_data.csv',
    output_dir='outputs'
)

# Run full analysis
analyzer.run_full_analysis()

# Or run individual analyses
analyzer.plot_lorenz_curve(analyzer.real_data['Real_Resilience'].values)
gini = analyzer.calculate_lorenz_curve(analyzer.real_data['Real_Resilience'].values)[2]
print(f"Gini Coefficient: {gini:.4f}")
```

## Analysis Methods

### 1. Distribution Fitting

Fits multiple probability distributions (Normal, Log-normal, Gamma, Beta) to resilience scores and evaluates goodness of fit using Kolmogorov-Smirnov test.

### 2. Lorenz Curve & Gini Coefficient

Measures inequality in resilience distribution:
- Gini = 0: Perfect equality
- Gini = 1: Perfect inequality

### 3. Correlation Analysis

Computes Pearson correlation coefficients between resilience indicators.

### 4. Feature Importance

Uses Random Forest to identify the most influential factors for urban resilience.

### 5. Spatial Clustering

Applies K-means clustering to identify groups of cities with similar resilience profiles.

### 6. Outlier Detection

Identifies anomalous cities using IQR and Z-score methods.

## Results

### Key Findings

| Metric | Value |
|--------|-------|
| Number of Cities | 50 |
| Mean Resilience Score | 58.4 |
| Gini Coefficient | 0.12 |
| Top City | Beijing (81.5) |

### Visualization Examples

#### Comprehensive Dashboard
![Dashboard](outputs/figures/comprehensive_dashboard.png)

#### Lorenz Curve
![Lorenz Curve](outputs/figures/lorenz_curve.png)

#### Spatial Clustering
![Clustering Map](outputs/figures/clustering_map.png)

## Technical Stack

- **Python 3.8+**
- **Data Processing**: pandas, numpy
- **Visualization**: matplotlib, seaborn
- **Statistical Analysis**: scipy, statsmodels
- **Machine Learning**: scikit-learn
- **Spatial Analysis**: geopandas, shapely

## Requirements

```
pandas>=1.3.0
numpy>=1.21.0
scipy>=1.7.0
matplotlib>=3.4.0
seaborn>=0.11.0
scikit-learn>=1.0.0
geopandas>=0.9.0
statsmodels>=0.12.0
```

## License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.

## Citation

If you use this code in your research, please cite:

```bibtex
@misc{urban-resilience-analysis-2024,
  author = {Urban Resilience Research Team},
  title = {Urban Resilience Analysis: A Comprehensive Framework},
  year = {2024},
  publisher = {GitHub},
  url = {https://github.com/yourusername/urban-resilience-analysis}
}
```

## Contact

For questions or issues, please open a GitHub issue.

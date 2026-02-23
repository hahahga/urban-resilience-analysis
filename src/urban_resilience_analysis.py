"""
Urban Resilience Analysis
=========================
A comprehensive framework for analyzing urban resilience across Chinese cities.

This module provides tools for:
- Probability distribution fitting
- Lorenz curve analysis for inequality assessment
- Correlation and feature importance analysis
- Spatial clustering and visualization
- Monte Carlo simulation comparison

Author: Urban Resilience Research Team
License: MIT
"""

import warnings
warnings.filterwarnings('ignore')

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from scipy import stats
from scipy.optimize import curve_fit
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import cross_val_score
import matplotlib.patches as mpatches
from matplotlib.gridspec import GridSpec
from pathlib import Path

plt.rcParams['font.sans-serif'] = ['SimHei', 'DejaVu Sans', 'Arial Unicode MS']
plt.rcParams['axes.unicode_minus'] = False
plt.rcParams['figure.dpi'] = 150
plt.rcParams['savefig.dpi'] = 300


class UrbanResilienceAnalyzer:
    """
    A comprehensive analyzer for urban resilience assessment.
    
    This class provides methods for analyzing urban resilience data,
    including distribution fitting, inequality analysis, correlation
    analysis, and spatial clustering.
    
    Attributes:
        real_data (pd.DataFrame): Real city data
        mc_data (pd.DataFrame): Monte Carlo simulated data
        output_dir (Path): Output directory for results
    
    Example:
        >>> analyzer = UrbanResilienceAnalyzer('data/real.csv', 'data/mc.csv')
        >>> analyzer.run_full_analysis()
    """
    
    def __init__(self, real_data_path: str, mc_data_path: str, output_dir: str = 'outputs'):
        """
        Initialize the analyzer with data paths.
        
        Args:
            real_data_path (str): Path to real city data CSV
            mc_data_path (str): Path to Monte Carlo data CSV
            output_dir (str): Output directory for saving results
        """
        self.real_data = pd.read_csv(real_data_path)
        self.mc_data = pd.read_csv(mc_data_path)
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        
        self.figures_dir = self.output_dir / 'figures'
        self.tables_dir = self.output_dir / 'tables'
        self.figures_dir.mkdir(parents=True, exist_ok=True)
        self.tables_dir.mkdir(parents=True, exist_ok=True)
        
        print(f"Loaded {len(self.real_data)} real cities and {len(self.mc_data)} MC samples")
    
    def fit_distributions(self, data: np.ndarray, distributions: list = None) -> dict:
        """
        Fit multiple probability distributions to data.
        
        Args:
            data (np.ndarray): Data to fit
            distributions (list): List of distribution names to fit
        
        Returns:
            dict: Fitted parameters and goodness of fit for each distribution
        """
        if distributions is None:
            distributions = ['norm', 'lognorm', 'gamma', 'beta', 'expon']
        
        results = {}
        
        for dist_name in distributions:
            try:
                dist = getattr(stats, dist_name)
                params = dist.fit(data)
                
                ks_stat, ks_pval = stats.kstest(data, dist_name, args=params)
                
                results[dist_name] = {
                    'params': params,
                    'ks_statistic': ks_stat,
                    'ks_pvalue': ks_pval,
                    'distribution': dist
                }
            except Exception as e:
                print(f"Failed to fit {dist_name}: {e}")
        
        return results
    
    def plot_distribution_fit(self, data: np.ndarray, title: str = 'Distribution Fit',
                              save_path: str = None):
        """
        Plot histogram with fitted distributions.
        
        Args:
            data (np.ndarray): Data to analyze
            title (str): Plot title
            save_path (str): Path to save the figure
        """
        fig, ax = plt.subplots(figsize=(10, 6))
        
        n, bins, patches = ax.hist(data, bins=30, density=True, alpha=0.6, 
                                   color='steelblue', edgecolor='black')
        
        x = np.linspace(data.min(), data.max(), 1000)
        
        colors = ['red', 'green', 'orange', 'purple', 'brown']
        distributions = ['norm', 'lognorm', 'gamma']
        
        fit_results = self.fit_distributions(data, distributions)
        
        for (dist_name, result), color in zip(fit_results.items(), colors):
            dist = result['distribution']
            params = result['params']
            y = dist.pdf(x, *params)
            ax.plot(x, y, color=color, linewidth=2, 
                   label=f'{dist_name} (KS={result["ks_statistic"]:.4f})')
        
        ax.set_xlabel('Resilience Score', fontsize=12)
        ax.set_ylabel('Density', fontsize=12)
        ax.set_title(title, fontsize=14, fontweight='bold')
        ax.legend(loc='best')
        ax.grid(True, alpha=0.3)
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            print(f"Saved distribution fit plot to {save_path}")
        
        plt.close()
        
        return fit_results
    
    def calculate_lorenz_curve(self, data: np.ndarray) -> tuple:
        """
        Calculate Lorenz curve for inequality analysis.
        
        Args:
            data (np.ndarray): Data to analyze
        
        Returns:
            tuple: (cumulative_population, cumulative_value, gini_coefficient)
        """
        sorted_data = np.sort(data)
        n = len(sorted_data)
        
        cumulative_pop = np.arange(1, n + 1) / n
        
        cumulative_value = np.cumsum(sorted_data) / np.sum(sorted_data)
        
        gini = 1 - 2 * np.trapz(cumulative_value, cumulative_pop)
        
        return cumulative_pop, cumulative_value, gini
    
    def plot_lorenz_curve(self, real_data: np.ndarray, mc_data: np.ndarray = None,
                          save_path: str = None):
        """
        Plot Lorenz curve for inequality comparison.
        
        Args:
            real_data (np.ndarray): Real city resilience data
            mc_data (np.ndarray): Monte Carlo data (optional)
            save_path (str): Path to save the figure
        """
        fig, ax = plt.subplots(figsize=(10, 8))
        
        cum_pop_real, cum_val_real, gini_real = self.calculate_lorenz_curve(real_data)
        
        ax.plot(cum_pop_real, cum_val_real, 'b-', linewidth=2.5, 
               label=f'Real Data (Gini={gini_real:.3f})')
        
        if mc_data is not None:
            cum_pop_mc, cum_val_mc, gini_mc = self.calculate_lorenz_curve(mc_data)
            ax.plot(cum_pop_mc, cum_val_mc, 'r--', linewidth=2.5,
                   label=f'Monte Carlo (Gini={gini_mc:.3f})')
        
        ax.plot([0, 1], [0, 1], 'k--', linewidth=1.5, label='Perfect Equality')
        
        ax.fill_between(cum_pop_real, cum_pop_real, cum_val_real, 
                        alpha=0.3, color='blue')
        
        ax.set_xlabel('Cumulative Share of Cities', fontsize=12)
        ax.set_ylabel('Cumulative Share of Resilience', fontsize=12)
        ax.set_title('Lorenz Curve Analysis of Urban Resilience', 
                    fontsize=14, fontweight='bold')
        ax.legend(loc='lower right', fontsize=11)
        ax.grid(True, alpha=0.3)
        ax.set_xlim(0, 1)
        ax.set_ylim(0, 1)
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            print(f"Saved Lorenz curve to {save_path}")
        
        plt.close()
        
        return gini_real
    
    def plot_correlation_matrix(self, data: pd.DataFrame, 
                                columns: list = None,
                                save_path: str = None):
        """
        Plot correlation matrix heatmap.
        
        Args:
            data (pd.DataFrame): Input data
            columns (list): Columns to include in correlation
            save_path (str): Path to save the figure
        """
        if columns is None:
            columns = data.select_dtypes(include=[np.number]).columns.tolist()
        
        corr_matrix = data[columns].corr()
        
        fig, ax = plt.subplots(figsize=(10, 8))
        
        mask = np.triu(np.ones_like(corr_matrix, dtype=bool))
        
        sns.heatmap(corr_matrix, mask=mask, annot=True, fmt='.2f',
                   cmap='RdBu_r', center=0, square=True,
                   linewidths=0.5, ax=ax,
                   cbar_kws={'shrink': 0.8})
        
        ax.set_title('Correlation Matrix of Urban Resilience Indicators',
                    fontsize=14, fontweight='bold')
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            print(f"Saved correlation matrix to {save_path}")
        
        plt.close()
        
        return corr_matrix
    
    def analyze_feature_importance(self, X: np.ndarray, y: np.ndarray,
                                   feature_names: list,
                                   save_path: str = None):
        """
        Analyze feature importance using Random Forest.
        
        Args:
            X (np.ndarray): Feature matrix
            y (np.ndarray): Target variable
            feature_names (list): List of feature names
            save_path (str): Path to save the figure
        """
        rf = RandomForestRegressor(n_estimators=100, random_state=42, n_jobs=-1)
        rf.fit(X, y)
        
        importances = rf.feature_importances_
        indices = np.argsort(importances)[::-1]
        
        fig, ax = plt.subplots(figsize=(10, 6))
        
        colors = plt.cm.RdYlBu_r(np.linspace(0.2, 0.8, len(feature_names)))
        
        bars = ax.barh(range(len(feature_names)), 
                       importances[indices],
                       color=colors)
        
        ax.set_yticks(range(len(feature_names)))
        ax.set_yticklabels([feature_names[i] for i in indices])
        ax.set_xlabel('Feature Importance', fontsize=12)
        ax.set_title('Feature Importance Analysis for Urban Resilience',
                    fontsize=14, fontweight='bold')
        ax.grid(True, axis='x', alpha=0.3)
        
        for bar, imp in zip(bars, importances[indices]):
            ax.text(bar.get_width() + 0.01, bar.get_y() + bar.get_height()/2,
                   f'{imp:.3f}', va='center', fontsize=10)
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            print(f"Saved feature importance plot to {save_path}")
        
        plt.close()
        
        return dict(zip(feature_names, importances))
    
    def perform_clustering(self, data: pd.DataFrame, 
                           features: list,
                           n_clusters: int = 4,
                           save_path: str = None):
        """
        Perform K-means clustering and visualize results.
        
        Args:
            data (pd.DataFrame): Input data with coordinates
            features (list): Features for clustering
            n_clusters (int): Number of clusters
            save_path (str): Path to save the figure
        """
        X = data[features].values
        scaler = StandardScaler()
        X_scaled = scaler.fit_transform(X)
        
        kmeans = KMeans(n_clusters=n_clusters, random_state=42, n_init=10)
        labels = kmeans.fit_predict(X_scaled)
        
        data_copy = data.copy()
        data_copy['Cluster'] = labels
        
        fig, ax = plt.subplots(figsize=(12, 10))
        
        colors = plt.cm.Set1(np.linspace(0, 1, n_clusters))
        
        for i in range(n_clusters):
            cluster_data = data_copy[data_copy['Cluster'] == i]
            ax.scatter(cluster_data['Lon'], cluster_data['Lat'],
                      c=[colors[i]], s=100, alpha=0.7,
                      label=f'Cluster {i+1} (n={len(cluster_data)})',
                      edgecolors='black', linewidth=0.5)
        
        ax.set_xlabel('Longitude', fontsize=12)
        ax.set_ylabel('Latitude', fontsize=12)
        ax.set_title('Spatial Clustering of Urban Resilience',
                    fontsize=14, fontweight='bold')
        ax.legend(loc='lower left', fontsize=10)
        ax.grid(True, alpha=0.3)
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            print(f"Saved clustering map to {save_path}")
        
        plt.close()
        
        return data_copy, kmeans
    
    def detect_outliers(self, data: np.ndarray, method: str = 'iqr') -> np.ndarray:
        """
        Detect outliers using specified method.
        
        Args:
            data (np.ndarray): Input data
            method (str): Detection method ('iqr' or 'zscore')
        
        Returns:
            np.ndarray: Boolean mask of outliers
        """
        if method == 'iqr':
            Q1 = np.percentile(data, 25)
            Q3 = np.percentile(data, 75)
            IQR = Q3 - Q1
            lower = Q1 - 1.5 * IQR
            upper = Q3 + 1.5 * IQR
            return (data < lower) | (data > upper)
        elif method == 'zscore':
            z_scores = np.abs(stats.zscore(data))
            return z_scores > 3
        else:
            raise ValueError(f"Unknown method: {method}")
    
    def plot_outlier_analysis(self, data: pd.DataFrame, 
                              column: str,
                              save_path: str = None):
        """
        Plot outlier analysis with box plot and distribution.
        
        Args:
            data (pd.DataFrame): Input data
            column (str): Column to analyze
            save_path (str): Path to save the figure
        """
        fig, axes = plt.subplots(1, 2, figsize=(14, 5))
        
        ax1 = axes[0]
        box_data = data[column].values
        bp = ax1.boxplot(box_data, patch_artist=True)
        bp['boxes'][0].set_facecolor('lightblue')
        ax1.set_ylabel(column, fontsize=12)
        ax1.set_title('Box Plot', fontsize=12, fontweight='bold')
        
        outliers = self.detect_outliers(box_data)
        ax1.scatter(np.ones(sum(outliers)) * 1.1, box_data[outliers],
                   c='red', s=50, zorder=5, label=f'Outliers (n={sum(outliers)})')
        ax1.legend()
        
        ax2 = axes[1]
        ax2.hist(box_data[~outliers], bins=20, alpha=0.7, color='steelblue',
                label='Normal', edgecolor='black')
        ax2.hist(box_data[outliers], bins=10, alpha=0.7, color='red',
                label='Outliers', edgecolor='black')
        ax2.set_xlabel(column, fontsize=12)
        ax2.set_ylabel('Frequency', fontsize=12)
        ax2.set_title('Distribution with Outliers', fontsize=12, fontweight='bold')
        ax2.legend()
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            print(f"Saved outlier analysis to {save_path}")
        
        plt.close()
        
        return outliers
    
    def plot_data_comparison(self, real_data: pd.DataFrame, 
                             mc_data: pd.DataFrame,
                             columns: list = None,
                             save_path: str = None):
        """
        Compare real and Monte Carlo data distributions.
        
        Args:
            real_data (pd.DataFrame): Real city data
            mc_data (pd.DataFrame): Monte Carlo data
            columns (list): Columns to compare
            save_path (str): Path to save the figure
        """
        if columns is None:
            columns = ['GDP', 'Population', 'Hospital_Beds', 'Resilience']
        
        n_cols = len(columns)
        fig, axes = plt.subplots(2, 2, figsize=(14, 10))
        axes = axes.flatten()
        
        for i, col in enumerate(columns[:4]):
            ax = axes[i]
            
            real_col = [c for c in real_data.columns if col.lower() in c.lower()]
            mc_col = [c for c in mc_data.columns if col.lower() in c.lower()]
            
            if real_col and mc_col:
                ax.hist(real_data[real_col[0]], bins=20, alpha=0.6, 
                       label='Real Data', color='steelblue', edgecolor='black')
                ax.hist(mc_data[mc_col[0]], bins=20, alpha=0.6,
                       label='Monte Carlo', color='coral', edgecolor='black')
                ax.set_xlabel(col, fontsize=11)
                ax.set_ylabel('Frequency', fontsize=11)
                ax.set_title(f'{col} Distribution Comparison', fontsize=12, fontweight='bold')
                ax.legend()
                ax.grid(True, alpha=0.3)
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            print(f"Saved data comparison to {save_path}")
        
        plt.close()
    
    def create_comprehensive_dashboard(self, save_path: str = None):
        """
        Create a comprehensive analysis dashboard.
        
        Args:
            save_path (str): Path to save the figure
        """
        fig = plt.figure(figsize=(20, 16))
        gs = GridSpec(3, 3, figure=fig, hspace=0.3, wspace=0.3)
        
        ax1 = fig.add_subplot(gs[0, 0])
        resilience = self.real_data['Real_Resilience'].values
        ax1.hist(resilience, bins=25, color='steelblue', edgecolor='black', alpha=0.7)
        ax1.set_xlabel('Resilience Score')
        ax1.set_ylabel('Frequency')
        ax1.set_title('Resilience Distribution', fontweight='bold')
        ax1.grid(True, alpha=0.3)
        
        ax2 = fig.add_subplot(gs[0, 1])
        cum_pop, cum_val, gini = self.calculate_lorenz_curve(resilience)
        ax2.plot(cum_pop, cum_val, 'b-', linewidth=2)
        ax2.plot([0, 1], [0, 1], 'k--', linewidth=1)
        ax2.fill_between(cum_pop, cum_pop, cum_val, alpha=0.3)
        ax2.set_xlabel('Cumulative Cities')
        ax2.set_ylabel('Cumulative Resilience')
        ax2.set_title(f'Lorenz Curve (Gini={gini:.3f})', fontweight='bold')
        ax2.grid(True, alpha=0.3)
        
        ax3 = fig.add_subplot(gs[0, 2])
        feature_cols = ['Real_GDP', 'Real_Population', 'Real_Hospital_Beds']
        if all(c in self.real_data.columns for c in feature_cols):
            corr = self.real_data[feature_cols + ['Real_Resilience']].corr()
            sns.heatmap(corr, annot=True, fmt='.2f', cmap='RdBu_r', 
                       center=0, ax=ax3, square=True)
        ax3.set_title('Correlation Matrix', fontweight='bold')
        
        ax4 = fig.add_subplot(gs[1, :2])
        scatter = ax4.scatter(self.real_data['Lon'], self.real_data['Lat'],
                             c=self.real_data['Real_Resilience'],
                             s=100, cmap='RdYlGn', alpha=0.7,
                             edgecolors='black', linewidth=0.5)
        plt.colorbar(scatter, ax=ax4, label='Resilience')
        ax4.set_xlabel('Longitude')
        ax4.set_ylabel('Latitude')
        ax4.set_title('Spatial Distribution of Urban Resilience', fontweight='bold')
        ax4.grid(True, alpha=0.3)
        
        ax5 = fig.add_subplot(gs[1, 2])
        features = ['Real_GDP', 'Real_Population', 'Real_Hospital_Beds']
        if all(f in self.real_data.columns for f in features):
            X = self.real_data[features].values
            y = self.real_data['Real_Resilience'].values
            rf = RandomForestRegressor(n_estimators=50, random_state=42)
            rf.fit(X, y)
            importances = rf.feature_importances_
            ax5.barh(['GDP', 'Population', 'Hospital Beds'], importances, color='teal')
            ax5.set_xlabel('Importance')
            ax5.set_title('Feature Importance', fontweight='bold')
            ax5.grid(True, axis='x', alpha=0.3)
        
        ax6 = fig.add_subplot(gs[2, :])
        top_cities = self.real_data.nlargest(15, 'Real_Resilience')
        colors = plt.cm.RdYlGn(np.linspace(0.2, 0.8, len(top_cities)))
        bars = ax6.barh(top_cities['City'], top_cities['Real_Resilience'], color=colors)
        ax6.set_xlabel('Resilience Score')
        ax6.set_title('Top 15 Cities by Resilience Score', fontweight='bold')
        ax6.grid(True, axis='x', alpha=0.3)
        
        plt.suptitle('Urban Resilience Analysis Dashboard', fontsize=16, fontweight='bold', y=1.02)
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            print(f"Saved comprehensive dashboard to {save_path}")
        
        plt.close()
    
    def run_full_analysis(self):
        """
        Run complete analysis pipeline and save all results.
        """
        print("=" * 60)
        print("Starting Urban Resilience Analysis")
        print("=" * 60)
        
        print("\n1. Distribution Fitting Analysis...")
        self.plot_distribution_fit(
            self.real_data['Real_Resilience'].values,
            title='Resilience Score Distribution Fit',
            save_path=self.figures_dir / 'distribution_fit.png'
        )
        
        print("\n2. Lorenz Curve Analysis...")
        gini = self.plot_lorenz_curve(
            self.real_data['Real_Resilience'].values,
            self.mc_data['MC_Resilience'].values if 'MC_Resilience' in self.mc_data.columns else None,
            save_path=self.figures_dir / 'lorenz_curve.png'
        )
        print(f"   Gini Coefficient: {gini:.4f}")
        
        print("\n3. Correlation Matrix Analysis...")
        feature_cols = ['Real_GDP', 'Real_Population', 'Real_Hospital_Beds', 'Real_Resilience']
        self.plot_correlation_matrix(
            self.real_data,
            columns=feature_cols,
            save_path=self.figures_dir / 'correlation_matrix.png'
        )
        
        print("\n4. Feature Importance Analysis...")
        X = self.real_data[['Real_GDP', 'Real_Population', 'Real_Hospital_Beds']].values
        y = self.real_data['Real_Resilience'].values
        self.analyze_feature_importance(
            X, y,
            feature_names=['GDP', 'Population', 'Hospital Beds'],
            save_path=self.figures_dir / 'feature_importance.png'
        )
        
        print("\n5. Spatial Clustering Analysis...")
        self.perform_clustering(
            self.real_data,
            features=['Real_GDP', 'Real_Population', 'Real_Hospital_Beds', 'Real_Resilience'],
            n_clusters=4,
            save_path=self.figures_dir / 'clustering_map.png'
        )
        
        print("\n6. Outlier Detection Analysis...")
        self.plot_outlier_analysis(
            self.real_data,
            column='Real_Resilience',
            save_path=self.figures_dir / 'outlier_analysis.png'
        )
        
        print("\n7. Data Comparison Analysis...")
        self.plot_data_comparison(
            self.real_data, self.mc_data,
            save_path=self.figures_dir / 'data_comparison.png'
        )
        
        print("\n8. Creating Comprehensive Dashboard...")
        self.create_comprehensive_dashboard(
            save_path=self.figures_dir / 'comprehensive_dashboard.png'
        )
        
        print("\n9. Saving Analysis Results...")
        self.real_data.to_csv(self.tables_dir / 'real_city_analysis.csv', index=False)
        self.mc_data.to_csv(self.tables_dir / 'monte_carlo_analysis.csv', index=False)
        
        print("\n" + "=" * 60)
        print("Analysis Complete!")
        print(f"Results saved to: {self.output_dir}")
        print("=" * 60)


def main():
    """Main entry point for the analysis."""
    import argparse
    
    parser = argparse.ArgumentParser(description='Urban Resilience Analysis')
    parser.add_argument('--real_data', type=str, default='data/china_city_real_data.csv',
                       help='Path to real city data')
    parser.add_argument('--mc_data', type=str, default='data/china_city_monte_carlo_data.csv',
                       help='Path to Monte Carlo data')
    parser.add_argument('--output', type=str, default='outputs',
                       help='Output directory')
    
    args = parser.parse_args()
    
    analyzer = UrbanResilienceAnalyzer(
        real_data_path=args.real_data,
        mc_data_path=args.mc_data,
        output_dir=args.output
    )
    
    analyzer.run_full_analysis()


if __name__ == '__main__':
    main()
